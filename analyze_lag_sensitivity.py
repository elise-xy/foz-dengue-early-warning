#!/usr/bin/env python3
"""Evaluate lagged surveillance predictors for dengue warning.

Reads the audited weekly feature CSV from data/processed/ and writes results to
tables/. Run fit_warning_models.py first to produce the baseline predictions
used to check agreement with the main analysis.

In corr(x[t-lag], case_innovation[t]), a positive lag means the external
observation precedes the case innovation. Screen lags on development weeks,
select them by raw validation Brier score, and evaluate them on the reused
2021–2022 temporal test weeks. Use observed mosquito survey weeks for the
correlation and observations at most four weeks old for model inputs.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

# Limit BLAS threads to avoid oversubscription.
for _thread_variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_thread_variable] = "1"

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "processed" / "foz_weekly_features_audited.csv"
TABLES = ROOT / "tables"
LAGS = tuple(range(13))
HORIZONS = (1, 2, 4, 6, 8)
TARGET_HORIZON = 4
DEVELOPMENT_END = pd.Timestamp("2019-12-30")
FRESH_MFAI_MAX_AGE_WEEKS = 4
CCF_BOOTSTRAP_REPS = 2000
TEST_BOOTSTRAP_REPS = 2000
BLOCK_LENGTH_WEEKS = 13
RNG_SEED_CCF = 8127
RNG_SEED_TEST = 8191


def load_warning_module():
    """Load the primary model definitions without depending on the cwd."""
    path = ROOT / "fit_warning_models.py"
    spec = importlib.util.spec_from_file_location("warning_models_for_lag_sensitivity", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load warning-model definitions")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def harmonic_design(index: np.ndarray, include_second_harmonic: bool = True) -> np.ndarray:
    """Deterministic annual design on the original weekly lattice."""
    t = np.asarray(index, dtype=float)
    centred = (t - np.mean(t)) / max(1.0, np.std(t))
    omega = 2.0 * np.pi / 52.1775
    columns = [np.ones(len(t)), centred, np.sin(omega * t), np.cos(omega * t)]
    if include_second_harmonic:
        columns.extend([np.sin(2.0 * omega * t), np.cos(2.0 * omega * t)])
    return np.column_stack(columns)


def ols_residual(values: np.ndarray, design: np.ndarray, fit_mask: np.ndarray) -> np.ndarray:
    """Fit a deterministic nuisance model only on the supplied development rows."""
    y = np.asarray(values, dtype=float)
    mask = np.asarray(fit_mask, dtype=bool) & np.isfinite(y) & np.isfinite(design).all(axis=1)
    if int(mask.sum()) <= design.shape[1] + 2:
        raise RuntimeError("Too few complete development rows for residualisation")
    coefficient, *_ = np.linalg.lstsq(design[mask], y[mask], rcond=None)
    residual = y - design @ coefficient
    residual[~np.isfinite(y)] = np.nan
    return residual


def case_innovations(frame: pd.DataFrame, development: np.ndarray) -> np.ndarray:
    """AR(2)+trend+annual/semiannual residuals fitted on development only."""
    y = np.log1p(frame["probable"].to_numpy(dtype=float))
    time_index = np.arange(len(frame), dtype=float)
    deterministic = harmonic_design(time_index, include_second_harmonic=True)
    lag1 = pd.Series(y).shift(1).to_numpy()
    lag2 = pd.Series(y).shift(2).to_numpy()
    design = np.column_stack([deterministic, lag1, lag2])
    fit_mask = development & np.isfinite(design).all(axis=1)
    coefficient, *_ = np.linalg.lstsq(design[fit_mask], y[fit_mask], rcond=None)
    innovation = y - np.nan_to_num(design, nan=0.0) @ coefficient
    innovation[~np.isfinite(design).all(axis=1)] = np.nan
    return innovation


def moving_block_indices(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    starts = np.arange(max(1, n - block + 1))
    selected: list[int] = []
    while len(selected) < n:
        start = int(rng.choice(starts))
        selected.extend(range(start, min(start + block, n)))
    return np.asarray(selected[:n], dtype=int)


def finite_correlation(x: np.ndarray, y: np.ndarray) -> tuple[int, float, float]:
    mask = np.isfinite(x) & np.isfinite(y)
    n = int(mask.sum())
    if n < 4 or np.std(x[mask]) < 1e-12 or np.std(y[mask]) < 1e-12:
        return n, float("nan"), float("nan")
    pearson = float(np.corrcoef(x[mask], y[mask])[0, 1])
    spearman = float(spearmanr(x[mask], y[mask]).statistic)
    return n, pearson, spearman


def aligned_block_bootstrap_ci(
    x: np.ndarray, y: np.ndarray, seed: int, block: int = BLOCK_LENGTH_WEEKS,
    repetitions: int = CCF_BOOTSTRAP_REPS,
) -> tuple[float, float, int]:
    """Aligned moving-block percentile interval, retaining missingness patterns."""
    rng = np.random.default_rng(seed)
    estimates: list[float] = []
    for _ in range(repetitions):
        idx = moving_block_indices(len(x), block, rng)
        n, value, _ = finite_correlation(x[idx], y[idx])
        if n >= 8 and np.isfinite(value):
            estimates.append(value)
    if len(estimates) < max(100, repetitions // 4):
        return float("nan"), float("nan"), len(estimates)
    lo, hi = np.quantile(estimates, [0.025, 0.975])
    return float(lo), float(hi), len(estimates)


def build_lag_features(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[tuple[str, int], list[str]]]:
    """Create 0--12 week issue-time features on the full weekly lattice."""
    out = frame.copy()
    mapping: dict[tuple[str, int], list[str]] = {}
    rain = np.log1p(out["precipitation_mm"].clip(lower=0))
    for lag in LAGS:
        temp_name = f"lagstudy_temp_mean_c_lag{lag}"
        rain_name = f"lagstudy_log1p_rain_lag{lag}"
        out[temp_name] = out["temp_mean_c"].shift(lag)
        out[rain_name] = rain.shift(lag)
        mapping[("temperature", lag)] = [temp_name]
        mapping[("rainfall", lag)] = [rain_name]

        historical_mfai = out["mfai_last"].shift(lag)
        historical_age = out["vector_observation_age"].shift(lag)
        historical_quality = out["vector_quality_q"].shift(lag)
        historical_observed = out["vector_observed"].shift(lag)
        fresh = historical_age.le(FRESH_MFAI_MAX_AGE_WEEKS) & historical_mfai.notna()
        mfai_name = f"lagstudy_mfai_fresh_lag{lag}"
        age_name = f"lagstudy_mfai_source_age_lag{lag}"
        quality_name = f"lagstudy_mfai_quality_lag{lag}"
        observed_name = f"lagstudy_mfai_observed_indicator_lag{lag}"
        out[mfai_name] = historical_mfai.where(fresh)
        out[age_name] = historical_age.where(fresh)
        out[quality_name] = historical_quality.where(fresh)
        out[observed_name] = historical_observed.where(historical_age.notna()).fillna(0.0)
        mapping[("mfai_fresh", lag)] = [mfai_name, age_name, quality_name, observed_name]
    return out, mapping


def development_ccf(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    development = frame["split"].eq("development").to_numpy()
    time_index = np.arange(len(frame), dtype=float)
    innovation = case_innovations(frame, development)
    full_harmonics = harmonic_design(time_index, include_second_harmonic=True)
    mfai_harmonics = harmonic_design(time_index, include_second_harmonic=False)[:, [0, 2, 3]]
    anomaly = {
        "temperature": ols_residual(
            frame["temp_mean_c"].to_numpy(dtype=float), full_harmonics, development
        ),
        "rainfall": ols_residual(
            np.log1p(frame["precipitation_mm"].clip(lower=0)).to_numpy(dtype=float),
            full_harmonics, development,
        ),
        # Use observed survey weeks so carried-forward values cannot inflate the CCF sample.
        "mfai_observed_only": ols_residual(
            frame["mfai"].to_numpy(dtype=float), mfai_harmonics, development
        ),
    }
    dev_position = np.flatnonzero(development)
    start, stop = int(dev_position.min()), int(dev_position.max()) + 1
    case_dev = innovation[start:stop]
    rows: list[dict] = []
    for factor_index, (factor, values) in enumerate(anomaly.items()):
        factor_dev = values[start:stop]
        for lag in LAGS:
            shifted = pd.Series(factor_dev).shift(lag).to_numpy(dtype=float)
            n, pearson, rank = finite_correlation(shifted, case_dev)
            lo, hi, valid_reps = aligned_block_bootstrap_ci(
                shifted, case_dev, seed=RNG_SEED_CCF + 100 * factor_index + lag
            )
            rows.append({
                "factor": factor,
                "lag_weeks_predictor_precedes_case": lag,
                "development_start": frame.loc[development, "week"].min().date().isoformat(),
                "development_end": frame.loc[development, "week"].max().date().isoformat(),
                "n_aligned_pairs": n,
                "pearson_residual_ccf": pearson,
                "spearman_residual_ccf": rank,
                "pearson_block13_bootstrap_95_lo": lo,
                "pearson_block13_bootstrap_95_hi": hi,
                "bootstrap_repetitions_requested": CCF_BOOTSTRAP_REPS,
                "bootstrap_repetitions_valid": valid_reps,
                "case_residualisation": "development OLS: log1p cases ~ AR(2)+trend+annual+semiannual harmonics",
                "factor_residualisation": (
                    "development OLS: value ~ trend+annual+semiannual harmonics"
                    if factor != "mfai_observed_only"
                    else "observation weeks only; development OLS: MFAI ~ annual harmonics"
                ),
                "sign_convention": "corr(external[t-lag],case_innovation[t]); association, not causation",
            })
    return pd.DataFrame(rows), anomaly


def discrimination_metrics(y: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    return {
        "auroc": float(roc_auc_score(y, probability)) if len(np.unique(y)) == 2 else float("nan"),
        "auprc": float(average_precision_score(y, probability)),
        "brier": float(brier_score_loss(y, probability)),
        "log_score": float(log_loss(y, np.c_[1.0 - probability, probability], labels=[0, 1])),
    }


def validation_screen(
    frame: pd.DataFrame, base_features: list[str], mapping: dict[tuple[str, int], list[str]], wm,
) -> pd.DataFrame:
    """Use a common L2-logistic screen, fitted on development and scored in 2020.

    The screen is intentionally lower variance and much cheaper than repeatedly
    tuning 39 tree ensembles on only 18 development events.  After selection,
    each frozen lag is refitted with the unchanged primary HGB pipeline.
    """
    target = f"outbreak_h{TARGET_HORIZON}"
    development = wm.horizon_split(frame, "development", TARGET_HORIZON, target)
    validation = wm.horizon_split(frame, "validation", TARGET_HORIZON, target)
    y_development = development[target].astype(int).to_numpy()
    y_validation = validation[target].astype(int).to_numpy()
    specifications: list[tuple[str, int | None, list[str]]] = [("case_history", None, base_features)]
    for factor in ("temperature", "rainfall", "mfai_fresh"):
        for lag in LAGS:
            specifications.append((factor, lag, base_features + mapping[(factor, lag)]))
    rows: list[dict] = []
    baseline_metrics: dict[str, float] | None = None
    for factor, lag, features in specifications:
        model = make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            StandardScaler(),
            LogisticRegression(C=0.5, max_iter=2000, random_state=81),
        )
        model.fit(development[features], y_development)
        probability = model.predict_proba(validation[features])[:, 1]
        metrics = discrimination_metrics(y_validation, probability)
        if factor == "case_history":
            baseline_metrics = metrics
        if baseline_metrics is None:
            raise RuntimeError("Baseline must be evaluated before lag candidates")
        rows.append({
            "factor": factor,
            "lag_weeks": lag,
            "n_development": int(len(development)),
            "n_validation": int(len(validation)),
            "development_events": int(y_development.sum()),
            "validation_events": int(y_validation.sum()),
            "validation_raw_auroc": metrics["auroc"],
            "validation_raw_auprc": metrics["auprc"],
            "validation_raw_brier": metrics["brier"],
            "validation_raw_log_score": metrics["log_score"],
            "raw_auroc_difference_vs_case_history": metrics["auroc"] - baseline_metrics["auroc"],
            "raw_auprc_difference_vs_case_history": metrics["auprc"] - baseline_metrics["auprc"],
            "raw_brier_difference_vs_case_history": metrics["brier"] - baseline_metrics["brier"],
            "selection_role": (
                "reference only" if factor == "case_history"
                else "L2-logistic candidate; minimum raw validation Brier within factor selects lag"
            ),
            "feature_columns": "+".join(features),
        })
    return pd.DataFrame(rows)


def select_lags(validation: pd.DataFrame) -> dict[str, int]:
    selected: dict[str, int] = {}
    for factor in ("temperature", "rainfall", "mfai_fresh"):
        candidates = validation.loc[validation["factor"].eq(factor)].copy()
        candidates = candidates.sort_values(["validation_raw_brier", "lag_weeks"], kind="mergesort")
        selected[factor] = int(candidates.iloc[0]["lag_weeks"])
    return selected


def fit_final_nested(
    frame: pd.DataFrame, specifications: dict[str, list[str]], wm,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]]:
    """Refit frozen specifications, calibrate in 2020, then open locked test."""
    performance_rows: list[dict] = []
    probability_rows: list[pd.DataFrame] = []
    h4_probabilities: dict[str, np.ndarray] = {}
    records: dict[tuple[str, int], dict] = {}
    for model_name, features in specifications.items():
        for horizon in HORIZONS:
            target = f"outbreak_h{horizon}"
            development = wm.horizon_split(frame, "development", horizon, target)
            validation = wm.horizon_split(frame, "validation", horizon, target)
            test = wm.horizon_split(frame, "locked_test", horizon, target)
            y_development = development[target].astype(int).to_numpy()
            y_validation = validation[target].astype(int).to_numpy()
            y_test = test[target].astype(int).to_numpy()
            model = wm.make_hgb_classifier()
            model.fit(development[features], y_development)
            p_validation_raw = model.predict_proba(validation[features])[:, 1]
            p_test_raw = model.predict_proba(test[features])[:, 1]
            calibrator = wm.PlattCalibrator.fit(y_validation, p_validation_raw)
            records[(model_name, horizon)] = {
                "development": development,
                "validation": validation,
                "test": test,
                "y_development": y_development,
                "y_validation": y_validation,
                "y_test": y_test,
                "p_validation_raw": p_validation_raw,
                "p_test_raw": p_test_raw,
                "p_validation": calibrator.predict(p_validation_raw),
                "p_test": calibrator.predict(p_test_raw),
                "features": features,
            }

        # Apply the main analysis's cross-horizon adjustment.
        for split_name in ("validation", "test"):
            matrices: list[pd.DataFrame] = []
            for horizon in HORIZONS:
                record = records[(model_name, horizon)]
                matrices.append(pd.DataFrame({
                    "week": record[split_name]["week"].to_numpy(),
                    f"h{horizon}": record[f"p_{split_name}"],
                }).set_index("week"))
            nested = pd.concat(matrices, axis=1).sort_index()
            nested.loc[:, :] = np.maximum.accumulate(nested.to_numpy(dtype=float), axis=1)
            for horizon in HORIZONS:
                record = records[(model_name, horizon)]
                record[f"p_{split_name}"] = record[split_name]["week"].map(
                    nested[f"h{horizon}"]
                ).to_numpy(dtype=float)

    for model_name, features in specifications.items():
        record = records[(model_name, TARGET_HORIZON)]
        watch, alert = wm.warning_thresholds(record["y_validation"], record["p_validation"])
        row = wm.metric_row(
            model_name, TARGET_HORIZON, record["y_test"], record["p_test"], record["p_test_raw"],
            watch, alert, float(record["y_development"].mean()),
        )
        row["analysis_role"] = "second-round reviewer-requested post-hoc temporal lag sensitivity"
        row["feature_set"] = "+".join(features)
        performance_rows.append(row)
        h4_probabilities[model_name] = record["p_test"].copy()
        probability_rows.append(pd.DataFrame({
            "week": record["test"]["week"].to_numpy(),
            "model": model_name,
            "horizon_weeks": TARGET_HORIZON,
            "observed_event": record["y_test"],
            "raw_probability": record["p_test_raw"],
            "nested_calibrated_probability": record["p_test"],
            "watch_threshold": watch,
            "alert_threshold": alert,
        }))
    performance = pd.DataFrame(performance_rows)
    baseline = performance.loc[performance["model"].eq("case_history_hgb")].iloc[0]
    for metric, source in (("auroc", "auroc"), ("auprc", "auprc"), ("brier", "brier_calibrated")):
        performance[f"{metric}_difference_vs_case_history"] = performance[source] - float(baseline[source])
    return performance, pd.concat(probability_rows, ignore_index=True), h4_probabilities


def paired_locked_test_bootstrap(
    y: np.ndarray, baseline: np.ndarray, alternatives: dict[str, np.ndarray], wm,
) -> pd.DataFrame:
    rng = np.random.default_rng(RNG_SEED_TEST)
    rows: list[dict] = []
    for model_name, probability in alternatives.items():
        samples = {"auroc": [], "auprc": [], "brier": []}
        for _ in range(TEST_BOOTSTRAP_REPS):
            idx = wm.moving_block_indices(len(y), BLOCK_LENGTH_WEEKS, rng)
            yy, pb, pa = y[idx], baseline[idx], probability[idx]
            if len(np.unique(yy)) == 2:
                samples["auroc"].append(float(roc_auc_score(yy, pa) - roc_auc_score(yy, pb)))
                samples["auprc"].append(float(
                    average_precision_score(yy, pa) - average_precision_score(yy, pb)
                ))
            samples["brier"].append(float(brier_score_loss(yy, pa) - brier_score_loss(yy, pb)))
        point = {
            "auroc": float(roc_auc_score(y, probability) - roc_auc_score(y, baseline)),
            "auprc": float(average_precision_score(y, probability) - average_precision_score(y, baseline)),
            "brier": float(brier_score_loss(y, probability) - brier_score_loss(y, baseline)),
        }
        for metric, values in samples.items():
            lo, hi = np.quantile(values, [0.025, 0.975])
            rows.append({
                "comparison": f"{model_name} minus case_history_hgb",
                "metric": metric,
                "point_difference_alternative_minus_baseline": point[metric],
                "block_length_weeks": BLOCK_LENGTH_WEEKS,
                "bootstrap_repetitions": TEST_BOOTSTRAP_REPS,
                "bootstrap_95_lo": float(lo),
                "bootstrap_95_hi": float(hi),
                "interpretation": "alternative minus baseline; lower is better only for Brier",
            })
    return pd.DataFrame(rows)


def mfai_freshness_audit(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for split, group in frame.groupby("split", sort=False):
        observed_positions = np.flatnonzero(group["vector_observed"].to_numpy(dtype=int) == 1)
        gaps = np.diff(observed_positions) if len(observed_positions) > 1 else np.asarray([], dtype=int)
        rows.append({
            "split": split,
            "start": group["week"].min().date().isoformat(),
            "end": group["week"].max().date().isoformat(),
            "n_weeks": int(len(group)),
            "raw_mfai_observation_weeks": int(group["mfai"].notna().sum()),
            "raw_mfai_observation_fraction": float(group["mfai"].notna().mean()),
            "fresh_locf_age_le2_weeks": int(
                (group["mfai_last"].notna() & group["vector_observation_age"].le(2)).sum()
            ),
            "fresh_locf_age_le4_weeks": int(
                (group["mfai_last"].notna() & group["vector_observation_age"].le(4)).sum()
            ),
            "fresh_locf_age_le4_fraction": float(
                (group["mfai_last"].notna() & group["vector_observation_age"].le(4)).mean()
            ),
            "maximum_gap_between_raw_observations_weeks": int(gaps.max()) if len(gaps) else None,
            "freshness_rule_used_for_prediction": f"last MFAI retained only when age <= {FRESH_MFAI_MAX_AGE_WEEKS} weeks",
        })
    return pd.DataFrame(rows)


def count_runs(values: np.ndarray) -> tuple[int, int]:
    x = np.asarray(values, dtype=bool)
    starts = x & ~np.r_[False, x[:-1]]
    count = int(starts.sum())
    complete = count - int(bool(x[-1]))
    return count, max(0, complete)


def ccm_eligibility_audit(frame: pd.DataFrame) -> pd.DataFrame:
    development = frame.loc[frame["split"].eq("development")].copy()
    regular = bool(development["week"].diff().dropna().eq(pd.Timedelta(days=7)).all())
    annual_cycles = float((development["week"].max() - development["week"].min()).days / 365.2425)
    total_runs, complete_runs = count_runs(development["high_burden_week"].fillna(0).to_numpy())
    factors = {
        "temperature": development["temp_mean_c"],
        "rainfall": development["precipitation_mm"],
        "mfai_observed_only": development["mfai"],
    }
    rows: list[dict] = []
    for factor, series in factors.items():
        positions = np.flatnonzero(series.notna().to_numpy())
        gaps = np.diff(positions) if len(positions) > 1 else np.asarray([], dtype=int)
        complete = int(series.notna().sum())
        coverage = float(series.notna().mean())
        max_gap = int(gaps.max()) if len(gaps) else len(development)
        checks = {
            "regular_weekly_grid_at_least_95pct": regular,
            "at_least_five_annual_cycles": annual_cycles >= 5.0,
            "at_least_five_complete_outbreak_recurrences": complete_runs >= 5,
            "at_least_100_contemporaneous_measurements": complete >= 100,
            "measurement_coverage_at_least_80pct": coverage >= 0.80,
            "maximum_measurement_gap_at_most_2_weeks": max_gap <= 2,
        }
        eligible = bool(all(checks.values()))
        failed = [name for name, passed in checks.items() if not passed]
        rows.append({
            "factor": factor,
            "development_weeks": int(len(development)),
            "development_annual_cycles": annual_cycles,
            "complete_measurements": complete,
            "measurement_coverage": coverage,
            "maximum_gap_weeks": max_gap,
            "high_burden_runs_total": total_runs,
            "high_burden_runs_complete_before_boundary": complete_runs,
            **checks,
            "ccm_eligible_under_recorded_study_audit": eligible,
            "failed_criteria": ";".join(failed),
            "decision": (
                "CCM may be attempted" if eligible
                else "CCM not used: library-size convergence would not be auditable with this development series"
            ),
        })
    return pd.DataFrame(rows)


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    wm = load_warning_module()
    frame = pd.read_csv(DATA, parse_dates=["week"]).sort_values("week").reset_index(drop=True)
    if not frame["week"].is_unique:
        raise RuntimeError("Input week keys must be unique")
    if not frame["week"].diff().dropna().eq(pd.Timedelta(days=7)).all():
        raise RuntimeError("Lag sensitivity requires a regular seven-day lattice")
    if frame.loc[frame["split"].eq("development"), "week"].max() != DEVELOPMENT_END:
        raise RuntimeError("Development endpoint changed; lag-selection audit must be reviewed")

    ccf, _ = development_ccf(frame)
    ccf.to_csv(TABLES / "lag_residual_ccf_development.csv", index=False)
    freshness = mfai_freshness_audit(frame)
    freshness.to_csv(TABLES / "lag_mfai_freshness_audit.csv", index=False)
    ccm_audit = ccm_eligibility_audit(frame)
    ccm_audit.to_csv(TABLES / "lag_ccm_eligibility_audit.csv", index=False)

    augmented, mapping = build_lag_features(frame)
    base_features = wm.feature_sets()["case_history_hgb"]
    validation = validation_screen(augmented, base_features, mapping, wm)
    selected = select_lags(validation)
    validation["selected_within_factor_by_2020_validation_only"] = False
    for factor, lag in selected.items():
        validation.loc[
            validation["factor"].eq(factor) & validation["lag_weeks"].eq(lag),
            "selected_within_factor_by_2020_validation_only",
        ] = True
    validation.to_csv(TABLES / "lag_predictive_selection_validation.csv", index=False)

    ccf_peak = {}
    for factor, ccf_name in (
        ("temperature", "temperature"),
        ("rainfall", "rainfall"),
        ("mfai_fresh", "mfai_observed_only"),
    ):
        subset = ccf.loc[ccf["factor"].eq(ccf_name)].copy()
        subset["absolute_ccf"] = subset["pearson_residual_ccf"].abs()
        subset = subset.sort_values(["absolute_ccf", "lag_weeks_predictor_precedes_case"], ascending=[False, True])
        ccf_peak[factor] = int(subset.iloc[0]["lag_weeks_predictor_precedes_case"])

    selected_rows = []
    for factor, lag in selected.items():
        chosen = validation.loc[
            validation["factor"].eq(factor) & validation["lag_weeks"].eq(lag)
        ].iloc[0]
        ccf_name = "mfai_observed_only" if factor == "mfai_fresh" else factor
        ccf_chosen = ccf.loc[
            ccf["factor"].eq(ccf_name)
            & ccf["lag_weeks_predictor_precedes_case"].eq(lag)
        ].iloc[0]
        selected_rows.append({
            "factor": factor,
            "selected_lag_weeks_by_validation_brier": lag,
            "development_ccf_peak_absolute_lag_weeks": ccf_peak[factor],
            "development_residual_ccf_at_selected_lag": ccf_chosen["pearson_residual_ccf"],
            "development_ccf_pairs_at_selected_lag": int(ccf_chosen["n_aligned_pairs"]),
            "validation_raw_brier_at_selected_lag": chosen["validation_raw_brier"],
            "validation_raw_brier_difference_vs_case_history": chosen[
                "raw_brier_difference_vs_case_history"
            ],
            "selection_rule": "minimum raw H4 L2-logistic validation Brier within factor; lower lag breaks exact ties",
        })
    selection_summary = pd.DataFrame(selected_rows)
    selection_summary.to_csv(TABLES / "lag_selected_feature_summary.csv", index=False)

    specifications = {
        "case_history_hgb": base_features,
        f"case_plus_temperature_lag{selected['temperature']}_hgb": (
            base_features + mapping[("temperature", selected["temperature"])]
        ),
        f"case_plus_rainfall_lag{selected['rainfall']}_hgb": (
            base_features + mapping[("rainfall", selected["rainfall"])]
        ),
        f"case_plus_mfai_fresh_lag{selected['mfai_fresh']}_hgb": (
            base_features + mapping[("mfai_fresh", selected["mfai_fresh"])]
        ),
        "case_plus_selected_external_lags_hgb": (
            base_features
            + mapping[("temperature", selected["temperature"])]
            + mapping[("rainfall", selected["rainfall"])]
            + mapping[("mfai_fresh", selected["mfai_fresh"])]
        ),
    }
    performance, probabilities, h4_probabilities = fit_final_nested(augmented, specifications, wm)

    # Verify the four-week baseline against the saved main-analysis forecasts.
    primary_path = TABLES / "forecast_probabilities_locked_test_long.csv"
    baseline_reproduction_max_abs_difference = None
    if primary_path.exists():
        primary = pd.read_csv(primary_path, parse_dates=["week"])
        primary = primary.loc[
            primary["horizon_weeks"].eq(TARGET_HORIZON)
            & primary["model"].eq("case_history_hgb")
        ].sort_values("week")
        reproduced = probabilities.loc[probabilities["model"].eq("case_history_hgb")].sort_values("week")
        baseline_reproduction_max_abs_difference = float(np.max(np.abs(
            primary["calibrated_probability"].to_numpy(dtype=float)
            - reproduced["nested_calibrated_probability"].to_numpy(dtype=float)
        )))
        if baseline_reproduction_max_abs_difference > 1e-14:
            raise RuntimeError(
                "Lag-sensitivity baseline did not reproduce the primary analysis: "
                f"max absolute difference={baseline_reproduction_max_abs_difference}"
            )

    performance.to_csv(TABLES / "lag_selected_locked_test_performance.csv", index=False)
    probabilities.to_csv(TABLES / "lag_selected_locked_test_probabilities.csv", index=False)
    test_y = probabilities.loc[
        probabilities["model"].eq("case_history_hgb"), "observed_event"
    ].to_numpy(dtype=int)
    paired = paired_locked_test_bootstrap(
        test_y,
        h4_probabilities["case_history_hgb"],
        {name: probability for name, probability in h4_probabilities.items() if name != "case_history_hgb"},
        wm,
    )
    paired.to_csv(TABLES / "lag_selected_locked_test_paired_block13.csv", index=False)

    specification = {
        "analysis_role": "second-round reviewer-requested post-hoc temporal sensitivity with development/validation-only lag selection",
        "primary_target": "high burden within the next four weeks (outbreak_h4)",
        "lag_range_weeks": list(LAGS),
        "lag_sign_convention": "corr(external[t-lag], case_innovation[t]); positive lag means external precedes case",
        "causal_interpretation": (
            "None. Residual CCF can reflect remaining common drivers, measurement schedules, autocorrelation, "
            "or model misspecification; it is used only as an association diagnostic."
        ),
        "multiplicity_interpretation": (
            "Thirteen lags per factor were inspected. Block-bootstrap intervals are descriptive and no lag-wise "
            "claim of statistical significance is made; the reused temporal test evaluates the settings frozen for this sensitivity run but is not a new independent confirmation."
        ),
        "case_residualisation": "development-only AR(2)+linear trend+annual/semiannual harmonic OLS on log1p cases",
        "weather_residualisation": "development-only trend+annual/semiannual harmonic OLS; rainfall analysed as log1p(mm)",
        "mfai_ccf": "raw observation weeks only; annual-harmonic residual; no carried-forward pseudo-replication",
        "mfai_prediction": {
            "value": "last observed MFAI at historical lag",
            "freshness_limit_weeks": FRESH_MFAI_MAX_AGE_WEEKS,
            "additional_fields": ["source age", "vector quality", "observation indicator"],
            "limitation": "sparse surveillance schedule remains informative missingness and is not converted into dense measurements",
        },
        "selection": {
            "data_used": "development model fit plus 2020 validation predictions only",
            "screen_model": (
                "common L2-logistic model with median/missingness imputation and standardisation; "
                "selected lags are then refit with the unchanged HGB primary pipeline"
            ),
            "criterion": "minimum uncalibrated H4 L2-logistic validation Brier within each factor; lower lag breaks exact ties",
            "selected_lags": selected,
            "development_absolute_ccf_peak_lags": ccf_peak,
            "reused_temporal_test_access": "after selected lags and combined feature specification were frozen for this reviewer-requested rerun; primary-period results had already been seen",
            "caveat": (
                "Validation is used for model selection, so its apparent gain is optimistic and is not reported "
                "as performance evidence; the 2021-2022 period provides a post-hoc temporal comparison only."
            ),
        },
        "final_model_pipeline": (
            "same HGB specification, horizon-specific purging, 2020 Platt calibration, and cross-horizon "
            "monotonic probability projection as the primary case-history analysis"
        ),
        "ccm_decision": {
            "used": False,
            "reason": (
                "No factor passed the study-level adequacy rules recorded before this sensitivity was computed. The development series spans "
                "fewer than five annual cycles and contains fewer than five complete epidemic recurrences; "
                "MFAI additionally has low contemporaneous coverage and long gaps. Under these conditions, "
                "an apparent library-size trend could not be separated credibly from seasonality/regime change."
            ),
            "audit_note": (
                "The thresholds are conservative rules recorded before this sensitivity was computed rather than a universal CCM theorem."
            ),
            "audit_output": "lag_ccm_eligibility_audit.csv",
        },
        "event_time_limitation": (
            "Historical as-of snapshots are unavailable; current-week fields are finalized event-time values, "
            "so this is not a prospective real-time evaluation."
        ),
        "baseline_reproduction_max_abs_difference": baseline_reproduction_max_abs_difference,
        "bootstrap": {
            "block_length_weeks": BLOCK_LENGTH_WEEKS,
            "ccf_repetitions": CCF_BOOTSTRAP_REPS,
            "locked_test_paired_repetitions": TEST_BOOTSTRAP_REPS,
            "ccf_seed_base": RNG_SEED_CCF,
            "locked_test_seed": RNG_SEED_TEST,
        },
        "outputs": [
            "lag_residual_ccf_development.csv",
            "lag_mfai_freshness_audit.csv",
            "lag_ccm_eligibility_audit.csv",
            "lag_predictive_selection_validation.csv",
            "lag_selected_feature_summary.csv",
            "lag_selected_locked_test_performance.csv",
            "lag_selected_locked_test_probabilities.csv",
            "lag_selected_locked_test_paired_block13.csv",
            "lag_sensitivity_method_specification.json",
        ],
    }
    (TABLES / "lag_sensitivity_method_specification.json").write_text(
        json.dumps(specification, indent=2), encoding="utf-8"
    )

    print("Selected lags (validation Brier only):", selected)
    print(selection_summary.round(4).to_string(index=False))
    print("\nLocked H4 test:")
    print(performance[[
        "model", "n_locked_test", "auroc", "auprc", "brier_calibrated",
        "auroc_difference_vs_case_history", "auprc_difference_vs_case_history",
        "brier_difference_vs_case_history",
    ]].round(4).to_string(index=False))
    print("\nCCM eligibility:")
    print(ccm_audit[[
        "factor", "development_annual_cycles", "complete_measurements",
        "measurement_coverage", "high_burden_runs_complete_before_boundary",
        "ccm_eligible_under_recorded_study_audit",
    ]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
