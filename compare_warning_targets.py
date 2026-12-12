#!/usr/bin/env python3
"""Compare alternative dengue warning targets.

Reads both audited weekly CSV files from data/processed/ and the weekly
feature table produced by analyze_changepoint_features.py in tables/.
Writes target definitions, feasibility checks and comparison results to tables/.

At one and two weeks, compare average log case growth and its binary
positive-growth indicator. Strict high-burden onset and R_t are assessed
for feasibility only.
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
from scipy.stats import rankdata, spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline


ROOT = Path(__file__).resolve().parent
FEATURE_DATA = ROOT / "data" / "processed" / "foz_weekly_features_audited.csv"
WEEKLY_DATA = ROOT / "data" / "processed" / "foz_weekly_multisource_audited.csv"
CP_DATA = ROOT / "tables" / "changepoint_features_weekly.csv"
TABLES = ROOT / "tables"
HORIZONS = (1, 2)
MODEL_ORDER = (
    "case_history_hgb",
    "case_weather_hgb",
    "case_vector_hgb",
    "case_origin_hgb",
    "audited_multisource_hgb",
    "case_history_case_changepoint_hgb",
    "case_history_full_changepoint_hgb",
)
BLOCK_LENGTH_WEEKS = 13
BOOTSTRAP_REPETITIONS = 2000
SPLIT_END = {
    "development": pd.Timestamp("2019-12-30"),
    "validation": pd.Timestamp("2020-12-28"),
}


def load_module(filename: str, name: str):
    path = ROOT / filename
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {filename}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def alternative_split(frame: pd.DataFrame, split: str, horizon: int, target: str) -> pd.DataFrame:
    out = frame.loc[(frame["split"] == split) & frame[target].notna()].copy()
    if split in SPLIT_END:
        out = out.loc[
            out["week"] + pd.to_timedelta(7 * horizon, unit="D") <= SPLIT_END[split]
        ].copy()
    return out.sort_values("week").reset_index(drop=True)


def add_growth_targets(frame: pd.DataFrame, weekly: pd.DataFrame) -> pd.DataFrame:
    """Construct future targets on the complete 313-week lattice, then join.

    The feature table is intentionally trimmed for lag/horizon completeness;
    shifting within it would incorrectly discard its last one or two eligible
    issue weeks.  Outcomes are therefore generated from the untrimmed weekly
    surveillance lattice.
    """
    target_frame = weekly[["week", "probable"]].sort_values("week").copy()
    target_frame["log_cases_at_issue"] = np.log1p(
        target_frame["probable"].to_numpy(dtype=float)
    )
    for horizon in HORIZONS:
        # Match outcomes by calendar week so missing rows cannot shorten the horizon.
        future = weekly[["week", "probable"]].copy()
        future["week"] = future["week"] - pd.to_timedelta(7 * horizon, unit="D")
        future = future.rename(columns={"probable": f"future_probable_h{horizon}"})
        target_frame = target_frame.merge(future, on="week", how="left", validate="one_to_one")
        future_log = np.log1p(target_frame[f"future_probable_h{horizon}"].to_numpy(dtype=float))
        growth = (future_log - target_frame["log_cases_at_issue"].to_numpy(dtype=float)) / horizon
        target_frame[f"reported_log_growth_h{horizon}"] = growth
        target_frame[f"positive_reported_growth_h{horizon}"] = np.where(
            np.isfinite(growth), (growth > 0).astype(float), np.nan
        )
    targets = target_frame.drop(
        columns=["probable", "log_cases_at_issue"]
        + [f"future_probable_h{h}" for h in HORIZONS]
    )
    return frame.merge(targets, on="week", how="left", validate="one_to_one")


def feature_specs(warning) -> dict[str, list[str]]:
    base = warning.feature_sets()
    case = base["case_history_hgb"]
    case_cp = case + [
        "seihr_innovation_z",
        "seihr_positive_innovation_z",
        "pca_mlp_spike",
        "pca_reconstruction_error_z",
        "case_changepoint_fusion_score",
        "case_changepoint_cusum",
        "case_changepoint_flag",
    ]
    full_cp = case_cp + [
        "aedes_observation_pressure_prior",
        "external_force_positive_z",
        "sindy_expected_case_growth",
        "sindy_growth_residual",
        "sindy_efi",
        "full_changepoint_fusion_score",
        "full_changepoint_cusum",
        "full_changepoint_flag",
    ]
    return {
        "case_history_hgb": case,
        "case_weather_hgb": base["case_weather_hgb"],
        "case_vector_hgb": base["case_vector_hgb"],
        "case_origin_hgb": base["case_origin_hgb"],
        "audited_multisource_hgb": base["audited_multisource_hgb"],
        "case_history_case_changepoint_hgb": case_cp,
        "case_history_full_changepoint_hgb": full_cp,
    }


def make_regressor() -> object:
    return make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        HistGradientBoostingRegressor(
            loss="squared_error",
            max_depth=2,
            learning_rate=0.05,
            max_iter=160,
            min_samples_leaf=15,
            l2_regularization=2.0,
            random_state=64,
        ),
    )


def continuous_metrics(y: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    rho = spearmanr(y, prediction).statistic
    return {
        "mae": float(mean_absolute_error(y, prediction)),
        "rmse": float(np.sqrt(mean_squared_error(y, prediction))),
        "spearman_rho": float(rho),
        "mean_prediction": float(np.mean(prediction)),
        "mean_observed": float(np.mean(y)),
    }


def binary_metrics(y: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    p = np.clip(probability, 1e-6, 1 - 1e-6)
    return {
        "auroc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan"),
        "auprc": float(average_precision_score(y, p)) if (y == 1).any() else float("nan"),
        "brier": float(brier_score_loss(y, p)),
        "log_score": float(log_loss(y, np.c_[1 - p, p], labels=[0, 1])),
        "event_prevalence": float(np.mean(y)),
    }


def block_indices(n: int, rng: np.random.Generator) -> np.ndarray:
    starts = np.arange(max(1, n - BLOCK_LENGTH_WEEKS + 1))
    sample: list[int] = []
    while len(sample) < n:
        start = int(rng.choice(starts))
        sample.extend(range(start, min(n, start + BLOCK_LENGTH_WEEKS)))
    return np.asarray(sample[:n], dtype=int)


def fast_auc(y: np.ndarray, probability: np.ndarray) -> float:
    y = np.asarray(y, dtype=int)
    n_positive = int(y.sum())
    n_negative = int(len(y) - n_positive)
    if n_positive == 0 or n_negative == 0:
        return float("nan")
    ranks = rankdata(np.asarray(probability, dtype=float), method="average")
    return float(
        (ranks[y == 1].sum() - n_positive * (n_positive + 1) / 2)
        / (n_positive * n_negative)
    )


def fast_average_precision(y: np.ndarray, probability: np.ndarray) -> float:
    """Tie-aware non-interpolated average precision."""
    y = np.asarray(y, dtype=int)
    positives = int(y.sum())
    if positives == 0:
        return float("nan")
    order = np.argsort(-np.asarray(probability, dtype=float), kind="mergesort")
    sorted_y = y[order]
    sorted_p = np.asarray(probability, dtype=float)[order]
    cumulative_tp = np.cumsum(sorted_y)
    cumulative_fp = np.cumsum(1 - sorted_y)
    group_end = np.r_[sorted_p[1:] != sorted_p[:-1], True]
    tp = cumulative_tp[group_end]
    fp = cumulative_fp[group_end]
    recall = tp / positives
    precision = tp / (tp + fp)
    recall_increment = np.diff(np.r_[0.0, recall])
    return float(np.sum(recall_increment * precision))


def fast_spearman(y: np.ndarray, prediction: np.ndarray) -> float:
    ry = rankdata(np.asarray(y, dtype=float), method="average")
    rp = rankdata(np.asarray(prediction, dtype=float), method="average")
    if np.std(ry) < 1e-12 or np.std(rp) < 1e-12:
        return float("nan")
    return float(np.corrcoef(ry, rp)[0, 1])


def paired_bootstrap(
    y: np.ndarray,
    reference: np.ndarray,
    enhanced: np.ndarray,
    outcome_type: str,
    comparison: str,
    horizon: int,
) -> list[dict]:
    rng = np.random.default_rng(8620 + horizon + (0 if outcome_type == "binary" else 100))
    if outcome_type == "binary":
        metric_names = ("auroc", "auprc", "brier")
        point_ref = binary_metrics(y.astype(int), reference)
        point_enhanced = binary_metrics(y.astype(int), enhanced)
    else:
        metric_names = ("mae", "rmse", "spearman_rho")
        point_ref = continuous_metrics(y, reference)
        point_enhanced = continuous_metrics(y, enhanced)
    values = {metric: [] for metric in metric_names}
    for _ in range(BOOTSTRAP_REPETITIONS):
        idx = block_indices(len(y), rng)
        yy, rr, ee = y[idx], reference[idx], enhanced[idx]
        if outcome_type == "binary":
            if len(np.unique(yy)) < 2:
                continue
            metrics_ref = {
                "auroc": fast_auc(yy, rr),
                "auprc": fast_average_precision(yy, rr),
                "brier": float(np.mean((yy - rr) ** 2)),
            }
            metrics_enhanced = {
                "auroc": fast_auc(yy, ee),
                "auprc": fast_average_precision(yy, ee),
                "brier": float(np.mean((yy - ee) ** 2)),
            }
        else:
            metrics_ref = {
                "mae": float(np.mean(np.abs(yy - rr))),
                "rmse": float(np.sqrt(np.mean((yy - rr) ** 2))),
                "spearman_rho": fast_spearman(yy, rr),
            }
            metrics_enhanced = {
                "mae": float(np.mean(np.abs(yy - ee))),
                "rmse": float(np.sqrt(np.mean((yy - ee) ** 2))),
                "spearman_rho": fast_spearman(yy, ee),
            }
        for metric in metric_names:
            delta = metrics_enhanced[metric] - metrics_ref[metric]
            if np.isfinite(delta):
                values[metric].append(float(delta))
    rows = []
    for metric in metric_names:
        samples = np.asarray(values[metric], dtype=float)
        lo, hi = np.quantile(samples, [0.025, 0.975]) if len(samples) else (np.nan, np.nan)
        rows.append({
            "target_family": "positive_reported_growth" if outcome_type == "binary" else "reported_log_growth",
            "horizon_weeks": horizon,
            "comparison": comparison,
            "metric": metric,
            "point_difference_enhanced_minus_reference": float(
                point_enhanced[metric] - point_ref[metric]
            ),
            "bootstrap_95_lo": float(lo),
            "bootstrap_95_hi": float(hi),
            "block_length_weeks": BLOCK_LENGTH_WEEKS,
            "bootstrap_repetitions": BOOTSTRAP_REPETITIONS,
            "interpretation": (
                "enhanced minus reference; lower is better for Brier, MAE, and RMSE; "
                "higher is better for AUROC, AUPRC, and Spearman rho"
            ),
            "analysis_role": "second_round_reviewer_requested_post_hoc_temporal_sensitivity",
        })
    return rows


def feasibility_table(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    definitions = []
    for horizon in HORIZONS:
        definitions.extend([
            (
                f"positive_reported_growth_h{horizon}",
                f"positive_reported_growth_h{horizon}",
                horizon,
                "fit_exploratory",
                "Observed short-term reported-case growth; not a transmission-rate estimate.",
            ),
            (
                f"strict_high_burden_onset_h{horizon}",
                f"onset_h{horizon}",
                horizon,
                "do_not_fit_if_sparse",
                "Episode-level threshold entry; retained for feasibility audit only.",
            ),
        ])
    definitions.append((
        "four_week_high_burden_state_primary",
        "outbreak_h4",
        4,
        "original_primary_unchanged",
        "Original resource-preparation estimand; overlapping windows are intentional.",
    ))
    for target_name, column, horizon, decision, note in definitions:
        for split in ("development", "validation", "locked_test"):
            subset = alternative_split(frame, split, horizon, column)
            y = subset[column].to_numpy(dtype=float)
            positives = int(np.nansum(y))
            fit_status = decision
            if "strict_high_burden_onset" in target_name and (
                (split == "development" and positives < 10)
                or (split == "validation" and positives < 5)
            ):
                fit_status = "not_fit_insufficient_events"
            rows.append({
                "target": target_name,
                "horizon_weeks": horizon,
                "split": split,
                "n_issue_weeks": int(len(subset)),
                "positive_events": positives,
                "prevalence": float(np.mean(y)) if len(y) else float("nan"),
                "fit_status": fit_status,
                "note": note,
            })
    rows.append({
        "target": "R_t_above_one",
        "horizon_weeks": np.nan,
        "split": "all",
        "n_issue_weeks": 0,
        "positive_events": 0,
        "prevalence": np.nan,
        "fit_status": "not_constructed",
        "note": (
            "R_t is not an observed ground-truth label; versioned as-of incidence, reporting-delay "
            "correction, and a generation-interval sensitivity are unavailable in this release."
        ),
    })
    return pd.DataFrame(rows)


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    warning = load_module("fit_warning_models.py", "warning_models_for_alternative_targets")
    if not CP_DATA.exists():
        raise FileNotFoundError("Run analyze_changepoint_features.py first")
    frame = pd.read_csv(FEATURE_DATA, parse_dates=["week"]).sort_values("week")
    weekly = pd.read_csv(WEEKLY_DATA, parse_dates=["week"]).sort_values("week")
    cp = pd.read_csv(CP_DATA, parse_dates=["week"]).sort_values("week")
    enriched = frame.merge(
        cp.drop(columns=["split", "probable", "cases_log1p"]),
        on="week",
        how="left",
        validate="one_to_one",
    )
    enriched = add_growth_targets(enriched, weekly)
    specs = feature_specs(warning)

    feasibility = feasibility_table(enriched)
    feasibility.to_csv(TABLES / "alternative_target_feasibility.csv", index=False)

    performance_rows: list[dict] = []
    prediction_rows: list[pd.DataFrame] = []
    paired_rows: list[dict] = []
    for horizon in HORIZONS:
        continuous_target = f"reported_log_growth_h{horizon}"
        binary_target = f"positive_reported_growth_h{horizon}"
        development = alternative_split(enriched, "development", horizon, continuous_target)
        validation = alternative_split(enriched, "validation", horizon, continuous_target)
        locked_test = alternative_split(enriched, "locked_test", horizon, continuous_target)
        if not (
            development["week"] + pd.to_timedelta(7 * horizon, unit="D")
            <= SPLIT_END["development"]
        ).all():
            raise RuntimeError("Development outcomes crossed the split boundary")
        if not (
            validation["week"] + pd.to_timedelta(7 * horizon, unit="D")
            <= SPLIT_END["validation"]
        ).all():
            raise RuntimeError("Validation outcomes crossed the split boundary")
        y_dev_cont = development[continuous_target].to_numpy(dtype=float)
        y_val_bin = validation[binary_target].astype(int).to_numpy()
        y_test_cont = locked_test[continuous_target].to_numpy(dtype=float)
        y_test_bin = locked_test[binary_target].astype(int).to_numpy()
        predictions: dict[tuple[str, str], np.ndarray] = {}

        for model_name in MODEL_ORDER:
            regressor = make_regressor()
            regressor.fit(development[specs[model_name]], y_dev_cont)
            pred_cont = regressor.predict(locked_test[specs[model_name]])
            predictions[(model_name, "continuous")] = pred_cont
            continuous_row = {
                "target_family": "reported_log_growth",
                "target": continuous_target,
                "outcome_type": "continuous",
                "horizon_weeks": horizon,
                "model": model_name,
                "n_development": int(len(development)),
                "n_validation": int(len(validation)),
                "n_temporal_test": int(len(locked_test)),
                **continuous_metrics(y_test_cont, pred_cont),
                "analysis_role": "second_round_reviewer_requested_post_hoc_temporal_sensitivity",
            }
            performance_rows.append(continuous_row)

            classifier = warning.make_hgb_classifier()
            classifier.fit(development[specs[model_name]], development[binary_target].astype(int))
            p_val_raw = classifier.predict_proba(validation[specs[model_name]])[:, 1]
            p_test_raw = classifier.predict_proba(locked_test[specs[model_name]])[:, 1]
            calibrator = warning.PlattCalibrator.fit(y_val_bin, p_val_raw)
            p_test = calibrator.predict(p_test_raw)
            predictions[(model_name, "binary")] = p_test
            binary_row = {
                "target_family": "positive_reported_growth",
                "target": binary_target,
                "outcome_type": "binary",
                "horizon_weeks": horizon,
                "model": model_name,
                "n_development": int(len(development)),
                "n_validation": int(len(validation)),
                "n_temporal_test": int(len(locked_test)),
                **binary_metrics(y_test_bin, p_test),
                "analysis_role": "second_round_reviewer_requested_post_hoc_temporal_sensitivity",
            }
            performance_rows.append(binary_row)

            out = pd.DataFrame({
                "week": locked_test["week"].to_numpy(),
                "horizon_weeks": horizon,
                "model": model_name,
                "observed_reported_log_growth": y_test_cont,
                "predicted_reported_log_growth": pred_cont,
                "observed_positive_reported_growth": y_test_bin,
                "probability_positive_reported_growth": p_test,
                "raw_probability_positive_reported_growth": p_test_raw,
                "analysis_role": "second_round_reviewer_requested_post_hoc_temporal_sensitivity",
            })
            prediction_rows.append(out)

        for outcome_type, y in (("continuous", y_test_cont), ("binary", y_test_bin)):
            reference = predictions[("case_history_hgb", outcome_type)]
            for enhanced_name in MODEL_ORDER[1:]:
                paired_rows.extend(paired_bootstrap(
                    y,
                    reference,
                    predictions[(enhanced_name, outcome_type)],
                    outcome_type,
                    f"{enhanced_name} minus case_history_hgb",
                    horizon,
                ))

    pd.DataFrame(performance_rows).to_csv(
        TABLES / "alternative_target_performance_temporal_test.csv", index=False
    )
    pd.concat(prediction_rows, ignore_index=True).to_csv(
        TABLES / "alternative_target_predictions_temporal_test_long.csv", index=False
    )
    pd.DataFrame(paired_rows).to_csv(
        TABLES / "alternative_target_paired_difference_block13.csv", index=False
    )

    specification = {
        "analysis_role": "second-round reviewer-requested post-hoc temporal sensitivity",
        "primary_estimand_status": "unchanged: any high-burden week in the next four weeks",
        "reason_not_to_switch_primary_endpoint": (
            "The primary endpoint and its 2021-2022 results were already observed; replacing it now "
            "would be outcome-driven endpoint switching."
        ),
        "alternative_targets": {
            "continuous": "[log(1+Y[t+h])-log(1+Y[t])]/h for h in {1,2}",
            "binary": "indicator that the observed continuous reported-case growth is positive",
            "interpretation": (
                "Reported-case growth is an observed short-term forecasting target, not an estimate "
                "of the infection growth rate or effective reproduction number."
            ),
        },
        "strict_onset": "audited but not fitted because development/calibration events are too sparse",
        "R_t": (
            "not constructed: it is a model-derived latent target requiring generation-interval, "
            "smoothing, delay-correction, and as-of revision assumptions"
        ),
        "splits": {
            "development": "2017-03-06 through purged 2019-12-30",
            "calibration": "purged 2020 issue weeks",
            "temporal_test": "2021-2022; reused after review and therefore not an independent locked confirmation for this analysis",
        },
        "horizons_weeks": list(HORIZONS),
        "models": specs,
        "classifier": (
            "separately fitted histogram-based gradient-boosting classifier for the binary "
            "growth target, with 2020 Platt calibration"
        ),
        "regressor": "separately fitted histogram-based gradient-boosting regressor with squared-error loss",
        "uncertainty": f"paired moving-block bootstrap, block={BLOCK_LENGTH_WEEKS} weeks, repetitions={BOOTSTRAP_REPETITIONS}",
        "multiplicity": "all target/model combinations are reported; no confirmatory p-values are claimed",
        "information_boundary": (
            "Forecasts are issued after week t closes. Outcomes end at t+h; pre-test split tails are purged. "
            "Finalized event-time surveillance is used because versioned as-of snapshots are unavailable."
        ),
    }
    (TABLES / "alternative_target_specification.json").write_text(
        json.dumps(specification, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("Wrote alternative-target sensitivity outputs")


if __name__ == "__main__":
    main()
