#!/usr/bin/env python3
"""Evaluate case-derived and multisource changepoint features.

Reads both audited weekly CSV files from data/processed/ and writes its
results to tables/. Run fit_warning_models.py first to reproduce and verify
the main-analysis benchmark. This script produces changepoint_features_weekly.csv
for compare_warning_targets.py.

The delay chain and sparse regression library are phenomenological features.
One-step predictions for week t use data through t-1. The innovation and
changepoint features become available once week t closes.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
FEATURE_DATA = ROOT / "data" / "processed" / "foz_weekly_features_audited.csv"
WEEKLY_DATA = ROOT / "data" / "processed" / "foz_weekly_multisource_audited.csv"
TABLES = ROOT / "tables"
HORIZONS = (1, 2, 4, 6, 8)
MODEL_ORDER = (
    "case_history_hgb",
    "case_history_case_changepoint_hgb",
    "case_history_full_changepoint_hgb",
)
FILTER_WINDOW_WEEKS = 13
PCA_WINDOW_WEEKS = 8
CUSUM_REFERENCE = 0.5
CUSUM_THRESHOLD = 5.0
BLOCK_BOOTSTRAP_REPS = 2000


def load_warning_module():
    path = ROOT / "fit_warning_models.py"
    spec = importlib.util.spec_from_file_location("warning_models_for_changepoint", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load warning model definitions")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def robust_location_scale(values: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    selected = np.asarray(values, dtype=float)[mask]
    selected = selected[np.isfinite(selected)]
    if not len(selected):
        raise ValueError("Development scaling set is empty")
    centre = float(np.median(selected))
    scale = float(1.4826 * np.median(np.abs(selected - centre)))
    if not np.isfinite(scale) or scale < 1e-8:
        scale = float(np.std(selected, ddof=1)) if len(selected) > 1 else 1.0
    return centre, max(scale, 1e-8)


def delay_chain_prior(y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reinitialise the fixed-rate filter on up to 13 weeks ending at t-1."""
    sigma = 1.0 - np.exp(-7.0 / 5.5)   # exposed-pressure transition
    gamma = 1.0 - np.exp(-7.0 / 7.0)   # infectious-pressure transition
    report = 1.0 - np.exp(-7.0 / 7.0)  # reported-pressure transition
    prior = np.full(len(y), np.nan)
    e_state = np.full(len(y), np.nan)
    i_state = np.full(len(y), np.nan)
    r_state = np.full(len(y), np.nan)
    for t in range(len(y)):
        start = max(0, t - FILTER_WINDOW_WEEKS)
        history = y[start:t]
        if len(history) < 1:
            continue
        # Initialize from the oldest observation, then replay the window chronologically.
        e = i = r = max(0.0, float(history[0]))
        for observation in history[1:]:
            e_new = max(0.0, (1.0 - sigma) * e + sigma * float(observation))
            i_new = max(0.0, (1.0 - gamma) * i + gamma * e)
            r_new = max(0.0, (1.0 - report) * r + report * i)
            e, i, r = e_new, i_new, r_new
        # Predict t with the input held at t-1. The third state gives the log-case prior.
        e_next = max(0.0, (1.0 - sigma) * e + sigma * float(history[-1]))
        i_next = max(0.0, (1.0 - gamma) * i + gamma * e)
        r_next = max(0.0, (1.0 - report) * r + report * i)
        prior[t], e_state[t], i_state[t], r_state[t] = r_next, e_next, i_next, r_next
    return prior, e_state, i_state, r_state


def trailing_windows(matrix: np.ndarray, window: int) -> np.ndarray:
    out = np.full((len(matrix), window * matrix.shape[1]), np.nan)
    for t in range(window, len(matrix)):
        out[t] = matrix[t - window:t].reshape(-1)
    return out


def one_sided_cusum(score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """After an alarm, clear the previous accumulation and include this week's score."""
    statistic = np.zeros(len(score), dtype=float)
    alarm = np.zeros(len(score), dtype=int)
    current = 0.0
    reset_next = False
    for t, value in enumerate(np.nan_to_num(score, nan=0.0, posinf=0.0, neginf=0.0)):
        previous = 0.0 if reset_next else current
        current = max(0.0, previous + max(0.0, float(value)) - CUSUM_REFERENCE)
        statistic[t] = current
        alarm[t] = int(current >= CUSUM_THRESHOLD)
        reset_next = bool(alarm[t])
    return statistic, alarm


def construct_changepoint_features(
    weekly: pd.DataFrame, analysis_start: pd.Timestamp, analysis_end: pd.Timestamp,
    development_end: pd.Timestamp,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    data = weekly.sort_values("week").reset_index(drop=True).copy()
    y = np.log1p(data["probable"].to_numpy(dtype=float))
    development = data["week"].between(analysis_start, development_end).to_numpy()
    prior, exposed, infectious, reported = delay_chain_prior(y)
    innovation = y - prior
    innovation_centre, innovation_scale = robust_location_scale(innovation, development)
    innovation_z = (innovation - innovation_centre) / innovation_scale
    positive_innovation = np.maximum(0.0, innovation_z)

    # Combine current observations scaled on development data with a past-only 13-week prior.
    external_columns = [
        "thermal_suitability", "precipitation_mm", "climate_vector_amplifier", "mfai_last",
    ]
    external_z = []
    external_parameters: dict[str, dict[str, float]] = {}
    for column in external_columns:
        values = data[column].to_numpy(dtype=float)
        centre, scale = robust_location_scale(values, development)
        filled = np.where(np.isfinite(values), values, centre)
        external_z.append((filled - centre) / scale)
        external_parameters[column] = {"development_median": centre, "development_robust_scale": scale}
    external_force = np.mean(np.column_stack(external_z), axis=1)
    external_centre, external_scale = robust_location_scale(external_force, development)
    external_force_positive_z = np.maximum(0.0, (external_force - external_centre) / external_scale)
    aedes_pressure_prior = pd.Series(external_force).shift(1).rolling(
        FILTER_WINDOW_WEEKS, min_periods=1
    ).mean().to_numpy()

    # Every sparse-library input for d_t is lagged or constructed from past observations.
    dy = pd.Series(y).diff().to_numpy()
    lag_y = pd.Series(y).shift(1).to_numpy()
    lag_dy = pd.Series(dy).shift(1).to_numpy()
    lag_sin = data["sin52"].shift(1).to_numpy(dtype=float)
    lag_cos = data["cos52"].shift(1).to_numpy(dtype=float)
    lag_thermal = data["thermal_suitability"].shift(1).to_numpy(dtype=float)
    lag_log_rain = np.log1p(data["precipitation_mm"].clip(lower=0)).shift(1).to_numpy(dtype=float)
    lag_vector = data["climate_vector_amplifier"].shift(1).to_numpy(dtype=float)
    lag_log_input = np.log1p(data["reported_non_autochthonous"].clip(lower=0)).shift(1).to_numpy(dtype=float)
    library = pd.DataFrame({
        "lag_log_cases": lag_y,
        "lag_case_growth": lag_dy,
        "lag_sin52": lag_sin,
        "lag_cos52": lag_cos,
        "lag_thermal_suitability": lag_thermal,
        "lag_log1p_rain": lag_log_rain,
        "lag_climate_vector_amplifier": lag_vector,
        "lag_log1p_non_autochthonous": lag_log_input,
        "past_aedes_observation_pressure": aedes_pressure_prior,
        "lag_cases_x_thermal": lag_y * lag_thermal,
        "lag_cases_x_vector": lag_y * lag_vector,
        "lag_cases_x_input": lag_y * lag_log_input,
    })
    sindy_fit = development & np.isfinite(dy)
    sindy_imputer = SimpleImputer(strategy="median")
    sindy_scaler = StandardScaler()
    x_sindy_fit = sindy_scaler.fit_transform(sindy_imputer.fit_transform(library.loc[sindy_fit]))
    sindy_model = Lasso(alpha=0.02, max_iter=20000, random_state=52)
    sindy_model.fit(x_sindy_fit, dy[sindy_fit])
    x_sindy_all = sindy_scaler.transform(sindy_imputer.transform(library))
    expected_growth = sindy_model.predict(x_sindy_all)
    sindy_residual = dy - expected_growth
    _, sindy_scale = robust_location_scale(sindy_residual, development & np.isfinite(sindy_residual))
    sindy_efi = np.maximum(0.0, sindy_residual) / sindy_scale
    coefficients = pd.DataFrame({
        "library_term": library.columns,
        "coefficient_standardized": sindy_model.coef_,
        "coefficient_original_scale": sindy_model.coef_ / sindy_scaler.scale_,
        "selected_nonzero": np.abs(sindy_model.coef_) > 1e-12,
        "role": "SINDy-inspired sparse discrete-time growth library; not an ODE or causal discovery result",
    })

    # The case-derived PCA–MLP uses only case and seasonal windows through t-1.
    pca_base = np.column_stack([y, np.nan_to_num(dy, nan=0.0), data["sin52"], data["cos52"]])
    pca_windows = trailing_windows(pca_base, PCA_WINDOW_WEEKS)
    pca_fit = development & np.isfinite(pca_windows).all(axis=1)
    pca_imputer = SimpleImputer(strategy="median")
    pca_scaler = StandardScaler()
    x_pca_fit = pca_scaler.fit_transform(pca_imputer.fit_transform(pca_windows[pca_fit]))
    components = min(5, x_pca_fit.shape[0], x_pca_fit.shape[1])
    pca = PCA(n_components=components, svd_solver="full")
    z_fit = pca.fit_transform(x_pca_fit)
    mlp = MLPRegressor(
        hidden_layer_sizes=(8,), solver="lbfgs", alpha=0.01,
        max_iter=2000, random_state=52,
    )
    mlp.fit(z_fit, y[pca_fit])
    x_pca_all = pca_scaler.transform(pca_imputer.transform(pca_windows))
    z_all = pca.transform(x_pca_all)
    mlp_prediction = np.maximum(0.0, mlp.predict(z_all))
    pca_residual = y - mlp_prediction
    _, pca_residual_scale = robust_location_scale(pca_residual, development)
    pca_mlp_spike = np.maximum(0.0, pca_residual) / pca_residual_scale
    reconstruction = pca.inverse_transform(z_all)
    reconstruction_error = np.mean((x_pca_all - reconstruction) ** 2, axis=1)
    reconstruction_centre, reconstruction_scale = robust_location_scale(reconstruction_error, development)
    reconstruction_error_z = np.maximum(
        0.0, (reconstruction_error - reconstruction_centre) / reconstruction_scale
    )

    case_fusion = np.mean(np.column_stack([
        np.clip(positive_innovation, 0, 10),
        np.clip(pca_mlp_spike, 0, 10),
        np.clip(reconstruction_error_z, 0, 10),
    ]), axis=1)
    full_fusion = np.mean(np.column_stack([
        case_fusion,
        np.clip(sindy_efi, 0, 10),
        np.clip(external_force_positive_z, 0, 10),
    ]), axis=1)
    case_cusum, case_flag = one_sided_cusum(case_fusion)
    full_cusum, full_flag = one_sided_cusum(full_fusion)

    out = pd.DataFrame({
        "week": data["week"], "split": data["split"], "probable": data["probable"],
        "cases_log1p": y,
        "seihr_history_weeks_used": np.minimum(np.arange(len(data)), FILTER_WINDOW_WEEKS),
        "seihr_inspired_prior_log_cases": prior,
        "seihr_inspired_prior_cases": np.expm1(prior).clip(0),
        "seihr_inspired_exposed_pressure": exposed,
        "seihr_inspired_infectious_pressure": infectious,
        "seihr_inspired_reported_pressure": reported,
        "seihr_innovation_log_cases": innovation,
        "seihr_innovation_z": innovation_z,
        "seihr_positive_innovation_z": positive_innovation,
        "aedes_observation_pressure_prior": aedes_pressure_prior,
        "external_force_positive_z": external_force_positive_z,
        "sindy_expected_case_growth": expected_growth,
        "sindy_growth_residual": sindy_residual,
        "sindy_efi": sindy_efi,
        "pca_mlp_predicted_log_cases": mlp_prediction,
        "pca_mlp_residual_log_cases": pca_residual,
        "pca_mlp_spike": pca_mlp_spike,
        "pca_reconstruction_error": reconstruction_error,
        "pca_reconstruction_error_z": reconstruction_error_z,
        "case_changepoint_fusion_score": case_fusion,
        "case_changepoint_cusum": case_cusum,
        "case_changepoint_flag": case_flag,
        "full_changepoint_fusion_score": full_fusion,
        "full_changepoint_cusum": full_cusum,
        "full_changepoint_flag": full_flag,
        "prediction_information_cutoff_week": data["week"] - pd.Timedelta(days=7),
        "feature_information_cutoff_week": data["week"],
    })
    analysis = out.loc[out["week"].between(analysis_start, analysis_end)].copy().reset_index(drop=True)
    if not analysis["week"].is_unique or not analysis["week"].diff().dropna().eq(pd.Timedelta(days=7)).all():
        raise RuntimeError("Changepoint output must be a unique seven-day lattice")
    if not analysis["seihr_history_weeks_used"].between(8, FILTER_WINDOW_WEEKS).all():
        raise RuntimeError("Delay-chain prior did not use the prespecified 8--13 historical weeks")
    if not (analysis["prediction_information_cutoff_week"] < analysis["week"]).all():
        raise RuntimeError("A one-step predictor used information from its prediction week")
    feature_columns = [c for c in analysis.columns if c not in {
        "week", "split", "probable", "cases_log1p", "prediction_information_cutoff_week",
        "feature_information_cutoff_week",
    }]
    forbidden = [c for c in feature_columns if c.startswith(("future_", "outbreak_", "onset_"))]
    if forbidden:
        raise RuntimeError(f"Forbidden future-labelled feature columns: {forbidden}")
    if not np.isfinite(analysis[feature_columns].to_numpy(dtype=float)).all():
        raise RuntimeError("Changepoint feature matrix contains non-finite values")
    parameters = {
        "innovation_development_median": innovation_centre,
        "innovation_development_robust_scale": innovation_scale,
        "sindy_residual_development_robust_scale": sindy_scale,
        "pca_residual_development_robust_scale": pca_residual_scale,
        "pca_reconstruction_development_median": reconstruction_centre,
        "pca_reconstruction_development_robust_scale": reconstruction_scale,
        "external_parameters": external_parameters,
        "sindy_alpha": 0.02,
        "sindy_intercept": float(sindy_model.intercept_),
        "pca_components": int(components),
        "pca_explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        "mlp_hidden_units": 8,
        "mlp_solver": "lbfgs",
        "cusum_reference": CUSUM_REFERENCE,
        "cusum_threshold": CUSUM_THRESHOLD,
        "cusum_reset": "clear the previous accumulation after an alarm, then include the current score",
    }
    return analysis, coefficients, parameters


def generic_paired_bootstrap(
    y: np.ndarray, reference: np.ndarray, enhanced: np.ndarray,
    comparison: str, warning_module,
) -> list[dict]:
    rng = np.random.default_rng(9052)
    samples = {"auroc": [], "auprc": [], "brier": []}
    for _ in range(BLOCK_BOOTSTRAP_REPS):
        idx = warning_module.moving_block_indices(len(y), 13, rng)
        yy, pr, pe = y[idx], reference[idx], enhanced[idx]
        if len(np.unique(yy)) == 2:
            samples["auroc"].append(float(roc_auc_score(yy, pe) - roc_auc_score(yy, pr)))
            samples["auprc"].append(float(
                average_precision_score(yy, pe) - average_precision_score(yy, pr)
            ))
        samples["brier"].append(float(brier_score_loss(yy, pe) - brier_score_loss(yy, pr)))
    point = {
        "auroc": float(roc_auc_score(y, enhanced) - roc_auc_score(y, reference)),
        "auprc": float(average_precision_score(y, enhanced) - average_precision_score(y, reference)),
        "brier": float(brier_score_loss(y, enhanced) - brier_score_loss(y, reference)),
    }
    rows = []
    for metric, values in samples.items():
        lo, hi = np.quantile(values, [0.025, 0.975])
        rows.append({
            "comparison": comparison, "metric": metric,
            "point_difference_enhanced_minus_reference": point[metric],
            "block_length_weeks": 13, "bootstrap_repetitions": BLOCK_BOOTSTRAP_REPS,
            "bootstrap_95_lo": float(lo), "bootstrap_95_hi": float(hi),
            "interpretation": "enhanced minus reference; lower is better only for Brier",
        })
    return rows


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    wm = load_warning_module()
    frame = pd.read_csv(FEATURE_DATA, parse_dates=["week"]).sort_values("week")
    weekly = pd.read_csv(WEEKLY_DATA, parse_dates=["week"]).sort_values("week")
    if not frame["week"].is_unique or not weekly["week"].is_unique:
        raise RuntimeError("Input week keys must be unique")
    analysis_start = frame["week"].min()
    analysis_end = frame["week"].max()
    development_end = pd.Timestamp("2019-12-30")
    cp, coefficients, feature_parameters = construct_changepoint_features(
        weekly, analysis_start, analysis_end, development_end
    )
    cp.to_csv(TABLES / "changepoint_features_weekly.csv", index=False)
    coefficients.to_csv(TABLES / "changepoint_sindy_library_coefficients.csv", index=False)
    enriched = frame.merge(
        cp.drop(columns=["split", "probable", "cases_log1p"]), on="week", how="left", validate="one_to_one"
    )
    case_features = wm.feature_sets()["case_history_hgb"]
    case_cp_features = case_features + [
        "seihr_innovation_z", "seihr_positive_innovation_z", "pca_mlp_spike",
        "pca_reconstruction_error_z", "case_changepoint_fusion_score",
        "case_changepoint_cusum", "case_changepoint_flag",
    ]
    full_cp_features = case_cp_features + [
        "aedes_observation_pressure_prior", "external_force_positive_z",
        "sindy_expected_case_growth", "sindy_growth_residual", "sindy_efi",
        "full_changepoint_fusion_score", "full_changepoint_cusum", "full_changepoint_flag",
    ]
    specs = {
        "case_history_hgb": case_features,
        "case_history_case_changepoint_hgb": case_cp_features,
        "case_history_full_changepoint_hgb": full_cp_features,
    }
    fitted: dict[tuple[int, str], dict] = {}
    for horizon in HORIZONS:
        target = f"outbreak_h{horizon}"
        dev = wm.horizon_split(enriched, "development", horizon, target)
        val = wm.horizon_split(enriched, "validation", horizon, target)
        test = wm.horizon_split(enriched, "locked_test", horizon, target)
        y_dev = dev[target].astype(int).to_numpy()
        y_val = val[target].astype(int).to_numpy()
        y_test = test[target].astype(int).to_numpy()
        for name in MODEL_ORDER:
            model = wm.make_hgb_classifier()
            model.fit(dev[specs[name]], y_dev)
            p_val_raw = model.predict_proba(val[specs[name]])[:, 1]
            p_test_raw = model.predict_proba(test[specs[name]])[:, 1]
            calibrator = wm.PlattCalibrator.fit(y_val, p_val_raw)
            fitted[(horizon, name)] = {
                "dev": dev, "val": val, "test": test,
                "y_dev": y_dev, "y_val": y_val, "y_test": y_test,
                "p_val_raw": p_val_raw, "p_test_raw": p_test_raw,
                "p_val": calibrator.predict(p_val_raw),
                "p_test": calibrator.predict(p_test_raw),
            }
    for name in MODEL_ORDER:
        for split_key in ("val", "test"):
            matrices = []
            for horizon in HORIZONS:
                record = fitted[(horizon, name)]
                matrices.append(pd.DataFrame({
                    "week": record[split_key]["week"].to_numpy(),
                    f"h{horizon}": record[f"p_{split_key}"],
                }).set_index("week"))
            joined = pd.concat(matrices, axis=1).sort_index()
            joined.loc[:, :] = np.maximum.accumulate(joined.to_numpy(), axis=1)
            for horizon in HORIZONS:
                record = fitted[(horizon, name)]
                record[f"p_{split_key}"] = record[split_key]["week"].map(
                    joined[f"h{horizon}"]
                ).to_numpy()

    performance_rows: list[dict] = []
    probability_rows: list[pd.DataFrame] = []
    thresholds: dict[tuple[int, str], tuple[float, float]] = {}
    for horizon in HORIZONS:
        for name in MODEL_ORDER:
            record = fitted[(horizon, name)]
            watch, alert = wm.warning_thresholds(record["y_val"], record["p_val"])
            thresholds[(horizon, name)] = (watch, alert)
            row = wm.metric_row(
                name, horizon, record["y_test"], record["p_test"], record["p_test_raw"],
                watch, alert, float(record["y_dev"].mean()),
            )
            row["analysis_role"] = "post_hoc_changepoint_feature_sensitivity"
            row["feature_set"] = "+".join(specs[name])
            performance_rows.append(row)
            prediction = pd.DataFrame({
                "week": record["test"]["week"].to_numpy(),
                "horizon_weeks": horizon, "model": name,
                "observed_event": record["y_test"],
                "observed_onset_for_evaluation": record["test"][f"onset_h{horizon}"].to_numpy(),
                "raw_probability": record["p_test_raw"],
                "nested_calibrated_probability": record["p_test"],
                "watch_threshold": watch, "alert_threshold": alert,
            })
            probability_rows.append(prediction)
    performance = pd.DataFrame(performance_rows)
    probabilities = pd.concat(probability_rows, ignore_index=True)
    performance.to_csv(TABLES / "changepoint_model_performance_locked_test.csv", index=False)
    probabilities.to_csv(TABLES / "changepoint_model_probabilities_locked_test_long.csv", index=False)

    # Check the reproduced probabilities against the saved primary baseline.
    primary_path = TABLES / "forecast_probabilities_locked_test_long.csv"
    if primary_path.exists():
        primary = pd.read_csv(primary_path, parse_dates=["week"])
        primary = primary.loc[
            (primary["horizon_weeks"] == 4) & (primary["model"] == "case_history_hgb")
        ].sort_values("week")
        reproduced = probabilities.loc[
            (probabilities["horizon_weeks"] == 4) & (probabilities["model"] == "case_history_hgb")
        ].sort_values("week")
        if not np.allclose(
            primary["calibrated_probability"], reproduced["nested_calibrated_probability"],
            rtol=0, atol=1e-14,
        ):
            raise RuntimeError("Changepoint baseline failed to reproduce primary case-history probabilities")

    y_h4 = fitted[(4, "case_history_hgb")]["y_test"]
    h4_probability = {
        name: fitted[(4, name)]["p_test"] for name in MODEL_ORDER
    }
    paired_rows: list[dict] = []
    for reference, enhanced in (
        ("case_history_hgb", "case_history_case_changepoint_hgb"),
        ("case_history_hgb", "case_history_full_changepoint_hgb"),
        ("case_history_case_changepoint_hgb", "case_history_full_changepoint_hgb"),
    ):
        paired_rows.extend(generic_paired_bootstrap(
            y_h4, h4_probability[reference], h4_probability[enhanced],
            f"{enhanced} minus {reference}", wm,
        ))
    pd.DataFrame(paired_rows).to_csv(
        TABLES / "changepoint_paired_difference_block13.csv", index=False
    )

    h4_test = fitted[(4, "case_history_hgb")]["test"]
    cards = h4_test[["week", "high_burden_week"]].copy()
    for name in MODEL_ORDER:
        cards[f"p_{name}"] = h4_probability[name]
    episode_rows = []
    for name in MODEL_ORDER:
        watch, alert = thresholds[(4, name)]
        episode_rows.append(wm.episode_warning_metrics(
            weekly, cards, name, watch, horizon=4, threshold_level="watch"
        ))
        episode_rows.append(wm.episode_warning_metrics(
            weekly, cards, name, alert, horizon=4, threshold_level="alert"
        ))
    pd.DataFrame(episode_rows).to_csv(
        TABLES / "changepoint_episode_warning_performance.csv", index=False
    )

    # Truncating future rows must preserve all features through the cutoff.
    prefix_cutoff = pd.Timestamp("2021-12-27")
    prefix_cp, _, _ = construct_changepoint_features(
        weekly.loc[weekly["week"].le(prefix_cutoff)],
        analysis_start, prefix_cutoff, development_end,
    )
    full_prefix = cp.loc[cp["week"].le(prefix_cutoff)].reset_index(drop=True)
    prefix_cp = prefix_cp.reset_index(drop=True)
    audit_columns = [
        column for column in cp.columns
        if column not in {"week", "split", "prediction_information_cutoff_week", "feature_information_cutoff_week"}
    ]
    if not full_prefix["week"].equals(prefix_cp["week"]):
        raise RuntimeError("Prefix-invariance audit week keys differ")
    prefix_max_abs_difference = float(np.max(np.abs(
        full_prefix[audit_columns].to_numpy(dtype=float)
        - prefix_cp[audit_columns].to_numpy(dtype=float)
    )))
    if prefix_max_abs_difference > 1e-10:
        raise RuntimeError(f"Prefix-invariance audit failed: {prefix_max_abs_difference}")

    specification = {
        "analysis_role": "post_hoc exploratory changepoint-feature sensitivity analysis",
        "issue_time": "after the Monday-start epidemiological week closes; current-week finalized event-time values are then available",
        "event_time_limitation": "No historical as-of snapshots; this is not a prospective real-time evaluation.",
        "filter_name": "SEIHR-Aedes-inspired constrained delay-chain observation filter",
        "filter_evidence_boundary": (
            "Nonnegative pressures are phenomenological delayed observation states, not identified S/E/I/H/R compartments, "
            "mechanism truth, infection incidence, hospitalization, or latent Aedes abundance."
        ),
        "filter_window_weeks": FILTER_WINDOW_WEEKS,
        "minimum_filter_history_weeks_in_analysis": 8,
        "filter_window_processing": (
            "Initialise all three states to the first available log-case value, "
            "apply the recurrence to the remaining observations in chronological order, "
            "and propagate once more with the last observed input held fixed."
        ),
        "fixed_transition_fractions": {
            "exposed_pressure": float(1 - np.exp(-7 / 5.5)),
            "infectious_pressure": float(1 - np.exp(-7 / 7)),
            "reported_pressure": float(1 - np.exp(-7 / 7)),
        },
        "sindy_name": "SINDy-inspired sparse discrete-time growth residual; not ODE discovery",
        "sindy_library": coefficients["library_term"].tolist(),
        "sindy_coefficients_standardized": dict(zip(
            coefficients["library_term"], coefficients["coefficient_standardized"]
        )),
        "pca_mlp_name": "case-derived trailing-window PCA-MLP one-step observation predictor; not a POD emulator",
        "pca_window_weeks": PCA_WINDOW_WEEKS,
        "pca_window_variables": ["log1p(probable)", "backward case growth", "sin52", "cos52"],
        "fusion": {
            "case_derived": "equal mean of clipped positive delay-chain innovation, PCA-MLP spike, and PCA reconstruction-error z",
            "full_multisource": "equal mean of case-derived fusion, sparse EFI, and current external-force positive z",
        },
        "cusum": {
            "recursion": "G_t=max(0,(1-A_previous)*G_previous+max(0,F_t)-0.5)",
            "threshold": CUSUM_THRESHOLD,
            "reset": "discard only the previous accumulation if the previous issue triggered an alarm",
        },
        "model_pipeline": "same HGB, horizon-specific purge, 2020 Platt calibration, and cross-horizon nesting as case-history primary analysis",
        "models": {name: specs[name] for name in MODEL_ORDER},
        "feature_fit_period": "2017-03-06 through 2019-12-30 development rows only",
        "information_audit": {
            "prediction_components": "all one-step priors/libraries/windows end at t-1",
            "innovation_components": "prediction for t compared with observed t only after t closes; allowed at issue t",
            "forbidden_feature_prefixes": ["future_", "outbreak_", "onset_"],
            "baseline_probability_reproduced_at_tolerance": 1e-14,
            "prefix_invariance_cutoff": prefix_cutoff.date().isoformat(),
            "prefix_invariance_max_abs_difference": prefix_max_abs_difference,
            "prefix_invariance_tolerance": 1e-10,
        },
        "parameters": feature_parameters,
        "random_seeds": {"mlp": 52, "paired_block_bootstrap": 9052},
        "outputs": [
            "changepoint_features_weekly.csv",
            "changepoint_sindy_library_coefficients.csv",
            "changepoint_model_performance_locked_test.csv",
            "changepoint_model_probabilities_locked_test_long.csv",
            "changepoint_paired_difference_block13.csv",
            "changepoint_episode_warning_performance.csv",
            "changepoint_method_specification.json",
        ],
    }
    (TABLES / "changepoint_method_specification.json").write_text(
        json.dumps(specification, indent=2), encoding="utf-8"
    )
    print(performance.loc[performance["horizon_weeks"].eq(4), [
        "model", "n_locked_test", "auroc", "auprc", "brier_calibrated",
        "ppv", "sensitivity", "specificity",
    ]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
