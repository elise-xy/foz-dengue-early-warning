#!/usr/bin/env python3
"""Fit dengue high-burden warning models and case-count forecasts.

Inputs: foz_weekly_features_audited.csv and foz_weekly_multisource_audited.csv
in data/processed/ beside these scripts. Results are written to tables/.
The original analysis used Python 3.12, NumPy 2.3.5, pandas 2.2.3,
SciPy 1.17.0 and scikit-learn 1.8.0.

Run this script first, then analyze_changepoint_features.py,
compare_warning_targets.py, evaluate_dynamic_fusion.py and
analyze_lag_sensitivity.py.

Forecasts are issued at the close of each epidemiological week in a
retrospective event-time evaluation. Tuning uses development and validation
data. The final h issue weeks of each pre-test split are purged to keep
outcome windows within their split.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, balanced_accuracy_score, brier_score_loss,
    log_loss, matthews_corrcoef, mean_absolute_error, mean_squared_error,
    precision_recall_fscore_support, roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "processed" / "foz_weekly_features_audited.csv"
WEEKLY_DATA = ROOT / "data" / "processed" / "foz_weekly_multisource_audited.csv"
TABLES = ROOT / "tables"
HORIZONS = (1, 2, 4, 6, 8)
MODEL_ORDER = (
    "seasonal_logistic", "case_history_hgb", "case_weather_hgb",
    "case_vector_hgb", "case_origin_hgb", "audited_multisource_hgb",
)
DEPLOYMENT_LOOKBACK_WEEKS = 104
DEPLOYMENT_UPDATE_WEEKS = 4
SHAPLEY_PERMUTATIONS = 64
SPLIT_END = {
    "development": pd.Timestamp("2019-12-30"),
    "validation": pd.Timestamp("2020-12-28"),
}


def make_hgb_classifier() -> object:
    return make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        HistGradientBoostingClassifier(
            max_depth=2, learning_rate=0.05, max_iter=160,
            min_samples_leaf=15, l2_regularization=2.0, random_state=4,
        ),
    )


def feature_sets() -> dict[str, list[str]]:
    case = ["probable"] + [f"probable_lag{k}" for k in (1, 2, 3, 4, 6, 8)] + ["sin52", "cos52"]
    weather = [
        "temp_mean_c", "precipitation_mm", "thermal_suitability",
        "temp_mean_c_lag2", "temp_mean_c_lag4", "precipitation_mm_lag2", "precipitation_mm_lag4",
    ]
    vector = [
        "mfai_last", "adi_last", "vector_observation_age", "traps_inspected_last",
        "vector_quality_q", "climate_vector_amplifier", "mfai_last_lag4", "adi_last_lag4",
    ]
    origin = [
        # With an available source and zero retained reports, set only evidence quality to 1.
        "reported_non_autochthonous", "origin_decisive_coverage", "origin_zero_report_week",
        "origin_quality_q", "reported_non_autochthonous_lag4",
    ]
    return {
        "seasonal_logistic": ["sin52", "cos52"],
        "case_history_hgb": case,
        "case_weather_hgb": case + weather,
        "case_vector_hgb": case + vector,
        "case_origin_hgb": case + origin,
        # This comparison isolates the contribution of origin-reporting fields.
        "case_weather_vector_hgb": case + weather + vector,
        "audited_multisource_hgb": case + weather + vector + origin,
    }


def model_for(name: str) -> object:
    if name == "seasonal_logistic":
        return make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(),
            LogisticRegression(C=0.5, max_iter=1000, random_state=4),
        )
    return make_hgb_classifier()


def horizon_split(frame: pd.DataFrame, split: str, horizon: int, target: str) -> pd.DataFrame:
    out = frame.loc[(frame["split"] == split) & frame[target].notna()].copy()
    if split in SPLIT_END:
        out = out.loc[out["week"] + pd.to_timedelta(7 * horizon, unit="D") <= SPLIT_END[split]].copy()
    return out.sort_values("week")


@dataclass
class PlattCalibrator:
    model: LogisticRegression | None

    @staticmethod
    def _logit(probability: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(probability, dtype=float), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p)).reshape(-1, 1)

    @classmethod
    def fit(cls, y: np.ndarray, raw_probability: np.ndarray) -> "PlattCalibrator":
        if len(np.unique(y)) < 2:
            return cls(None)
        model = LogisticRegression(C=1.0, max_iter=1000, random_state=17)
        model.fit(cls._logit(raw_probability), y)
        return cls(model)

    def predict(self, raw_probability: np.ndarray) -> np.ndarray:
        if self.model is None:
            return np.clip(raw_probability, 1e-6, 1 - 1e-6)
        return self.model.predict_proba(self._logit(raw_probability))[:, 1]


def threshold_at_sensitivity(y: np.ndarray, p: np.ndarray, sensitivity_floor: float) -> float:
    candidates = np.unique(np.r_[0.0, np.linspace(0.01, 0.99, 99), p, 1.0])
    feasible: list[float] = []
    for threshold in candidates:
        pred = p >= threshold
        tp = int((pred & (y == 1)).sum())
        fn = int((~pred & (y == 1)).sum())
        if tp / max(1, tp + fn) >= sensitivity_floor:
            feasible.append(float(threshold))
    return max(feasible) if feasible else 0.0


def warning_thresholds(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Validation-only watch/alert thresholds under sensitivity constraints."""
    watch = threshold_at_sensitivity(y, p, 0.90)
    alert = threshold_at_sensitivity(y, p, 0.75)
    return min(watch, alert), max(watch, alert)


def calibration_coefficients(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    if len(np.unique(y)) < 2:
        return float("nan"), float("nan")
    model = LogisticRegression(C=1e6, max_iter=2000, random_state=31)
    model.fit(PlattCalibrator._logit(p), y)
    return float(model.intercept_[0]), float(model.coef_[0, 0])


def net_benefit(y: np.ndarray, p: np.ndarray, threshold: float) -> float:
    if threshold <= 0 or threshold >= 1:
        return float("nan")
    pred = p >= threshold
    tp = float((pred & (y == 1)).sum())
    fp = float((pred & (y == 0)).sum())
    return tp / len(y) - fp / len(y) * threshold / (1 - threshold)


def metric_row(model: str, horizon: int, y: np.ndarray, p: np.ndarray, raw_p: np.ndarray,
               watch: float, alert: float, development_rate: float) -> dict:
    pred = p >= alert
    precision, sensitivity, f1, _ = precision_recall_fscore_support(
        y, pred, average="binary", zero_division=0
    )
    tn = int(((~pred) & (y == 0)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int(((~pred) & (y == 1)).sum())
    tp = int((pred & (y == 1)).sum())
    specificity = tn / max(1, tn + fp)
    npv = tn / max(1, tn + fn)
    brier = float(brier_score_loss(y, p))
    reference_brier = float(np.mean((y - development_rate) ** 2))
    intercept, slope = calibration_coefficients(y, p)
    ap = float(average_precision_score(y, p))
    return {
        "model": model, "horizon_weeks": horizon, "n_locked_test": int(len(y)),
        "event_prevalence": float(y.mean()), "development_event_rate": development_rate,
        "watch_threshold_validation_sens90": watch, "alert_threshold_validation_sens75": alert,
        "auroc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan"),
        "auprc": ap, "auprc_skill_vs_test_prevalence": float((ap - y.mean()) / max(1e-12, 1 - y.mean())),
        "brier_raw": float(brier_score_loss(y, raw_p)), "brier_calibrated": brier,
        "brier_skill_vs_development_rate": float(1 - brier / reference_brier),
        "log_score": float(log_loss(y, np.c_[1 - p, p], labels=[0, 1])),
        "calibration_intercept": intercept, "calibration_slope": slope,
        "ppv": float(precision), "npv": float(npv), "sensitivity": float(sensitivity),
        "specificity": float(specificity), "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "mcc": float(matthews_corrcoef(y, pred)), "f1": float(f1),
        "false_alerts_per_100_nonevent_weeks": float(100 * fp / max(1, tn + fp)),
        "false_alerts_per_52_assessment_weeks": float(52 * fp / len(y)),
        "net_benefit_at_alert_threshold": net_benefit(y, p, alert),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }


def moving_block_indices(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    starts = np.arange(max(1, n - block + 1))
    take: list[int] = []
    while len(take) < n:
        start = int(rng.choice(starts))
        take.extend(range(start, min(start + block, n)))
    return np.asarray(take[:n])


def bootstrap_metric_ci(y: np.ndarray, p: np.ndarray, metric: str, block: int = 13,
                        n_rep: int = 2000) -> tuple[float, float]:
    rng = np.random.default_rng(4100 + block)
    values: list[float] = []
    for _ in range(n_rep):
        idx = moving_block_indices(len(y), block, rng)
        yy, pp = y[idx], p[idx]
        if metric in {"auroc", "auprc"} and len(np.unique(yy)) < 2:
            continue
        if metric == "auroc":
            value = roc_auc_score(yy, pp)
        elif metric == "auprc":
            value = average_precision_score(yy, pp)
        else:
            value = brier_score_loss(yy, pp)
        values.append(float(value))
    return tuple(np.quantile(values, [0.025, 0.975]).tolist()) if values else (float("nan"), float("nan"))


def paired_difference_bootstrap(y: np.ndarray, p_case: np.ndarray, p_full: np.ndarray,
                                block: int, n_rep: int = 2000) -> list[dict]:
    rng = np.random.default_rng(7300 + block)
    values = {"auroc": [], "auprc": [], "brier_full_minus_case": []}
    for _ in range(n_rep):
        idx = moving_block_indices(len(y), block, rng)
        yy, pc, pf = y[idx], p_case[idx], p_full[idx]
        if len(np.unique(yy)) == 2:
            values["auroc"].append(float(roc_auc_score(yy, pf) - roc_auc_score(yy, pc)))
            values["auprc"].append(float(average_precision_score(yy, pf) - average_precision_score(yy, pc)))
        values["brier_full_minus_case"].append(float(brier_score_loss(yy, pf) - brier_score_loss(yy, pc)))
    point = {
        "auroc": roc_auc_score(y, p_full) - roc_auc_score(y, p_case),
        "auprc": average_precision_score(y, p_full) - average_precision_score(y, p_case),
        "brier_full_minus_case": brier_score_loss(y, p_full) - brier_score_loss(y, p_case),
    }
    rows = []
    for metric, samples in values.items():
        lo, hi = np.quantile(samples, [0.025, 0.975])
        rows.append({
            "block_length_weeks": block, "metric": metric, "point_difference": float(point[metric]),
            "bootstrap_95_lo": float(lo), "bootstrap_95_hi": float(hi),
            "interpretation": "full minus case; lower is better only for brier_full_minus_case",
        })
    return rows


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    phat = successes / n
    den = 1 + z * z / n
    centre = (phat + z * z / (2 * n)) / den
    radius = z * np.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / den
    return float(max(0, centre - radius)), float(min(1, centre + radius))


def calibration_table(y: np.ndarray, p: np.ndarray, model: str, bins: int = 5) -> pd.DataFrame:
    groups = pd.qcut(pd.Series(p), q=min(bins, max(2, len(p) // 12)), labels=False, duplicates="drop")
    rows: list[dict] = []
    for group in sorted(groups.dropna().unique()):
        mask = groups.to_numpy() == group
        n = int(mask.sum())
        k = int(y[mask].sum())
        lo, hi = wilson_interval(k, n)
        rows.append({
            "model": model, "bin": int(group) + 1, "n": n,
            "mean_prediction": float(p[mask].mean()), "observed_frequency": float(k / n),
            "observed_wilson_95_lo": lo, "observed_wilson_95_hi": hi,
        })
    return pd.DataFrame(rows)


def interval_score(y: np.ndarray, lower: np.ndarray, upper: np.ndarray, alpha: float) -> np.ndarray:
    return (upper - lower) + 2 / alpha * (lower - y) * (y < lower) + 2 / alpha * (y - upper) * (y > upper)


def weighted_interval_score(y: np.ndarray, quantiles: dict[float, np.ndarray]) -> float:
    total = 0.5 * np.abs(y - quantiles[0.5])
    for alpha in (0.5, 0.1):
        total += alpha / 2 * interval_score(y, quantiles[alpha / 2], quantiles[1 - alpha / 2], alpha)
    return float(np.mean(total / 2.5))


def fit_burden_forecasts(frame: pd.DataFrame, specs: dict[str, list[str]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict] = []
    predictions: list[pd.DataFrame] = []
    quantile_levels = (0.05, 0.25, 0.5, 0.75, 0.95)
    for horizon in HORIZONS:
        target = f"future_max_cases_h{horizon}"
        dev = horizon_split(frame, "development", horizon, target)
        test = horizon_split(frame, "locked_test", horizon, target)
        y_train = np.log1p(dev[target].to_numpy())
        y_test = test[target].to_numpy(dtype=float)
        for name in ("case_history_hgb", "audited_multisource_hgb"):
            qpred: dict[float, np.ndarray] = {}
            for q in quantile_levels:
                model = make_pipeline(
                    SimpleImputer(strategy="median", add_indicator=True),
                    HistGradientBoostingRegressor(
                        loss="quantile", quantile=q, max_depth=2, learning_rate=0.05,
                        max_iter=180, min_samples_leaf=15, l2_regularization=2.0,
                        random_state=40 + int(100 * q),
                    ),
                )
                model.fit(dev[specs[name]], y_train)
                qpred[q] = np.expm1(model.predict(test[specs[name]])).clip(0)
            ordered = np.sort(np.column_stack([qpred[q] for q in quantile_levels]), axis=1)
            qpred = {q: ordered[:, i] for i, q in enumerate(quantile_levels)}
            wis = weighted_interval_score(y_test, qpred)
            rows.append({
                "model": name, "horizon_weeks": horizon, "n_locked_test": len(test),
                "mae_median_forecast": float(mean_absolute_error(y_test, qpred[0.5])),
                "rmse_median_forecast": float(np.sqrt(mean_squared_error(y_test, qpred[0.5]))),
                "wis_50_90": wis, "wis_normalized_by_mean_observed": float(wis / max(1e-12, y_test.mean())),
                "coverage_50": float(np.mean((y_test >= qpred[0.25]) & (y_test <= qpred[0.75]))),
                "coverage_90": float(np.mean((y_test >= qpred[0.05]) & (y_test <= qpred[0.95]))),
                "mean_width_50": float(np.mean(qpred[0.75] - qpred[0.25])),
                "mean_width_90": float(np.mean(qpred[0.95] - qpred[0.05])),
            })
            out = test[["week", target]].rename(columns={target: "observed_future_max"}).copy()
            out["model"] = name
            out["horizon_weeks"] = horizon
            for q in quantile_levels:
                out[f"q{int(q * 100):02d}"] = qpred[q]
            predictions.append(out)
    return pd.DataFrame(rows), pd.concat(predictions, ignore_index=True)


def finite_sample_conformal_quantile(scores: np.ndarray, coverage: float) -> tuple[float, int]:
    """Return the conservative split-conformal order statistic.

    The rank is ceil((n + 1) * coverage), capped at n.  Using an order
    statistic rather than an interpolated sample quantile preserves the usual
    finite-sample split-conformal construction under exchangeability.
    """
    values = np.asarray(scores, dtype=float)
    if len(values) == 0 or not np.isfinite(values).all():
        raise ValueError("Conformal calibration scores must be finite and non-empty")
    rank = min(len(values), max(1, int(np.ceil((len(values) + 1) * coverage))))
    return float(np.partition(values, rank - 1)[rank - 1]), rank


def fit_burden_split_conformal_h4(
    frame: pd.DataFrame, specs: dict[str, list[str]], horizon: int = 4
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Log-scale CQR intervals calibrated only on purged 2020 nonconformity scores."""
    target = f"future_max_cases_h{horizon}"
    dev = horizon_split(frame, "development", horizon, target)
    val = horizon_split(frame, "validation", horizon, target)
    test = horizon_split(frame, "locked_test", horizon, target)
    if not (dev["week"] + pd.to_timedelta(7 * horizon, unit="D") <= SPLIT_END["development"]).all():
        raise RuntimeError("Conformal development outcomes crossed the purged split boundary")
    if not (val["week"] + pd.to_timedelta(7 * horizon, unit="D") <= SPLIT_END["validation"]).all():
        raise RuntimeError("Conformal calibration outcomes crossed the purged split boundary")
    if set(dev["week"]) & set(val["week"]) or set(val["week"]) & set(test["week"]):
        raise RuntimeError("CQR development, calibration, and test issue weeks must be disjoint")
    if not val["week"].dt.year.eq(2020).all():
        raise RuntimeError("CQR nonconformity calibration must be confined to the 2020 validation split")

    performance_rows: list[dict] = []
    interval_rows: list[pd.DataFrame] = []
    quantile_levels = (0.05, 0.25, 0.5, 0.75, 0.95)
    for name in ("case_history_hgb", "audited_multisource_hgb"):
        val_log_predictions: dict[float, np.ndarray] = {}
        test_log_predictions: dict[float, np.ndarray] = {}
        y_dev_log = np.log1p(dev[target].to_numpy(dtype=float))
        for quantile in quantile_levels:
            model = make_pipeline(
                SimpleImputer(strategy="median", add_indicator=True),
                HistGradientBoostingRegressor(
                    loss="quantile", quantile=quantile, max_depth=2, learning_rate=0.05,
                    max_iter=180, min_samples_leaf=15, l2_regularization=2.0,
                    random_state=40 + int(100 * quantile),
                ),
            )
            model.fit(dev[specs[name]], y_dev_log)
            val_log_predictions[quantile] = model.predict(val[specs[name]])
            test_log_predictions[quantile] = model.predict(test[specs[name]])
        val_ordered = np.sort(
            np.column_stack([val_log_predictions[q] for q in quantile_levels]), axis=1
        )
        test_ordered = np.sort(
            np.column_stack([test_log_predictions[q] for q in quantile_levels]), axis=1
        )
        val_log_predictions = {q: val_ordered[:, i] for i, q in enumerate(quantile_levels)}
        test_log_predictions = {q: test_ordered[:, i] for i, q in enumerate(quantile_levels)}
        y_val = val[target].to_numpy(dtype=float)
        y_test = test[target].to_numpy(dtype=float)
        y_val_log = np.log1p(y_val)

        base_log_lower50, base_log_upper50 = val_log_predictions[0.25], val_log_predictions[0.75]
        base_log_lower90, base_log_upper90 = val_log_predictions[0.05], val_log_predictions[0.95]
        score50 = np.maximum(base_log_lower50 - y_val_log, y_val_log - base_log_upper50)
        score90 = np.maximum(base_log_lower90 - y_val_log, y_val_log - base_log_upper90)
        qhat50, rank50 = finite_sample_conformal_quantile(score50, 0.50)
        qhat90, rank90 = finite_sample_conformal_quantile(score90, 0.90)

        base_quantiles = {
            q: np.expm1(test_log_predictions[q]).clip(0) for q in quantile_levels
        }
        conformal_lower50 = np.expm1(test_log_predictions[0.25] - qhat50).clip(0)
        conformal_upper50 = np.expm1(test_log_predictions[0.75] + qhat50).clip(0)
        conformal_lower90 = np.expm1(test_log_predictions[0.05] - qhat90).clip(0)
        conformal_upper90 = np.expm1(test_log_predictions[0.95] + qhat90).clip(0)
        conformal_upper50 = np.maximum(conformal_upper50, conformal_lower50)
        conformal_upper90 = np.maximum(conformal_upper90, conformal_lower90)
        base_covered50 = (y_test >= base_quantiles[0.25]) & (y_test <= base_quantiles[0.75])
        base_covered90 = (y_test >= base_quantiles[0.05]) & (y_test <= base_quantiles[0.95])
        conformal_covered50 = (y_test >= conformal_lower50) & (y_test <= conformal_upper50)
        conformal_covered90 = (y_test >= conformal_lower90) & (y_test <= conformal_upper90)
        base_wis = weighted_interval_score(y_test, base_quantiles)
        conformal_quantiles = {
            0.05: conformal_lower90, 0.25: conformal_lower50, 0.5: base_quantiles[0.5],
            0.75: conformal_upper50, 0.95: conformal_upper90,
        }
        conformal_wis = weighted_interval_score(y_test, conformal_quantiles)
        performance_rows.append({
            "model": name, "horizon_weeks": horizon,
            "analysis_role": "sensitivity_conformalized_quantile_regression_burden_interval",
            "n_development": int(len(dev)), "n_validation_calibration": int(len(val)),
            "n_locked_test": int(len(test)),
            "validation_first_issue": val["week"].min().date().isoformat(),
            "validation_last_issue": val["week"].max().date().isoformat(),
            "calibration_split": "validation_2020_only",
            "point_mae_locked_test": float(mean_absolute_error(y_test, base_quantiles[0.5])),
            "point_rmse_locked_test": float(np.sqrt(mean_squared_error(y_test, base_quantiles[0.5]))),
            "cqr_nonconformity_qhat_50_log1p": qhat50,
            "cqr_nonconformity_qhat_90_log1p": qhat90,
            "finite_sample_rank_50": rank50, "finite_sample_rank_90": rank90,
            # Check coverage on the log scale to avoid rounding at exact interval boundaries.
            "validation_conformal_coverage_50": float(np.mean(score50 <= qhat50)),
            "validation_conformal_coverage_90": float(np.mean(score90 <= qhat90)),
            "base_locked_test_coverage_50": float(base_covered50.mean()),
            "base_locked_test_coverage_90": float(base_covered90.mean()),
            "base_locked_test_mean_width_50": float(np.mean(base_quantiles[0.75] - base_quantiles[0.25])),
            "base_locked_test_mean_width_90": float(np.mean(base_quantiles[0.95] - base_quantiles[0.05])),
            "base_locked_test_wis_50_90": base_wis,
            "base_locked_test_wis_normalized_by_mean_observed": float(base_wis / max(1e-12, y_test.mean())),
            "conformal_locked_test_coverage_50": float(conformal_covered50.mean()),
            "conformal_locked_test_coverage_90": float(conformal_covered90.mean()),
            "conformal_locked_test_mean_width_50": float(np.mean(conformal_upper50 - conformal_lower50)),
            "conformal_locked_test_mean_width_90": float(np.mean(conformal_upper90 - conformal_lower90)),
            "conformal_locked_test_wis_50_90": conformal_wis,
            "conformal_locked_test_wis_normalized_by_mean_observed": float(
                conformal_wis / max(1e-12, y_test.mean())
            ),
            "calibration_scale": "log1p",
            "method": "split conformalized quantile regression with finite-sample higher order statistic",
            "caution": "Sensitivity analysis; temporal distribution shift can invalidate exchangeability-based coverage.",
        })
        out = pd.DataFrame({
            "week": test["week"].to_numpy(), "model": name, "horizon_weeks": horizon,
            "observed_future_max": y_test, "point_forecast_q50": base_quantiles[0.5],
            "base_lower_50": base_quantiles[0.25], "base_upper_50": base_quantiles[0.75],
            "base_covered_50": base_covered50.astype(int),
            "base_lower_90": base_quantiles[0.05], "base_upper_90": base_quantiles[0.95],
            "base_covered_90": base_covered90.astype(int),
            "conformal_lower_50": conformal_lower50, "conformal_upper_50": conformal_upper50,
            "conformal_covered_50": conformal_covered50.astype(int),
            "conformal_lower_90": conformal_lower90, "conformal_upper_90": conformal_upper90,
            "conformal_covered_90": conformal_covered90.astype(int),
            "cqr_nonconformity_qhat_50_log1p": qhat50,
            "cqr_nonconformity_qhat_90_log1p": qhat90,
            "calibration_scale": "log1p",
            "analysis_role": "sensitivity_conformalized_quantile_regression_burden_interval",
        })
        interval_rows.append(out)
    performance = pd.DataFrame(performance_rows)
    intervals = pd.concat(interval_rows, ignore_index=True)
    if intervals.duplicated(["week", "model"]).any() or intervals["week"].nunique() != len(test):
        raise RuntimeError("CQR output must have one row per model and locked-test issue week")
    for level in (50, 90):
        if not (intervals[f"base_lower_{level}"] <= intervals[f"base_upper_{level}"]).all():
            raise RuntimeError(f"Crossed base {level}% CQR interval")
        if not (
            intervals[f"conformal_lower_{level}"] <= intervals[f"conformal_upper_{level}"]
        ).all():
            raise RuntimeError(f"Crossed conformal {level}% CQR interval")
    return performance, intervals


def conditional_warning_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    """Binary operating characteristics without silently replacing empty denominators."""
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    pred = p >= threshold
    tp = int(((y == 1) & pred).sum())
    fp = int(((y == 0) & pred).sum())
    tn = int(((y == 0) & ~pred).sum())
    fn = int(((y == 1) & ~pred).sum())
    false_alert_lo, false_alert_hi = wilson_interval(fp, fp + tn)

    def ratio(num: float, den: float) -> float:
        return float(num / den) if den else float("nan")

    return {
        "n": int(len(y)), "event_count": int((y == 1).sum()),
        "nonevent_count": int((y == 0).sum()), "event_prevalence": float(y.mean()) if len(y) else float("nan"),
        "alert_count": int(pred.sum()), "alert_rate": float(pred.mean()) if len(pred) else float("nan"),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "ppv": ratio(tp, tp + fp), "npv": ratio(tn, tn + fn),
        "sensitivity": ratio(tp, tp + fn), "specificity": ratio(tn, tn + fp),
        "false_alert_rate": ratio(fp, fp + tn),
        "false_alert_rate_wilson_95_lo": false_alert_lo,
        "false_alert_rate_wilson_95_hi": false_alert_hi,
        "false_alert_rate_per_100_nonevent_weeks": 100 * ratio(fp, fp + tn),
        "false_alerts_per_52_assessment_weeks": 52 * ratio(fp, len(y)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)) if len(np.unique(y)) == 2 else float("nan"),
        "auroc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan"),
        "auprc": float(average_precision_score(y, p)) if (y == 1).any() else float("nan"),
        "brier": float(brier_score_loss(y, p)) if len(y) else float("nan"),
    }


def evidence_grade_operating_table(
    cards: pd.DataFrame, probability_column: str, watch: float, alert: float
) -> pd.DataFrame:
    """Stratified audit; evidence grade never changes or suppresses the risk tier."""
    rows: list[dict] = []
    for level, threshold in (("watch", watch), ("alert", alert)):
        for grade in ("A", "B", "C", "All"):
            subset = cards if grade == "All" else cards.loc[cards["evidence_grade"].eq(grade)]
            metrics = conditional_warning_metrics(
                subset["outbreak_h4"].astype(int).to_numpy(),
                subset[probability_column].to_numpy(dtype=float), threshold,
            )
            rows.append({
                "model": "audited_multisource_hgb", "horizon_weeks": 4,
                "evidence_grade": grade, "threshold_level": level,
                "probability_threshold": threshold, **metrics,
                "analysis_role": "conditional_audit_not_a_risk_suppression_rule",
                "note": "Risk and evidence are orthogonal; this table does not authorize withholding an alert.",
            })
    return pd.DataFrame(rows)


def fit_source_marginal_sensitivity(
    fitted: dict[tuple[int, str], dict], specs: dict[str, list[str]], horizon: int = 4
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compare nested full probabilities with nested probabilities excluding origin fields."""
    full = fitted[(horizon, "audited_multisource_hgb")]
    comparator_name = "case_weather_vector_hgb"
    comparator_records: dict[int, dict] = {}
    for candidate_horizon in HORIZONS:
        reference = fitted[(candidate_horizon, "audited_multisource_hgb")]
        comparator_model = model_for(comparator_name)
        comparator_model.fit(reference["dev"][specs[comparator_name]], reference["y_dev"])
        p_val_raw = comparator_model.predict_proba(reference["val"][specs[comparator_name]])[:, 1]
        p_test_raw = comparator_model.predict_proba(reference["test"][specs[comparator_name]])[:, 1]
        comparator_calibrator = PlattCalibrator.fit(reference["y_val"], p_val_raw)
        comparator_records[candidate_horizon] = {
            "val": reference["val"], "test": reference["test"],
            "p_val_raw": p_val_raw, "p_test_raw": p_test_raw,
            "p_val": comparator_calibrator.predict(p_val_raw),
            "p_test": comparator_calibrator.predict(p_test_raw),
        }
    for split_key in ("val", "test"):
        matrices = []
        for candidate_horizon in HORIZONS:
            record = comparator_records[candidate_horizon]
            matrices.append(pd.DataFrame({
                "week": record[split_key]["week"].to_numpy(),
                f"h{candidate_horizon}": record[f"p_{split_key}"],
            }).set_index("week"))
        joined = pd.concat(matrices, axis=1).sort_index()
        joined.loc[:, :] = np.maximum.accumulate(joined.to_numpy(), axis=1)
        for candidate_horizon in HORIZONS:
            record = comparator_records[candidate_horizon]
            record[f"p_{split_key}"] = (
                record[split_key]["week"].map(joined[f"h{candidate_horizon}"]).to_numpy()
            )

    comparator_h4 = comparator_records[horizon]
    comparator_val, comparator_test = comparator_h4["p_val"], comparator_h4["p_test"]
    comparator_test_raw = comparator_h4["p_test_raw"]
    full_val, full_test = full["p_val"], full["p_test"]
    probabilities = {
        comparator_name: (comparator_val, comparator_test, comparator_test_raw),
        "audited_multisource_hgb": (full_val, full_test, full["p_test_raw"]),
    }
    performance_rows: list[dict] = []
    threshold_lookup: dict[str, tuple[float, float]] = {}
    for name, (p_val, p_test, p_raw) in probabilities.items():
        watch, alert = warning_thresholds(full["y_val"], p_val)
        threshold_lookup[name] = (watch, alert)
        row = metric_row(
            name, horizon, full["y_test"], p_test, p_raw, watch, alert,
            float(full["y_dev"].mean()),
        )
        row.update({
            "analysis_role": "sensitivity_source_marginal_contribution",
            "feature_count": len(specs[name]),
            "included_sources": (
                "cases+seasonality+weather+vector" if name == comparator_name
                else "cases+seasonality+weather+vector+origin_reporting"
            ),
            "probability_postprocessing": "validation-only Platt at every horizon then monotone cross-horizon rearrangement",
            "estimand": "final nested h4 probability, identical postprocessing to the primary analysis",
        })
        performance_rows.append(row)
    performance = pd.DataFrame(performance_rows)
    base = performance.loc[performance["model"].eq(comparator_name)].iloc[0]
    enriched = performance.loc[performance["model"].eq("audited_multisource_hgb")].iloc[0]
    for metric in ("auroc", "auprc", "brier_calibrated", "log_score", "ppv", "sensitivity", "specificity"):
        performance[f"full_minus_without_origin_{metric}"] = float(enriched[metric] - base[metric])

    difference = pd.DataFrame(paired_difference_bootstrap(
        full["y_test"], comparator_test, full_test, block=13
    ))
    difference["comparison"] = "audited_multisource_hgb minus case_weather_vector_hgb"
    difference["added_source"] = "origin-reporting values and their observation-quality fields"
    difference["analysis_role"] = "sensitivity_source_marginal_contribution"
    difference["metric"] = difference["metric"].replace({
        "auroc": "auroc_full_minus_without_origin",
        "auprc": "auprc_full_minus_without_origin",
        "brier_full_minus_case": "brier_full_minus_without_origin",
    })
    difference["interpretation"] = (
        "full minus case+weather+vector; lower is better only for brier_full_minus_without_origin"
    )

    prediction_rows = []
    for name, (_, p_test, p_raw) in probabilities.items():
        watch, alert = threshold_lookup[name]
        prediction_rows.append(pd.DataFrame({
            "week": full["test"]["week"].to_numpy(), "model": name,
            "observed_event": full["y_test"], "raw_probability": p_raw,
            "nested_h4_probability": p_test,
            "watch_threshold": watch, "alert_threshold": alert,
            "analysis_role": "sensitivity_source_marginal_contribution",
        }))
    predictions = pd.concat(prediction_rows, ignore_index=True)
    if predictions.duplicated(["week", "model"]).any() or predictions["week"].nunique() != len(full["test"]):
        raise RuntimeError("Source-marginal comparison must have one row per model and test week")
    return performance, difference, predictions


def prequential_rolling_platt_h4(
    frame: pd.DataFrame, fitted: dict[tuple[int, str], dict],
    features: list[str], horizon: int = 4
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Four-weekly resolved-outcome Platt updates followed by primary-analysis nesting."""
    primary = "audited_multisource_hgb"
    reference = fitted[(horizon, primary)]
    test = reference["test"].sort_values("week").copy()
    if not test["week"].is_unique:
        raise RuntimeError("Prequential calibration requires unique locked-test issue weeks")
    test_index = pd.Index(test["week"], name="week")
    rolling_direct: dict[int, np.ndarray] = {}
    audit_by_horizon: dict[int, list[dict]] = {}

    for candidate_horizon in HORIZONS:
        record = fitted[(candidate_horizon, primary)]
        if not record["test"]["week"].reset_index(drop=True).equals(test["week"].reset_index(drop=True)):
            raise RuntimeError("All horizons must share locked-test issue weeks for probability nesting")
        target = f"outbreak_h{candidate_horizon}"
        candidate = frame.loc[
            frame["week"].ge(pd.Timestamp("2020-01-06")) & frame[target].notna()
        ].sort_values("week").copy()
        candidate["raw_probability"] = record["model"].predict_proba(candidate[features])[:, 1]
        candidate["outcome_available_week"] = (
            candidate["week"] + pd.to_timedelta(7 * candidate_horizon, unit="D")
        )
        raw_test = record["p_test_raw"]
        probability = np.full(len(test), np.nan)
        horizon_audit: list[dict] = []
        for update_start in range(0, len(test), DEPLOYMENT_UPDATE_WEEKS):
            update_end = min(update_start + DEPLOYMENT_UPDATE_WEEKS, len(test))
            issue_week = test.iloc[update_start]["week"]
            earliest_issue = issue_week - pd.to_timedelta(7 * DEPLOYMENT_LOOKBACK_WEEKS, unit="D")
            eligible = candidate.loc[
                candidate["week"].ge(earliest_issue)
                & candidate["outcome_available_week"].le(issue_week)
            ].copy()
            if eligible.empty:
                raise RuntimeError(f"No resolved outcomes available for rolling h={candidate_horizon} calibration")
            if eligible["outcome_available_week"].max() > issue_week:
                raise RuntimeError("Rolling calibration used an outcome not known at update issue time")
            if eligible["week"].min() < earliest_issue:
                raise RuntimeError("Rolling calibration exceeded the prespecified two-year lookback")
            rolling_calibrator = PlattCalibrator.fit(
                eligible[target].astype(int).to_numpy(), eligible["raw_probability"].to_numpy()
            )
            block_probability = rolling_calibrator.predict(raw_test[update_start:update_end])
            probability[update_start:update_end] = block_probability
            intercept = (
                float(rolling_calibrator.model.intercept_[0])
                if rolling_calibrator.model is not None else float("nan")
            )
            coefficient = (
                float(rolling_calibrator.model.coef_[0, 0])
                if rolling_calibrator.model is not None else float("nan")
            )
            for offset in range(update_start, update_end):
                horizon_audit.append({
                    "week": test.iloc[offset]["week"],
                    "calibrator_update_issue_week": issue_week,
                    "training_n": int(len(eligible)),
                    "training_event_rate": float(eligible[target].mean()),
                    "training_first_issue": eligible["week"].min(),
                    "training_last_issue": eligible["week"].max(),
                    "latest_training_outcome_available_week": eligible["outcome_available_week"].max(),
                    "platt_intercept": intercept,
                    "platt_logit_coefficient": coefficient,
                })
        if not np.isfinite(probability).all() or len(horizon_audit) != len(test):
            raise RuntimeError(f"Rolling calibration did not cover every h={candidate_horizon} test issue")
        audit_frame = pd.DataFrame(horizon_audit)
        if not (
            audit_frame["latest_training_outcome_available_week"]
            <= audit_frame["calibrator_update_issue_week"]
        ).all():
            raise RuntimeError(f"Prequential outcome-availability audit failed for h={candidate_horizon}")
        rolling_direct[candidate_horizon] = probability
        audit_by_horizon[candidate_horizon] = horizon_audit

    direct_matrix = pd.DataFrame(
        {f"h{candidate_horizon}": rolling_direct[candidate_horizon] for candidate_horizon in HORIZONS},
        index=test_index,
    )
    nested_matrix = pd.DataFrame(
        np.maximum.accumulate(direct_matrix.to_numpy(), axis=1),
        index=test_index, columns=direct_matrix.columns,
    )
    rolling_probability = nested_matrix[f"h{horizon}"].to_numpy()
    fixed_probability = reference["p_test"]
    detail = pd.DataFrame({
        "week": test["week"].to_numpy(),
        "observed_event": reference["y_test"],
        "raw_probability_h4": reference["p_test_raw"],
        "fixed_validation_platt_nested_h4_probability": fixed_probability,
        "rolling_prequential_platt_direct_h4_probability": rolling_direct[horizon],
        "rolling_prequential_platt_nested_h4_probability": rolling_probability,
        "update_frequency_weeks": DEPLOYMENT_UPDATE_WEEKS,
        "maximum_lookback_weeks": DEPLOYMENT_LOOKBACK_WEEKS,
        "analysis_role": "deployment_simulation_prequential_calibration",
        "estimand": "nested h4 probability after horizon-specific rolling Platt maps",
    })
    for candidate_horizon in HORIZONS:
        audit_frame = pd.DataFrame(audit_by_horizon[candidate_horizon])
        detail[f"rolling_nested_probability_h{candidate_horizon}"] = nested_matrix[
            f"h{candidate_horizon}"
        ].to_numpy()
        detail[f"h{candidate_horizon}_calibrator_update_issue_week"] = audit_frame[
            "calibrator_update_issue_week"
        ].to_numpy()
        detail[f"h{candidate_horizon}_calibrator_training_n"] = audit_frame["training_n"].to_numpy()
        detail[f"h{candidate_horizon}_latest_training_outcome_available_week"] = audit_frame[
            "latest_training_outcome_available_week"
        ].to_numpy()
    h4_audit = pd.DataFrame(audit_by_horizon[horizon])
    detail["calibrator_update_issue_week"] = h4_audit["calibrator_update_issue_week"].to_numpy()
    detail["calibrator_training_n"] = h4_audit["training_n"].to_numpy()
    detail["calibrator_training_event_rate"] = h4_audit["training_event_rate"].to_numpy()
    detail["calibrator_training_first_issue"] = h4_audit["training_first_issue"].to_numpy()
    detail["calibrator_training_last_issue"] = h4_audit["training_last_issue"].to_numpy()
    detail["latest_training_outcome_available_week"] = h4_audit[
        "latest_training_outcome_available_week"
    ].to_numpy()
    detail["rolling_h4_platt_intercept"] = h4_audit["platt_intercept"].to_numpy()
    detail["rolling_h4_platt_logit_coefficient"] = h4_audit["platt_logit_coefficient"].to_numpy()
    if not detail["week"].is_unique or len(detail) != len(test):
        raise RuntimeError("Prequential output must have exactly one row per locked-test issue week")
    if not (detail["latest_training_outcome_available_week"] <= detail["calibrator_update_issue_week"]).all():
        raise RuntimeError("Prequential h4 time-availability audit failed")

    summary_rows: list[dict] = []
    for method, probability in (
        ("fixed_validation_platt_cross_horizon_nested_h4", fixed_probability),
        ("rolling_prequential_platt_every_4_weeks_cross_horizon_nested_h4", rolling_probability),
    ):
        intercept, slope = calibration_coefficients(reference["y_test"], probability)
        summary_rows.append({
            "method": method, "horizon_weeks": horizon, "n_locked_test": len(test),
            "brier": float(brier_score_loss(reference["y_test"], probability)),
            "log_score": float(log_loss(reference["y_test"], np.c_[1 - probability, probability], labels=[0, 1])),
            "calibration_intercept": intercept, "calibration_slope": slope,
            "auroc": float(roc_auc_score(reference["y_test"], probability)),
            "auprc": float(average_precision_score(reference["y_test"], probability)),
            "update_frequency_weeks": 0 if method.startswith("fixed") else DEPLOYMENT_UPDATE_WEEKS,
            "maximum_lookback_weeks": "validation_only" if method.startswith("fixed") else DEPLOYMENT_LOOKBACK_WEEKS,
            "probability_postprocessing": "monotone rearrangement across h=1,2,4,6,8 after calibration",
            "estimand": "final nested h4 probability, identical postprocessing in both rows",
            "analysis_role": "deployment_simulation_prequential_calibration",
            "note": (
                "Base classifiers remain development-fitted; only horizon-specific Platt maps update. "
                "Rolling labels enter only after their complete horizon-specific outcome window has closed."
            ),
        })
    summary = pd.DataFrame(summary_rows)
    fixed_brier = float(summary.loc[summary["method"].str.startswith("fixed"), "brier"].iloc[0])
    summary["brier_difference_vs_fixed"] = summary["brier"] - fixed_brier
    if not np.isclose(fixed_brier, brier_score_loss(reference["y_test"], reference["p_test"]), atol=1e-14):
        raise RuntimeError("Fixed prequential comparator failed to reproduce the primary nested h4 Brier score")
    return summary, detail


def monte_carlo_interventional_shapley_h4(
    record: dict, features: list[str], specs: dict[str, list[str]], n_permutations: int = SHAPLEY_PERMUTATIONS
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Model-agnostic Monte Carlo interventional Shapley values on probability scale.

    This is deliberately not labelled TreeSHAP or exact SHAP.  Each path starts
    from one purged-development background row, visits a uniformly random
    feature order, and attributes the calibrated-probability increments.
    """
    rng = np.random.default_rng(20260902)
    background = record["dev"][features].to_numpy(dtype=float)
    test_matrix = record["test"][features].to_numpy(dtype=float)
    background_median = np.nanmedian(background, axis=0)
    background_q25 = np.nanquantile(background, 0.25, axis=0)
    background_q75 = np.nanquantile(background, 0.75, axis=0)
    model = record["model"]
    calibrator = record["calibrator"]
    n_features = len(features)
    local_rows: list[dict] = []
    additivity_residuals: list[float] = []
    case_features = set(specs["case_history_hgb"])
    weather_features = set(specs["case_weather_hgb"]) - case_features
    vector_features = set(specs["case_vector_hgb"]) - case_features
    origin_features = set(specs["case_origin_hgb"]) - case_features

    def source_group(feature: str) -> str:
        if feature in origin_features:
            return "origin_reporting"
        if feature in vector_features:
            return "vector_surveillance"
        if feature in weather_features:
            return "weather"
        return "case_history_or_seasonality"

    for row_index, x in enumerate(test_matrix):
        paths = np.empty((n_permutations, n_features + 1, n_features), dtype=float)
        permutations = np.empty((n_permutations, n_features), dtype=int)
        for permutation_index in range(n_permutations):
            current = background[int(rng.integers(0, len(background)))].copy()
            order = rng.permutation(n_features)
            permutations[permutation_index] = order
            paths[permutation_index, 0] = current
            for step, feature_index in enumerate(order, start=1):
                current = current.copy()
                current[feature_index] = x[feature_index]
                paths[permutation_index, step] = current
        flat = pd.DataFrame(paths.reshape(-1, n_features), columns=features)
        raw_path_probability = model.predict_proba(flat)[:, 1]
        path_probability = calibrator.predict(raw_path_probability).reshape(n_permutations, n_features + 1)
        increments = np.diff(path_probability, axis=1)
        contributions = np.zeros(n_features, dtype=float)
        for permutation_index in range(n_permutations):
            contributions[permutations[permutation_index]] += increments[permutation_index]
        contributions /= n_permutations
        baseline_probability = float(path_probability[:, 0].mean())
        prediction_probability = float(path_probability[:, -1].mean())
        residual = float(prediction_probability - baseline_probability - contributions.sum())
        additivity_residuals.append(residual)
        week = record["test"].iloc[row_index]["week"]
        for feature_index, (feature, contribution) in enumerate(zip(features, contributions)):
            original_value = float(x[feature_index])
            local_rows.append({
                "week": week, "observed_event": int(record["y_test"][row_index]),
                "feature": feature, "source_group": source_group(feature),
                "original_feature_value": original_value,
                "feature_missing": int(not np.isfinite(original_value)),
                "development_background_median": float(background_median[feature_index]),
                "development_background_q25": float(background_q25[feature_index]),
                "development_background_q75": float(background_q75[feature_index]),
                "mc_interventional_shapley_probability_contribution": float(contribution),
                "baseline_expected_probability_mc": baseline_probability,
                "fixed_validation_platt_probability_direct_h4": prediction_probability,
                "local_additivity_residual": residual,
                "n_permutations": n_permutations,
                "background_rows": len(background),
                "background_period": "purged development-period issue weeks",
                "method": "Monte Carlo interventional permutation-Shapley on calibrated probability scale",
                "not_tree_shap": True,
            })
    local = pd.DataFrame(local_rows)
    if local.duplicated(["week", "feature"]).any():
        raise RuntimeError("Shapley output must have one row per locked-test week and feature")
    if local["week"].nunique() != len(record["test"]):
        raise RuntimeError("Shapley output did not cover all locked-test issue weeks")
    maximum_residual = float(np.max(np.abs(additivity_residuals)))
    if maximum_residual > 1e-10:
        raise RuntimeError(f"Monte Carlo Shapley additivity audit failed: {maximum_residual}")
    global_table = (
        local.groupby(["feature", "source_group"], as_index=False)
        .agg(
            mean_absolute_probability_contribution=("mc_interventional_shapley_probability_contribution", lambda s: float(np.mean(np.abs(s)))),
            mean_signed_probability_contribution=("mc_interventional_shapley_probability_contribution", "mean"),
            sd_probability_contribution=("mc_interventional_shapley_probability_contribution", "std"),
        )
        .sort_values("mean_absolute_probability_contribution", ascending=False)
        .reset_index(drop=True)
    )
    global_table["importance_rank"] = np.arange(1, len(global_table) + 1)
    global_table["method"] = "Monte Carlo interventional permutation-Shapley; not TreeSHAP or exact SHAP"
    metadata = {
        "analysis_role": "post_hoc_explainability_sensitivity_analysis",
        "method": "Monte Carlo interventional permutation-Shapley on fixed h=4 validation-Platt probability",
        "shap_python_package_available_in_runtime": False,
        "not_claimed_method": ["TreeSHAP", "KernelSHAP", "exact SHAP"],
        "background": "purged development-period feature rows",
        "background_rows": int(len(background)),
        "permutations_per_test_week": int(n_permutations),
        "random_seed": 20260902,
        "maximum_absolute_local_additivity_residual": maximum_residual,
        "estimand": "interventional feature contribution on the calibrated probability scale",
        "limitations": (
            "Monte Carlo uncertainty remains; interventional replacement can create implausible combinations "
            "for correlated surveillance features; contributions are predictive, not causal."
        ),
    }
    return local, global_table, metadata


def episode_warning_metrics(weekly: pd.DataFrame, cards: pd.DataFrame, model: str,
                            threshold: float, horizon: int = 4, threshold_level: str = "alert") -> dict:
    pcol = f"p_{model}"
    onset_mask = weekly["high_burden_week"].eq(1) & weekly["high_burden_week"].shift(1, fill_value=0).eq(0)
    outcome_end = cards["week"].max() + pd.to_timedelta(7 * horizon, unit="D")
    onset_dates = weekly.loc[
        onset_mask & weekly["week"].between(cards["week"].min(), outcome_end), "week"
    ].tolist()
    detected = 0
    lead_times: list[int] = []
    for onset in onset_dates:
        window = cards.loc[
            cards["week"].isin([onset - pd.to_timedelta(7 * k, unit="D") for k in range(1, horizon + 1)])
        ]
        alerted = window.loc[window[pcol] >= threshold]
        if not alerted.empty:
            detected += 1
            lead_times.append(int((onset - alerted["week"].min()).days / 7))

    risk_set = cards.loc[cards["high_burden_week"].eq(0)].copy()
    risk_set["alert"] = risk_set[pcol] >= threshold
    preceding = set()
    for onset in onset_dates:
        preceding.update(onset - pd.to_timedelta(7 * k, unit="D") for k in range(1, horizon + 1))
    false_weeks = risk_set.loc[risk_set["alert"] & ~risk_set["week"].isin(preceding), "week"].sort_values()
    false_runs = 0
    previous = None
    for week in false_weeks:
        if previous is None or (week - previous).days != 7:
            false_runs += 1
        previous = week
    return {
        "model": model, "horizon_weeks": horizon, "threshold_level": threshold_level,
        "probability_threshold": threshold, "n_high_burden_onsets": len(onset_dates),
        "onsets_detected": detected, "episode_sensitivity": detected / max(1, len(onset_dates)),
        "median_first_alert_lead_weeks": float(np.median(lead_times)) if lead_times else float("nan"),
        "false_alert_weeks_outside_preonset_windows": int(len(false_weeks)),
        "false_alert_runs": int(false_runs), "episode_alert_ppv": detected / max(1, detected + false_runs),
        "note": "Exploratory: few distinct onsets; repeated weekly labels are collapsed by episode.",
    }


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(DATA, parse_dates=["week"]).sort_values("week")
    weekly = pd.read_csv(WEEKLY_DATA, parse_dates=["week"]).sort_values("week")
    if not frame["week"].is_unique or not weekly["week"].is_unique:
        raise RuntimeError("Every analysis table must have one unique row per week")
    if not weekly["week"].diff().dropna().eq(pd.Timedelta(days=7)).all():
        raise RuntimeError("The full surveillance lattice must be spaced at seven-day intervals")

    specs = feature_sets()
    missing = sorted({column for columns in specs.values() for column in columns} - set(frame.columns))
    if missing:
        raise KeyError(f"Missing prespecified features: {missing}")

    fitted: dict[tuple[int, str], dict] = {}
    probability_rows: list[pd.DataFrame] = []
    split_audit_rows: list[dict] = []
    for horizon in HORIZONS:
        target = f"outbreak_h{horizon}"
        dev = horizon_split(frame, "development", horizon, target)
        val = horizon_split(frame, "validation", horizon, target)
        test = horizon_split(frame, "locked_test", horizon, target)
        y_dev = dev[target].astype(int).to_numpy()
        y_val = val[target].astype(int).to_numpy()
        y_test = test[target].astype(int).to_numpy()
        if not (dev["week"] + pd.to_timedelta(7 * horizon, unit="D") <= SPLIT_END["development"]).all():
            raise RuntimeError("Development outcomes crossed the purged split boundary")
        if not (val["week"] + pd.to_timedelta(7 * horizon, unit="D") <= SPLIT_END["validation"]).all():
            raise RuntimeError("Validation outcomes crossed the purged split boundary")
        split_audit_rows.append({
            "horizon_weeks": horizon,
            "development_n": len(dev),
            "development_first_issue": dev["week"].min().date().isoformat(),
            "development_last_issue": dev["week"].max().date().isoformat(),
            "validation_n": len(val),
            "validation_first_issue": val["week"].min().date().isoformat(),
            "validation_last_issue": val["week"].max().date().isoformat(),
            "locked_test_n": len(test),
            "locked_test_first_issue": test["week"].min().date().isoformat(),
            "locked_test_last_issue": test["week"].max().date().isoformat(),
        })
        for name in MODEL_ORDER:
            model = model_for(name)
            model.fit(dev[specs[name]], y_dev)
            p_val_raw = model.predict_proba(val[specs[name]])[:, 1]
            p_test_raw = model.predict_proba(test[specs[name]])[:, 1]
            calibrator = PlattCalibrator.fit(y_val, p_val_raw)
            fitted[(horizon, name)] = {
                "dev": dev, "val": val, "test": test, "y_dev": y_dev, "y_val": y_val, "y_test": y_test,
                "p_val_raw": p_val_raw, "p_test_raw": p_test_raw,
                "p_val": calibrator.predict(p_val_raw), "p_test": calibrator.predict(p_test_raw),
                "model": model, "calibrator": calibrator,
            }

    for name in MODEL_ORDER:
        for split_key in ("val", "test"):
            matrices = []
            for horizon in HORIZONS:
                record = fitted[(horizon, name)]
                matrices.append(pd.DataFrame({
                    "week": record[split_key]["week"].to_numpy(), f"h{horizon}": record[f"p_{split_key}"],
                }).set_index("week"))
            joined = pd.concat(matrices, axis=1).sort_index()
            joined.loc[:, :] = np.maximum.accumulate(joined.to_numpy(), axis=1)
            for horizon in HORIZONS:
                record = fitted[(horizon, name)]
                record[f"p_{split_key}"] = record[split_key]["week"].map(joined[f"h{horizon}"]).to_numpy()

    performance_rows: list[dict] = []
    calibration_rows: list[pd.DataFrame] = []
    threshold_map: dict[tuple[int, str], tuple[float, float]] = {}
    for horizon in HORIZONS:
        for name in MODEL_ORDER:
            record = fitted[(horizon, name)]
            watch, alert = warning_thresholds(record["y_val"], record["p_val"])
            threshold_map[(horizon, name)] = (watch, alert)
            row = metric_row(name, horizon, record["y_test"], record["p_test"], record["p_test_raw"],
                             watch, alert, float(record["y_dev"].mean()))
            if horizon == 4:
                for metric in ("auroc", "auprc", "brier"):
                    lo, hi = bootstrap_metric_ci(record["y_test"], record["p_test"], metric, block=13)
                    row[f"{metric}_block13_bootstrap_95_lo"] = lo
                    row[f"{metric}_block13_bootstrap_95_hi"] = hi
                calibration_rows.append(calibration_table(record["y_test"], record["p_test"], name))
            performance_rows.append(row)
            pred = record["test"][["week", f"outbreak_h{horizon}"]].rename(
                columns={f"outbreak_h{horizon}": "observed_event"}
            )
            pred["horizon_weeks"] = horizon
            pred["model"] = name
            pred["raw_probability"] = record["p_test_raw"]
            pred["calibrated_probability"] = record["p_test"]
            pred["watch_threshold"] = watch
            pred["alert_threshold"] = alert
            probability_rows.append(pred)

    performance = pd.DataFrame(performance_rows)
    performance.to_csv(TABLES / "warning_model_performance_locked_test.csv", index=False)
    performance.to_csv(TABLES / "horizon_model_performance_locked_test.csv", index=False)
    pd.DataFrame(split_audit_rows).to_csv(TABLES / "forecast_training_split_audit.csv", index=False)
    pd.concat(calibration_rows, ignore_index=True).to_csv(TABLES / "warning_calibration_locked_test.csv", index=False)
    pd.concat(probability_rows, ignore_index=True).to_csv(TABLES / "forecast_probabilities_locked_test_long.csv", index=False)

    paired_rows: list[dict] = []
    case_record = fitted[(4, "case_history_hgb")]
    full_record = fitted[(4, "audited_multisource_hgb")]
    for block in (4, 8, 13):
        paired_rows.extend(paired_difference_bootstrap(
            case_record["y_test"], case_record["p_test"], full_record["p_test"], block
        ))
    pd.DataFrame(paired_rows).to_csv(TABLES / "paired_model_difference_bootstrap.csv", index=False)

    source_performance, source_difference, source_predictions = fit_source_marginal_sensitivity(
        fitted, specs, horizon=4
    )
    source_performance.to_csv(
        TABLES / "source_marginal_contribution_h4_performance_locked_test.csv", index=False
    )
    source_difference.to_csv(
        TABLES / "source_marginal_contribution_h4_paired_difference_block13.csv", index=False
    )
    source_predictions.to_csv(
        TABLES / "source_marginal_contribution_h4_probabilities_locked_test_long.csv", index=False
    )

    prequential_summary, prequential_detail = prequential_rolling_platt_h4(
        frame, fitted, specs["audited_multisource_hgb"], horizon=4
    )
    prequential_summary.to_csv(
        TABLES / "prequential_platt_h4_summary_locked_test.csv", index=False
    )
    prequential_detail.to_csv(
        TABLES / "prequential_platt_h4_timeseries_locked_test.csv", index=False
    )

    dca_rows: list[dict] = []
    for threshold in np.arange(0.05, 0.951, 0.025):
        y = full_record["y_test"]
        prevalence = y.mean()
        dca_rows.append({
            "threshold_probability": threshold,
            "case_history_hgb": net_benefit(y, case_record["p_test"], threshold),
            "audited_multisource_hgb": net_benefit(y, full_record["p_test"], threshold),
            "respond_all": float(prevalence - (1 - prevalence) * threshold / (1 - threshold)),
            "respond_none": 0.0,
        })
    pd.DataFrame(dca_rows).to_csv(TABLES / "decision_curve_locked_test.csv", index=False)

    h4_test = full_record["test"].copy()
    cards = h4_test[[
        "week", "probable", "high_burden_week", "future_max_cases_h4", "outbreak_h4", "onset_h4",
        "mfai_last", "adi_last", "traps_inspected_last", "vector_observation_age", "vector_quality_q",
        "reported_non_autochthonous", "origin_coverage", "origin_decisive_coverage", "origin_zero_report_week",
        "origin_quality_q", "context_quality_q", "climate_vector_amplifier",
    ]].copy()
    for name in MODEL_ORDER:
        cards[f"p_{name}"] = fitted[(4, name)]["p_test"]
    primary = "audited_multisource_hgb"
    watch, alert = threshold_map[(4, primary)]
    cards["risk_tier"] = np.select(
        [cards[f"p_{primary}"] >= alert, cards[f"p_{primary}"] >= watch],
        ["red", "yellow"], default="blue",
    )
    cards["evidence_grade"] = np.select(
        [cards["context_quality_q"] >= 0.75, cards["context_quality_q"] >= 0.40],
        ["A", "B"], default="C",
    )
    cards["primary_model"] = primary
    cards["watch_threshold"] = watch
    cards["alert_threshold"] = alert
    evidence_grade_operating_table(cards, f"p_{primary}", watch, alert).to_csv(
        TABLES / "evidence_grade_warning_performance_h4_locked_test.csv", index=False
    )

    burden_performance, burden_predictions = fit_burden_forecasts(frame, specs)
    burden_performance.to_csv(TABLES / "burden_forecast_performance_locked_test.csv", index=False)
    burden_predictions.to_csv(TABLES / "burden_forecasts_locked_test_long.csv", index=False)
    conformal_performance, conformal_intervals = fit_burden_split_conformal_h4(frame, specs, horizon=4)
    conformal_performance.to_csv(
        TABLES / "burden_h4_split_conformal_performance_locked_test.csv", index=False
    )
    conformal_intervals.to_csv(
        TABLES / "burden_h4_split_conformal_intervals_locked_test_long.csv", index=False
    )
    burden_h4 = burden_predictions.loc[
        (burden_predictions["horizon_weeks"] == 4) &
        (burden_predictions["model"] == "audited_multisource_hgb")
    ].drop(columns=["model", "horizon_weeks", "observed_future_max"])
    cards = cards.merge(burden_h4, on="week", how="left", validate="one_to_one")
    cards.to_csv(TABLES / "locked_test_warning_cards.csv", index=False)

    shapley_local, shapley_global, shapley_metadata = monte_carlo_interventional_shapley_h4(
        full_record, specs["audited_multisource_hgb"], specs
    )
    shapley_local.to_csv(
        TABLES / "explainability_h4_mc_interventional_shapley_values_locked_test_long.csv", index=False
    )
    shapley_global.to_csv(
        TABLES / "explainability_h4_mc_interventional_shapley_global_importance.csv", index=False
    )
    (TABLES / "explainability_h4_method.json").write_text(
        json.dumps(shapley_metadata, indent=2), encoding="utf-8"
    )

    episode_rows = []
    for name in ("case_history_hgb", "audited_multisource_hgb"):
        model_watch, model_alert = threshold_map[(4, name)]
        episode_rows.append(episode_warning_metrics(
            weekly, cards, name, model_watch, horizon=4, threshold_level="watch"
        ))
        episode_rows.append(episode_warning_metrics(
            weekly, cards, name, model_alert, horizon=4, threshold_level="alert"
        ))
    pd.DataFrame(episode_rows).to_csv(TABLES / "episode_warning_performance_locked_test.csv", index=False)

    quality_rows = []
    y = cards["outbreak_h4"].astype(int).to_numpy()
    p = cards[f"p_{primary}"].to_numpy()
    pred = p >= alert
    for cutoff in np.arange(0.20, 0.81, 0.10):
        eligible = cards["context_quality_q"].fillna(0).to_numpy() >= cutoff
        yy, pp, aa = y[eligible], p[eligible], pred[eligible]
        if eligible.any():
            precision, sensitivity, _, _ = precision_recall_fscore_support(
                yy, aa, average="binary", zero_division=0
            )
        else:
            precision, sensitivity = float("nan"), float("nan")
        quality_rows.append({
            "context_quality_cutoff": cutoff, "prediction_coverage": float(eligible.mean()),
            "n_eligible": int(eligible.sum()), "event_rate_eligible": float(yy.mean()) if len(yy) else float("nan"),
            "conditional_auroc": float(roc_auc_score(yy, pp)) if len(np.unique(yy)) == 2 else float("nan"),
            "conditional_brier": float(brier_score_loss(yy, pp)) if len(yy) else float("nan"),
            "conditional_ppv": float(precision), "conditional_sensitivity": float(sensitivity),
            "overall_event_catch_if_suppressed": float(((pred & eligible) & (y == 1)).sum() / max(1, (y == 1).sum())),
            "note": "Sensitivity analysis only; the delivered risk tier is not suppressed by context quality.",
        })
    pd.DataFrame(quality_rows).to_csv(TABLES / "context_quality_sensitivity.csv", index=False)

    vector_rows = []
    for index_name in ("mfai", "adi", "deposit_index"):
        for lead in (1, 2, 4, 6, 8):
            target = weekly["probable"].shift(-lead)
            mask = weekly[index_name].notna() & target.notna() & weekly["week"].ge(pd.Timestamp("2017-03-06"))
            result = spearmanr(weekly.loc[mask, index_name], target.loc[mask])
            vector_rows.append({
                "vector_index": index_name, "case_lead_weeks": lead, "n_observed_trap_weeks": int(mask.sum()),
                "spearman_rho": float(result.statistic), "two_sided_p_value": float(result.pvalue),
                "interpretation": "Association at observed trap weeks; not a causal effect or weekly vector state.",
            })
    pd.DataFrame(vector_rows).to_csv(TABLES / "vector_case_lead_association.csv", index=False)

    vector_frame = frame.loc[frame["mfai"].notna()].copy()
    vdev = vector_frame.loc[vector_frame["split"] == "development"]
    vtest = vector_frame.loc[vector_frame["split"] == "locked_test"]
    vector_features = [
        "temp_mean_c", "precipitation_mm", "humidity_pct", "thermal_suitability", "sin52", "cos52",
        "temp_mean_c_lag2", "precipitation_mm_lag2", "humidity_pct_lag2",
    ]
    vector_model = make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestRegressor(n_estimators=500, max_depth=3, min_samples_leaf=5, random_state=7, n_jobs=-1),
    )
    vector_model.fit(vdev[vector_features], np.log1p(vdev["mfai"]))
    vp = vector_model.predict(vtest[vector_features])
    vt = np.log1p(vtest["mfai"].to_numpy())
    pd.DataFrame([{
        "model": "weather_to_adult_trap_random_forest", "n_development": len(vdev), "n_locked_test": len(vtest),
        "mae_log1p_mfai": float(np.mean(np.abs(vt - vp))), "spearman": float(spearmanr(vt, vp).statistic),
        "note": "Adult-trap index is a protocol-specific observation, not latent vector abundance.",
    }]).to_csv(TABLES / "weather_vector_benchmark.csv", index=False)

    specification = {
        "forecast_origin": "end of each Monday-start epidemiological week; finalized event-time values in this retrospective benchmark",
        "high_burden_threshold": "ceiling of the development-period empirical q90 of weekly reported probable cases",
        "case_threshold": float(frame["outbreak_threshold_development_q90"].iloc[0]),
        "horizons_weeks": list(HORIZONS),
        "legacy_target_column_mapping": "outbreak_h{h} equals the future high-burden state target; onset_h{h} is the separate transition target",
        "development": "2017-03-06 through 2019-12-30, with horizon-specific boundary purge",
        "validation": "2020-01-06 through 2020-12-28, with horizon-specific boundary purge; Platt calibration and thresholds only",
        "locked_test_issue_weeks": "2021-01-04 through 2022-10-31; outcome ascertainment extends by the forecast horizon",
        "probability_nesting": "post-calibration monotone rearrangement across 1,2,4,6,8-week horizons",
        "calibration_diagnostic_input": "cross-horizon-adjusted probabilities after Platt calibration",
        "risk_thresholds": "validation-only: watch is the highest threshold with sensitivity >=0.90; alert uses sensitivity >=0.75",
        "context_rule": "separate evidence grade from vector freshness/effort and determinate origin coverage; never suppresses or downgrades risk",
        "sensitivity_analyses": {
            "burden_intervals": "h=4 log1p-scale conformalized quantile-regression intervals calibrated on purged 2020 nonconformity scores",
            "evidence_grade_audit": "full-model operating characteristics within A/B/C evidence strata; never a suppression rule",
            "source_marginal_comparison": "case+weather+vector versus full model with origin-reporting fields",
            "prequential_calibration": "four-weekly rolling Platt update, maximum 104-week lookback, resolved outcomes only",
            "explainability": "Monte Carlo interventional permutation-Shapley; not TreeSHAP or exact SHAP",
        },
        "interpretation": "Temporally locked historical event-time evaluation; no versioned as-of snapshots, so not an operational nowcast.",
    }
    (TABLES / "warning_model_specification.json").write_text(json.dumps(specification, indent=2))

    print(performance.loc[performance["horizon_weeks"] == 4, [
        "model", "n_locked_test", "event_prevalence", "auroc", "auprc",
        "brier_calibrated", "ppv", "sensitivity", "specificity",
    ]].round(4).to_string(index=False))
    print(burden_performance.loc[burden_performance["horizon_weeks"] == 4].round(3).to_string(index=False))
    print("\nH4 split-conformal burden intervals (sensitivity):")
    print(conformal_performance[[
        "model", "conformal_locked_test_coverage_50", "conformal_locked_test_coverage_90",
        "conformal_locked_test_mean_width_50", "conformal_locked_test_mean_width_90",
        "conformal_locked_test_wis_50_90",
    ]].round(3).to_string(index=False))
    print("\nPrequential Platt calibration (deployment simulation):")
    print(prequential_summary[[
        "method", "brier", "calibration_intercept", "calibration_slope",
    ]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
