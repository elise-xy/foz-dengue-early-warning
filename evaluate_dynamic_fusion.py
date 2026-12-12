#!/usr/bin/env python3
"""Evaluate evidence-weighted pooling for four-week dengue warning.

Reads the audited weekly feature CSV from data/processed/ and writes results to
tables/. Run fit_warning_models.py first to produce the baseline predictions
used to check agreement with the main analysis.

Evidence grade and adult-vector observation quality determine the prior
weight. Discounted log losses update the weight only after each four-week
outcome has matured. Pooling settings are selected on purged 2020 validation
weeks and evaluated on the reused 2021–2022 temporal test weeks.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

# Limit BLAS threads to avoid oversubscription.
for _thread_variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_thread_variable] = "1"

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "processed" / "foz_weekly_features_audited.csv"
BASELINE_PROBABILITIES = ROOT / "tables" / "forecast_probabilities_locked_test_long.csv"
TABLES = ROOT / "tables"

HORIZON_WEEKS = 4
NESTING_HORIZONS = (1, 2, 4)
CASE_MODEL = "case_history_hgb"
FULL_MODEL = "audited_multisource_hgb"
EXPERTS = (CASE_MODEL, FULL_MODEL)

# Select pooling settings on validation data with the evidence gate held fixed.
LEARNING_RATE_GRID = (0.25, 0.5, 1.0, 2.0, 4.0)
LOSS_DISCOUNT_GRID = (0.90, 0.95, 0.98, 1.00)
BLOCK_LENGTH_WEEKS = 13
BOOTSTRAP_REPS = 2000
PROBABILITY_EPS = 1e-6

# Grade A favors the full model and grade C caps its prior weight at 0.30.
# Within each grade, vector quality adjusts the prior continuously.
GATE_PARAMETERS = {
    "A": {"base": 0.65, "vector_quality_span": 0.25},  # [0.65, 0.90]
    "B": {"base": 0.35, "vector_quality_span": 0.30},  # [0.35, 0.65]
    "C": {"base": 0.10, "vector_quality_span": 0.20},  # [0.10, 0.30]
}

METHOD_ORDER = (
    "case_only",
    "full_multisource_only",
    "equal_weight_50_50",
    "quality_gate_only",
    "online_exponential_weighting",
    "quality_gated_online_pool",
)


def load_warning_module():
    """Load the frozen base-model definitions without requiring a package install."""
    path = ROOT / "fit_warning_models.py"
    spec = importlib.util.spec_from_file_location("warning_models_for_dynamic_fusion", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load the frozen warning-model definitions")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def clip_probability(values: np.ndarray | pd.Series) -> np.ndarray:
    return np.clip(np.asarray(values, dtype=float), PROBABILITY_EPS, 1.0 - PROBABILITY_EPS)


def logit(value: float) -> float:
    p = float(np.clip(value, PROBABILITY_EPS, 1.0 - PROBABILITY_EPS))
    return float(np.log(p / (1.0 - p)))


def expit(value: float) -> float:
    if value >= 0:
        z = np.exp(-value)
        return float(1.0 / (1.0 + z))
    z = np.exp(value)
    return float(z / (1.0 + z))


def evidence_grade(context_quality: np.ndarray | pd.Series) -> np.ndarray:
    q = np.nan_to_num(np.asarray(context_quality, dtype=float), nan=0.0)
    return np.select([q >= 0.75, q >= 0.40], ["A", "B"], default="C")


def quality_gate_weight(frame: pd.DataFrame) -> np.ndarray:
    """Prespecified prior weight for the external/full expert at each issue."""
    grade = evidence_grade(frame["context_quality_q"])
    vector_q = np.clip(
        np.nan_to_num(frame["vector_quality_q"].to_numpy(dtype=float), nan=0.0), 0.0, 1.0
    )
    weight = np.empty(len(frame), dtype=float)
    for candidate in ("A", "B", "C"):
        mask = grade == candidate
        parameters = GATE_PARAMETERS[candidate]
        weight[mask] = (
            parameters["base"] + parameters["vector_quality_span"] * vector_q[mask]
        )
    if np.any((weight <= 0.0) | (weight >= 1.0)):
        raise RuntimeError("Quality gate must produce strictly interior weights")
    return weight


def fit_base_experts() -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """Recreate frozen validation/test expert probabilities and verify the test copy."""
    warning = load_warning_module()
    frame = pd.read_csv(DATA, parse_dates=["week"]).sort_values("week")
    if not frame["week"].is_unique:
        raise RuntimeError("Feature table must have one row per issue week")
    specs = warning.feature_sets()
    fitted: dict[tuple[int, str], dict] = {}

    for horizon in NESTING_HORIZONS:
        target = f"outbreak_h{horizon}"
        development = warning.horizon_split(frame, "development", horizon, target)
        validation = warning.horizon_split(frame, "validation", horizon, target)
        locked_test = warning.horizon_split(frame, "locked_test", horizon, target)
        y_development = development[target].astype(int).to_numpy()
        y_validation = validation[target].astype(int).to_numpy()
        for name in EXPERTS:
            model = warning.model_for(name)
            model.fit(development[specs[name]], y_development)
            validation_raw = model.predict_proba(validation[specs[name]])[:, 1]
            test_raw = model.predict_proba(locked_test[specs[name]])[:, 1]
            calibrator = warning.PlattCalibrator.fit(y_validation, validation_raw)
            fitted[(horizon, name)] = {
                "validation": validation,
                "locked_test": locked_test,
                "validation_probability": calibrator.predict(validation_raw),
                "locked_test_probability": calibrator.predict(test_raw),
            }

    # Apply the main analysis's cross-horizon adjustment before taking h=4.
    for name in EXPERTS:
        for split in ("validation", "locked_test"):
            parts = []
            for horizon in NESTING_HORIZONS:
                record = fitted[(horizon, name)]
                parts.append(pd.DataFrame({
                    "week": record[split]["week"].to_numpy(),
                    f"h{horizon}": record[f"{split}_probability"],
                }).set_index("week"))
            joined = pd.concat(parts, axis=1).sort_index()
            joined.loc[:, :] = np.maximum.accumulate(joined.to_numpy(dtype=float), axis=1)
            for horizon in NESTING_HORIZONS:
                record = fitted[(horizon, name)]
                record[f"{split}_probability"] = (
                    record[split]["week"].map(joined[f"h{horizon}"]).to_numpy(dtype=float)
                )

    def assemble(split: str) -> pd.DataFrame:
        reference = fitted[(HORIZON_WEEKS, CASE_MODEL)][split].copy()
        columns = [
            "week", f"outbreak_h{HORIZON_WEEKS}", "context_quality_q", "vector_quality_q",
            "vector_observation_age", "traps_inspected_last", "origin_quality_q",
        ]
        result = reference[columns].copy()
        result = result.rename(columns={f"outbreak_h{HORIZON_WEEKS}": "observed_event"})
        result["observed_event"] = result["observed_event"].astype(int)
        for name in EXPERTS:
            record = fitted[(HORIZON_WEEKS, name)]
            if not record[split]["week"].reset_index(drop=True).equals(
                reference["week"].reset_index(drop=True)
            ):
                raise RuntimeError("Expert issue-week lattices do not agree")
            result[f"p_{name}"] = record[f"{split}_probability"]
        result["evidence_grade"] = evidence_grade(result["context_quality_q"])
        result["quality_gate_full_weight"] = quality_gate_weight(result)
        result["outcome_available_week"] = result["week"] + pd.to_timedelta(
            7 * HORIZON_WEEKS, unit="D"
        )
        return result.sort_values("week").reset_index(drop=True)

    validation = assemble("validation")
    locked_test = assemble("locked_test")

    # Check the reproduced probabilities against the saved main-analysis forecasts.
    maximum_difference = float("nan")
    if BASELINE_PROBABILITIES.exists():
        saved = pd.read_csv(BASELINE_PROBABILITIES, parse_dates=["week"])
        saved = saved.loc[
            saved["horizon_weeks"].eq(HORIZON_WEEKS) & saved["model"].isin(EXPERTS),
            ["week", "model", "calibrated_probability"],
        ]
        saved = saved.pivot(index="week", columns="model", values="calibrated_probability")
        differences = []
        for name in EXPERTS:
            expected = locked_test.set_index("week")[f"p_{name}"]
            differences.append(np.abs(expected - saved[name]).to_numpy(dtype=float))
        maximum_difference = float(np.nanmax(np.concatenate(differences)))
        if maximum_difference > 1e-12:
            raise RuntimeError(
                f"Recreated test probabilities differ from frozen outputs by {maximum_difference:.3g}"
            )
    return validation, locked_test, maximum_difference


@dataclass(frozen=True)
class FusionParameters:
    learning_rate: float
    loss_discount: float


def expert_log_losses(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    y = frame["observed_event"].to_numpy(dtype=int)
    p_case = clip_probability(frame[f"p_{CASE_MODEL}"])
    p_full = clip_probability(frame[f"p_{FULL_MODEL}"])
    loss_case = -(y * np.log(p_case) + (1 - y) * np.log(1 - p_case))
    loss_full = -(y * np.log(p_full) + (1 - y) * np.log(1 - p_full))
    return loss_case, loss_full


def discounted_resolved_score(
    archive: pd.DataFrame, issue_week: pd.Timestamp, loss_discount: float
) -> tuple[float, float, pd.DataFrame]:
    """Loss state using only outcomes whose fixed four-week horizon has matured."""
    eligible = archive.loc[archive["outcome_available_week"].le(issue_week)].copy()
    if eligible.empty:
        return 0.0, 0.0, eligible
    age_weeks = (
        (issue_week - eligible["outcome_available_week"]).dt.days.to_numpy(dtype=float) / 7.0
    )
    decay = np.power(loss_discount, age_weeks)
    loss_case, loss_full = expert_log_losses(eligible)
    return float(np.dot(decay, loss_case)), float(np.dot(decay, loss_full)), eligible


def dynamic_predictions(
    issue_frame: pd.DataFrame,
    archive: pd.DataFrame,
    parameters: FusionParameters,
) -> pd.DataFrame:
    """Generate prequential weights for a specified issue set and outcome archive."""
    rows: list[dict] = []
    for record in issue_frame.itertuples(index=False):
        issue_week = pd.Timestamp(record.week)
        score_case, score_full, eligible = discounted_resolved_score(
            archive, issue_week, parameters.loss_discount
        )
        performance_log_odds = -parameters.learning_rate * (score_full - score_case)
        online_weight = expit(performance_log_odds)
        gate_weight = float(record.quality_gate_full_weight)
        combined_weight = expit(logit(gate_weight) + performance_log_odds)
        p_case = float(getattr(record, f"p_{CASE_MODEL}"))
        p_full = float(getattr(record, f"p_{FULL_MODEL}"))
        latest_available = (
            eligible["outcome_available_week"].max() if len(eligible) else pd.NaT
        )
        latest_issue = eligible["week"].max() if len(eligible) else pd.NaT
        rows.append({
            "week": issue_week,
            "observed_event": int(record.observed_event),
            "outcome_available_week": pd.Timestamp(record.outcome_available_week),
            "evidence_grade": str(record.evidence_grade),
            "context_quality_q": float(record.context_quality_q),
            "vector_quality_q": float(record.vector_quality_q),
            "vector_observation_age": float(record.vector_observation_age),
            "traps_inspected_last": float(record.traps_inspected_last),
            "origin_quality_q": float(record.origin_quality_q),
            "p_case_history_hgb": p_case,
            "p_audited_multisource_hgb": p_full,
            "quality_gate_full_weight": gate_weight,
            "online_exponential_full_weight": online_weight,
            "quality_gated_online_full_weight": combined_weight,
            "discounted_log_loss_case": score_case,
            "discounted_log_loss_full": score_full,
            "resolved_outcomes_available_n": int(len(eligible)),
            "resolved_validation_outcomes_n": int(eligible["source_split"].eq("validation").sum()),
            "resolved_locked_test_outcomes_n": int(eligible["source_split"].eq("locked_test").sum()),
            "latest_resolved_issue_week": latest_issue,
            "latest_resolved_outcome_available_week": latest_available,
            "learning_rate_validation_selected": parameters.learning_rate,
            "loss_discount_validation_selected": parameters.loss_discount,
            "p_case_only": p_case,
            "p_full_multisource_only": p_full,
            "p_equal_weight_50_50": 0.5 * (p_case + p_full),
            "p_quality_gate_only": (1.0 - gate_weight) * p_case + gate_weight * p_full,
            "p_online_exponential_weighting": (1.0 - online_weight) * p_case + online_weight * p_full,
            "p_quality_gated_online_pool": (
                (1.0 - combined_weight) * p_case + combined_weight * p_full
            ),
        })
    result = pd.DataFrame(rows)
    resolved = result["latest_resolved_outcome_available_week"].notna()
    if not (
        result.loc[resolved, "latest_resolved_outcome_available_week"]
        <= result.loc[resolved, "week"]
    ).all():
        raise RuntimeError("Online fusion used an outcome before it matured")
    if not np.isfinite(result[[f"p_{name}" for name in METHOD_ORDER]].to_numpy()).all():
        raise RuntimeError("Dynamic fusion generated a non-finite probability")
    return result


def calibration_coefficients(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    if len(np.unique(y)) < 2:
        return float("nan"), float("nan")
    x = np.log(clip_probability(p) / (1.0 - clip_probability(p))).reshape(-1, 1)
    model = LogisticRegression(C=1e6, max_iter=2000, random_state=709)
    model.fit(x, y)
    return float(model.intercept_[0]), float(model.coef_[0, 0])


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    y = np.asarray(y, dtype=int)
    p = clip_probability(p)
    intercept, slope = calibration_coefficients(y, p)
    return {
        "brier": float(brier_score_loss(y, p)),
        "log_score": float(log_loss(y, p, labels=[0, 1])),
        "auroc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan"),
        "auprc": float(average_precision_score(y, p)) if np.any(y == 1) else float("nan"),
        "calibration_intercept": intercept,
        "calibration_slope": slope,
    }


def moving_block_indices(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    starts = np.arange(max(1, n - block + 1))
    selected: list[int] = []
    while len(selected) < n:
        start = int(rng.choice(starts))
        selected.extend(range(start, min(start + block, n)))
    return np.asarray(selected[:n], dtype=int)


def absolute_bootstrap_intervals(
    y: np.ndarray, p: np.ndarray, seed: int
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    draws: dict[str, list[float]] = {name: [] for name in ("brier", "log_score", "auroc", "auprc")}
    for _ in range(BOOTSTRAP_REPS):
        index = moving_block_indices(len(y), BLOCK_LENGTH_WEEKS, rng)
        yy, pp = y[index], p[index]
        draws["brier"].append(float(brier_score_loss(yy, pp)))
        draws["log_score"].append(float(log_loss(yy, pp, labels=[0, 1])))
        if len(np.unique(yy)) == 2:
            draws["auroc"].append(float(roc_auc_score(yy, pp)))
            draws["auprc"].append(float(average_precision_score(yy, pp)))
    result: dict[str, float] = {}
    for name, values in draws.items():
        if values:
            lo, hi = np.quantile(values, [0.025, 0.975])
        else:
            lo = hi = float("nan")
        result[f"{name}_block13_bootstrap_95_lo"] = float(lo)
        result[f"{name}_block13_bootstrap_95_hi"] = float(hi)
    return result


def paired_bootstrap(
    y: np.ndarray,
    primary: np.ndarray,
    comparator: np.ndarray,
    comparator_name: str,
    seed: int,
) -> list[dict]:
    """Block-bootstrap primary-minus-comparator paired metric differences."""
    rng = np.random.default_rng(seed)
    metric_names = ("brier", "log_score", "auroc", "auprc")
    samples: dict[str, list[float]] = {name: [] for name in metric_names}
    for _ in range(BOOTSTRAP_REPS):
        index = moving_block_indices(len(y), BLOCK_LENGTH_WEEKS, rng)
        yy = y[index]
        pp = primary[index]
        pc = comparator[index]
        samples["brier"].append(float(brier_score_loss(yy, pp) - brier_score_loss(yy, pc)))
        samples["log_score"].append(
            float(log_loss(yy, pp, labels=[0, 1]) - log_loss(yy, pc, labels=[0, 1]))
        )
        if len(np.unique(yy)) == 2:
            samples["auroc"].append(float(roc_auc_score(yy, pp) - roc_auc_score(yy, pc)))
            samples["auprc"].append(
                float(average_precision_score(yy, pp) - average_precision_score(yy, pc))
            )
    point_primary = metrics(y, primary)
    point_comparator = metrics(y, comparator)
    rows = []
    for name in metric_names:
        lo, hi = np.quantile(samples[name], [0.025, 0.975])
        rows.append({
            "primary_method": "quality_gated_online_pool",
            "comparator_method": comparator_name,
            "metric": name,
            "point_difference_primary_minus_comparator": float(
                point_primary[name] - point_comparator[name]
            ),
            "block_length_weeks": BLOCK_LENGTH_WEEKS,
            "bootstrap_repetitions": BOOTSTRAP_REPS,
            "bootstrap_95_lo": float(lo),
            "bootstrap_95_hi": float(hi),
            "favours_primary_if": "negative" if name in {"brier", "log_score"} else "positive",
        })
    return rows


def select_validation_parameters(validation: pd.DataFrame) -> tuple[FusionParameters, pd.DataFrame]:
    archive = validation.assign(source_split="validation")
    rows = []
    for learning_rate in LEARNING_RATE_GRID:
        for loss_discount in LOSS_DISCOUNT_GRID:
            parameters = FusionParameters(learning_rate, loss_discount)
            predictions = dynamic_predictions(validation, archive, parameters)
            score = metrics(
                predictions["observed_event"].to_numpy(dtype=int),
                predictions["p_quality_gated_online_pool"].to_numpy(dtype=float),
            )
            rows.append({
                "learning_rate": learning_rate,
                "loss_discount": loss_discount,
                "validation_n": int(len(predictions)),
                "validation_first_issue_week": predictions["week"].min(),
                "validation_last_issue_week": predictions["week"].max(),
                **score,
            })
    selection = pd.DataFrame(rows).sort_values(
        ["log_score", "brier", "learning_rate", "loss_discount"], kind="mergesort"
    ).reset_index(drop=True)
    selection["selection_rank"] = np.arange(1, len(selection) + 1)
    selection["selected"] = selection["selection_rank"].eq(1)
    winner = selection.iloc[0]
    parameters = FusionParameters(float(winner["learning_rate"]), float(winner["loss_discount"]))
    return parameters, selection


def performance_table(predictions: pd.DataFrame) -> pd.DataFrame:
    y = predictions["observed_event"].to_numpy(dtype=int)
    rows = []
    for order, name in enumerate(METHOD_ORDER):
        p = predictions[f"p_{name}"].to_numpy(dtype=float)
        row = {
            "method": name,
            "horizon_weeks": HORIZON_WEEKS,
            "n_locked_test": int(len(y)),
            "event_count": int(y.sum()),
            "event_prevalence": float(y.mean()),
            **metrics(y, p),
            **absolute_bootstrap_intervals(y, p, seed=9400 + 101 * order),
        }
        if name == "case_only":
            weight = np.zeros(len(predictions))
        elif name == "full_multisource_only":
            weight = np.ones(len(predictions))
        elif name == "equal_weight_50_50":
            weight = np.repeat(0.5, len(predictions))
        elif name == "quality_gate_only":
            weight = predictions["quality_gate_full_weight"].to_numpy(dtype=float)
        elif name == "online_exponential_weighting":
            weight = predictions["online_exponential_full_weight"].to_numpy(dtype=float)
        else:
            weight = predictions["quality_gated_online_full_weight"].to_numpy(dtype=float)
        row["mean_full_model_weight"] = float(np.mean(weight))
        for grade in ("A", "B", "C"):
            mask = predictions["evidence_grade"].eq(grade).to_numpy()
            row[f"mean_full_model_weight_grade_{grade}"] = (
                float(np.mean(weight[mask])) if mask.any() else float("nan")
            )
        row["analysis_role"] = "second_round_reviewer_requested_post_hoc_temporal_sensitivity"
        rows.append(row)
    return pd.DataFrame(rows)


def evidence_stratified_table(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name in METHOD_ORDER:
        for grade in ("A", "B", "C", "All"):
            subset = predictions if grade == "All" else predictions.loc[
                predictions["evidence_grade"].eq(grade)
            ]
            y = subset["observed_event"].to_numpy(dtype=int)
            p = subset[f"p_{name}"].to_numpy(dtype=float)
            score = metrics(y, p) if len(subset) else {
                key: float("nan") for key in (
                    "brier", "log_score", "auroc", "auprc",
                    "calibration_intercept", "calibration_slope",
                )
            }
            rows.append({
                "method": name,
                "evidence_grade": grade,
                "n": int(len(subset)),
                "event_count": int(y.sum()) if len(y) else 0,
                "event_prevalence": float(y.mean()) if len(y) else float("nan"),
                **score,
                "analysis_role": "descriptive_post_hoc_evidence_stratified_temporal_sensitivity",
                "caution": "Very small A/B strata; do not interpret as independent validation.",
            })
    return pd.DataFrame(rows)


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    validation, locked_test, reproduction_difference = fit_base_experts()
    parameters, selection = select_validation_parameters(validation)

    validation_archive = validation.assign(source_split="validation")
    locked_archive = locked_test.assign(source_split="locked_test")
    combined_archive = pd.concat([validation_archive, locked_archive], ignore_index=True).sort_values("week")
    trajectory = dynamic_predictions(locked_test, combined_archive, parameters)

    # Check that weight updates respect the four-week outcome delay.
    resolved = trajectory["latest_resolved_outcome_available_week"].notna()
    causal_audit_passed = bool((
        trajectory.loc[resolved, "latest_resolved_outcome_available_week"]
        <= trajectory.loc[resolved, "week"]
    ).all())
    first_test_updates = int(trajectory.iloc[0]["resolved_locked_test_outcomes_n"])
    if not causal_audit_passed or first_test_updates != 0:
        raise RuntimeError("Resolved-outcome audit failed at locked-test entry")

    performance = performance_table(trajectory)
    evidence = evidence_stratified_table(trajectory)
    y = trajectory["observed_event"].to_numpy(dtype=int)
    primary = trajectory["p_quality_gated_online_pool"].to_numpy(dtype=float)
    difference_rows: list[dict] = []
    for order, comparator in enumerate(
        ("case_only", "full_multisource_only", "equal_weight_50_50", "quality_gate_only", "online_exponential_weighting")
    ):
        difference_rows.extend(paired_bootstrap(
            y,
            primary,
            trajectory[f"p_{comparator}"].to_numpy(dtype=float),
            comparator,
            seed=11600 + 211 * order,
        ))
    differences = pd.DataFrame(difference_rows)

    selection.to_csv(TABLES / "dynamic_fusion_validation_selection.csv", index=False)
    trajectory.to_csv(TABLES / "dynamic_fusion_weight_trajectory_locked_test.csv", index=False)
    performance.to_csv(TABLES / "dynamic_fusion_performance_locked_test.csv", index=False)
    differences.to_csv(TABLES / "dynamic_fusion_paired_difference_block13.csv", index=False)
    evidence.to_csv(TABLES / "dynamic_fusion_evidence_stratified_locked_test.csv", index=False)

    specification = {
        "analysis": "evidence-quality-gated online exponential-loss expert pooling",
        "analysis_role": "second-round reviewer-requested post-hoc temporal sensitivity",
        "terminology_boundary": "This is deterministic exponential weighting with a quality gate, not posterior Bayesian model averaging.",
        "horizon_weeks": HORIZON_WEEKS,
        "estimand": "future four-week high-burden state, identical to the primary analysis",
        "experts": {
            CASE_MODEL: "case history plus deterministic seasonality",
            FULL_MODEL: "case history, deterministic seasonality, weather, vector, and origin-reporting fields",
        },
        "base_model_training": "unchanged fixed HGB hyperparameters; development split only",
        "base_probability_calibration": "horizon-specific Platt maps fit on purged 2020 validation outcomes, followed by monotone cross-horizon nesting",
        "fusion_input_probabilities": "cross-horizon-adjusted four-week probabilities of the two base models",
        "fusion_selection_split": "purged 2020 validation issue weeks only",
        "fusion_selection_objective": "minimum validation mean Bernoulli log score; ties ordered by Brier, learning rate, then loss discount",
        "fusion_selection_caution": "The same validation split estimates the frozen Platt maps and selects two fusion hyperparameters; its score is therefore a tuning diagnostic, not an unbiased performance estimate. The 2021-2022 period supplies a post-hoc temporal comparison but had already been examined for the primary analysis and is not a new independent locked confirmation.",
        "learning_rate_grid": list(LEARNING_RATE_GRID),
        "loss_discount_grid": list(LOSS_DISCOUNT_GRID),
        "selected_learning_rate": parameters.learning_rate,
        "selected_loss_discount": parameters.loss_discount,
        "quality_gate": {
            "grade_definition": "A if context_quality_q >= 0.75; B if >= 0.40; otherwise C",
            "vector_quality_definition": "existing score combining observation age (freshness) and trap effort; clipped to [0,1]",
            "parameters_recorded_before_this_sensitivity_was_computed": GATE_PARAMETERS,
            "formula": "pi_full(t)=grade_base + grade_vector_quality_span * vector_quality_q(t)",
            "guarantees": "A prior full-model weight in [0.65,0.90]; B in [0.35,0.65]; C in [0.10,0.30]",
            "final_weight_note": "The grade-specific range constrains the prior; mature-outcome performance evidence can subsequently move the final combined weight beyond that prior range.",
        },
        "online_update": {
            "loss": "Bernoulli logarithmic score for each expert",
            "discounted_score": "S_m(t)=sum_{j: issue_j+4weeks<=t} rho^((t-(issue_j+4weeks))/1week) * loss_m(j)",
            "online_exponential_weight": "logit(w_full)= -eta * (S_full-S_case)",
            "quality_gated_online_weight": "logit(w_full)=logit(pi_full(t)) - eta * (S_full-S_case)",
            "outcome_maturity_rule": "only outcomes with issue_week + horizon <= current issue week enter the weight",
        },
        "reused_temporal_test": {
            "period": "2021-01-04 through 2022-10-31 issue weeks",
            "used_for_tuning": False,
            "first_issue_locked_test_outcomes_available_to_updater": first_test_updates,
            "causal_outcome_maturity_audit_passed": causal_audit_passed,
        },
        "uncertainty": {
            "method": "paired moving-block bootstrap for metric differences and moving-block bootstrap for absolute metrics",
            "block_length_weeks": BLOCK_LENGTH_WEEKS,
            "repetitions": BOOTSTRAP_REPS,
            "random_seeds_fixed": True,
        },
        "input_sha256": sha256(DATA),
        "recreated_locked_probability_max_abs_difference": reproduction_difference,
        "interpretation_boundary": "Second-round reviewer-requested post-hoc analysis of a reused temporal test period; not a new independent confirmation, an as-of operational nowcast, Bayesian posterior inference, or evidence of causality.",
    }
    (TABLES / "dynamic_fusion_method_specification.json").write_text(
        json.dumps(specification, indent=2), encoding="utf-8"
    )

    print("Selected validation-only fusion parameters:")
    print(selection.head(5).round(5).to_string(index=False))
    print("\nLocked-test dynamic-fusion performance:")
    print(performance[[
        "method", "brier", "log_score", "auroc", "auprc", "calibration_intercept",
        "calibration_slope", "mean_full_model_weight",
    ]].round(5).to_string(index=False))
    print(f"\nCausal maturity audit passed: {causal_audit_passed}")


if __name__ == "__main__":
    main()
