# Dengue early warning in Foz do Iguaçu

This repository contains the analysis code for *Beyond case history: incremental value of multisource surveillance for four-week dengue high-burden probabilistic warning in Foz do Iguaçu, Brazil*.

The study evaluates whether adding weather, adult mosquito surveillance and case-origin information improves probabilistic warnings of high dengue burden. The analysis also covers changepoint features, alternative outcomes, dynamic model fusion and predictor lags.

## Setup

Create and activate a Python 3.12 virtual environment. From the repository root, install the four analysis dependencies at the versions used in the study.

```bash
python -m pip install -r requirements.txt
```

## Required study inputs

Obtain the two processed weekly study files separately and place them in `data/processed/`.

| File | Contents |
| --- | --- |
| `foz_weekly_multisource_audited.csv` | Weekly surveillance series, including reported cases, weather, adult mosquito observations and effort, and case-origin records aggregated by week. |
| `foz_weekly_features_audited.csv` | Model-ready weekly features and outcome labels, including prespecified lags, evidence-quality fields and temporal split assignments. |

Use the study versions of both files. The scripts expect one record per epidemiological week with a `week` column, and the full surveillance series must have a regular seven-day interval. The repository distributes the analysis scripts and instructions. Refer to the manuscript's Data Availability statement for further information about the study inputs.

## Run the analyses

From the repository root, run the scripts in this order.

```bash
python fit_warning_models.py
python analyze_changepoint_features.py
python compare_warning_targets.py
python evaluate_dynamic_fusion.py
python analyze_lag_sensitivity.py
```

The first script produces the baseline forecasts used to check agreement across analyses. The changepoint script produces `tables/changepoint_features_weekly.csv`, which the target comparison reads.

## Main outputs

The scripts create `tables/` for CSV results and JSON method specifications.

| Script | Main results |
| --- | --- |
| [`fit_warning_models.py`](fit_warning_models.py) | High-burden warning performance, case-count forecasts, calibration, and weekly warning records. Start with `warning_model_performance_locked_test.csv` and `locked_test_warning_cards.csv`. |
| [`analyze_changepoint_features.py`](analyze_changepoint_features.py) | Week-level changepoint features and model comparisons in `changepoint_model_performance_locked_test.csv`. |
| [`compare_warning_targets.py`](compare_warning_targets.py) | Alternative target definitions, feasibility checks and model results in `alternative_target_performance_temporal_test.csv`. |
| [`evaluate_dynamic_fusion.py`](evaluate_dynamic_fusion.py) | Time-varying model weights and four-week fusion performance in `dynamic_fusion_performance_locked_test.csv`. |
| [`analyze_lag_sensitivity.py`](analyze_lag_sensitivity.py) | Development-period lag associations, validation-based lag selection and test performance in `lag_selected_locked_test_performance.csv`. |
