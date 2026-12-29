# junyueli-ds-project

Predicting late delivery legs so dispatchers can reassign work or notify customers before a committed delivery window is missed.

**Question:** will a delivery leg that is currently in progress arrive within the customer-committed time window?

**Final test result (week 7, sealed test set scored once):** the capped values are treated as a pipeline artifact, and **outside that cap cluster no model has real skill** (tuned model: test PR-AUC 0.070 vs 5.3% base rate, ROC-AUC 0.50; hyperparameter tuning gain +0.018, CI includes 0). Only if the caps turned out to be valid does the week 4 gradient-boosting model reach test PR-AUC 0.777 / F1 0.796 (validation 0.775). Timestamps and vehicle IDs are not available (fixed constraint). See [docs/week7/final_test_scorecard.md](docs/week7/final_test_scorecard.md).

## Progress

| Week | Deliverable | Link |
|---|---|---|
| 1 | Problem statement: target, decision context, success criteria, assumptions | [docs/problem_statement.md](docs/problem_statement.md) |
| 1 | Data source inventory: sources, join keys, coverage gaps, quality concerns | [docs/data_source_inventory.md](docs/data_source_inventory.md) |
| 1 | Framing critique: load-bearing vs revisable assumptions | [docs/framing_critique.md](docs/framing_critique.md) |
| 1 | Follow-up: class imbalance and temporal-ordering proxy | [docs/week1_followup.md](docs/week1_followup.md) |
| 2 | Label construction & class balance audit | [docs/week2/label_audit_report.md](docs/week2/label_audit_report.md) · [scripts/build_labels.py](scripts/build_labels.py) |
| 2 | EDA & anomaly detection | [notebooks/02_eda_anomaly_detection.ipynb](notebooks/02_eda_anomaly_detection.ipynb) |
| 2 | Naive baselines & scorecard | [docs/week2/baseline_scorecard.md](docs/week2/baseline_scorecard.md) · [scripts/baselines.py](scripts/baselines.py) |
| 3 | Feature candidates & leakage audit | [docs/week3/feature_leakage_audit.md](docs/week3/feature_leakage_audit.md) · [per-column table](docs/week3/feature_leakage_table.csv) · [scripts/leakage_audit.py](scripts/leakage_audit.py) |
| 3 | Feature engineering pipeline (v1.1.0) | [docs/week3/feature_pipeline.md](docs/week3/feature_pipeline.md) · [scripts/build_features.py](scripts/build_features.py) · [scripts/features.py](scripts/features.py) · [tests/](tests/test_features.py) |
| 3 | Feature importance & redundancy | [docs/week3/feature_selection.md](docs/week3/feature_selection.md) · [scripts/feature_importance.py](scripts/feature_importance.py) · [chart](docs/week3/figures/permutation_importance_main.png) |
| 4 | Model families & train/val/test split design | [docs/week4/model_and_split_design.md](docs/week4/model_and_split_design.md) · [scripts/make_splits.py](scripts/make_splits.py) |
| 4 | First model training & debugging (experiment log, 6 model artifacts) | [docs/week4/training_log.md](docs/week4/training_log.md) · [scripts/train_models.py](scripts/train_models.py) · [models/](models/model_registry.json) |
| 4 | Validation comparison & model selection (**selected: gradient boosting**) | [docs/week4/model_selection_memo.md](docs/week4/model_selection_memo.md) · [scripts/compare_models.py](scripts/compare_models.py) · [comparison table](docs/week4/model_comparison.csv) |
| 5 | Temporal patterns & lag-feature design | [docs/week5/temporal_feature_spec.md](docs/week5/temporal_feature_spec.md) · [scripts/temporal_features.py](scripts/temporal_features.py) · [tests](tests/test_temporal_features.py) |
| 5 | Walk-forward CV, retraining & shift stress tests | [docs/week5/walk_forward_results.md](docs/week5/walk_forward_results.md) · [scripts/walk_forward_cv.py](scripts/walk_forward_cv.py) · [tests](tests/test_walk_forward.py) |
| 5 | Temporal leakage post-mortem & metric revision | [docs/week5/leakage_postmortem.md](docs/week5/leakage_postmortem.md) · [walk-forward results](docs/week5/walk_forward_cv_results.csv) |
| 6 | External data scoping & join feasibility | [docs/week6/external_data_scoping.md](docs/week6/external_data_scoping.md) · [join-key map](docs/week6/figures/join_key_map.png) |
| 6 | Weather feature integration & retraining (before/after) | [docs/week6/weather_feature_experiment.md](docs/week6/weather_feature_experiment.md) · [experiment log](docs/week6/experiment_log.csv) · `python scripts/retrain_weather.py` |
| 6 | Signal value attribution & integration trade-off | [docs/week6/signal_value_report.md](docs/week6/signal_value_report.md) · `python scripts/signal_value.py` |
| 7 | Hyperparameter search space & compute budget plan | [docs/week7/tuning_plan.md](docs/week7/tuning_plan.md) · [search_space.json](docs/week7/search_space.json) · `python scripts/tuning_budget.py` |
| 7 | Tuning run, regularisation & learning curves | [docs/week7/tuning_report.md](docs/week7/tuning_report.md) · [tuning log](docs/week7/tuning_trials.csv) · `python scripts/tune_model.py` |
| 7 | **Final test evaluation** (single use) & overfitting risk assessment | [docs/week7/final_test_scorecard.md](docs/week7/final_test_scorecard.md) · [declaration](docs/week7/test_evaluation_declaration.json) · `python scripts/final_test_eval.py` |
| 8 | Uncertainty quantification method selection | [docs/week8/uq_method_selection.md](docs/week8/uq_method_selection.md) · `python scripts/uq_diagnostics.py` |
| 8 | Calibrated model, prediction sets & coverage | [docs/week8/calibration_report.md](docs/week8/calibration_report.md) · `python scripts/calibrate_model.py` · inference: `python scripts/predict.py --input legs.csv --output pred.csv` |
| 8 | Dispatcher confidence display: spec, mockup, usability risks & guardrails | [docs/week8/dispatcher_display_spec.md](docs/week8/dispatcher_display_spec.md) · [mockup](docs/week8/mockup/dispatcher_board.png) · `python scripts/build_dispatcher_mockup.py` |
| 9 | Slice-based failure-mode mapping | [docs/week9/slice_failure_modes.md](docs/week9/slice_failure_modes.md) · [slice table](docs/week9/slice_metrics.csv) · `python scripts/slice_analysis.py` |
| 9 | Robustness: temporal & distribution shift, input sensitivity | [docs/week9/robustness_report.md](docs/week9/robustness_report.md) · `python scripts/robustness.py` |
| 9 | Fairness audit by zone & disparity risk register | [docs/week9/fairness_audit_memo.md](docs/week9/fairness_audit_memo.md) · [risk register](docs/week9/risk_register.md) · `python scripts/fairness_audit.py` |

## Structure

- `docs/` – written deliverables
- `scripts/` – reproducible Python scripts
- `notebooks/` – Jupyter notebooks
- `tests/` – pytest tests for the feature pipeline
- `models/` – fitted model pipelines (joblib) + `model_registry.json`
- `data/` – local dataset (**not tracked in git**)

## Setup

Python 3.13; package versions are pinned in `requirements.txt`.

```bash
pip install -r requirements.txt
```

Place `delivery_leg_telemetry_train.csv` in a local `data/` folder, then run:

```bash
python scripts/profile_train.py        # week 1 data profiling
python scripts/build_labels.py         # week 2 label + segment audit
python scripts/baselines.py            # week 2 baseline scorecard
python scripts/leakage_audit.py        # week 3 leakage audit
python scripts/build_features.py       # week 3 feature pipeline (one command) -> data/processed/
python scripts/feature_importance.py   # week 3 importance & redundancy (~10 min)
python scripts/make_splits.py          # week 4 60/20/20 split -> data/processed/splits_v1.csv
python scripts/train_models.py         # week 4 training + debugging (~2 min) -> models/, docs/week4/
python scripts/compare_models.py       # week 4 validation comparison & selection (~2 min)
python scripts/temporal_patterns.py    # week 5 temporal patterns in the current data
python scripts/temporal_alignment_diagram.py  # week 5 alignment diagram
python scripts/walk_forward_cv.py      # week 5 walk-forward CV + stress tests (~1 min)
python -m pytest tests -q              # tests
```

The holdout file is the test set (week 4 design). Only `make_splits.py` touches it, and only to count rows; it is scored once, for the final model.
