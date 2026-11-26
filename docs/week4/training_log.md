# First Full Model Training & Iterative Debugging

**Author:** Junyue Li
**Stage:** Week 4 · Task 2
**Reproduce:** `python scripts/make_splits.py` then `python scripts/train_models.py` (about 2 minutes)
**Data:** train split (1,800 legs) for fitting and tuning; validation split (600 legs) for scoring. **The test set (holdout) was not touched.**

| Output | Contents |
|---|---|
| `models/*.joblib` (6 files) + `models/model_registry.json` | Fitted end-to-end pipelines (preprocessing + model) for each family × variant, with hyperparameters, feature list, CV and validation scores, training data description and SHA-256 hash |
| `docs/week4/experiment_log.csv` | **53 experiments**: every configuration tried, with train PR-AUC, CV PR-AUC ± SD, fit time, convergence warnings, iterations used and a note |
| `docs/week4/validation_scores.csv` | The best configuration per family × variant, scored on the validation split (all legs and non-extreme legs) |
| `docs/week4/figures/` | Learning curves, gradient-boosting iteration curve, forest depth vs over-fitting, logistic-regression convergence |

---

## 1. Summary

- **All three model types beat the week 2 rule on validation F1.** Random forest scored **0.806** and gradient boosting **0.792**, against the rule's 0.751. Logistic regression scored 0.672.
- **The four debugging experiments each changed the final setup:**
  - **D1:** logistic regression didn't converge until the features were standardised.
  - **D2:** deeper random forests memorised the training data (train 1.00 vs CV 0.83).
  - **D3:** gradient boosting over-fitted badly without early stopping; validation loss tripled after iteration 30.
  - **D4, the most important:** my first "cap-free" version (capped values replaced with missing) **did not remove the signal**. "Missing" simply became a new marker for the caps.
- **When the extreme rows are genuinely removed (variant C), no model finds real signal.** Validation PR-AUC was 0.05–0.07 against a 0.053 base rate. On the current features, almost all predictive power comes from the capped / hour-23 cluster. This is the key open question for task 3 and for Carlos.

## 2. What was trained

| | Logistic regression | Random forest | Gradient boosting (`HistGradientBoostingClassifier`) |
|---|---|---|---|
| Features | Reduced 11 + `hour_sin`, `hour_cos` | Reduced 11 | Reduced 11 |
| Preprocessing | median impute, **standardise**, one-hot, vehicle-class aggregates | median impute, one-hot, vehicle-class aggregates | **no numeric imputation** (native NaN handling), one-hot, vehicle-class aggregates |
| Class imbalance | `class_weight="balanced"` | `class_weight="balanced"` | `class_weight="balanced"` |
| Grid searched | `C` ∈ {0.01, 0.1, 1, 10} | `max_depth` ∈ {4, 6, 8, None} × `min_samples_leaf` ∈ {5, 20, 50}; 300 trees | `learning_rate` ∈ {0.03, 0.1} × `max_depth` ∈ {3, 5}; up to 500 iterations with **early stopping** (15% internal split, patience 20) |
| Tuning | 5-fold stratified CV inside the 1,800 training legs; select on mean CV PR-AUC (late class); preprocessing fit inside each fold | same | same |

**Variants**

| Variant | Training legs | Validation legs | Question it answers |
|---|---|---|---|
| **A: reduced** | 1,800 (311 late) | 600 (104 late) | Best achievable score if the caps are real |
| **C: extreme rows excluded** | 1,481 (74 late) | 495 (26 late) | Can anything be predicted **without** the capped / hour-23 cluster? |

Variant C was originally designed as "cap values set to missing". Debug experiment D4 (§3.4) showed that version still leaks, so it was replaced by excluding the rows. The design doc's §2 has been updated accordingly.

## 3. Debugging

### 3.1 D1 · Logistic regression did not converge

![LR convergence](figures/lr_convergence.png)

| Run | Iterations used | Converged? | CV PR-AUC |
|---|---|---|---|
| unscaled, `max_iter=100` (sklearn default) | 100 (limit) | **No**, `ConvergenceWarning` | 0.801 |
| unscaled, `max_iter=1000` | 1000 (limit) | **No** | 0.804 |
| **standardised**, `max_iter=100` | **58** | **Yes** | **0.806** |

**Cause.** Features have very different scales: distance up to 420, window up to 480, binary flags 0/1, and the class-ratio aggregates around 1. The solver takes tiny steps along the large-scale directions. Raising `max_iter` tenfold didn't fix it.
**Fix.** `StandardScaler` (fit inside each fold) for the logistic regression only. Trees don't need it. With scaling, no grid configuration produced a convergence warning.

### 3.2 D2 · Random forest over-fitting with depth

![RF depth](figures/rf_depth_overfitting.png)

| `max_depth` (leaf = 1) | 2 | 4 | 6 | 8 | 12 | None |
|---|---|---|---|---|---|---|
| Train PR-AUC | 0.815 | 0.864 | 0.932 | 0.974 | 0.998 | **1.000** |
| CV PR-AUC | 0.805 | 0.826 | **0.834** | 0.832 | 0.831 | 0.830 |
| Gap | 0.010 | 0.038 | 0.098 | 0.142 | 0.166 | **0.170** |

Past depth 6, the forest only gets better at memorising: train PR-AUC goes to 1.0 and CV PR-AUC doesn't move.
**Fix.** The grid adds `min_samples_leaf`. The selected `max_depth=8, min_samples_leaf=5` keeps the CV score (0.832) with a smaller gap than unlimited depth. The remaining gap (train 0.936 vs CV 0.832) is typical of forests; what matters is that CV doesn't fall as depth grows.

### 3.3 D3 · Gradient boosting without early stopping

![HGB iteration curve](figures/hgb_iteration_curve.png)

With `learning_rate=0.1, max_depth=5` and 500 iterations, **internal validation log-loss bottoms out at iteration 30 (0.354) and then climbs to 1.08 by iteration 500**, while training loss heads to 0. That's classic over-fitting.
**Fix.** Early stopping (patience 20) in every grid configuration, plus a slower learning rate in the grid. The selected model (`learning_rate=0.03, max_depth=5`) stopped at **121 iterations**.

### 3.4 D4 · "Cap → missing" does not neutralise the caps

My first cap-free variant replaced the five capped values with missing values. CV PR-AUC hardly moved (random forest 0.826, gradient boosting 0.825, against 0.832 / 0.836 with the caps). I checked why:

| Number of core values missing after replacement | 0 | 1 | 2 | 3+ |
|---|---|---|---|---|
| Late rate (train split) | 4.7% | 12.4% | 55.3% | **91.3%** |

Genuine missing values are rare and uninformative (week 2), so after replacement **"missing" means "was capped"**. The trees learn it through median-imputed values sitting exactly at the median, the `miss__early_speed` indicator, or gradient boosting's native NaN branch.
**Fix.** Variant C now **excludes** the extreme rows from training and validation. Lesson: removing or masking a value doesn't remove the information if the masking itself is a pattern.

## 4. Training curves

![Learning curves](figures/learning_curves.png)

- **Logistic regression:** train and CV converge at about 0.81. **High bias**: more data won't help, and it needs richer features.
- **Random forest and gradient boosting:** a persistent train–CV gap (about 0.10), with CV still rising slowly at 1,440 legs. **Some variance**, so more data would help a little. Regularisation is already as strong as possible without losing CV score (D2, D3).
- CV bands are wide (±0.05) because each fold has only about 60 late legs.

## 5. Results: best configuration per family

**Variant A: all legs** (validation n = 600, 104 late; F1 / precision / recall at threshold 0.5)

| Model | Best hyperparameters | CV PR-AUC | Train PR-AUC (refit) | **Val PR-AUC** | Val precision | Val recall | **Val F1** | Val F1, non-extreme legs |
|---|---|---|---|---|---|---|---|---|
| Logistic regression | C = 0.1 | 0.814 | 0.818 | 0.735 | 0.591 | 0.779 | 0.672 | 0.107 |
| Random forest | depth 8, leaf 5 | 0.832 | 0.931 | **0.776** | **0.859** | 0.760 | **0.806** | 0.114 |
| Gradient boosting | lr 0.03, depth 5 (121 iters) | **0.836** | 0.925 | 0.775 | 0.816 | 0.769 | 0.792 | 0.103 |
| *B3 rule (week 2, CV)* | — | — | — | — | *0.745* | *0.759* | *0.751* | *0* |

**Variant C: extreme rows excluded** (validation n = 495, 26 late, **base rate 0.053**)

| Model | Best hyperparameters | CV PR-AUC | Train PR-AUC (refit) | **Val PR-AUC** | Val F1 |
|---|---|---|---|---|---|
| Logistic regression | C = 0.01 | 0.097 | 0.162 | 0.072 | 0.090 |
| Random forest | depth 6, leaf 5 | 0.144 | 0.751 | 0.064 | 0.082 |
| Gradient boosting | lr 0.1, depth 5 (20 iters) | 0.114 | 0.726 | 0.048 | 0.041 |

**Reading the results**
1. **Validation is below CV** for every model in variant A (about 0.78 vs 0.83). With only 104 late legs, a 0.05 difference is within the noise. Task 3 will add bootstrap CIs before any model is chosen.
2. **In variant C, the models are at or near the base rate.** Trees still over-fit (train 0.73–0.75 vs val 0.05–0.06): they memorise 74 positives they can't generalise from. Within CV, the forest's 0.14 was the best non-extreme number, but it didn't hold up on validation.
3. **This revises a week 3 result.** Week 3 estimated F1 0.20 on non-extreme legs from out-of-fold predictions. On an independent validation split, the best non-extreme F1 is **0.11**, about the same as the week 2 rule (0.12). The week 3 number was optimistic, most likely because 25 late legs per fold are too few for a stable estimate.

## 6. Artifacts

| File | Family | Variant | Trained on | Size |
|---|---|---|---|---|
| `models/logreg__A_reduced.joblib` | Logistic regression | A | 1,800 legs | 3 KB |
| `models/random_forest__A_reduced.joblib` | Random forest | A | 1,800 legs | 613 KB |
| `models/grad_boosting__A_reduced.joblib` | Gradient boosting | A | 1,800 legs | 74 KB |
| `models/logreg__C_extreme_excluded.joblib` | Logistic regression | C | 1,481 legs | 3 KB |
| `models/random_forest__C_extreme_excluded.joblib` | Random forest | C | 1,481 legs | 317 KB |
| `models/grad_boosting__C_extreme_excluded.joblib` | Gradient boosting | C | 1,481 legs | 22 KB |

Each file is a full sklearn `Pipeline` (preprocessing + model). Load it with `joblib.load(path)` and call `.predict_proba(features)` on the row-wise output of `build_features()`, selecting the columns listed in `model_registry.json`. Hyperparameters, scores and SHA-256 hashes are in `models/model_registry.json`.

## 7. Next (task 3)

- Compare the variant A models on validation with **bootstrap 95% CIs**, set each one's threshold for precision ≥ 0.50, and select one model by the rule in the design doc.
- Report variant C alongside, as the honest "if the caps are artifacts" number. Today that number says **the features can't predict lateness outside the cap cluster**.
- Message Carlos with this result, since it makes the cap question decisive.
