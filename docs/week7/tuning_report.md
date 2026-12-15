# Hyperparameter Tuning Run & Regularisation

**Author:** Junyue Li
**Stage:** Week 7 · Task 2
**Run:** `python scripts/tune_model.py` (~9 min on 2 cores) · redraw figures only: `python scripts/tune_model.py --figures-only`
**Plan followed:** `docs/week7/tuning_plan.md`, including amendment A1, which was added before the run.

**Outputs:**
- **Tuning log:** `docs/week7/tuning_trials.csv` (122 trials) and `tuning_trial_folds.csv` (1,830 fold scores)
- **Re-scoring:** `tuning_rescoring.csv`
- **Validation check:** `tuning_validation.csv`
- **Selection:** `selected_hyperparameters.json`
- **Learning curves:** `learning_curves.csv` and `figures/learning_curves.png`

---

## 1. Result

| Track | Selected configuration | Why |
|---|---|---|
| **A, non-extreme legs (decides)** | **Trial 23**: a strongly regularised config (below) | Passed the "better" rule. On 50 fresh CV folds, PR-AUC rose from **0.089 to 0.132**, a paired gain of **+0.044 (95% CI +0.027, +0.061)**, above the 0.017 noise floor. The overfitting gap fell from **0.367 to 0.297 (−19%)**. Validation sanity check passed: +0.029 (CI −0.020, +0.099). |
| B, all legs (only if caps valid) | **Baseline kept** (week 4 config) | All 61 configs land within 0.816–0.835 CV PR-AUC, a spread equal to the noise floor. The best re-scored gain was +0.004 (CI −0.000, +0.007), below the 0.005 floor. Regularised configs cut the gap by up to 25% at equal CV, short of the 50% the A1 rule needs. |

**Honest reading:** tuning found a real improvement on the realistic track, but from a very low starting point.
- **Weak overall.** The tuned model's non-extreme PR-AUC of 0.13 is only about 2.5× the 5% base rate.
- **No better at ranking on validation.** ROC-AUC on the 26 non-extreme late validation legs is ≈ 0.44 for *both* models.
- **No usable alert threshold yet.** No threshold reaches the 0.50 precision floor, so this is not a usable alerting model either.

Outside the cap cluster, the model still has no meaningful skill. Tuning makes it less bad, not useful.

## 2. What was run

| Stage | What | Size |
|---|---|---|
| 1. Random search | Baseline + 60 configs sampled from the 10-dimension space (`ParameterSampler`, seed 42); the same 61 configs in both tracks | 5-fold × 3-repeat stratified CV on the **train split**, with train **and** CV PR-AUC logged per fold → 1,830 fits |
| 2. Re-scoring | Per track: top 5 by CV, plus up to 3 "regularised equivalents" (within the noise floor of the best, smallest gap), plus the other track's top 2. All compared with the baseline on **new seeds** | 5-fold × 10 repeats, paired → ~1,000 fits |
| 3. Validation | Selected config vs baseline, fit on train and scored **once** on the validation split; threshold re-chosen on train out-of-fold predictions | paired bootstrap, 2,000 resamples |
| Learning curves | Baseline vs selected config (Track B: vs its most regularised candidate), 30–100% of training rows | 5-fold × 2 repeats per size |

The **test split was not used**.

**Compute:** about 9 minutes wall-clock on 2 cores (≈ 18 CPU-minutes). That's at the low end of the planned 16–32 CPU-minutes and well inside the 45-minute budget. Stage 1 fit time was 89 s for Track A and 188 s for Track B.

## 3. Selected hyperparameters (Track A)

| Hyperparameter | Baseline (week 4) | **Selected (trial 23)** | Effect |
|---|---|---|---|
| `learning_rate` | 0.03 | **0.017** | smaller steps |
| `max_depth` | 5 | **4** | shallower trees |
| `max_leaf_nodes` | 31 | **7** | much smaller trees (main capacity cut) |
| `min_samples_leaf` | 20 | **29** | larger leaves |
| `l2_regularization` | 0 | **1.99** | shrinks leaf values |
| `max_features` | 1.0 | **0.43** | each split sees ~43% of features |
| `class_weight` | balanced | **None** | no up-weighting of the 74 late legs |
| `n_iter_no_change` | 20 | **50** | more patience: 67 iterations instead of 20 |
| `validation_fraction` | 0.15 | **0.20** | steadier early-stopping signal |
| Feature set | v1.1.0 (11) | **v1.2.0 (18, + weather crosses)** | |

**Why this config overfits less and scores better:**
- **Smaller, shrunk, feature-subsampled trees with a slower rate** give each boosting step less capacity, which reduces overfitting.
- **More patience in early stopping.** With the baseline, early stopping ended after the minimum 20 iterations, before the model had learned anything stable (tuning plan, Fact 3). The tuned model trains for 67 small steps instead.

**Two choices that differ from earlier weeks:**
- **The weather crosses come back.** Under the baseline settings they added nothing (week 6). Under heavy regularisation, the v1.2.0 trials averaged +0.008 CV PR-AUC over v1.1.0 in Track A. That's within noise per trial, but the winning config uses them.
- **`class_weight=None`.** Without up-weighting, the predicted probabilities stay close to the 5% base rate, which helps PR-AUC (a ranking metric). The consequence is that the default 0.5 threshold flags nothing. Any operating threshold would have to be set separately.

## 4. Learning curves: reduced overfitting

![Learning curves](figures/learning_curves.png)

The gap between the dashed (train) and solid (CV) lines is the overfitting.

| Track, at full training size | Train PR-AUC | CV PR-AUC | **Gap** |
|---|---|---|---|
| A, baseline | 0.487 | 0.075 | 0.41 |
| **A, selected (trial 23)** | **0.429** | **0.102** | **0.33** |
| B, baseline | 0.942 | 0.829 | 0.113 |
| B, most regularised candidate (trial 36, not selected) | 0.908 | 0.827 | 0.081 |

- **Track A:** the tuned config lowers the train score *and* raises the CV score, so the gap narrows from both sides. The curves are noisy (±0.03–0.06 between folds), and a large gap remains: with 74 late legs, any boosted model can memorise more than it can generalise.
- **Track B:** regularisation closes about a quarter of the gap at no CV cost. Under the pre-set rule, though, that isn't enough to replace a model that isn't actually worse. It is documented as an option if a simpler all-legs model is preferred.

The re-scoring (`tuning_rescoring.csv`) gives the same picture on 50 fresh folds: Track A gap 0.367 → 0.297, Track B best regularised gap 0.109 → 0.082.

## 5. What the search learned

![Sensitivity](figures/tuning_sensitivity.png)

- **Track B is flat.** All 61 configurations span 0.816–0.835, and the standard deviation across configs (0.0045) equals the CV reshuffling noise (0.0048). On all legs, model quality is set by the data (the cap cluster), not by hyperparameters. The week 4 4-point grid was already good enough.
- **In Track A no single hyperparameter dominates.** The Spearman correlation between CV score and any numeric hyperparameter is at most |0.15|. The gain comes from the *combination* (small trees + shrinkage + patience), which is the case random search handles better than a grid.
- **Overfitting and score are not simply traded off.** On the gap-vs-CV plot (`figures/tuning_gap_vs_cv.png`), Track A trials with gaps from 0.1 to 0.8 all score 0.08–0.13. Regularising more does not automatically help; the selected config is the best-scoring one among the low-gap configs.

## 6. Limitations and checks

| Concern | Status |
|---|---|
| Winner's curse | The stage 2 folds use new seeds, and trial 23 held up (stage 1: 0.134 → stage 2: 0.132). But both stages use the **same 1,481 training rows**, so some selection bias may remain. The validation check is independent but inconclusive (CI −0.020 to +0.099, only 26 late legs). |
| Absolute skill | Still minimal: validation ROC-AUC ≈ 0.44 for both models, and no threshold meets the precision floor. |
| Track A model is trained on non-extreme legs only | It answers "how well could we do if the caps are a pipeline artifact". It is not a drop-in replacement for the all-legs production model. |
| Pre-registration | The acceptance rule and amendment A1 were written before the run. The search space, trial count and seeds match `search_space.json`. |
| Test leakage | None. The test split was not used. |

## 7. Decision and next step

- **Selected hyperparameters: trial 23** (Track A, the deciding track). Saved as `models/grad_boosting__tuned_A_nonextreme.joblib` and registered in `models/model_registry.json`.
- **All-legs model: unchanged** (`grad_boosting__A_reduced.joblib`, threshold 0.656).
- **For the final evaluation**, I propose declaring now that **both** models will be scored once on the sealed test split:
  - the week 4 all-legs model, reported on all legs and on non-extreme legs;
  - the tuned non-extreme model, on non-extreme legs.

  This keeps the "score once" rule while answering both the conditional and the realistic question. I'll confirm this with my mentor before touching the test set.
