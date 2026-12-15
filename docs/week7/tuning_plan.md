# Hyperparameter Search Space & Compute Budget Plan

**Author:** Junyue Li
**Stage:** Week 7 · Task 1
**Status:** plan. The search itself is task 2.
**Files:**
- `docs/week7/search_space.json`: machine-readable search space
- `scripts/tuning_budget.py`: benchmark, outputs `tuning_budget_benchmark.csv` and `tuning_noise_floor.csv`

---

## 1. Summary

| Item | Plan |
|---|---|
| Model | Selected week 4 model: `HistGradientBoostingClassifier` |
| Strategy | **Random search**, 60 trials per track, then fresh-seed re-scoring of the top 5 against the baseline, then one validation check |
| Search space | 10 dimensions (§3): learning rate, tree shape, regularisation, feature subsampling, class weighting, early-stopping settings, feature set |
| Objective | PR-AUC on the late class, 5-fold × 3-repeat stratified CV on the **train split only** |
| Tracks | **A, realistic (decides):** non-extreme legs, caps treated as a pipeline artifact. **B, conditional:** all legs, valid only if the caps were real. |
| Trials and fits | 2 tracks × (60 × 15 + 6 × 50) = **2,400 model fits** |
| Compute budget | **~16–32 CPU-minutes** measured on a 2-core machine, no GPU. Budget **45 minutes** including a 40% contingency. |
| Acceptance rule | A tuned config replaces the baseline only if its gain beats the **measured noise floor** with a paired CI excluding 0 on fresh CV seeds (§6) |
| Test split | Still sealed. Scored once with the final model. |

**Expectation, stated up front:** tuning is unlikely to create skill on non-extreme legs. There, ROC-AUC is ≈ 0.5 and the CV noise is about 20% of the score itself. The plan is built so that a lucky configuration **cannot** be mistaken for a better model.

## 2. What we are tuning and why it needs care

In week 4, gradient boosting was tuned on a **4-point grid**: learning rate {0.03, 0.1} × max depth {3, 5}. Everything else stayed at the defaults. This week I want a systematic search, but two facts from the benchmark shape how rigorous it has to be.

**Fact 1. The noise floor is large on the realistic track.** I scored the baseline config with 5-fold CV under 10 different shuffles of the same rows:

| Data (train split) | Rows | Late | CV PR-AUC mean | **Std across shuffles** | Range |
|---|---|---|---|---|---|
| All legs | 1,800 | 311 | 0.831 | **0.005** | 0.823–0.838 |
| Non-extreme legs | 1,481 | 74 | 0.087 | **0.017** | 0.067–0.114 |

On non-extreme legs, just reshuffling the folds moves the score by ±20%.

**Fact 2. Picking the best of many trials inflates its score (winner's curse).** The expected maximum of 60 noisy scores is about 2.3 standard deviations above their mean. That means the "best" trial will look better than it really is by:
- up to about **+0.011** PR-AUC on all legs;
- up to about **+0.040** on non-extreme legs.

This is an upper bound, because trials are correlated. Without protection, a search could "find" a gain of that size from noise alone.

**Fact 3. Early stopping ends immediately on non-extreme legs.** It stops at the minimum, 20 iterations, in 3 of the 4 benchmark configurations, and at 35 in the slowest. The held-out loss barely improves, which is consistent with no learnable signal. That's why the early-stopping settings are included in the search space below.

## 3. Search space

The baseline values are the current selected model, so the baseline is always a point inside the space.

| Hyperparameter | Range / values | Distribution | Baseline | Why this range |
|---|---|---|---|---|
| `learning_rate` | 0.01 – 0.3 | log-uniform | 0.03 | Below 0.01, fits take more than 1,000 iterations. Above 0.3, early stopping triggers after a few noisy steps. Log scale because the effect is multiplicative. |
| `max_depth` | {2, 3, 4, 5, 6, 8, None} | choice | 5 | Interactions up to depth 8. With 74–311 positives, deeper trees mostly memorise. |
| `max_leaf_nodes` | 7 – 63 | log-uniform int | 31 | Capacity control that works together with depth. |
| `min_samples_leaf` | 5 – 100 | log-uniform int | 20 | The main overfitting control on small data: 100 is ~7% of non-extreme training rows. |
| `l2_regularization` | 0, or 0.001 – 10 | 20% exactly 0, else log-uniform | 0 | Shrinks leaf values. Untested so far. |
| `max_features` | 0.3 – 1.0 | uniform | 1.0 | Feature subsampling per split, which de-correlates trees. |
| `class_weight` | {balanced, None} | choice | balanced | PR-AUC is rank-based, but weighting changes which splits are found. The threshold is re-chosen anyway. |
| `n_iter_no_change` | {10, 20, 50} | choice | 20 | Patience. Fact 3 shows this matters on non-extreme legs. |
| `validation_fraction` | {0.1, 0.15, 0.2} | choice | 0.15 | Trade-off between training rows and a stable stopping signal. |
| Feature set | {v1.1.0 reduced 11, v1.2.0 + 7 weather crosses} | choice | v1.1.0 | Lets the "richer feature set" from week 6 compete under tuned settings, not just under the baseline. |

**Fixed (not tuned):**
- `max_iter = 1000`. Early stopping decides the real number of iterations, so `max_iter` only needs to be large enough not to bind; the slowest corner used 287.
- `max_bins = 255`. Already the maximum.
- `scoring = "loss"` for early stopping, and `random_state = 42`.

**Excluded on purpose:**
- **Other model families.** Week 4 already compared logistic regression and random forest, and this task is about the selected model.
- **Decision threshold.** It isn't a hyperparameter of the model. It is re-chosen after tuning with the existing rule: max out-of-fold F1 on train, subject to precision ≥ 0.50.

## 4. Search strategy

### Why random search, not grid or Bayesian

| Option | Verdict |
|---|---|
| **Grid** | ❌ With 10 dimensions, even 3 values each gives 3¹⁰ ≈ 59,000 configurations. A grid also wastes trials on dimensions that don't matter: only 3 distinct learning rates get tested, however many trials there are. |
| **Random search** | ✅ Every trial tests a new value of *every* dimension, so the important ones get explored well (Bergstra & Bengio, 2012). It is simple, reproducible with a seed, already in scikit-learn (`RandomizedSearchCV`), and needs no new dependency. |
| **Bayesian (e.g. Optuna/TPE)** | ❌ for now. On a noisy objective (Fact 1), a model-based search tends to chase lucky points. It also adds a dependency for a budget that random search already covers. Reconsider if the data grows. |
| Successive halving | ❌ Its rationale is cheap early rounds on less data. With 74 positives, a subsample would be almost pure noise. |

### How many trials: 60 per track

If the best 5% of the space is "good enough", then 60 random trials give a **1 − 0.95⁶⁰ ≈ 95%** chance that at least one trial lands there. Going to 120 trials only raises that to 99.8%, and it also raises the winner's-curse inflation. So 60 is the point where more trials stop paying off.

### Three stages

```
Stage 1  Random search          60 trials x (5-fold x 3 repeats) on the TRAIN split, per track
           |  rank by mean CV PR-AUC
Stage 2  Re-score               top 5 + baseline on 5-fold x 10 repeats with NEW seeds (same folds for all 6)
           |  paired difference vs baseline; acceptance rule (sec. 6)
Stage 3  Confirm once           winner vs baseline: train on train split, score the VALIDATION split,
                                paired bootstrap CI (2,000 resamples), threshold re-chosen on train OOF
Test split: sealed until the final evaluation
```

Stage 2 is what stops the winner's curse. The top trials are re-scored on folds the search never used, so a configuration that won by luck in stage 1 regresses back toward its true level.

### Two tracks

| Track | Training and evaluation rows | Used for |
|---|---|---|
| **A, realistic** | Non-extreme legs only (1,481 train rows, 74 late) | **The decision.** The caps are treated as a pipeline artifact, per the mentor's instruction. |
| B, conditional | All legs (1,800 train rows, 311 late) | Reported as "if the caps were valid" only. Also checks that a track-A winner doesn't break the all-legs model. |

## 5. Compute budget

**Measured fit times** (`tuning_budget_benchmark.csv`): median of 5 fits on the train split, single process, 2-core machine.

| Config (corner of the space) | All legs: seconds / iterations | Non-extreme: seconds / iterations |
|---|---|---|
| Baseline (lr 0.03, depth 5) | 0.43 s / 121 | 0.35 s / 20 |
| Slow corner (lr 0.01, depth 8, leaf 5) | **1.15 s** / 287 | 0.42 s / 35 |
| Fast corner (lr 0.3, depth 2, leaf 100) | 0.33 s / 53 | 0.31 s / 20 |
| Mid (lr 0.1, depth 4) | 0.36 s / 63 | 0.32 s / 20 |

**Fits needed per track:**

| Stage | Fits |
|---|---|
| Stage 1 | 60 trials × 15 folds = 900 |
| Stage 2 | 6 configs × 50 folds = 300 |
| Stage 3 | ~12 (threshold choice + final fits) |
| **Total per track** | **~1,212** |

**Estimated time** (single process; low = median fit time, high = slow-corner fit time):

| Track | Low | High |
|---|---|---|
| A, non-extreme | 1,212 × 0.35 s ≈ **7 min** | 1,212 × 0.44 s ≈ **9 min** |
| B, all legs | 1,212 × 0.45 s ≈ **9 min** | 1,212 × 1.15 s ≈ **23 min** |
| **Total** | **~16 min** | **~32 min** |

With `n_jobs=2`, wall time is about half. **Budget: 45 CPU-minutes**, which is the high estimate plus 40% for evaluation overhead and one re-run. That fits on a laptop with no GPU and no cloud cost. Each trial's parameters, fold scores and fit time will be logged, so the real cost can be compared with this estimate.

**Cost scaling, for later:** HGB fit time grows roughly linearly with rows. At 10× the data (~18,000 legs), the same plan would take ~3–5 CPU-hours, so a 10-core machine or cutting stage 1 to 40 trials would be needed.

## 6. Acceptance rule (decided before running)

A tuned configuration **replaces the baseline only if all three hold**:
1. In stage 2, its paired PR-AUC gain over the baseline (50 shared folds) has a 95% CI that **excludes 0**.
2. The mean gain is **larger than the noise floor**: > 0.005 on all legs, > 0.017 on non-extreme legs.
3. In stage 3, the validation paired-bootstrap gain is **not negative**, meaning its CI upper bound is > 0. The validation split is small (26 non-extreme late legs), so it is a sanity check, not a second significance test.

**Amendment A1 (added 15 Dec, before the search was run).** The week 7 build task also asks to close the train–validation gap. So a second route to replacing the baseline is allowed: **"less overfit"**. The stage 2 paired gain must have a CI lower bound above **−noise floor** (not meaningfully worse), **and** the train − CV gap must be **≤ 50% of the baseline's gap**. Stage 3 applies unchanged. A "better" config takes priority over a "less overfit" one.

If the rule fails, **the baseline is kept**, and that counts as a valid outcome. The report will still show the stage 1 ranking and which hyperparameters mattered (a sensitivity plot per dimension), because knowing that tuning doesn't help is useful for the final evaluation.

## 7. Outputs planned for task 2

| File | Content |
|---|---|
| `scripts/tune_model.py` | The search, seeded and reproducible |
| `docs/week7/tuning_trials.csv` | One row per trial: params, fold scores, mean/std, fit time |
| `docs/week7/tuning_rescoring.csv` | Stage 2 paired differences with CIs |
| `docs/week7/figures/tuning_sensitivity.png` | Score vs each hyperparameter |
| `docs/week7/tuning_report.md` | Result, decision, actual vs planned compute |
| `models/grad_boosting__tuned.joblib` | Only if the acceptance rule passes |

## 8. Risks

| Risk | Mitigation |
|---|---|
| Tuning on noise (winner's curse) | Stage 2 re-scoring on fresh seeds; acceptance rule fixed in advance |
| Leaking validation or test into tuning | Stages 1–2 use the train split only; validation is used once; test is sealed |
| The non-extreme track has no signal to tune | Expected. Report the null result and don't force a "winner". |
| Feature-set choice overfits | It is one dimension among ten, and it must pass the same acceptance rule |
| Fit time is higher on another machine | Each trial's fit time is logged. Stage 1 can stop early at 40 trials (still a 87% hit chance) if the budget is exceeded. |

## References

- Bergstra, J. & Bengio, Y. (2012). *Random Search for Hyper-Parameter Optimization.* JMLR 13, 281–305.
- scikit-learn documentation: `HistGradientBoostingClassifier`, `RandomizedSearchCV`, `RepeatedStratifiedKFold`.
