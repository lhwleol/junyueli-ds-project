# Model Architecture Selection & Train / Validation / Test Split Design

**Author:** Junyue Li
**Stage:** Week 4 · Task 1
**Reproduce the split:** `python scripts/make_splits.py` → `data/processed/splits_v1.csv`, `docs/week4/split_summary.csv`
**Builds on:** Week 3 feature pipeline v1.1.0 and the reduced feature set (`docs/week3/feature_selection.md`)

---

## 1. Summary

| Decision | Choice |
|---|---|
| Model families | **Logistic regression** (interpretable reference), **random forest**, **gradient boosting** (`HistGradientBoostingClassifier`); week 2 rules B0 and B3 kept as floors |
| Split | **60 / 20 / 20**: train 1,800 · validation 600 · **test = the 600-leg holdout** |
| Split boundaries by date | **Not possible:** the data has no date or timestamp, and `leg_id` order behaves like a random shuffle (tested, §3.2). A date-based design is fully specified (§3.4) and switches on as soon as timestamps are recovered. |
| Instead of random shuffling | A **stratified** split (`is_late` × extreme-value regime × region, fixed seed), plus **shift stress tests** that stand in for the temporal shift a date split would expose (§3.3) |
| Use of each set | Train → fitting and CV tuning · Validation → one comparison of the tuned candidates and threshold choice · **Test → once, for the final model only** |
| Headline metric | PR-AUC and F1 on the late class, at a threshold that meets precision ≥ 0.50. Always reported on **all legs, non-extreme legs and an extreme-rows-excluded variant** |

## 2. Candidate model families

| Family | Why it's a candidate | Configuration and search space (task 2) | Feature set |
|---|---|---|---|
| **Logistic regression** | Transparent coefficients that can be explained to dispatchers; a sanity check on how much of the signal is linear; well-calibrated probabilities by default | L2 penalty, `C` ∈ {0.01, 0.1, 1, 10}, `class_weight="balanced"`, numeric features standardised (`make_preprocessor(scale_numeric=True)`) | Reduced 11 **+ `time__hour_sin`, `time__hour_cos`**, which were dropped for trees but matter for a linear model (week 3, §5) |
| **Random forest** | Week 3 showed a shallow forest already beats the rule baseline (F1 0.795 vs 0.751); robust to the flat, uniform feature distributions; few hyperparameters | `n_estimators=300`, `max_depth` ∈ {4, 6, 8, None}, `min_samples_leaf` ∈ {5, 20, 50}, `class_weight="balanced"` | Reduced 11 |
| **Gradient boosting** (`HistGradientBoostingClassifier`) | Usually the strongest family on tabular data; handles **missing values natively** (43% of rows have at least one gap), so it can learn from missingness without imputation | `learning_rate` ∈ {0.03, 0.1}, `max_depth` ∈ {3, 5}, `max_iter` with early stopping on an internal 15% split of the training data, `class_weight="balanced"` | Reduced 11 |
| *Rule B3 (week 2)* | Floor: "capped value or hour 23 → late", F1 0.751 | — | — |
| *Majority class B0 (week 2)* | Sanity floor: F1 0 | — | — |

**Considered but not chosen now:** neural networks (2,400 rows is too few to justify them, and they're harder to explain); SVMs (no probabilities without extra calibration, and slow to tune); k-NN (sensitive to the capped spikes and to scaling choices).

**Three feature variants**, run for every family, because the week 3 analysis showed the model finds the suspected cap artifact even without the indicator columns:

| Variant | What changes | What it answers |
|---|---|---|
| **A. Reduced** (main) | The 11-feature set | Best achievable score if the caps are real |
| **B. Non-extreme evaluation** | Same model as A, scored only on legs without capped values or hour 23 | Can the model predict the hard cases? (week 3 bar: F1 0.20) |
| **C. Extreme rows excluded** *(revised in task 2)* | Legs with a capped value or hour-23 departure are removed from training and validation. The first version (capped values set to missing) was dropped: debug experiment D4 showed the missingness itself became a proxy for the caps (`training_log.md` §3.4). | Honest score if the caps turn out to be a pipeline artifact |

## 3. Split design

### 3.1 The split

| Set | Legs | Share of all 3,000 | Late legs | Late rate | Extreme-value share | Mountain legs (late) | Used for |
|---|---|---|---|---|---|---|---|
| **Train** | 1,800 | 60% | 311 | 17.3% | 17.7% | 101 (14) | Fitting; 5-fold stratified CV for hyperparameter tuning |
| **Validation** | 600 | 20% | 104 | 17.3% | 17.5% | 33 (5) | One comparison of the tuned candidates; choosing the decision threshold |
| **Test** | 600 | 20% | *not read* | — | — | — | **Final model only, once** |

The test set is the provided holdout file, so it is a genuinely separate sample that played no part in any week 1–3 decision. `make_splits.py` reads only its row count. The train / validation boundary is stratified on **`is_late` × extreme-value regime × region**, so both sets get the same late rate (17.3%), the same share of capped rows, and a proportional share of the thin Mountain segment.

This matches the 60 / 20 / 20 split recommended in the weekly meeting. Comparing models on the validation set, and touching the test set only once, keeps the final test score unbiased. Every time a model is chosen *because* it scored well on a set, that set stops measuring generalisation (data README: "the moment you tune against it, it stops measuring anything").

### 3.2 Why the split can't be "by date"

The brief asks for split boundaries by date. That isn't possible with this extract:
- **No date, timestamp, vehicle ID or route ID** (week 1 inventory, gaps G1–G2).
- **`leg_id` is not a time proxy.** In week 1 I tested whether consecutive `leg_id`s behave like consecutive legs in time. They don't: there is no drift in the late rate across `leg_id` blocks (χ² p = 0.60), neighbouring legs share weather or region no more often than chance, and every lag-1 autocorrelation is |r| < 0.04. A split "by `leg_id`" would be a random split under another name.
- The holdout's `HO-` ids are a separate numbering, not evidence that the holdout comes later in time.

### 3.3 Why random shuffling is still a risk, and what replaces the date split

If the data had dates, a random shuffle would be the **wrong** choice, for three reasons:
1. **Look-ahead.** Training on legs from later days and testing on earlier ones lets the model learn about conditions (a new depot, a road closure, a change in the capping logic) that wouldn't be known at prediction time.
2. **Correlated neighbours.** Legs from the same driver, route and day share weather, traffic and surge conditions. A shuffle puts some of them in train and some in test, so the test set is partly "seen" and scores look better than they will on a genuinely new day.
3. **No measure of drift.** A shuffle mixes all periods, so it can't show whether performance decays over time, which is what will happen after deployment.

Without dates, these risks can't be removed, but they can be **bounded**:

| Risk | Mitigation in this design |
|---|---|
| Unknown optimism from correlated legs | Every validation and test score is labelled **"optimistic: no temporal validation possible"** |
| No measure of drift | **Shift stress tests** that stand in for a later period: train on all but one region and test on the left-out region; train on non-surge legs and test on surge legs; train on Clear weather and test on bad weather. The drop from the standard validation score gives a rough range for deployment decay. |
| The suspected cap artifact could change over time | Variants B and C (§2) show performance with the artifact removed |
| Over-fitting the validation set | Hyperparameters are tuned by CV **inside** the 1,800 training legs; the validation set is used for one comparison, not for tuning |

### 3.4 The date-based design to switch to if timestamps are recovered

Already implemented as `assign_by_date()` in `make_splits.py`:

| Set | Boundary | Notes |
|---|---|---|
| Train | Oldest 60% of dates | Fitting and tuning with **walk-forward** CV (week 5) |
| *Embargo* | 1 day after the train cut-off | Dropped, so legs from the same day or route never sit on both sides |
| Validation | Next 20% of dates | Model comparison and threshold |
| *Embargo* | 1 day | Dropped |
| Test | Newest 20% of dates | Final model, once |

At that point every feature must also satisfy `event_time ≤ t₀` and `available_time ≤ t₀ + scoring latency` (week 3 audit, §4.4).

## 4. Evaluation protocol (applies to task 2 and task 3)

1. **Tuning:** 5-fold stratified CV on the 1,800 training legs; select hyperparameters by mean PR-AUC (late class). Preprocessing is fit inside each fold through the week 3 `Pipeline`.
2. **Comparison:** refit each family's best configuration on all 1,800 training legs and score it **once** on the 600 validation legs. Report PR-AUC, and precision / recall / F1 at the chosen threshold, with **bootstrap 95% CIs** (1,000 resamples). With only 104 late legs in validation, differences smaller than the CI are treated as ties.
3. **Threshold:** for each model, the lowest threshold with validation precision ≥ 0.50 (week 2 precision floor). This maximises recall within the floor. Also report F1 at 0.5 for comparison.
4. **Always report three ways:** all legs · non-extreme legs · extreme-rows-excluded variant (§2).
5. **Selection rule:** highest validation PR-AUC on *non-extreme* legs among models that are not worse than B3 overall. Ties go to the simpler or more interpretable model.
6. **Test:** refit the chosen model on train + validation (2,400 legs), apply the validation threshold, score the 600-leg test set **once**, and report it whatever the result.

## 5. Risks and open points

| Risk | Effect | Response |
|---|---|---|
| Validation has only 104 late legs (26 non-extreme, 5 Mountain) | Noisy comparisons | Bootstrap CIs; CV results inside train as a second opinion; ties go to the simpler model |
| Caps confirmed as an artifact | Variant A scores are not meaningful | Report variant C as the headline |
| Holdout drawn from a different period than the training file | Test score differs from validation | Report it as is; this would be the first real evidence about drift |
| Timestamps recovered mid-project | This split becomes outdated | Switch to `assign_by_date()` and re-run (§3.4) |
