# Temporal Leakage Post-Mortem & Metric Revision

**Author:** Junyue Li
**Stage:** Week 5 · Task 3
**Inputs:** `docs/week5/walk_forward_results.csv` (6 walk-forward folds on `leg_id` deciles), `walk_forward_nonextreme_folds.csv`, `walk_forward_folds.csv` (from `scripts/walk_forward_cv.py`); `docs/week4/validation_scores.csv` and `model_comparison.csv` (week 4 static split)
**Model audited:** `HistGradientBoostingClassifier` variant A (week 4 selection), retrained in every fold
**Time-proxy assumption:** fold boundaries are `leg_id`-order deciles. `leg_id` is **not** real time (it behaves like a random shuffle), so this audit can show variance and residual-leakage symptoms, but it can't fully rule out temporal leakage.

---

## 1. The honest numbers to carry forward

Rule for the conservative estimate: **the lower of the worst walk-forward fold and the walk-forward mean − 1 SD**, also checked against the static split.

| Scenario | Worst fold | Mean − 1 SD | Static split | **Conservative estimate carried forward** |
|---|---|---|---|---|
| **A. The capped / hour-23 values are genuine** (working assumption): PR-AUC | **0.752** | 0.782 | 0.775 | **PR-AUC 0.75** |
| A: F1 (late class) | 0.805 | **0.799** | 0.808 | **F1 0.80** |
| A, **a region the model hasn't seen** (leave-one-region-out) | Mountain 0.707 | — | — | **PR-AUC 0.71**, F1 0.69 |
| **B. The caps are a pipeline artifact** (extreme rows unusable): PR-AUC | 0.045 | 0.037 | 0.048 | **PR-AUC ≈ 0.05 = the base rate** |
| B: ROC-AUC | 0.459 | 0.466 | 0.420 | **ROC-AUC ≈ 0.5 (no ranking ability)** |

**Headline from now on:** *PR-AUC ≈ 0.75 / F1 ≈ 0.80 on the late class, valid only if the capped values are genuine at prediction time. If they aren't, the current features have no predictive value.* The optimistic figures (0.836 inner CV, 0.823 walk-forward mean) are no longer quoted on their own.

## 2. Before / after: every estimate side by side

| # | Evaluation | Rows scored | PR-AUC | ROC-AUC | F1 | Comment |
|---|---|---|---|---|---|---|
| 1 | Week 4 inner CV (random 5-fold inside the 1,800-leg train split) | 1,800 | 0.836 | — | — | **Most optimistic**: the best of 4 configurations, scored on the folds used to pick it |
| 2 | **Week 4 static split** (train 1,800 → validation 600), `validation_scores.csv` | 600 | **0.775** | 0.866 | 0.792 (threshold 0.5) / 0.808 (chosen threshold) | One sample of 104 late legs; bootstrap CI ±0.08 |
| 3 | Random stratified 5-fold CV (2,400 legs) | 2,400 | 0.811 ± 0.017 | — | 0.811 | Same data, shuffled |
| 4 | **Walk-forward CV** (6 expanding folds, `leg_id` deciles, 24-leg embargo) | 6 × 240 | **0.823 ± 0.041** | **0.884 ± 0.022** | **0.826 ± 0.027** | 95% t-interval PR-AUC [0.780, 0.866] |
| 5 | Walk-forward, worst fold (fold 5) | 240 | **0.752** | 0.877 | 0.806 | Used for the conservative estimate |
| 6 | Leave-one-region-out, worst region | 134–458 | 0.707 | — | 0.688 | Unseen-region shift |
| 7 | Static split, extreme rows excluded (week 4 variant C) | 495 | 0.048 | 0.420 | 0.000 | Base rate 0.053 |
| 8 | **Walk-forward, extreme rows excluded** | 6 × ~198 | **0.098 ± 0.061** | **0.523 ± 0.057** | 0.065 | Base rate 0.051 |

Per-fold values (`walk_forward_results.csv`, `walk_forward_nonextreme_folds.csv`):

| Fold | Train → test (`leg_id` decile) | PR-AUC | ROC-AUC | F1 | Extreme rows excluded: PR-AUC / ROC-AUC (late legs in test) |
|---|---|---|---|---|---|
| 1 | deciles 1–4 → 5 | 0.822 | 0.890 | 0.824 | 0.045 / 0.459 (9) |
| 2 | 1–5 → 6 | 0.864 | 0.912 | 0.840 | 0.046 / 0.518 (8) |
| 3 | 1–6 → 7 | 0.856 | 0.885 | 0.874 | 0.084 / 0.476 (12) |
| 4 | 1–7 → 8 | 0.806 | 0.848 | 0.811 | 0.068 / 0.569 (10) |
| 5 | 1–8 → 9 | **0.752** | 0.877 | 0.806 | 0.192 / 0.609 (10) |
| 6 | 1–9 → 10 | 0.839 | 0.894 | 0.805 | 0.156 / 0.508 (11) |
| **Mean ± SD** | | **0.823 ± 0.041** | **0.884 ± 0.022** | **0.826 ± 0.027** | **0.098 ± 0.061 / 0.523 ± 0.057** |

## 3. Explaining the gaps

**Walk-forward (0.823) vs static split (0.775): +0.05, not a sign of leakage in the static split.**
1. **Noise.** The static value is one draw. It lies close to the worst fold (0.752) and about 1.2 SD below the walk-forward mean.
2. **More training data in later folds** (up to 2,136 legs vs 1,800). That's a minor factor; the learning curve was flat after about 1,200 legs (week 4).
3. **Mild optimism in the walk-forward folds.** Their test deciles include legs from the week 4 *validation* split, which was used to choose this model and its threshold rule. That flatters the walk-forward scores slightly, which is one more reason to carry forward the lower number.

**Is the variance high?** Fold SD is 0.041 (PR-AUC), about 2.4× the random-CV SD (0.017). Deciles are contiguous blocks whose mix of capped legs varies (35–47 late legs per decile). It's moderate, not alarming. It justifies quoting a range or the conservative bound rather than a mean.

**The test that should have caught temporal leakage didn't really happen.** Walk-forward exposes leakage when later folds score *worse* than random CV. Here walk-forward isn't lower, so the outlook doesn't get worse, but partly because **`leg_id` isn't real time order** (χ² p = 0.66, lag-1 r = −0.04). Temporal leakage (same-day neighbours, future regional conditions) can't be ruled out until `departure_ts` exists. The agreement isn't a clean bill of health.

**Inner CV (0.836) vs static (0.775): selection bias.** The best of four configurations scored on the folds that picked it. It should never be reported as performance.

## 4. Which features are most suspect, given the new evidence

The final-fold model (trained on 2,136 legs) relies on exactly the columns that carry the caps:

| Final-fold importance rank | Feature | Δ PR-AUC | Carries a cap? |
|---|---|---|---|
| 1 | `veh__early_speed_kmh` | 0.206 | **105 km/h** |
| 2 | `route__window_min` | 0.116 | **480 min** |
| 3 | `route__leg_distance_km` | 0.100 | **420 km** |
| 4 | `time__departure_hour` | 0.075 | **hour 23** |
| 5 | `route__stop_position` | 0.062 | **stop 22** |
| 6 | `wx__severity` | 0.040 | no (joined overnight) |

All five capped columns take the top five places. Removing the capped rows drops ROC-AUC to 0.52. Together, this is the strongest evidence so far that **the model's skill is the cap signal**.

| # | Source | Mechanism | Evidence | Would walk-forward catch it? | Risk | Status / mitigation |
|---|---|---|---|---|---|---|
| **L1** | **Capped values and hour 23** | If written by the close-out or midnight join *after* the outcome, they encode it | 76% of late legs; `n_extreme_flags` out-predicts the known leak (0.865 vs 0.857); top-5 final-fold features; without them ROC-AUC 0.52 | **No.** The artifact is in every fold. | **Critical** | Unresolved; scenario B in §1 is the fallback. Question to Carlos is open. |
| L2 | `avg_speed_kmh` | First 20% of the leg, but records are written at close-out; if computed then, it includes post-t₀ driving | #1 feature (0.206) | No | High | Confirm when it's computed; departure-time model without speed is the fallback |
| L3 | `weather_condition` / `wx__severity` | Joined overnight from the nearest NOAA station; may pick a post-departure observation | #6 feature | No | Medium | Use the as-of feature T9 with an availability lag once timestamps exist |
| L4 | `stop_sequence_position` | Leaks if it's the *actual* completed order written at close-out | #5 feature; stop 22 is 71% late | No | Medium | Confirm planned vs actual |
| L5 | `demand_spike_flag` | Day-level flag possibly set after the day | No signal (p = 0.90) | — | Low | Not in the model |
| L6 | Missing-value patterns | A missing value created by a post-outcome join acts as an outcome marker | Week 4 debug D4: legs with 3+ missing values after cap masking were 91% late | No | Medium | Only one missing indicator kept; revisit gradient boosting's native NaN handling once L1 is resolved |
| L7 | **Rolling late-rate features** | Leak if they use legs that closed after t₀ | **Not in the current model.** No label-based aggregates (no target encoding, no rolling rates). The only cross-row feature, vehicle-class aggregates, uses feature values only and is fit inside each training fold. | — | None today | Specified with a strict `close_j + lag < t₀` cutoff and 10 causality tests (task 1); must be validated by a **date-ordered** walk-forward when switched on |
| L8 | Threshold and model choice | Decisions informed by validation scores | Week 4 operating rule revised after seeing results (documented); thresholds chosen in-fold here | Partly | Low | Test set sealed; conservative reporting (§1) |
| L9 | Same-day / same-route neighbours across train and test | Shared conditions inflate any non-temporal split | Can't be measured without `vehicle_id` / date | **Only with real dates** | Unknown | 1-day time embargo ready in `WalkForwardSplit` |

On the reviewer's point about rolling late-rate features "replaced by static proxies": the stand-ins for temporal information are `departure_hour` (time of day) and `stop_sequence_position` (position within the day). Both are **row-level values, not aggregates of other legs' outcomes**, so they can't leak across legs. Their risk is what the value means and when it is written (L1, L2, L4).

## 5. Dedicated section: the non-extreme legs (PR-AUC near the base rate)

**Why it matters.** 100 of the 415 late legs in the training file (24%) are **non-extreme**: no capped value, not hour 23. They're the late legs a dispatcher would most want warning about, because nothing obvious marks them. Every evaluation so far says the model can't find them.

| Evaluation of non-extreme legs | PR-AUC | ROC-AUC | F1 | Late legs scored | Base rate |
|---|---|---|---|---|---|
| Week 4 static: selected model (trained on all legs), non-extreme validation legs | 0.097 | — | 0.06 (catches 1 of 26) | 26 | 0.053 |
| Week 4 static: model trained *without* extreme rows (variant C) | 0.048 | 0.420 | 0.000 | 26 | 0.053 |
| Walk-forward: selected model, non-extreme rows of each test decile | 0.145 ± 0.097 (range 0.038 – 0.258) | — | 0.121 ± 0.146 | 8–12 per fold | ≈ 0.05 |
| **Walk-forward: trained and tested without extreme rows** | **0.098 ± 0.061** (range 0.045 – 0.192) | **0.523 ± 0.057** | 0.065 ± 0.060 | 8–12 per fold | 0.051 |

**Reading it**
1. **ROC-AUC ≈ 0.5 means no ranking ability.** A model that can rank late legs above on-time legs scores well above 0.5; this one ranks them about as well as a coin.
2. **PR-AUC of 0.10–0.15 looks like "2–3× the base rate", but it's mostly noise.** Each fold has only 8–12 non-extreme late legs, so one or two lucky hits swing PR-AUC from 0.04 to 0.26. The folds that look better (5 and 6) don't improve ROC-AUC meaningfully.
3. **The consequence is a recall ceiling.** If none of the non-extreme late legs can be caught, the model can never catch more than about **76%** of all late legs, which matches the recall plateau seen in every evaluation (0.73–0.81).

**Why the model can't find them: three hypotheses, and what would test each**

| Hypothesis | What would test it |
|---|---|
| **H1: the information isn't in the features.** Delays on normal legs come from things only visible *during* the route (traffic, a slow earlier stop, a customer not home). | The route-history features T1–T5 from task 1 (previous stop late, region late rate in the last 3 h). They need `departure_ts`, `close_ts`, `vehicle_id`. |
| **H2: the labels are noisy.** Week 2 found that `carrier_close_code` disagrees with the label on 7.5% of rows. On non-extreme legs, the close code catches only 15 of 100 late legs. | Ask Carlos which field is correct when they disagree; re-score with disputed rows excluded |
| **H3: those delays are genuinely random** at prediction time | Only after H1 and H2 are ruled out |

**What it means for production:** the model shouldn't be presented as "predicting late deliveries" in general. It predicts the **capped / late-shift cluster** well and is **blind elsewhere**. Dispatchers should be told that a "no alert" leg still has about a 5% chance of being late.

## 6. How the honest figures change the project outlook

- **Did walk-forward come out materially lower than the static split?** No (0.823 vs 0.775; conservative 0.75). So **the outlook does not get worse because of temporal leakage**, as far as it can be tested without timestamps.
- **The outlook *is* revised for production readiness, because of L1 and §5:**

  | Question | Before week 5 | After week 5 |
  |---|---|---|
  | Headline performance | "PR-AUC 0.78, F1 0.81 on validation" | **PR-AUC 0.75 / F1 0.80 conservative**, conditional on L1 |
  | Can it run on live data? | Assumed yes | **Not yet.** The top-5 features all carry a suspected post-outcome artifact; L1 and L2 must be confirmed first |
  | Which late legs does it catch? | Not separated | **Only the capped / late-shift cluster (~76% of late legs)**; no skill on the rest (ROC-AUC 0.52) |
  | Worst realistic case | Not stated | New region: 0.71. Caps are artifacts: **0.05 = no value** |
  | Production readiness | "First model ready" | **Not production-ready until L1 is resolved**; the value proposition is limited to the cap cluster until the route-history features exist |

- **Most valuable next step:** not more modelling, but answers from Carlos on L1 and L2, plus `departure_ts`, `close_ts` and `vehicle_id`. Those turn on the route-history features (the best hope for §5) and a genuine date-ordered walk-forward with a 1-day embargo.

## 7. Assumptions stated explicitly

1. **Temporal proxy = `leg_id` numeric order, with fold boundaries at its deciles.** It is not real time (tested twice), so walk-forward here measures variance and training-size effects, not temporal drift.
2. **Embargo = 24 legs (1% of the data)**, a row-count stand-in for the 1-day embargo, which can't be located without timestamps. The time-based embargo is implemented and tested for when it can.
3. **Scope = train + validation splits (2,400 legs).** The 600-leg test set is still sealed until the week 7 final evaluation.
4. **"Extreme rows"** = any leg with a capped value (420 km, 105 km/h, 480 min, stop 22) or departure hour 23.
5. The 95% intervals use a t-distribution over 6 folds. They are approximate because folds share training data.
