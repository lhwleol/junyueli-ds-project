# Time-Series Cross-Validation & Retraining

**Author:** Junyue Li
**Stage:** Week 5 · Task 2
**Reproduce:** `python scripts/walk_forward_cv.py` (about 1 minute) · tests: `python -m pytest tests/test_walk_forward.py -q`
**Model:** the week 4 selection, `HistGradientBoostingClassifier` variant A (learning rate 0.03, max depth 5, early stopping, reduced 11 features), **retrained in every fold**, with its threshold re-chosen inside each fold's training data
**Data:** train + validation splits (2,400 legs). **The test set is still sealed.**

| Output | Contents |
|---|---|
| **`docs/week5/walk_forward_results.csv`** (same as `walk_forward_cv_results.csv`) | Per-fold PR-AUC, ROC-AUC, F1, precision, recall, Brier, **plus mean and SD rows** |
| `docs/week5/walk_forward_folds.csv` | Per-fold details: `leg_id` boundaries, threshold, iterations, non-extreme metrics |
| `docs/week5/walk_forward_summary.csv` | Mean, SD, 95% t-interval, min / max for each metric |
| `docs/week5/walk_forward_nonextreme_folds.csv` | Same folds with extreme rows removed from train and test |
| `docs/week5/cv_scheme_comparison.csv`, `random_cv_folds.csv` | Walk-forward vs random CV vs the static week 4 split |
| `docs/week5/shift_stress_tests.csv` | 10 distribution-shift tests |
| `models/grad_boosting__walkforward_final_fold.joblib` + registry entry | **Updated model from the final fold** |
| `docs/week5/final_fold_importance.csv` | What the final-fold model relies on |
| `docs/week5/figures/walk_forward.png` | Folds, per-fold scores, stress tests |

---

## 1. Summary

- **Walk-forward CV** (6 expanding folds on `leg_id` deciles, 24-leg embargo): **PR-AUC 0.823 ± 0.041**, **ROC-AUC 0.884 ± 0.022**, **F1 0.826 ± 0.027** (mean ± SD). Worst fold: PR-AUC **0.752**.
- **Static week 4 validation** (PR-AUC 0.775, F1 0.808) sits just below the walk-forward range (worst fold 0.752 – best 0.864) and about 1.2 SD below the mean. **Walk-forward is not lower than the static split**, so there's no sign that the static evaluation was inflated.
- **Assumption, stated explicitly: `leg_id` order is a time proxy, not real time.** It behaves like a random shuffle (weeks 1 and 5), so this walk-forward measures fold-to-fold variance and training-size effects. It does **not** measure decay over real time. A real date-ordered walk-forward needs `departure_ts`.
- **Shift stress tests:** a new region costs up to about 0.12 PR-AUC (Midwest, Mountain). The apparent collapse on Clear weather is mostly a base-rate effect, not a shift effect (§4.2).

## 2. Walk-forward design

**Fold boundaries = `leg_id`-order deciles.** Fold *k* trains on every leg before its test decile, minus an embargo, and tests on decile 4 + *k*:

| Fold | Train window (`leg_id`) | Embargo (dropped) | Test window (`leg_id`) | Train legs | Test legs (late) |
|---|---|---|---|---|---|
| 1 | 1 – 936 (deciles 1–4) | 937 – 960 | 961 – 1200 (decile 5) | 936 | 240 (44) |
| 2 | 1 – 1176 | 1177 – 1200 | 1201 – 1440 (decile 6) | 1,176 | 240 (44) |
| 3 | 1 – 1416 | 1417 – 1440 | 1441 – 1680 (decile 7) | 1,416 | 240 (47) |
| 4 | 1 – 1656 | 1657 – 1680 | 1681 – 1920 (decile 8) | 1,656 | 240 (41) |
| 5 | 1 – 1896 | 1897 – 1920 | 1921 – 2160 (decile 9) | 1,896 | 240 (35) |
| 6 | 1 – 2136 | 2137 – 2160 | 2161 – 2400 (decile 10) | 2,136 | 240 (44) |

- **Expanding window:** each fold trains on all earlier history, as a model retrained on all past data would in production. Every training window ends **strictly before** its test window.
- **Embargo:** the review asked for a one-day embargo. With no timestamp, a "day" can't be located in the data, so the 24 legs (1% of the data) just before each test decile are dropped instead. **A real 1-day embargo is already implemented** (`WalkForwardSplit(embargo=pd.Timedelta("1D"))`) and tested on synthetic timestamps; switching is a one-line change once `departure_ts` exists.
- **Retraining per fold:** the full pipeline is refit. The decision threshold is re-chosen in every fold from inner 5-fold out-of-fold predictions on that fold's training data (max F1 at precision ≥ 0.50), so the test decile never influences it.
- **Splitter tests** (`tests/test_walk_forward.py`, 5 tests): training data is always strictly before test data; folds expand; test blocks are disjoint and cover the tail exactly once; row and time embargoes leave the required gap; integer ordering works.

## 3. Results across folds

| Fold | Threshold | Boosting iterations | **PR-AUC** | **ROC-AUC** | Precision | Recall | **F1** | Brier | Non-extreme PR-AUC |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.581 | 102 | 0.822 | 0.890 | 0.854 | 0.795 | 0.824 | 0.078 | 0.038 |
| 2 | 0.642 | 99 | 0.864 | **0.912** | 0.919 | 0.773 | 0.840 | 0.070 | 0.084 |
| 3 | 0.665 | 136 | 0.856 | 0.885 | **0.950** | 0.809 | **0.874** | 0.063 | 0.233 |
| 4 | 0.727 | 121 | 0.806 | **0.848** | 0.909 | 0.732 | 0.811 | 0.078 | 0.055 |
| 5 | 0.647 | 166 | **0.752** | 0.877 | 0.844 | 0.771 | 0.806 | 0.073 | 0.258 |
| 6 | 0.687 | 132 | 0.839 | 0.894 | 0.868 | 0.750 | 0.805 | 0.070 | 0.200 |
| **Mean** | 0.658 | 126 | **0.823** | **0.884** | 0.891 | 0.772 | **0.826** | 0.072 | 0.145 |
| **SD** | 0.049 | 25 | **0.041** | **0.022** | 0.042 | 0.028 | **0.027** | 0.006 | 0.097 |

**95% t-intervals** (6 folds): PR-AUC [0.780, 0.866] · ROC-AUC [0.862, 0.907] · F1 [0.799, 0.854].

**Stability of the selected configuration:** the threshold stays within 0.58–0.73 (week 4 chose 0.656), and early stopping lands at 99–166 iterations (week 4: 121). The configuration doesn't depend on one particular training sample.

## 4. Comparison with the static split evaluation

![Walk-forward results](figures/walk_forward.png)

| Scheme | PR-AUC | ROC-AUC | F1 | Precision | Recall | Brier | Fold SD (PR-AUC) |
|---|---|---|---|---|---|---|---|
| **Walk-forward** (6 expanding folds, `leg_id` deciles) | **0.823** | **0.884** | **0.826** | 0.891 | 0.772 | 0.072 | 0.041 |
| Random stratified 5-fold CV (same 2,400 legs) | 0.811 | — | 0.811 | 0.891 | 0.747 | 0.071 | 0.017 |
| **Static split** (week 4: train 1,800 → validation 600; `docs/week4/validation_scores.csv`) | **0.775** | 0.866 | **0.808** | 0.876 | 0.750 | 0.074 | — |

### 4.1 Interpretation
1. **The schemes agree within noise.** The static number is one draw from the same distribution the walk-forward folds sample: it lies close to the worst fold (0.752) and about 1.2 SD below the mean. If the static evaluation had been leaking, walk-forward would have come out *lower*. It didn't.
2. **Walk-forward is noisier than random CV** (SD 0.041 vs 0.017) because each test block is a contiguous decile whose mix of capped legs varies. That's the honest uncertainty for any single future period. **Single-split numbers should be read as ±0.04–0.06.**
3. **This doesn't rule out temporal leakage**, because `leg_id` isn't real time order. See `leakage_postmortem.md` §3.

### 4.2 Shift stress tests (substitutes for "the future looks different")

| Test | Train on → test on | Test legs (late) | PR-AUC | F1 | Precision | Recall |
|---|---|---|---|---|---|---|
| Leave one region out | others → **Midwest** | 458 (76) | **0.713** | 0.779 | 0.883 | 0.697 |
| | others → **Mountain** | 134 (19) | **0.707** | 0.688 | 0.846 | 0.579 |
| | others → Northeast | 435 (67) | 0.795 | 0.850 | 0.900 | 0.806 |
| | others → Southeast | 442 (78) | 0.889 | 0.880 | 0.917 | 0.846 |
| | others → Southwest | 456 (93) | 0.857 | 0.842 | 0.923 | 0.774 |
| | others → West Coast | 475 (82) | 0.827 | 0.805 | 0.896 | 0.732 |
| Surge shift | no surge → surge | 1,119 (193) | 0.798 | 0.803 | 0.892 | 0.731 |
| | surge → no surge | 1,125 (197) | 0.815 | 0.778 | 0.832 | 0.731 |
| Weather shift | Clear → non-Clear | 691 (271) | 0.848 | 0.768 | 0.909 | 0.664 |
| | **non-Clear → Clear** | 1,546 (112) | **0.414** | **0.498** | 0.548 | 0.455 |

- **Regions:** a new region costs up to about 0.12 PR-AUC. Midwest was also the weakest region in week 4, a consistent pattern for the week 9 slice analysis. Mountain rests on 19 late legs.
- **Surge:** no effect either way, consistent with the flag having no signal (weeks 2 and 3).
- **Weather, non-Clear → Clear:** I diagnosed it before drawing a conclusion:

  | Clear-weather legs | Late legs | Shifted model PR-AUC | Same legs under random CV |
  |---|---|---|---|
  | All | 112 | 0.414 | **0.450** |
  | Extreme (capped / hour-23) | 49 | 0.789 | 0.851 |
  | Non-extreme | **63** | 0.050 | 0.050 (base 0.044) |

  Even *without* a shift, the model only reaches 0.45 on Clear-weather legs, because **most of their late legs (63 of 112) are non-extreme**, the kind nothing can predict. The real cost of never having seen Clear weather is small (0.45 → 0.41). **Lesson: a scary stress-test number needs a baseline on the same rows before it's blamed on distribution shift.**

## 5. Updated model from the final fold

`models/grad_boosting__walkforward_final_fold.joblib` was trained on fold 6's training window (2,136 legs, `leg_id` ≤ 2136): 132 boosting iterations, threshold 0.687. On its test decile it scored PR-AUC 0.839, F1 0.805 (precision 0.868, recall 0.750). It's registered in `models/model_registry.json` with its SHA-256 hash.

**What it relies on** (permutation importance on the fold-6 test decile, 20 repeats; Δ PR-AUC):

| Feature | Final fold | Week 3 (shallow forest) |
|---|---|---|
| `veh__early_speed_kmh` | **0.206** | 0.031 |
| `route__window_min` | **0.116** | 0.007 |
| `route__leg_distance_km` | **0.100** | 0.023 |
| `time__departure_hour` | 0.075 | 0.007 |
| `route__stop_position` | 0.062 | 0.009 |
| `wx__severity` | 0.040 | 0.004 |
| `veh__class` | 0.012 | 0.008 |
| `wx__bad_weather_x_heavy`, `miss__early_speed`, `time__is_night`, `wx__condition` | ≈ 0 | ≤ 0.007 |

The magnitudes are larger than in week 3 because the model is stronger and the test block is a single decile. **The top five are exactly the five columns that carry a cap** (105 km/h, 480 min, 420 km, hour 23, stop 22). The retrained model leans on the suspected artifact at least as much as before (post-mortem, L1). This is the final-fold model to hand over, but not a replacement for the planned week 7 refit on all 2,400 legs.

## 6. What this changes

1. **Reporting:** scores come with the walk-forward range, not as single numbers. The conservative figure to quote is in `leakage_postmortem.md` §1.
2. **Week 7 final evaluation:** a test PR-AUC within about 0.75–0.87 is consistent with this model; below about 0.70 would be a real signal (for example, the holdout comes from a different period).
3. **Week 9 slices:** prioritise Midwest, Mountain and Clear-weather non-extreme legs.
4. **Still blocked on `departure_ts`** for a genuine date-ordered walk-forward with a real 1-day embargo. The splitter is ready.
