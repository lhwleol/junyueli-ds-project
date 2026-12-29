# Slice-Based Failure Mode Mapping

**Author:** Junyue Li
**Stage:** Week 9 · Task 1
**Run:** `python scripts/slice_analysis.py` (~2 min) · redraw figures only: `--figures-only`

**Outputs (`docs/week9/`):**
- `slice_metrics.csv`: every slice × both views
- `slice_worst.csv`
- `oof_predictions.csv`
- `figures/slice_roc_auc.png`
- `figures/slice_recall_vs_capshare.png`

---

## 1. Summary

**The model fails in one pattern, and it shows up in five slices.** These are its worst:

| | Slice | What goes wrong |
|---|---|---|
| 🔴 1 | **Night departures, 00:00–05:59** | No skill at all |
| 🔴 2 | **Clear weather** | Catches about 1 late leg in 3 |
| 🔴 3 | **Light vans** | Catches about 1 late leg in 3 |
| 🔴 4 | **Morning departures, 06:00–11:59** | Catches about 1 late leg in 3 |
| 🟠 5 | **Mountain region** | Misses even some of its capped late legs; small sample |

**The common cause:** the model only recognises capped legs. A slice's recall almost equals the share of its late legs that carry a capped value. Across the 25 slices the correlation is **r = 0.97**. In the worst slices, most late legs are ordinary, uncapped legs, so the model cannot see them.

**These are not niche slices.** Clear weather and light vans are each about **65% of all legs**, and the most common leg of all (clear weather + light van) is in both. The failure is in the core of the fleet, not at the edges.

**On non-extreme legs, no slice is significantly better or worse.** All are near ROC-AUC 0.5, consistent with no skill outside the cap cluster. There is one possible pocket of signal (Heavy Rigid trucks); it is treated as a hypothesis, not a finding (§5).

**Calibration holds in every slice:** the calibrated probability is within ±0.04 of the observed late rate. The model is honest about its risk even where it can't rank legs.

## 2. Method

**Predictions.** The selected week 4 model configuration, scored **out-of-fold** on all 2,400 train and validation legs. Using 5-fold × 2 repeats, each leg is scored by models that never saw it. Calibrated probabilities are cross-fitted (isotonic calibration fitted inside each training fold only). The test split stays closed, since it was scored once in week 7. Using out-of-fold predictions gives every slice **4× more legs** than the validation split alone.

**Slices:**

| Dimension | Slices |
|---|---|
| Region | 6 regions |
| Weather | 6 conditions, plus missing |
| Vehicle | 5 classes, plus missing |
| Time of day | night 00–05, morning 06–11, afternoon 12–17, evening 18–22, **23:00 separately** (the clipped/capped hour found in week 2), plus missing |

Missing values are kept as their own slice, so missingness can show up as a failure mode.

**Two views:**
- **All legs:** the conditional view, valid only if the caps are real.
- **Non-extreme legs:** the realistic view, with caps treated as a pipeline artifact.

**Metrics per slice:**
- **Counts:** legs, late legs, base rate, and share of the slice's late legs that are capped.
- **Ranking quality:** ROC-AUC and PR-AUC with bootstrap 95% CIs. PR-AUC lift = PR-AUC ÷ base rate, so slices with different base rates can be compared.
- **At the operating rule** (dispatcher "Likely late", calibrated p ≥ 0.65): recall with Wilson CI, precision, false-negative rate.
- **Calibration gap:** mean calibrated p minus observed late rate.

**What counts as "degraded":** the slice's ROC-AUC CI lies entirely below the overall ROC-AUC, **or** its recall CI lies entirely below overall recall. Slices with fewer than 30 legs or fewer than 5 late legs report counts only.

## 3. Slice table: all legs (conditional view)

**Overall:** 2,400 legs, 415 late (17.3%). ROC-AUC 0.880 (0.854–0.904). Recall 0.72, precision 0.94.

🔴 = degraded (CI below overall) · 🟠 = degraded on recall only

| Dimension | Slice | Legs | Late | Base rate | Late legs capped | ROC-AUC (95% CI) | PR-AUC lift | Recall (95% CI) | Precision | Cal. gap |
|---|---|---|---|---|---|---|---|---|---|---|
| Region | Midwest | 458 | 76 | 16.6% | 70% | 0.816 (0.74–0.89) | 4.2× | 0.70 (0.59–0.79) | 0.91 | +0.00 |
| Region | 🟠 **Mountain** | 134 | 19 | 14.2% | 58% | 0.826 (0.69–0.93) | 4.8× | **0.37** (0.19–0.59) | 0.78 | −0.02 |
| Region | Northeast | 435 | 67 | 15.4% | 78% | 0.905 (0.85–0.95) | 5.4× | 0.73 (0.62–0.82) | 0.96 | +0.01 |
| Region | Southeast | 442 | 78 | 17.6% | 85% | 0.926 (0.87–0.97) | 5.0× | 0.83 (0.74–0.90) | 0.93 | +0.02 |
| Region | Southwest | 456 | 93 | 20.4% | 78% | 0.894 (0.84–0.94) | 4.2× | 0.74 (0.65–0.82) | 0.95 | −0.01 |
| Region | West Coast | 475 | 82 | 17.3% | 73% | 0.874 (0.81–0.93) | 4.7× | 0.70 (0.59–0.78) | 0.95 | −0.01 |
| Weather | 🔴 **Clear** | 1,546 | 112 | 7.2% | 44% | **0.690** (0.62–0.76) | 6.5× | **0.34** (0.26–0.43) | 0.83 | +0.00 |
| Weather | Fog | 140 | 56 | 40.0% | 88% | 0.922 (0.87–0.97) | 2.1× | 0.84 (0.72–0.91) | 0.89 | +0.01 |
| Weather | Heavy Rain | 123 | 45 | 36.6% | 84% | 0.934 (0.87–0.98) | 2.3× | 0.82 (0.69–0.91) | 0.93 | +0.00 |
| Weather | Light Rain | 143 | 52 | 36.4% | 94% | 0.989 (0.96–1.00) | 2.7× | 0.92 (0.82–0.97) | 1.00 | −0.00 |
| Weather | Severe Storm | 133 | 51 | 38.3% | 88% | 0.955 (0.91–0.99) | 2.5× | 0.86 (0.74–0.93) | 0.96 | −0.00 |
| Weather | Snow | 152 | 67 | 44.1% | 91% | 0.960 (0.91–1.00) | 2.2× | 0.94 (0.86–0.98) | 1.00 | −0.01 |
| Weather | missing | 163 | 32 | 19.6% | 75% | 0.848 (0.73–0.95) | 3.9× | 0.72 (0.55–0.84) | 0.92 | −0.01 |
| Vehicle | Articulated | 139 | 66 | 47.5% | 88% | 0.940 (0.88–0.99) | 2.0× | 0.82 (0.71–0.89) | 0.96 | −0.04 |
| Vehicle | Heavy Rigid | 181 | 84 | 46.4% | 90% | 0.961 (0.93–0.99) | 2.0× | 0.95 (0.88–0.98) | 0.94 | +0.01 |
| Vehicle | 🔴 **Light Van** | 1,574 | 114 | 7.2% | 43% | **0.690** (0.62–0.76) | 6.7× | **0.33** (0.25–0.42) | 0.88 | +0.00 |
| Vehicle | Medium Rigid | 151 | 60 | 39.7% | 93% | 0.969 (0.94–1.00) | 2.4× | 0.92 (0.82–0.96) | 0.98 | −0.01 |
| Vehicle | Refrigerated | 169 | 55 | 32.5% | 84% | 0.893 (0.83–0.95) | 2.4× | 0.84 (0.72–0.91) | 0.87 | +0.01 |
| Vehicle | missing | 186 | 36 | 19.4% | 83% | 0.924 (0.85–0.99) | 4.7× | 0.75 (0.59–0.86) | 0.96 | +0.01 |
| Time | 🔴 **night 00–05** | 460 | 17 | 3.7% | **0%** | **0.456** (0.34–0.57) | 1.3× | **0.00** (0.00–0.18) | — | +0.01 |
| Time | 🔴 **morning 06–11** | 527 | 39 | 7.4% | 41% | **0.709** (0.59–0.82) | 7.2× | **0.36** (0.23–0.52) | 1.00 | −0.00 |
| Time | afternoon 12–17 | 591 | 99 | 16.8% | 67% | 0.835 (0.77–0.89) | 4.4× | 0.64 (0.54–0.72) | 0.94 | −0.01 |
| Time | evening 18–22 | 482 | 82 | 17.0% | 83% | 0.914 (0.86–0.96) | 5.2× | 0.73 (0.63–0.82) | 0.97 | +0.01 |
| Time | 23:00 (clipped hour) | 180 | 140 | 77.8% | 100% | 0.871 (0.78–0.95) | 1.2× | 0.96 (0.92–0.99) | 0.92 | +0.01 |
| Time | missing | 160 | 38 | 23.8% | 66% | 0.856 (0.75–0.94) | 3.5× | 0.74 (0.58–0.85) | 0.93 | −0.01 |

![Slice ROC-AUC](figures/slice_roc_auc.png)

## 4. The five worst slices

The ranking takes the slices flagged as degraded, then orders them by combined ROC-AUC and recall shortfall.

### 🔴 1. Night departures (00:00–05:59): a complete blind spot
- **460 legs, 17 late (3.7%). ROC-AUC 0.456 (0.34–0.57), no better than chance. Recall 0 of 17.**
- **None of its late legs is capped.** The model has nothing to recognise, so every night-time late leg is missed.
- **Possible data cause:** in week 2 we found departure hours clipped into 23:00, and the 23:00 slice is 78% late. Some real night-time late legs may have been shifted into hour 23, leaving the 00–05 slice with only "ordinary" lates. *Hypothesis to check with the data team.*

### 🔴 2. Clear weather: the majority of legs, a third of the late legs caught
- **1,546 legs (64% of all), 112 late (7.2%). ROC-AUC 0.690 (0.62–0.76). Recall 0.34 (0.26–0.43).**
- Only 44% of its late legs are capped, against 84–94% in every adverse-weather slice.
- **74 of the 115 late legs the model misses overall are clear-weather legs.**
- The adverse-weather slices *look* excellent (ROC-AUC 0.92–0.99), but only because their late legs are almost all capped. As found in week 6, weather and the cap cluster overlap.

### 🔴 3. Light vans: the same failure, seen through vehicle type
- **1,574 legs (66%), 114 late (7.2%). ROC-AUC 0.690 (0.62–0.76). Recall 0.33 (0.25–0.42).**
- Only 43% of late legs are capped, against 84–93% for every other vehicle class.
- **Overlap with Clear:** 1,105 legs are both clear-weather *and* light-van. That subgroup is 4.7% late, and **only 15% of its late legs are capped**. Clear weather and light vans are largely the same "ordinary leg" seen from two angles, not two independent failures.

### 🔴 4. Morning departures (06:00–11:59)
- **527 legs, 39 late (7.4%). ROC-AUC 0.709 (0.59–0.82). Recall 0.36 (0.23–0.52)**, though precision is 1.00 on the 14 legs it flags.
- 41% of late legs are capped. The model is right when it fires but rarely fires.
- Afternoon (0.64 recall) and evening (0.73) are progressively better as their share of capped late legs rises (67%, 83%).

### 🟠 5. Mountain region: small, and the one slice worse than its cap share predicts
- **134 legs (the smallest region), 19 late. Recall 0.37 (0.19–0.59)**, below the overall 0.72. Its ROC-AUC (0.83, CI 0.69–0.93) overlaps the overall.
- **The only slice clearly below the diagonal** in the recall vs. cap-share figure. 58% of its late legs are capped, but only 37% are caught, so even some capped Mountain legs are missed.
- **Small sample (19 late legs).** It is also the region where external weather and traffic data would be sparsest (week 6 scoping). Flag for monitoring, not a confirmed defect.

![Recall vs cap share](figures/slice_recall_vs_capshare.png)

## 5. Slice table: non-extreme legs (realistic view)

**Overall:** 1,976 legs, 100 late (5.1%). ROC-AUC **0.533** (0.46–0.60). Recall 0.06.

| Dimension | Slice | Legs | Late | ROC-AUC (95% CI) | Recall |
|---|---|---|---|---|---|
| Region | Midwest | 382 | 23 | 0.424 (0.28–0.57) | 0.04 |
| Region | Mountain | 117 | 8 | 0.614 (0.44–0.80) | 0.00 |
| Region | Northeast | 363 | 15 | 0.607 (0.44–0.77) | 0.00 |
| Region | Southeast | 353 | 12 | 0.558 (0.34–0.78) | 0.08 |
| Region | Southwest | 360 | 20 | 0.534 (0.39–0.70) | 0.05 |
| Region | West Coast | 401 | 22 | 0.549 (0.40–0.71) | 0.14 |
| Weather | Clear | 1,424 | 63 | 0.464 (0.39–0.54) | 0.00 |
| Weather | Fog | 83 | 7 | 0.731 (0.44–0.97) | 0.14 |
| Weather | Heavy Rain | 76 | 7 | 0.764 (0.49–0.97) | 0.14 |
| Weather | Light Rain | 90 | 3 | too small | — |
| Weather | Severe Storm | 80 | 6 | 0.716 (0.45–0.99) | 0.00 |
| Weather | Snow | 91 | 6 | 0.559 (0.12–0.99) | 0.50 |
| Weather | missing | 132 | 8 | 0.431 (0.19–0.69) | 0.00 |
| Vehicle | Articulated | 79 | 8 | 0.607 (0.25–0.97) | 0.13 |
| Vehicle | **Heavy Rigid** | 96 | 8 | **0.892 (0.69–1.00)** | 0.50 |
| Vehicle | Light Van | 1,449 | 65 | 0.470 (0.40–0.55) | 0.00 |
| Vehicle | Medium Rigid | 92 | 4 | too small | — |
| Vehicle | Refrigerated | 113 | 9 | 0.569 (0.30–0.83) | 0.11 |
| Vehicle | missing | 147 | 6 | 0.563 (0.29–0.85) | 0.00 |
| Time | night 00–05 | 440 | 17 | 0.459 (0.35–0.58) | 0.00 |
| Time | morning 06–11 | 494 | 23 | 0.512 (0.37–0.65) | 0.04 |
| Time | afternoon 12–17 | 512 | 33 | 0.524 (0.41–0.65) | 0.03 |
| Time | evening 18–22 | 403 | 14 | 0.521 (0.32–0.74) | 0.00 |
| Time | missing | 127 | 13 | 0.609 (0.37–0.81) | 0.31 |

**Reading:**
- **No slice's CI lies below the overall** (which is itself ≈ chance). In the realistic view, every slice is a "worst slice": the model has no skill anywhere outside the cap cluster.
- **Possible pocket, not a finding.** Adverse weather (0.72–0.76) and Heavy Rigid (0.89) are nominally above chance. With ~23 slices tested, about 1 would cross a 95% threshold by luck. Heavy Rigid's interval corrected for multiple testing (99.8%) is 0.51–1.00, on only 8 late legs. *A hypothesis for task 2, not a finding.*

## 6. What the slices tell us

| Observation | Implication |
|---|---|
| Recall per slice ≈ share of its late legs that are capped (r = 0.97, 25 slices) | The model has **one** failure mode, not many. Anything that moves the cap mix (a pipeline fix, a new region, a season) moves performance with it. |
| Clear weather, light van and morning cover the bulk of the fleet | Most late legs the business would care about are in the slices the model can't see: 82% of the 115 missed late legs are uncapped. |
| Adverse weather and heavy vehicles look excellent on all legs | It comes from the cap overlap, not weather skill (consistent with week 6). These slices would collapse if the caps were fixed. |
| Night slice has zero capped late legs, and 23:00 is 78% late | Possible hour-clipping artifact moving late night legs into 23:00. Check with the data team. |
| Calibration within ±0.04 in all slices | Dispatcher wording (week 8) stays truthful per slice; the problem is ranking, not probability level. |

## 7. Limitations

- **Out-of-fold, not live, predictions.** Each fold's model is trained on 80% of the data, so the scores are slightly pessimistic compared with the deployed model, uniformly across slices.
- **Many comparisons:** 25 slices × 2 views. A slice is only called degraded when its CI excludes the overall value, and the conclusions rest on the five slices whose shortfalls are large, consistent, and explained by one mechanism.
- **Small slices:** Mountain (19 late) and every non-extreme slice (3–65 late) have wide intervals.
- **Single-dimension slices only.** Intersections are not yet mapped, apart from Clear × Light Van in §4. That is the natural next step (task 2: error analysis and root causes).
