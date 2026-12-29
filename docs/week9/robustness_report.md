# Robustness Report: Temporal Shift, Distribution Shift & Input Sensitivity

**Author:** Junyue Li
**Stage:** Week 9 · Task 2
**Run:** `python scripts/robustness.py` (~3 min) · redraw figures only: `--figures-only`

**Outputs (`docs/week9/`):**
- `robustness_temporal.csv`
- `robustness_shift_scenarios.csv`
- `robustness_perturbations.csv`
- `robustness_feature_ranking.csv`
- `robustness_baseline.csv` (unperturbed metrics)
- `robustness_leg_order_evidence.csv`
- `figures/temporal_degradation.png`, `shift_scenarios.png`, `perturbation_sensitivity.png`

**Model:** the selected week 4 model (gradient boosting, reduced features v1.1.0). The test split stays closed.

---

## Briefing for the dispatch operations lead (plain language)

**1. Does the model get worse over time?** We don't have real dates, so we used the order of the leg IDs as a stand-in for time. We trained the model on the earliest 960 legs, then checked it on six later batches of 240.

The shaded band in the chart is the normal range you'd expect from chance alone (0.77–0.85).
- Three batches scored slightly **above** that range (0.85–0.87).
- One scored **below** it (batch 5, 0.74).
- Two were inside.

The ups and downs go both ways, and every batch's own uncertainty range overlaps the normal band. **So there's no sign of steady decline.** But the leg-ID order is unrelated to lateness or to the data issues (checked statistically), so **this doesn't prove the model will hold up over real months.** That can only be checked once departure dates are recorded.

**2. What could break it?** The model mostly recognises late legs through a few values stuck at a recording limit (the "capped" values). If the data team fixes that recording issue, the model would catch about **1 in 17** late legs instead of 3 in 4. More ordinary legs in the mix would also lower how many late legs it catches: dry weather, light vans, night departures.

**3. Which inputs matter most if they're wrong?** Three inputs cause the biggest swings in alerts:

| # | Input | What goes wrong if it's off | Size of the effect |
|---|---|---|---|
| 1 | **Average speed** (telematics) | A speed sensor reading 20% high adds false alarms | Out of every 600 legs, **+23 false alerts**. Alert accuracy falls from about 9 in 10 to 7 in 10. Reading low makes the model miss more late legs. |
| 2 | **Leg distance** | Noisy or wrong distances | **+17 false alerts** per 600 legs. Accuracy about 7.4 in 10. |
| 3 | **Scheduled delivery window** | Wrong window times | Smaller: **+5 false alerts** per 600 legs |

Missing values (for example a telematics dropout) do little harm.

**What we'd ask of you:**
- Have speed sensors checked if alert volume jumps suddenly.
- Expect weaker coverage on quiet, ordinary days.
- Don't treat a quiet board as "all on time".

---

## 1. Summary

| Test | Result | Severity |
|---|---|---|
| **A. Temporal shift** (train on the earliest legs, score later windows) | **No detectable degradation.** PR-AUC 0.74–0.87 across 6 later windows; trend ρ = −0.60, p = 0.21; every window's CI overlaps the random-split reference (0.81). **But leg_id is not real time** (week 5), so this can't rule out real-world drift. | Inconclusive by design |
| **B. Distribution shift** (simulated degradation curves) | **Fixing the cap artifact upstream is a cliff:** PR-AUC **0.81 → 0.17**, recall **0.72 → 0.06**. Fleet mix and season move PR-AUC by up to 0.16–0.18. **A rising late rate breaks calibration**: ×3 → the model under-predicts by 7.6 points. | 🔴 High |
| **C. Input perturbations** | **Ranking (PR-AUC) is robust:** every perturbation moves it by ≤ 0.03. **Alerting is not:** a +20% speed-sensor bias cuts alert precision **0.88 → 0.70** (+23 false alerts per 600 legs); noisy distances → 0.74. | 🟠 Medium |

**Most sensitive features** (by operational swing): **avg_speed_kmh > leg_distance_km** > scheduled window > weather ≈ departure hour > stop position ≈ vehicle class. `region` has no effect because it isn't in the reduced feature set.

## 2. A. Temporal shift (pseudo-time)

**Design.** Real departure timestamps are unavailable (fixed project constraint), so **leg_id order stands in for time**. The model is trained on the earliest 40% of train+validation legs (960). It then scores the following 1,440 legs in 6 consecutive windows of 240. The reference is the same model trained on 960 *random* legs (10 repeats). A model that degrades with "time" would show falling PR-AUC as the windows move further from training.

![Temporal degradation](figures/temporal_degradation.png)

| Window (legs after training) | Late / legs | Capped share | PR-AUC, all legs (95% CI) | ROC-AUC | Recall @ 0.656 | PR-AUC, non-extreme |
|---|---|---|---|---|---|---|
| 1 (240) | 44 / 240 | 21.7% | 0.854 (0.76–0.94) | 0.911 | 0.80 | 0.060 |
| 2 (480) | 44 / 240 | 18.8% | 0.866 (0.78–0.94) | 0.921 | 0.77 | 0.080 |
| 3 (720) | 47 / 240 | 18.3% | 0.873 (0.79–0.95) | 0.911 | 0.79 | 0.277 |
| 4 (960) | 41 / 240 | 16.7% | 0.826 (0.72–0.91) | 0.895 | 0.73 | 0.095 |
| 5 (1,200) | 35 / 240 | 15.0% | 0.737 (0.58–0.88) | 0.859 | 0.77 | 0.273 |
| 6 (1,440) | 44 / 240 | 17.5% | 0.831 (0.72–0.92) | 0.881 | 0.77 | 0.139 |
| Random-split reference | | | 0.808 | | | 0.127 |

**Does PR-AUC fall outside the random-split reference band?**
- **All legs (band 0.768–0.847):** windows 1–3 sit **above** it (0.854, 0.866, 0.873), window 5 **below** it (0.737), and windows 4 and 6 inside. Movement goes in both directions, and **every window's own 95% CI overlaps the band.** The band only reflects training-sample variation (10 random splits scored on 1,440 legs), while each window has 240 legs and so more sampling noise. These excursions are what that noise looks like, not degradation.
- **Non-extreme legs (band 0.069–0.186):** window 1 is below (0.060) and windows 3 and 5 are above (0.277, 0.273), all with very wide CIs from 7–11 late legs.

**Evidence that leg_id order approximates event time:** none. Spearman correlation with lateness is ρ = 0.015 (p = 0.46), and with being capped ρ = 0.003 (p = 0.87), on 2,400 legs (`robustness_leg_order_evidence.csv`, recomputed every run in `leg_order_evidence()`). Week 5 also found walk-forward folds on leg_id behave like random folds. **No timestamp exists to validate the proxy.**

**Reading:**
- There's no significant trend (all legs ρ = −0.60, p = 0.21, 6 windows), and every window's CI overlaps the random reference.
- The weakest window (5) also has the lowest capped share (15%), which matches the cap-share curve in §3.
- Non-extreme legs stay near the base rate (~0.05), with noise from only 7–11 late legs per window.
- **Caveat:** since leg_id behaves like a random order (week 5), "no degradation" here mostly confirms there's no hidden ordering effect in the IDs. **True temporal robustness can't be tested without timestamps.** The scenario curves in §3 stand in for the shifts time would bring.

## 3. B. Distribution shift: degradation curves

**Design.** The out-of-fold predictions on 2,400 legs (from task 1) are re-sampled so that one property of the evaluation population changes. Each point is 200 resamples of 2,400 legs.
- **Scenarios 1–4** are covariate shifts: the chance of being late *given a leg* is held fixed.
- **Scenario 5** is a prior shift: non-extreme legs become later more often, which is what heavier congestion would do.

![Shift scenarios](figures/shift_scenarios.png)

| Scenario | Today | Shifted to | PR-AUC (5–95%) | ROC-AUC | Recall @ "Likely late" | Precision | Calibration gap |
|---|---|---|---|---|---|---|---|
| — (today) | | | **0.81** (0.78–0.84) | 0.88 | 0.72 | 0.93 | +0.00 |
| **1 Capped-leg share** (cap artifact fixed upstream) | 17.7% | 10% | 0.71 | 0.82 | 0.60 | 0.93 | +0.00 |
| | | 5% | 0.56 | 0.73 | 0.44 | 0.92 | +0.00 |
| | | **0%** | **0.17** (0.12–0.23) | **0.53** | **0.06** | 0.74 | +0.00 |
| 2 Adverse-weather share (season) | 28.8% | 5% (dry season) | 0.63 (0.57–0.68) | 0.77 | 0.51 | 0.89 | +0.00 |
| | | 60% (wet/winter) | 0.88 | 0.93 | 0.83 | 0.95 | +0.00 |
| 3 Light-van share (fleet mix) | 65.6% | 90% | 0.65 (0.60–0.70) | 0.79 | 0.53 | 0.92 | +0.00 |
| | | 30% | 0.88 | 0.93 | 0.83 | 0.94 | +0.00 |
| 4 Night-departure share 00–05 | 19.2% | 50% | 0.73 (0.68–0.77) | 0.83 | 0.64 | 0.92 | +0.00 |
| **5 Late rate on non-extreme legs** (prior shift) | ×1 (5.1%) | ×2 | 0.74 | 0.81 | 0.60 | 0.94 | **−0.037** |
| | | **×3** | 0.71 (0.68–0.73) | 0.76 | **0.51** | 0.94 | **−0.076** |

**What the curves show:**
1. **The cap cliff is the dominant risk.** Performance is nearly linear in the capped share down to 10%, then collapses. At 0% capped (the pipeline fixed), the model is at chance: ROC-AUC 0.53, PR-AUC 0.17 against a 0.05 base rate. That's the realistic baseline from weeks 5–7, reached through the scenario the project considers *most likely*.
2. **Every "ordinary-leg" shift degrades the model:** a dry season, more light vans, more night departures. This is the task 1 finding (the worst slices are the ordinary legs) restated as a forecast. The model looks *better* in bad-weather seasons only because those late legs are more often capped.
3. **Calibration survives covariate shift, but not prior shift.** Under scenarios 1–4 the calibrated probability stays within ±0.004 of the observed rate. That's expected, since the chance of being late *given a leg* doesn't change. If ordinary legs become later more often (scenario 5), the model **under-predicts**: by 3.7 points at ×2 and 7.6 points at ×3. Recall falls to 0.51, and "Rarely late — about 1 in 20" would become untrue. This is exactly the drift trigger planned in week 8 (R10).
4. **Precision of alerts is stable** (0.89–0.95) in every scenario except the cap cliff (0.74). When the model alerts, it is usually right. Shifts mainly cost recall.

**Limitation:** resampling assumes the leg-to-outcome relationship stays fixed (except scenario 5). Real shifts can also change that relationship, so these curves are a **best case**.

## 4. C. Input-perturbation sensitivity

**Design.** The selected model re-scores the **600 held-out validation legs** after the raw inputs are corrupted, then features are rebuilt with the production feature code. Each setting is averaged over 10 seeds.

**Baseline:** PR-AUC 0.775, precision 0.876, recall 0.750 at threshold 0.656, 11 false alerts.

| Perturbation | Levels | What it simulates |
|---|---|---|
| Gaussian noise | 0.01–0.5 × column SD (integer columns rounded) | Sensor / entry noise |
| Set missing | 5–50% of legs, per column | Telemetry dropouts |
| Category swap | 5–50% of legs | Wrong vehicle / weather / region entry |
| Speed-sensor bias | −20% … +20% | Miscalibrated GPS / odometer |
| Cap injection | 1–20% of uncapped legs given speed = 105 km/h | The pipeline capping **more** legs |

![Perturbation sensitivity](figures/perturbation_sensitivity.png)

### 4.1 Feature ranking

All deltas are measured against the **unperturbed validation baseline** (`robustness_baseline.csv`): PR-AUC 0.775, precision 0.876, recall 0.750, 89 alerts, 11 false alerts. The first submission used the region category-swap rows as a stand-in baseline; region isn't a model input, so the values matched, but the baseline is now computed explicitly.

Ranked by operational swing (worst change in alert precision across all settings). PR-AUC swings are shown for comparison.

| Rank | Feature | Worst Δ alert precision | Extra false alerts / 600 | Worst Δ recall | Δ PR-AUC (moderate) | Worst Δ PR-AUC | Worst setting |
|---|---|---|---|---|---|---|---|
| **1** | **avg_speed_kmh** | **−0.180** | **+23** | **−0.077** | −0.004 | −0.018 | **+20% sensor bias** (precision 0.70); cap injection 20% (0.71); −20% bias cuts recall to 0.67 |
| **2** | **leg_distance_km** | **−0.140** | **+17** | −0.023 | **−0.016** | **−0.029** | Noise 0.5 SD (precision 0.74) |
| 3 | scheduled_window_minutes | −0.048 | +5 | −0.025 | −0.004 | −0.011 | Noise 0.5 SD |
| 4 | weather_condition | −0.041 | +4 | −0.035 | −0.002 | −0.011 | 50% category swap |
| 5 | departure_hour | −0.039 | +4 | −0.018 | −0.006 | −0.014 | Noise 0.5 SD |
| 6 | stop_sequence_position | −0.012 | +1 | −0.026 | −0.002 | −0.003 | Noise 0.5 SD |
| 7 | vehicle_class | −0.009 | +1 | −0.015 | −0.001 | −0.004 | 50% category swap |
| 8 | region | 0 | 0 | 0 | 0 | 0 | Not in the reduced feature set |

Moderate level = 0.1 SD noise / 10% missing / 10% swap.

### 4.2 Why ranking is robust but alerting is not

- **Redundant caps protect the ranking.** About half of capped legs (232 of 424) carry **two or more** capped values, and those legs are 96–98% late, against 50% for single-cap legs. Corrupting one value usually leaves another cap in place, so the leg keeps its high score. That's why PR-AUC barely moves (≤ 0.03), even when the noise knocks values off their exact cap.
- **Alerts are fragile in the other direction: false alerts.** Pushing *uncapped* legs towards the cap region creates new alerts on on-time legs. That happens with a speed sensor reading 10–20% high, cap injection, or large distance noise. PR-AUC hardly notices a few extra false positives, but a dispatcher would: **+23 false alerts per 600 legs is about 2 extra false alarms for every 5 real ones** (precision 0.88 → 0.70).
- **A speed sensor reading low** (−20%) does the opposite: recall falls to 0.67, as capped-speed legs drop below the cap.
- **Missing data is handled gracefully** (≤ 0.014 PR-AUC at 50% missing), because gradient boosting routes missing values natively and early speed has an explicit missing-value flag (week 3).

## 5. Implications and recommended monitors

| Risk found | Trigger to monitor in production | Action |
|---|---|---|
| **Cap cliff** (B1): performance follows the share of capped legs | **Share of legs with any capped value**, daily. Alarm if it falls below **10%** or moves by more than 5 points week on week. | Treat as an upstream pipeline change: freeze alerts (shadow mode, week 8), recalibrate, re-run the slice and robustness checks |
| **Prior shift** (B5) breaks calibration | Observed late rate per risk band vs promised range (week 8, R10). Alarm if the non-extreme late rate exceeds **8%** (×1.5). | Recalibrate (scores + outcomes only, no retraining) |
| **Speed-sensor bias** (C, rank 1) | Median avg_speed per vehicle class vs a 4-week baseline; alarm at **±5%** | Check telematics calibration before trusting alerts |
| **Distance noise** (C, rank 2) | Planned vs recorded distance difference; share of distances exactly 420 | Data-validation rule at ingestion |
| **Fleet / season mix** (B2–B4) | Shares of light vans, clear weather and night departures | Expect lower recall when ordinary legs dominate; report recall by slice (task 1) |
| **Cap injection** (C) | New values appearing exactly at a cap that weren't capped before | Flag at ingestion; such legs show the week 8 "Data check" badge |

## 6. Limitations

- **No real time axis.** The temporal test uses leg_id order, which isn't time. All "future" shifts are simulated.
- **Scenario curves are best-case:** they keep the leg-to-outcome relationship fixed, except the prior-shift scenario.
- **Perturbations are univariate and independent.** Real sensor faults can be correlated, e.g. speed and distance from the same GPS unit.
- **Small samples:** perturbation results use 600 validation legs (104 late), and alert counts per setting are small (± a few legs). The 10-seed averages smooth the noise, but they don't add data.
