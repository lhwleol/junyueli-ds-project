# Fairness Audit Memo: Per-Zone Disparity in Late-Leg Alerts

**Author:** Junyue Li
**Stage:** Week 9 · resubmission item 1
**Run:** `python scripts/fairness_audit.py` (needs `docs/week9/oof_predictions.csv` from `scripts/slice_analysis.py`)

**Outputs (`docs/week9/`):**
- `fairness_zone_metrics.csv`: per zone, both views
- `fairness_other_slices.csv`: vehicle, weather, time of day
- `fairness_zone_diagnostics.csv`
- `figures/fairness_fnr_by_zone.png`

**Risk register:** `docs/week9/risk_register.md`

---

## 1. Question and answer

**Do late legs in some zones get proactive alerts less often than in others?**

**Yes, in one zone: Mountain.**
- **Recall 0.37** (95% CI 0.19–0.59), against 0.74 in all other zones.
- **False-negative rate 0.63**, which is **2.3× the overall 0.28**.
- **Equal opportunity difference −0.37** (95% CI −0.55 to −0.15).
- Fisher p = 0.001, still significant after Holm correction across the 6 zones (p = 0.006).

**The other five zones:**
- No significant gap.
- Southeast looks *better* (recall 0.83, FNR 0.6×), but only before correction (unadjusted p = 0.017, Holm p = 0.084).
- False-positive rates don't differ significantly in any zone (0.5–1.7%, all Holm p = 1.0).

**In the realistic view (non-extreme legs), the zones are "equal" only because the model fails everywhere.** It catches between 0% and 14% of late legs in every zone, with no significant gap. That is parity by failure, not fairness.

## 2. Definitions

**Alerting rule:** dispatcher "Likely late", calibrated p ≥ 0.65 (week 8).

**Data:** out-of-fold predictions on 2,400 train+validation legs (415 late), each leg scored by models that never saw it. The test split stays closed.

| Measure | Definition | Why it matters here |
|---|---|---|
| Recall (true-positive rate) | Late legs alerted ÷ late legs | Chance that a late delivery gets a proactive alert |
| **False-negative rate (FNR)** | 1 − recall | Late legs the dispatcher is **not** warned about |
| **Equal opportunity difference (EOD)** | recall(zone) − recall(all other zones) | 0 = every zone's late legs are equally likely to be caught |
| FNR gap / ratio | FNR(zone) − FNR(overall), and FNR(zone) ÷ FNR(overall) | Size of the disadvantage in operational terms |
| False-positive rate, precision | Alerts on on-time legs ÷ on-time legs; true alerts ÷ alerts | Whether a zone gets more false alarms (equalised-odds check) |

**Statistics:**
- **Wilson 95% CIs** for every rate.
- **Newcombe (Wilson-based) 95% CI** for the equal opportunity difference.
- **Fisher exact test**, each zone against the other zones.
- **Holm correction** across the zones within each dimension.

**"Significantly worse"** = Holm-adjusted p < 0.05 **and** recall below the other zones.

## 3. Results by zone

![FNR by zone](figures/fairness_fnr_by_zone.png)

### 3.1 All legs (conditional view: caps treated as valid)

Overall: 415 late, recall 0.723, **FNR 0.277**, FPR 1.1%.

| Zone | Legs | Late | Recall (95% CI) | FNR (95% CI) | FNR × overall | EOD vs other zones (95% CI) | p (Fisher) | p (Holm) | FPR | Precision | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Midwest | 458 | 76 | 0.697 (0.59–0.79) | 0.303 (0.21–0.41) | 1.09 | −0.031 (−0.15, +0.07) | 0.574 | 1.000 | 1.3% | 0.91 | no significant gap |
| **Mountain** | **134** | **19** | **0.368 (0.19–0.59)** | **0.632 (0.41–0.81)** | **2.28** | **−0.371 (−0.55, −0.15)** | **0.001** | **0.006** | 1.7% | 0.78 | 🔴 **significantly worse** |
| Northeast | 435 | 67 | 0.731 (0.62–0.82) | 0.269 (0.18–0.39) | 0.97 | +0.010 (−0.12, +0.11) | 1.000 | 1.000 | 0.5% | 0.96 | no significant gap |
| Southeast | 442 | 78 | 0.833 (0.74–0.90) | 0.167 (0.10–0.27) | 0.60 | +0.136 (+0.03, +0.22) | 0.017 | 0.084 | 1.4% | 0.93 | better before correction only |
| Southwest | 456 | 93 | 0.742 (0.65–0.82) | 0.258 (0.18–0.35) | 0.93 | +0.025 (−0.08, +0.12) | 0.694 | 1.000 | 1.1% | 0.95 | no significant gap |
| West Coast | 475 | 82 | 0.695 (0.59–0.78) | 0.305 (0.22–0.41) | 1.10 | −0.035 (−0.15, +0.07) | 0.582 | 1.000 | 0.8% | 0.95 | no significant gap |

### 3.2 Non-extreme legs (realistic view: caps treated as a pipeline artifact)

Overall: 100 late, recall 0.06, **FNR 0.94**.

| Zone | Late | Recall (95% CI) | FNR | p (Holm) | Verdict |
|---|---|---|---|---|---|
| Midwest | 23 | 0.04 (0.01–0.21) | 0.96 | 1.00 | no significant gap |
| Mountain | 8 | 0.00 (0.00–0.32) | 1.00 | 1.00 | no significant gap |
| Northeast | 15 | 0.00 (0.00–0.20) | 1.00 | 1.00 | no significant gap |
| Southeast | 12 | 0.08 (0.02–0.35) | 0.92 | 1.00 | no significant gap |
| Southwest | 20 | 0.05 (0.01–0.24) | 0.95 | 1.00 | no significant gap |
| West Coast | 22 | 0.14 (0.05–0.33) | 0.86 | 0.71 | no significant gap |

## 4. Why Mountain is worse

`region` is **not** a model input (the reduced feature set excludes it), so the gap comes from how Mountain legs differ in the features the model does use.

| | Mountain | All zones |
|---|---|---|
| Late legs that carry any capped value | 58% (11 of 19) | 76% |
| Recall on **capped** late legs | **0.64** (7 of 11) | 0.93 |
| Recall on **uncapped** late legs | 0.00 (0 of 8) | 0.06 |
| Capped late legs with only **one** capped value | **55%** | 31% |
| Mean capped values per capped late leg | 1.64 | 2.10 |
| Capped late legs with the speed cap (105 km/h) | **18%** | 46% |

Across all zones, single-cap late legs are caught 82% of the time and multi-cap legs 98%. **Two things stack in Mountain:**
1. **Fewer of its late legs are capped at all.** The model can't see uncapped late legs anywhere.
2. **Its capped late legs carry weaker signals:** fewer caps, and rarely the speed cap.

Mountain is also the smallest zone, at 134 legs, 6% of the training data.

**Would a lower threshold fix it?** Alerting Mountain legs from the "Watch" level (p ≥ 0.35) raises its recall to **0.58**, with precision 0.85 on 13 alerts. That narrows the gap to the other zones (0.74 at the normal threshold) but **cannot close it**: 0.58 equals Mountain's share of capped late legs. These numbers come from the same out-of-fold data, so any zone-specific threshold would need validation on new data, and policy sign-off, before use.

## 5. Other dimensions (appendix)

The same audit across the task 1 slices (all legs) finds **four groups significantly worse after Holm correction**. All are larger gaps than Mountain's:

| Dimension | Group | Late | Recall | FNR | FNR × overall | p (Holm) |
|---|---|---|---|---|---|---|
| Time of day | **Night 00–05** | 17 | 0.00 | 1.00 | **3.61** | < 0.001 |
| Vehicle | **Light Van** | 114 | 0.33 | 0.67 | 2.41 | < 0.001 |
| Weather | **Clear** | 112 | 0.34 | 0.66 | 2.38 | < 0.001 |
| Time of day | **Morning 06–11** | 39 | 0.36 | 0.64 | 2.31 | < 0.001 |

In the non-extreme view, Light Van and Clear are significantly worse than the other groups (FNR 1.00). Full table: `fairness_other_slices.csv`.

## 6. Limitations

- **Small zone samples.** Mountain has 19 late legs, so its CI is wide (recall 0.19–0.59). The gap is significant, but its exact size is uncertain.
- **Out-of-fold predictions** come from models trained on 80% of the data. They are slightly pessimistic, roughly uniformly across zones.
- **"Zone" = the 6 broad regions in the data.** Depot-level or route-level disparities can't be audited without location keys (week 6 constraint).
- **Fairness here means equal service to dispatch zones**, i.e. equal chance that a late leg is flagged. It is not a protected-attribute analysis: the data has no personal or demographic fields.
