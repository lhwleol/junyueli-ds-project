# Calibrated Model, Prediction Sets & Coverage Validation

**Author:** Junyue Li
**Stage:** Week 8 · Task 2

**Run:**
- `python scripts/calibrate_model.py` (~1 min): fits the calibration layers and validates them
- `python scripts/predict.py --input legs.csv --output pred.csv`: inference
- Tests: `pytest tests/test_calibration.py` (11 tests; 41 in the suite)

**Artifact:** `models/calibrated_late_risk_v1.joblib`, a wrapper around the unchanged week 4 model.

**Data:**
- **Calibration:** 5-fold out-of-fold scores on the train split (1,800 legs).
- **Held-out check:** the validation split (600 legs), never used to fit any calibration layer.
- **Test split:** spent in week 7; not touched.

---

## 1. Result

| Deliverable | Result on held-out validation legs |
|---|---|
| **Calibrated probability** (isotonic-based Venn-Abers) | Calibration error (ECE) **0.106 → 0.015**. Mean predicted late rate **0.279 → 0.169**, observed 0.173. Non-extreme legs: **0.171 → 0.053**, observed 0.053. |
| **Probability interval** [p0, p1] per leg | Median width 0.002 (non-extreme) and 0.008 (capped). The observed late rate falls inside the interval's CI in **5 of 5** probability bins. |
| **Prediction sets** at 80 / 90 / 95% | The deployed variant (Mondrian by segment × class) meets its target within the 95% CI in **all 27 cells** (3 levels × 3 segments × 3 class groups). Class-only misses 5 cells; marginal misses 9. |
| **Confidence score** | Calibrated: legs with confidence ≈ 0.96 are right **95%** of the time; ≈ 0.87 → 94%; ≈ 0.60 → 65%. |
| **Inference code** | `scripts/predict.py` outputs per leg: probability, interval, point prediction, confidence, conformal p-values, credibility, prediction set, decision. |
| **Decision at 90%** | 64 alerts at **86% precision** (53% recall). 6 of them are on non-extreme legs. **489 of 495 non-extreme legs are "unsure"**: the honest answer for a segment where the model has no skill. |

## 2. What was implemented

```
raw leg row ──► build_features (v1.1.0) ──► week 4 gradient boosting ──► score s
                                                                           │
             ┌─────────────────────────────────────────────────────────────┤
             ▼                                                             ▼
   Venn-Abers (isotonic ×2)                                Mondrian conformal p-values
   p0, p1, merged p                                        group = segment(x) × class
             │                                             (extreme / non-extreme × late / on-time)
             ▼                                                             ▼
   late_probability, interval, confidence = max(p, 1-p)    prediction set at alpha, credibility
             └────────────────────────────┬────────────────────────────────┘
                                          ▼
                     decision: alert / no alert / unsure (monitor) / unsure (atypical)
```

**Calibration (the brief: Platt or isotonic).** Both were fitted and compared (§3). The deployed method is **Venn-Abers**, which is isotonic regression run twice per leg: once as if the leg were on-time (→ p0), once as if late (→ p1). The merged p = p1 / (1 − p0 + p1) is the calibrated probability. Why not plain isotonic?
- **Interval:** Venn-Abers gives the same isotonic fit plus an interval.
- **Guarantee:** its calibration is guaranteed in finite samples under exchangeability.
- **Finer output:** 43 distinct probabilities on validation, against 14 for plain isotonic.

**Prediction sets ("intervals" for a binary target).** For a yes/no outcome, the interval is a **set of labels**. Under exchangeability, it contains the true outcome with probability ≥ 1 − α. Each leg gets a p-value for each candidate label, computed against calibration legs of the **same segment and same true class**:

`p_value(y) = (#{calibration nonconformity ≥ this leg's} + 1) / (n_group + 1)`, with nonconformity = 1 − score of label y.

The set is every label whose p-value is above α.

**Calibration group sizes:**

| Segment | Late | On-time |
|---|---|---|
| Non-extreme | 74 | 1,407 |
| Capped | 237 | 82 |

## 3. Reliability diagrams

![Reliability diagrams](figures/reliability_diagrams.png)

| Method (fitted on train OOF) | Segment | Observed | Mean predicted | ECE | Brier | Log loss | Distinct values |
|---|---|---|---|---|---|---|---|
| Raw score | all | 0.173 | **0.279** | 0.106 | 0.074 | 0.287 | 598 |
| Platt | all | 0.173 | 0.169 | 0.027 | 0.056 | 0.232 | 595 |
| Isotonic | all | 0.173 | 0.170 | **0.008** | **0.054** | **0.216** | **14** |
| **Venn-Abers (deployed)** | all | 0.173 | 0.169 | 0.015 | **0.054** | **0.216** | 43 |
| Raw score | non-extreme | 0.053 | **0.171** | 0.122 | 0.075 | 0.287 | 495 |
| Platt | non-extreme | 0.053 | 0.059 | 0.045 | 0.052 | 0.221 | 492 |
| Isotonic | non-extreme | 0.053 | 0.050 | 0.002 | 0.051 | 0.208 | 8 |
| **Venn-Abers (deployed)** | non-extreme | 0.053 | 0.053 | 0.025 | 0.051 | 0.208 | 18 |
| Raw score | capped | 0.743 | 0.788 | 0.110 | 0.072 | 0.286 | 104 |
| Platt | capped | 0.743 | 0.689 | 0.116 | 0.076 | 0.283 | 104 |
| **Venn-Abers (deployed)** | capped | 0.743 | 0.718 | 0.088 | 0.067 | 0.255 | 33 |

**Reading:**
- **The raw model over-states risk** by 1.6× overall and 3.3× on non-extreme legs, the side effect of `class_weight="balanced"`.
- **Platt fixes the average but not the shape:** it is the worst method on capped legs.
- **Isotonic and Venn-Abers are tied on Brier and log loss.** Venn-Abers has slightly higher ECE but less step-like output.
- **Calibration does not create skill.** On non-extreme legs, almost every leg is mapped to 4–5%, which is the honest probability.

**Probability-interval check** (`interval_check.csv`): validation legs are split into bins by calibrated probability.

| Bin | Legs | Mean [p0, p, p1] | Observed late rate (95% CI) | Interval consistent? |
|---|---|---|---|---|
| lowest | 193 | [0.037, 0.038, 0.038] | 0.042 (0.021–0.080) | ✅ |
| 2 | 144 | [0.046, 0.048, 0.048] | 0.076 (0.043–0.132) | ✅ |
| 3 | 165 | [0.046, 0.049, 0.049] | 0.030 (0.013–0.069) | ✅ |
| 4 | 23 | [0.372, 0.423, 0.461] | 0.391 (0.222–0.592) | ✅ |
| highest | 75 | [0.922, 0.926, 0.948] | 0.947 (0.871–0.979) | ✅ |

The interval is widest in the sparse middle range (0.37–0.46), where few calibration legs exist. That's where the calibration itself is least certain.

## 4. Coverage table

![Coverage by alpha](figures/coverage_by_alpha.png)

### 4.1 Deployed variant (Mondrian by segment × class), by interval level

| Target | Segment | Coverage (95% CI) | Mean set size | `{one label}` | `{late, on-time}` | Empty |
|---|---|---|---|---|---|---|
| **80%** (α 0.20) | all | 0.780 (0.745–0.811) | 1.58 | 37.2% | 60.5% | 2.3% |
| | capped | 0.771 (0.682–0.841) | 0.87 | 86.7% | 0% | 13.3% |
| | non-extreme | 0.782 (0.743–0.816) | 1.73 | 26.7% | 73.3% | 0% |
| **90%** (α 0.10), default | all | **0.917** (0.892–0.936) | 1.79 | 21.5% | 78.5% | 0% |
| | capped | 0.867 (0.789–0.919) | 1.13 | 86.7% | 13.3% | 0% |
| | non-extreme | 0.927 (0.901–0.947) | 1.92 | 7.7% | 92.3% | 0% |
| **95%** (α 0.05) | all | 0.958 (0.939–0.972) | 1.87 | 12.7% | 87.3% | 0% |
| | capped | 0.924 (0.857–0.961) | 1.46 | 54.3% | 45.7% | 0% |
| | non-extreme | 0.966 (0.946–0.978) | 1.96 | 3.8% | 96.2% | 0% |

The full table, with late and on-time legs separately, is in `coverage_table.csv`. The deployed variant meets target within CI in **27 of 27** cells.

### 4.2 Why segment × class: the variants at 90%

| Variant | Late legs covered: all / capped / **non-extreme** | On-time covered: all / capped / non-extreme | Cells missing target |
|---|---|---|---|
| Marginal (one group) | 0.769 / 1.000 / **0.077** | 0.944 / 0.704 / 0.957 | 9 of 27 |
| Mondrian by class | 0.923 / 1.000 / **0.692** | 0.929 / 0.630 / 0.947 | 5 of 27 |
| **Mondrian by segment × class** | 0.904 / 0.872 / **1.000** | 0.919 / 0.852 / 0.923 | **0 of 27** |

**The marginal version hides the problem.** It reaches 92% overall while covering 2 of 26 non-extreme late legs. Class-only Mondrian still under-covers both small cells. Segment × class covers every group, and in exchange it admits it can't separate non-extreme legs: 92% of them get `{late, on-time}`.

## 5. Confidence score

**Definition:** confidence = max(p, 1 − p), the calibrated probability that the point prediction (late if p ≥ 0.5) is correct.

| Segment | Confidence band | Legs | Mean confidence | Actual accuracy (95% CI) |
|---|---|---|---|---|
| All | ≥ 0.95 | 549 | 0.957 | **0.951** (0.929–0.966) |
| All | 0.90–0.95 | 10 | 0.928 | 0.900 (0.596–0.982) |
| All | 0.80–0.90 | 18 | 0.866 | 0.944 (0.742–0.990) |
| All | 0.50–0.80 | 23 | 0.599 | 0.652 (0.449–0.812) |

**A first definition failed validation.** I first used the standard conformal "confidence" (1 − the second-largest p-value). On validation, non-extreme legs with that confidence ≥ 0.95 were right only **10%** of the time. Class-conditional p-values ignore the 5% base rate, so they act like likelihoods, not probabilities of being right. It was replaced by the calibrated version above, and the p-values are still output as separate fields. On non-extreme legs, "95% confident on-time" mostly reflects the base rate. **The prediction set, not the confidence, shows whether the model actually separated the leg from others.**

## 6. Decision rule and what dispatch would see

| Prediction set (90%) | Calibrated p | Decision |
|---|---|---|
| `{late}` | ≥ 0.50 | **alert** |
| `{on-time}` | any | **no alert** |
| `{late, on-time}`, or `{late}` with p < 0.50 | any | **unsure: standard monitoring** |
| `{}` | any | **unsure: atypical leg** |

**Decisions on validation:**

| Segment | Decision | Legs | Late | Late rate |
|---|---|---|---|---|
| Capped | alert | 58 | 54 | **0.93** |
| Capped | no alert | 33 | 10 | 0.30 |
| Capped | unsure | 14 | 14 | 1.00 |
| Non-extreme | alert | 6 | 1 | 0.17 |
| Non-extreme | unsure | 489 | 25 | 0.05 |
| **All alerts** | | **64** | **55** | **precision 0.86, recall 0.53** |

- **Why the p ≥ 0.50 gate was added after validation.** Without it, 38 non-extreme legs were alerted at 5% precision. In a segment with no skill, the conformal set excludes about α of on-time legs purely by chance. The gate re-uses the project's **existing** 0.50 precision floor from week 1, not a newly tuned value, but it was added after looking at validation, so these decision numbers are slightly optimistic.
- **Compared with the week 4 threshold model** (precision 0.88, recall 0.75 on the same legs), the conformal rule alerts less. It trades recall for an explicit "unsure" category, which is where the 14 capped late legs went.
- **Capped legs with "no alert" are 30% late.** That's the expected miss rate: 10 of 78 capped late legs fall outside their 90% set, within the guarantee. Dispatch should read "no alert" as "not flagged", not as "safe".

**Sample output** (`validation_predictions.csv`):

| Field | Leg TR-00001 |
|---|---|
| segment | non-extreme |
| late_probability [low, high] | 0.049 [0.046, 0.049] |
| point_prediction / confidence | on-time / 0.951 |
| p_value_late / p_value_ontime | 0.773 / 0.085 |
| prediction_set_90 | `{late}` |
| decision | unsure: standard monitoring (set excludes on-time, but p = 0.05 < 0.50) |

## 7. Limitations

| Issue | Note |
|---|---|
| Validation split informed two choices | The segment × class variant (planned in task 1 as a comparison) and the p ≥ 0.50 gate. There is no unused holdout left to confirm them; the test set was spent in week 7. |
| Calibration scores come from models fitted out-of-fold, but the deployed model was fitted on all of train | Standard "cross-calibration". Its effect is checked directly: validation coverage is on target. |
| Small groups | 26 non-extreme late validation legs and 27 capped on-time legs, so coverage CIs are ±0.10–0.15. Unit tests check the guarantee itself on synthetic data over 150 draws. |
| Exchangeability | The guarantees assume new legs look like calibration legs. If the cap artifact is fixed upstream, the capped groups disappear and both layers must be refitted. That needs scores and outcomes only, not retraining. |
| Venn-Abers inference cost | Two isotonic fits on 1,800 points per leg: a few milliseconds, fine for live dispatch. A precomputed lookup table would make it constant-time if needed. |
