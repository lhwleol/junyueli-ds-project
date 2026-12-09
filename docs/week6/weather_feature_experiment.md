# Weather Feature Integration & Model Retraining

**Author:** Junyue Li
**Stage:** Week 6 · Task 2
**Run:** `python scripts/retrain_weather.py` (~4 min) · tests: `pytest tests/test_weather_features.py`
**Experiment log:** `docs/week6/experiment_log.csv` (entries W6-01 … W6-25)

---

## 1. Result in one paragraph

Adding seven weather features built from `weather_condition` × `region` × `leg_distance_km` **did not improve the model in any evaluation setting**. On **non-extreme legs**, where the model has no real skill today, the change in PR-AUC is between −0.009 and +0.018, and every 95% CI includes zero; ROC-AUC stays at ≈ 0.50. On all legs the static validation PR-AUC moves from 0.775 to 0.751, also within noise. **The week 4 model stays selected.** The enriched model is saved as a candidate only. This is a valid negative finding: the weather information we can actually join is already used by the existing three weather features, and crossing it with region and distance adds nothing we can detect.

## 2. What "integration" means here

External weather and traffic feeds can't be joined: the extract has no date, timestamp or coordinates (see `docs/week6/external_data_scoping.md`, a fixed project constraint). Following mentor guidance, the weather signal was engineered from the column we already have. Each feature is row-wise, uses only that leg's own columns, never reads `carrier_close_code` / `on_time_delivery`, and is unit-tested (`tests/test_weather_features.py`, 6 tests).

| Feature (v1.2.0 add-on) | Cross | Definition |
|---|---|---|
| `wx__is_adverse` | — | 1 if condition ≠ Clear (missing stays missing) |
| `wx__region_condition` | **region** | categorical `region|condition` (36 combinations + missing) |
| `wx__severity_x_distance` | **distance** | severity 0–3 × leg km |
| `wx__adverse_long_leg` | **distance** | adverse weather and leg ≥ 200 km |
| `wx__speed_penalty` | — | assumed speed loss: Light Rain 5%, Fog 10%, Heavy Rain 15%, Snow 25%, Severe Storm 30% |
| `wx__expected_delay_min` | **distance** | extra minutes for the remaining 80% of the leg at the penalised speed |
| `wx__adj_slack_min` | **distance** | window − (implied travel + expected weather delay) |

The speed-penalty table is a **fixed planning assumption**, set at the order of magnitude that road-weather studies report. It is not fitted to our labels, so it cannot leak the target.

## 3. Design of the comparison

- **Model held constant:** the week 4 selection (HistGradientBoosting, lr 0.03, depth 5, early stopping, balanced class weights). Only the feature set changes.
- **Feature sets:**
  - **NO_WX:** the 8 reduced features without weather
  - **BEFORE:** the reduced 11-feature set v1.1.0, which already contains 3 weather features
  - **+REGION_X:** BEFORE + region cross
  - **+DISTANCE_X:** BEFORE + the 6 distance/delay features
  - **AFTER:** BEFORE + all 7 new features
- **Settings:**
  - **S1:** fit on train (1,800 legs), score validation (600), the week 4 protocol.
  - **S2:** the same predictions, scored on non-extreme validation legs only (495 legs, 26 late).
  - **S3:** a **non-extreme model**, with capped / hour-23 rows removed from training and evaluation; 5×5 repeated stratified CV on train+validation (1,976 legs, 100 late). This is the realistic setting now that caps are treated as a pipeline artifact.
  - **S4:** the week 5 walk-forward folds (6 folds, 24-leg embargo), for all legs and for the non-extreme model.
- **Paired differences** (same rows / same folds): bootstrap CI (2,000 resamples) for S1–S2, fold t-interval for S3–S4.
- **Reproducibility check:** BEFORE in S1 gives PR-AUC **0.7754**, identical to the week 4 selected model, so the comparison is anchored to the documented baseline.
- **The test split stays sealed** for the week 7 final evaluation.

## 4. Before / after results

![Before vs after](figures/weather_before_after.png)

**PR-AUC (late class)**. Base rates are 17.3% on all validation legs and 5.1–5.3% on non-extreme legs.

| Setting | NO_WX | BEFORE | AFTER | AFTER − BEFORE (95% CI) |
|---|---|---|---|---|
| S1 static, all legs | 0.758 | **0.775** | 0.751 | −0.020 (−0.049, +0.005) |
| S2 static, non-extreme legs | 0.057 | **0.097** | 0.113 | +0.018 (−0.009, +0.075) |
| S3 non-extreme model, 5×5 CV | 0.077 | **0.096** | 0.087 | −0.009 (−0.019, +0.002) |
| S4 walk-forward, all legs | 0.807 | **0.823** | 0.828 | +0.005 (−0.017, +0.026) |
| S4 walk-forward, non-extreme model | 0.098 | **0.098** | 0.102 | +0.003 (−0.101, +0.108) |

**ROC-AUC on non-extreme legs:**

| Setting | BEFORE | AFTER |
|---|---|---|
| S2 | 0.499 | 0.480 |
| S3 | 0.512 | 0.519 |
| S4 | 0.523 | 0.507 |

All are ≈ 0.5, so ranking skill outside the cap cluster is still absent.

**Operating point (S1, threshold chosen on train out-of-fold):**

| | Precision | Recall | F1 | Threshold |
|---|---|---|---|---|
| BEFORE | 0.876 | 0.750 | 0.808 | 0.656 |
| AFTER | 0.893 | 0.721 | 0.798 | 0.751 |

On non-extreme validation legs both flag 1–2 of the 26 late legs (recall 0.04–0.08).

**Partial sets.** Neither the region cross nor the distance/delay features help on their own; every CI includes zero (`weather_before_after.csv`).

## 5. What the ablation does show

Removing the **existing** three weather features (NO_WX vs BEFORE) makes things measurably worse in three settings:

| Setting | PR-AUC change, NO_WX − BEFORE (95% CI) |
|---|---|
| S2 | −0.035 (−0.091, −0.002) |
| S3 | −0.019 (−0.033, −0.005) |
| S4 all legs | −0.016 (−0.025, −0.008) |

So weather **does** carry a small signal, even on non-extreme legs: their late rate is 4.4% in Clear weather vs 3–9% in adverse conditions. But the existing `wx__condition` / `wx__severity` already capture it, and the new crosses do not add information beyond them.

Two cautions:
1. **Weather and the cap cluster overlap.** About 40% of adverse-weather legs are capped, vs 8% of Clear legs. Most of weather's apparent value on *all* legs therefore runs through the cap artifact.
2. **One importance result is noise.** In the AFTER model's permutation importance, `wx__adverse_long_leg` ranks first on non-extreme validation legs (PR-AUC drop 0.049 ± 0.014). That is computed on only 26 late legs, and the cross-validated settings (S3, S4) show no matching gain, so I read it as validation-set noise, not a real effect.

## 6. Decision

| Item | Decision |
|---|---|
| Selected model | **Unchanged:** `models/grad_boosting__A_reduced.joblib` (week 4), threshold 0.656 |
| Enriched model | Saved as candidate `models/grad_boosting__B_weather.joblib` (feature set v1.2.0), registry status "not selected" |
| Weather features in production feature set | Keep the existing 3; **do not add** the 7 crosses (no lift, extra complexity) |
| Headline | Outside the cap cluster the model still has no real skill. Weather from the existing column cannot fix that. |

## 7. Limitations

- **Power is low.** Only 100 non-extreme late legs exist in train+validation (26 in validation). A lift below ~0.02 PR-AUC could not be detected. The S3 CIs are also optimistic because repeated CV folds overlap.
- **Weather timing is uncertain.** `weather_condition` is a once-per-leg category from an overnight NOAA join (week 3 audit). It is not the weather the vehicle met along the route, and as built it would not be available in time for live dispatch (`external_data_scoping.md` §5).
- **The speed-penalty values are assumptions.** A different table could change `wx__expected_delay_min`, though a tree model only uses the ordering, which follows severity.

## 8. Next (task 3)

The trade-off report will rank signal groups (route, time, vehicle/telemetry, weather, and the disabled temporal features) by lift against inference-time cost, re-using this script's ablation design. It will flag the overnight weather join and the historical external sources as not retrievable fast enough for live dispatch.
