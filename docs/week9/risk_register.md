# Risk Register: Disparity Gaps (Week 9)

**Author:** Junyue Li
**Source:** `docs/week9/fairness_audit_memo.md` (`fairness_zone_metrics.csv`, `fairness_other_slices.csv`) and `slice_failure_modes.md`

**Basis:** alerting rule "Likely late" (calibrated p ≥ 0.65); out-of-fold predictions on 2,400 legs. Overall recall 0.72, **FNR 0.28**: about 3 in 4 late legs get a proactive alert.

**Severity:**

| Level | Meaning |
|---|---|
| 🔴 High | Significant after Holm correction **and** FNR ≥ 2× overall |
| 🟠 Medium | Significant, or a large gap affecting many legs |
| 🟡 Watch | Not significant; monitor |

---

## Zone (region) disparities

### DR-01 · Mountain zone: late legs missed at 2.3× the overall rate 🔴

| Field | Entry |
|---|---|
| **Gap** | Recall 0.37 (0.19–0.59) vs 0.74 elsewhere. FNR **0.63** vs 0.28 overall (**2.3×**). EOD −0.37 (−0.55, −0.15). Holm p = 0.006. Precision also lower (0.78 vs 0.91–0.96). |
| **Operational consequence** | **Mountain dispatchers receive a proactive alert for about 1 in 3 late legs, against about 3 in 4 in other zones: half as often.** Two out of three Mountain late deliveries reach the customer without warning. Mountain dispatchers may also come to trust the tool less, because its misses there are visible. |
| **Cause** | `region` isn't a model input. Mountain's late legs are less often capped (58% vs 76%), and when capped they carry weaker signals: 55% have a single cap (vs 31%), and few have the speed cap (18% vs 46%). Smallest zone (6% of data). |
| **Proposed mitigation** | **1. Disclose now:** label the Mountain desk's board "reduced model coverage", and keep its manual late-leg monitoring at full level. **2. Monitor:** per-zone FNR with Wilson CI on a rolling 8 weeks of outcomes; alarm when a zone's FNR CI lies entirely above overall. **3. Evaluate, don't deploy yet:** alerting Mountain from the "Watch" level (p ≥ 0.35) raises recall to 0.58 at precision 0.85. That closes about half the gap but cannot close it all, and needs fresh validation data plus policy sign-off for a zone-specific rule. **4. Data:** ask the data team why Mountain's capped legs carry fewer and different caps (depot pipeline? genuinely longer routes?), and collect more Mountain legs. |
| **Owner / review** | Data science (monitoring, threshold study); dispatch ops lead (desk disclosure); data engineering (cap investigation). Review at the 4-week pilot checkpoint. |

### DR-02 · Southeast zone: better than other zones before correction only 🟡

| Field | Entry |
|---|---|
| **Gap** | Recall 0.83 (0.74–0.90), FNR 0.17 (0.6× overall). EOD +0.14 (+0.03, +0.22). Unadjusted p = 0.017, **Holm p = 0.084 (not significant)**. |
| **Operational consequence** | If real, Southeast dispatchers get warned about 5 of 6 late legs while others get 3 of 4, so resources and trust could tilt towards the Southeast desk. Not established. |
| **Cause** | Highest share of capped late legs (85%). |
| **Proposed mitigation** | Monitor with DR-01's per-zone FNR alarm. No action unless it persists in new data. |

### DR-03 · Midwest and West Coast: slightly higher FNR, not significant 🟡

| Field | Entry |
|---|---|
| **Gap** | FNR 0.30 and 0.31 (1.1× overall). EOD −0.03 / −0.04; CIs include 0. Holm p = 1.0. |
| **Operational consequence** | About 1 in 10 more late legs missed than average if real. Not established. |
| **Proposed mitigation** | Monitor only. |

### DR-04 · All zones, realistic view: parity by failure 🔴

| Field | Entry |
|---|---|
| **Gap** | On non-extreme legs every zone's FNR is **0.86–1.00**, with no significant differences. |
| **Operational consequence** | **If the cap artifact is fixed upstream, no zone gets useful alerts:** about 19 in 20 late legs are missed everywhere. "No zone disparity" must not be read as "the model serves all zones well". |
| **Proposed mitigation** | Shadow mode until the caps are resolved (week 8 recommendation). After the fix, recalibrate and **re-run this audit before any zone sees alerts**. Report the realistic view alongside every fairness number. |

## Other disparity gaps (same audit, non-zone slices)

### DR-05 · Night departures 00–05: no late leg is ever alerted 🔴

| Field | Entry |
|---|---|
| **Gap** | Recall **0.00** (0 of 17; CI 0.00–0.18). FNR 1.00 (**3.6×** overall). Holm p < 0.001. |
| **Operational consequence** | **Night-shift dispatchers get no proactive alerts at all;** every late night departure arrives unannounced. |
| **Cause** | None of its late legs are capped. Possible hour-clipping artifact moving late night legs into 23:00, which is 78% late (week 2 / task 1). |
| **Proposed mitigation** | Tell the night desk the tool gives them no coverage. Ask the data team to check hour clipping. Exclude night legs from the model's performance claims until resolved. |

### DR-06 · Light vans: late legs missed at 2.4× the overall rate 🟠

| Field | Entry |
|---|---|
| **Gap** | Recall 0.33 (0.25–0.42), FNR 0.67 (**2.4×**). Holm p < 0.001. **66% of all legs.** |
| **Operational consequence** | **The most common vehicle gets the worst coverage:** 2 of 3 late light-van deliveries get no warning, so the bulk of customer-facing misses comes from here. |
| **Cause** | Only 43% of light-van late legs are capped (vs 84–93% for other classes). |
| **Proposed mitigation** | Communicate the coverage gap. Prioritise light-van data (stop-level telemetry, timestamps) in the next data request. Track recall per vehicle class. |

### DR-07 · Clear weather: late legs missed at 2.4× the overall rate 🟠

| Field | Entry |
|---|---|
| **Gap** | Recall 0.34 (0.26–0.43), FNR 0.66 (**2.4×**). Holm p < 0.001. 64% of legs; overlaps heavily with DR-06 (1,105 legs are both). |
| **Operational consequence** | On ordinary dry days the board flags only 1 in 3 late legs. Good-weather complacency is reinforced exactly where the model is weakest. |
| **Cause** | Same "ordinary leg" mechanism as DR-06 (44% of late legs capped). |
| **Proposed mitigation** | As DR-06. In dispatcher training, explain that bad-weather alerts look strong because of data overlap, not weather skill (week 6). |

### DR-08 · Morning departures 06–11: late legs missed at 2.3× the overall rate 🟠

| Field | Entry |
|---|---|
| **Gap** | Recall 0.36 (0.23–0.52), FNR 0.64 (**2.3×**). Holm p < 0.001. Precision 1.00 when it does alert. |
| **Operational consequence** | The morning shift gets few alerts, but each one is reliable. Missed lates concentrate at the start of the day, when recovery options are best. |
| **Proposed mitigation** | Communicate. Monitor recall by shift. Revisit with real timestamps (morning congestion is a plausible signal the data lacks). |

---

## Summary

| ID | Group | FNR (× overall) | Significant (Holm) | Severity | Main mitigation |
|---|---|---|---|---|---|
| DR-01 | **Mountain zone** | 0.63 (2.3×) | ✅ p = 0.006 | 🔴 | Disclose + per-zone FNR alarm + threshold study + cap investigation |
| DR-02 | Southeast zone | 0.17 (0.6×) | ❌ p = 0.084 | 🟡 | Monitor |
| DR-03 | Midwest, West Coast | 0.30–0.31 (1.1×) | ❌ | 🟡 | Monitor |
| DR-04 | All zones, realistic view | 0.86–1.00 | n/a | 🔴 | Shadow mode; re-audit after the cap fix |
| DR-05 | Night 00–05 | 1.00 (3.6×) | ✅ | 🔴 | Disclose; investigate hour clipping |
| DR-06 | Light vans | 0.67 (2.4×) | ✅ | 🟠 | Disclose; data request |
| DR-07 | Clear weather | 0.66 (2.4×) | ✅ | 🟠 | As DR-06; training note |
| DR-08 | Morning 06–11 | 0.64 (2.3×) | ✅ | 🟠 | Communicate; monitor by shift |
