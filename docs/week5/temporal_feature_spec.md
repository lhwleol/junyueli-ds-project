# Temporal Pattern Identification & Lag Feature Design

**Author:** Junyue Li
**Stage:** Week 5 · Task 1
**Reproduce:**
- `python scripts/temporal_patterns.py` → patterns in the current data
- `python -m pytest tests/test_temporal_features.py -q` → 10 causality tests
- `python scripts/temporal_alignment_diagram.py` → the alignment diagram

**Code:** `scripts/temporal_features.py`, a reference implementation of every feature specified below.

---

## 1. Summary

- **The extract still has no date, timestamp or vehicle ID**, so cyclical patterns across days (day of week, season) and trends over time **can't be measured**. I checked the three time-like structures the data does have (training split only):

  | Structure | All legs | Non-extreme legs (no cap / hour-23) | Verdict |
  |---|---|---|---|
  | **Hour-of-day cycle** (`departure_hour`) | 0–6% late before 10:00, 9–25% from 10:00–22:00, **79% at hour 23** | flat at 0–10%; χ² p = 0.23; a sin/cos model reaches only ROC-AUC 0.60 | Visible overall, but driven by the cap cluster. No significant cycle once the cluster is removed. |
  | **Within-day sequence** (`stop_sequence_position`) | 0–7% for stops 1–10, 14–25% for 11–21, **71% at stop 22** | Spearman ρ = +0.047, p = 0.08 | A weak "later in the route → later" trend, mostly the cap again |
  | **Record order** (`leg_id`) | no trend (Spearman p = 0.20), deciles χ² p = 0.66, lag-1 r = −0.04 | — | `leg_id` is **not** a time proxy (confirms week 1) |

- So **no lag or rolling feature can be computed from the current extract**. Rather than stop there, I **specified 14 time-aware features** (§3) with lookback windows and cutoff rules, and **implemented them** in `temporal_features.py`. **10 tests on synthetic timestamped data** prove they never use information from after the prediction time, including a perturbation test: changing every future outcome leaves the features unchanged. They can be switched on as soon as Carlos provides `departure_ts`, `close_ts` and `vehicle_id`.

## 2. Patterns in the current data

![Temporal patterns](figures/temporal_patterns.png)

1. **Hour of day.** The all-legs curve has an obvious shape: low in the morning, higher from 10:00, and a spike at 23:00. That shape almost disappears for non-extreme legs: no hour differs significantly from the others (χ² p = 0.23), and cyclical encodings alone barely rank legs (AUC 0.60). The cycle that *looks* real is mostly the hour-23 artifact plus the capped legs, which depart later in the day.
2. **Within-day sequence.** Stop position is the only measure of *time within a day* in the data. Outside the cap cluster, its link to lateness is weak and not significant at 5% (ρ = +0.047, p = 0.08). Delays accumulating along a route can't be confirmed without knowing *how late the previous stops actually were*. That is exactly what the route-history features in §3 would measure.
3. **Record order.** The late rate by `leg_id` decile stays between 14% and 21% with no trend, and neighbouring records are independent. There's no hidden time order to exploit.

**Implication:** the meaningful temporal signals for this problem are *cross-leg* ones: how this route, this vehicle and this region are doing **right now**. They need timestamps and IDs, and they need strict causal alignment, which is what the rest of this document specifies.

## 3. Time-aware feature specifications

Notation: leg *i* is predicted at **t₀ᵢ** (when 20% of its distance is covered, as in the week 1 framing). Leg *j*'s outcome becomes known at **closeⱼ** (TMS close-out).

| # | Feature | Type | Grouping key | **Lookback window** | **Cutoff rule** | Min history / cold start | Needs (not in extract) | Hypothesis | Priority |
|---|---|---|---|---|---|---|---|---|---|
| T1 | `route_late_so_far` | lag (count) | vehicle × day | since start of day | closeⱼ + lag < t₀ᵢ | 0 → 0 | `vehicle_id`, `departure_ts`, `close_ts` | Delays cascade along a route | **High** |
| T2 | `route_prev_leg_late` | lag-1 | vehicle × day | most recent closed leg | closeⱼ + lag < t₀ᵢ | none yet → −1 | same | The previous stop being late predicts this one | **High** |
| T3 | `route_minutes_since_prev_close` | lag (time) | vehicle × day | most recent closed leg | closeⱼ + lag < t₀ᵢ | none yet → NaN + indicator | same | A long gap means the driver is behind | **High** |
| T4 | `route_legs_closed_so_far` | lag (count) | vehicle × day | since start of day | closeⱼ + lag < t₀ᵢ | 0 → 0 | same | Progress through the route; replaces `stop_sequence_position` with what has actually been completed | Medium |
| T5 | `region_late_rate_3h` | rolling rate | region | **3 h** | closeⱼ + lag ∈ [t₀ᵢ − 3h, t₀ᵢ) | < 10 legs → smoothed to training prior, `_low_history` = 1 | `region` ✓, `close_ts` | Live disruption (traffic, weather) affects a whole region | **High** |
| T6 | `region_late_rate_7d` | rolling rate | region | **7 days** | closeⱼ + lag ∈ [t₀ᵢ − 7d, t₀ᵢ) | < 20 → prior | `close_ts` | Slower-moving regional conditions | Medium |
| T7 | `vehicle_late_rate_30d` | rolling rate | vehicle | **30 days** | closeⱼ + lag ∈ [t₀ᵢ − 30d, t₀ᵢ) | < 20 → prior | `vehicle_id`, `close_ts` | Vehicle or driver reliability | Medium |
| T8 | `region_departures_2h` | rolling count (no label) | region | **2 h** | departureⱼ ∈ [t₀ᵢ − 2h, t₀ᵢ) | 0 → 0 | `departure_ts` | A **measured** substitute for `demand_spike_flag`, whose meaning is unclear | Medium |
| T9 | `wx_severity_asof_t0` | as-of join | region (station) | latest observation | obs_ts + **availability lag (1 h)** < t₀ᵢ | none → missing indicator | NOAA observation times | Replaces `weather_condition`, which is joined overnight (week 3 audit) | Medium |
| T10–T11 | `cal_hour_sin/cos` | cyclical | — | none (own row) | from departureᵢ ≤ t₀ᵢ | — | `departure_ts` | Already in the pipeline via `departure_hour`; recomputed in local time | Low |
| T12–T13 | `cal_dow_sin/cos` | cyclical | — | none | from departureᵢ | — | `departure_ts` | Weekday vs weekend operations | Medium |
| T14 | `cal_month_sin/cos`, `cal_is_weekend` | cyclical | — | none | from departureᵢ | — | `departure_ts` (≥ 1 year of data for month) | Seasonality (winter weather, peak season) | Low |

**Design choices**
- **Smoothing instead of raw rates.** A rate from 3 legs is noise. Rolling rates are shrunk toward a prior: (late + p·20) / (n + 20). **The prior p must come from the training period only**, and the code refuses to run without one. A `_low_history` flag tells the model when to trust the rate less.
- **Short and long windows together** (3 h and 7 days for region) let the model separate "something is happening right now" from "this region is always slow".
- **Counts with no label** (T8) use departure time, not close-out time, because they don't depend on any outcome.
- **Each window was chosen on operational grounds, before seeing any data:** 3 h is about one dispatch wave, 7 days covers a full weekly cycle, and 30 days gives enough history per vehicle (about 1 leg a day). They should be validated with walk-forward CV (task 2) once data exists.

## 4. Temporal alignment logic

![Temporal alignment](figures/temporal_alignment.png)

**The cutoff rule for every feature that uses another leg's outcome:**

> leg *j*'s outcome may be used for leg *i* ⇔ **closeⱼ + label_lag < t₀ᵢ** (strict), and closeⱼ + label_lag ≥ t₀ᵢ − window

Three points from the diagram:
1. **Departure order doesn't matter; close-out order does.** Leg *b* (the previous stop on the same route) departed long before *c*'s prediction time, but it closed one minute *after*. Its outcome wasn't known yet, so it can't be used. A naive "previous row" lag would include it. That is the most common way rolling features leak.
2. **A leg never sees its own outcome.** Closeᵢ is always after t₀ᵢ, so the strict rule excludes it automatically.
3. **`label_lag`** covers the delay between close-out and the value reaching the scoring system (for example, a warehouse sync). It defaults to 0 and should be set from the real pipeline. One test checks that a 2-hour lag removes outcomes that would otherwise count.

**How to compute it without look-ahead:** for each group, the close-out times are sorted and two binary searches find the window [t₀ − window, t₀). Cumulative sums give count and late count in O(n log n). External data uses `pd.merge_asof(direction="backward", allow_exact_matches=False)` on the **availability** time. Nothing is computed with `shift()` on rows ordered by departure.

**At the split boundaries** (bottom panel): features near a boundary only look backwards, so validation legs may use training-period outcomes, as they would in production. The reverse never happens. A 1-day embargo drops legs whose day or route would span two sets. If the holdout turns out not to be the latest period, the 60/20/20 split is re-drawn by date over all 3,000 legs.

## 5. Tests proving causal ordering (`tests/test_temporal_features.py`)

| Test | What it proves |
|---|---|
| `test_outcome_used_only_if_closed_strictly_before_t0` | A leg closing 1 minute after t₀ is excluded; one closing before is included |
| `test_a_leg_never_sees_its_own_outcome` | Own outcome is always after own t₀ |
| **`test_changing_the_future_does_not_change_features`** | Flipping every outcome known after t₀ (and moving those legs' close-out times) leaves **every** feature of the leg unchanged |
| `test_window_boundaries` | Only events inside [t₀ − window, t₀) count |
| `test_label_lag_delays_availability` | A 2-hour reporting lag removes outcomes that would otherwise count |
| `test_cold_start_uses_training_prior_and_flags_low_history` | No history gives the training prior plus a low-history flag; no prior gives an error |
| `test_same_route_history` | Previous-leg outcome and minutes since it closed are correct; the first leg of the day gives −1 |
| `test_dispatch_volume_counts_departures_before_t0_only` | Count features use departure time inside the window |
| `test_weather_respects_availability_lag` | An observation isn't used until it's available |
| `test_missing_columns_raise` | Running on the current extract fails loudly instead of silently producing wrong features |

## 6. What's needed to switch these on

| Ask | From | Unlocks |
|---|---|---|
| `departure_ts` per leg (with time zone) | Carlos | T5–T14, the date-based split, and the week 1 time-zone question |
| `close_ts` (TMS close-out time) | Carlos | Every label-based feature (T1–T7) |
| `vehicle_id` (or route id) | Carlos | T1–T4, T7, and duplicate detection (week 2) |
| NOAA observation timestamps | Carlos | T9 |

If none of this can be provided, the only time-aware features remain `departure_hour` (with sin/cos) and `stop_sequence_position`, which are already in the pipeline. Task 2's walk-forward validation would then have to rely on the shift stress tests from the week 4 design.
