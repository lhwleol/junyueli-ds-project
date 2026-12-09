# Signal Value Attribution & Integration Trade-Off

**Author:** Junyue Li
**Stage:** Week 6 · Task 3
**Run:** `python scripts/signal_value.py` (~3 min)
**Data:** `docs/week6/signal_value_lift.csv`, `signal_value_ranking.csv`, `signal_value_scoring_cost.csv`

---

## 1. Summary

- **Ranked by realistic lift (non-extreme legs), only one group helps: the existing weather features**, +0.019 PR-AUC (95% CI +0.005 to +0.032). **That group is also the one that can't be used live:** `weather_condition` comes from an overnight NOAA join and is added ~1 day after the leg.
- **Route plan, time of day and vehicle telematics are all available live at no cost**, but on non-extreme legs none has a detectable lift. Their large lift on *all* legs (+0.035 to +0.044) comes from the cap cluster, which we now treat as a pipeline artifact.
- **The week 6 weather crosses add nothing** (−0.009, CI includes 0) and inherit the overnight latency. Recommendation: **do not integrate**.
- **No external source (NWS, NOAA GHCNh, TomTom, NPMRDS) has a measurable lift**, because none can be joined without a date and location (fixed constraint). Of these, **GHCNh and NPMRDS are too slow for live dispatch** (daily / monthly), TomTom Flow is **borderline**, and NWS/METAR is fast enough.
- **Model scoring is not the bottleneck:** 0.06 ms per leg in batch and ~31 ms for a single leg, compared with the 0.2–2 s an external API call would take. Inference cost is set by **data retrieval, not computation**.

## 2. Method

**Lift is leave-one-group-out**:
- For each group in the selected model, lift = score(all 11 features) − score(without that group).
- The week 6 weather crosses are not in the selected model, so their lift is score(model + crosses) − score(model).
- The model and hyper-parameters are the week 4 selection; only the features change.
- Removing route or vehicle features also removes the two vehicle-class ratio features built from them.

| Setting | Data | Role |
|---|---|---|
| **Non-extreme legs** (primary) | capped / hour-23 rows removed from training and evaluation; 5×5 repeated CV on train+validation (1,976 legs, 100 late) | realistic: caps treated as artifact |
| All legs | train → validation (600 legs), paired bootstrap | only valid if caps were real |
| Walk-forward | week 5 folds, all legs | stability check |

**Inference cost** combines:
1. **measured** feature-build + scoring time;
2. data **freshness at t₀** (20% of the leg covered);
3. **retrieval latency** and **money cost** per source, taken from `external_data_scoping.md` §5. Retrieval times there are planning estimates, not measurements.

A signal is **"live-feasible"** if it is fresh at t₀ (≲ 1 h) and retrievable within ~1–2 s.

The test split stays sealed.

## 3. Ranking: lift vs inference-time cost

![Signal value](figures/signal_value_tradeoff.png)

### 3.1 Feature groups we can measure

PR-AUC lift is the main measure. The non-extreme base rate is 5.1%, the non-extreme model's PR-AUC is ≈ 0.10 and its ROC-AUC ≈ 0.51.

| Rank | Group | Non-extreme lift (95% CI) | All-legs lift (95% CI) | Walk-forward lift (95% CI) |
|---|---|---|---|---|
| 1 | **Weather (existing)**: condition, severity, bad weather × heavy | **+0.019** (+0.005, +0.032) ✅ | +0.017 (−0.006, +0.042) | +0.016 (+0.008, +0.025) |
| 2 | Time of day: departure hour, night | +0.002 (−0.010, +0.013) | +0.035 (+0.010, +0.062) ⚠️ caps | +0.013 (−0.000, +0.026) |
| 3 | Vehicle & telematics: class, early speed, speed missing | −0.001 (−0.012, +0.010) | +0.038 (+0.002, +0.077) ⚠️ caps | +0.011 (−0.016, +0.038) |
| 4 | Route plan: distance, stop position, window | −0.001 (−0.015, +0.013) | +0.044 (+0.004, +0.087) ⚠️ caps | +0.026 (−0.001, +0.053) |
| 5 | Weather crosses (week 6, 7 features) | −0.009 (−0.019, +0.002) | −0.020 (−0.049, +0.005) | +0.005 (−0.017, +0.026) |

⚠️ caps: the lift exists only on all legs. These groups contain the capped columns (leg distance 420, window 480, stop 22, departure hour 23, and the speed cap of 105 via early speed), so their all-legs lift is the cap artifact.

**Inference-time cost of the same groups:**

| Group | Source | Freshness at t₀ | Retrieval | Money | **Live dispatch?** |
|---|---|---|---|---|---|
| Weather (existing) | Overnight NOAA station join | **~1 day** (after the leg) | batch | none | 🚩 **NO as built**; a live substitute is NWS/METAR |
| Time of day | Dispatch plan | before departure | ~0 | none | ✅ |
| Vehicle & telematics | Telematics stream | seconds–minutes | < 1 s | none | ✅ |
| Route plan | Dispatch plan | before departure | ~0 | none | ✅ |
| Weather crosses (week 6) | Derived from weather | same as weather | same; +0.02 ms scoring | none | 🚩 **NO** (inherits overnight join) |

### 3.2 External sources (lift not measurable)

| Source | Freshness at t₀ | Retrieval per leg (est.) | Money | Missing join keys | **Live dispatch?** |
|---|---|---|---|---|---|
| NWS / METAR latest observations | ≤ ~60 min | 0.2–1 s, cacheable per station | free | depot lat/lon | ✅ fast enough, but **cannot join** |
| NWS gridpoint forecast | forecast cycle | 0.5–2 s (2 calls), cacheable | free | destination lat/lon, times | ✅ with caching, **cannot join** |
| TomTom Traffic Flow | ~1 min | 0.1–0.5 s × many segments per route | commercial | route geometry, timestamp | ⚠️ **borderline**: cost grows with route length |
| NOAA GHCNh | 1+ day | batch | free | station + date | 🚩 **NO**: training/backfill only |
| FHWA NPMRDS | ~1 month | batch, monthly release | licence | TMC segment + date | 🚩 **NO**: historical profiles only |
| TomTom Traffic Index | ~1 year | static table | agreement | city, weekday | ✅ (static), too coarse to matter |
| Temporal lag features (week 5, disabled) | would be minutes | in-memory | none | timestamps, vehicle_id | ✅ if timestamps existed |

## 4. Trade-off reading

1. **The only signal with real lift is the one that can't be served live.** Existing weather gives the largest realistic lift, but the value in the extract arrives after the leg. To use it live, the overnight join would need to be replaced by an NWS/METAR call at t₀: free and ~1 s, but it needs the depot location we don't have. Even then the lift is small: +0.019 PR-AUC on a model whose non-extreme ROC-AUC is ≈ 0.51.
2. **The cheap live signals carry no realistic lift.** Route, time and telematics cost nothing to serve, but their value is the cap artifact. If the caps are fixed upstream, the model loses almost all of its apparent skill.
3. **Computation is not the constraint.** Scoring adds 0.06 ms per leg in batch (~31 ms for a single leg, mostly fixed overhead), and the weather crosses add 0.02 ms. Any external API adds 10–1,000× more latency, so integration decisions depend on retrieval and join keys, not on model cost.
4. **Low power.** There are 100 non-extreme late legs. The 5×5 CV intervals are optimistic because the folds overlap, and lifts below ~0.01–0.02 PR-AUC can't be resolved. The weather result is supported by walk-forward (+0.016, CI excludes 0), but it is still small.

## 5. Recommendations

| Signal | Recommendation |
|---|---|
| Weather crosses (week 6) | **Drop**: no lift, not live. |
| Existing weather | **Keep for offline evaluation**. For live use, it needs a replacement feed at t₀ (NWS/METAR), which requires depot coordinates. Flag to the data team. |
| Route / time / telematics | Keep. Free and live, but expect their value to vanish once the cap artifact is fixed. |
| GHCNh, NPMRDS | **Not for live dispatch.** Use only for training history or typical-condition profiles, if location and date keys ever exist. |
| TomTom Traffic Flow | Not worth a commercial licence now: borderline latency and no join keys. Revisit only with route geometry and timestamps. |
| Highest-value data request | **Depot/destination coordinates and departure timestamps.** They are the prerequisite for every external source and for the disabled lag features. It is outside the current scope (fixed constraint), but worth recording. |
