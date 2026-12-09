# External Data Source Scoping & Join Feasibility Study

**Author:** Junyue Li
**Stage:** Week 6 · Task 1
**Status:** design document (no external data is fetched in this task)
**Figure:** `docs/week6/figures/join_key_map.png` (`python scripts/join_key_diagram.py`)

---

## 1. Summary

- **Six candidate sources were scoped**: three for weather (NOAA GHCNh historical, NWS/METAR live observations, NWS gridpoint forecasts) and three for traffic (TomTom Traffic Flow live, FHWA NPMRDS historical, TomTom Traffic Index city-level).
- **None can be joined to an individual leg at its actual time.** Every time-specific join needs **a date and a location**, and the extract has neither: no departure date or timestamp, no depot or destination coordinates, no vehicle or route ID. Per mentor guidance (9 Dec) this is a **fixed project constraint**.
- **What is feasible:**
  1. features engineered from the **already-joined `weather_condition`**, crossed with `region` and `leg_distance_km` (this is the Week 6 build task);
  2. coarse **"typical conditions" profiles** joined on `region` × `departure_hour`, for example the usual congestion level in a region at that hour, built offline from a historical source.

  Neither is a true external-data join, and both carry the coarseness of the 6 broad regions.
- **Live-dispatch suitability:** only NWS/METAR observations, NWS forecasts and TomTom Traffic Flow refresh fast enough for a decision made 20% into a leg. GHCNh (daily) and NPMRDS (monthly) are suitable for **training and backfill only**.

## 2. The decision this data would serve

The model predicts at **t₀ = 20% of the leg distance covered** (Week 1 framing). External data is only useful at inference if it is **available at t₀**:
- **Freshness:** the data should describe conditions within roughly the last hour, since a delivery window is a few hours long.
- **Retrieval time:** a lookup should fit inside a scoring budget of about 1–2 seconds per leg (a working assumption to confirm with Carlos).

Sources that can't meet both are flagged "not live".

## 3. Source descriptions

### 3.1 Weather

| | **W1. NOAA GHCNh** (historical station observations) | **W2. NWS / METAR latest observations** (live) | **W3. NWS gridpoint hourly forecast** (live) |
|---|---|---|---|
| What it is | NCEI's hourly/synoptic station dataset; it **replaced ISD**, which has had no updates since 24 Aug 2025 | Latest observation per station from `api.weather.gov/stations/{id}/observations/latest`, or the METAR feed from aviationweather.gov | Hourly forecast for a 2.5 km grid cell: `api.weather.gov/points/{lat},{lon}` → gridpoint forecast |
| Relevance to the README | The README's "nearest NOAA station" weather is station data of this kind. ISD would have been the historical source, but it is superseded, so GHCNh is the one to use. | The live equivalent of the overnight NOAA join | Conditions *ahead* on the route, not just at departure |
| Variables | Temperature, precipitation, visibility, wind, present-weather codes, snow depth | Same, as the latest report | Forecast temperature, precipitation probability, wind, short text forecast |
| Temporal granularity | Hourly (some sub-hourly) | Most METARs hourly (around :55); AWOS stations about every 20 min | Hourly forecast steps |
| Spatial granularity | Point (station); > 20,000 stations globally, dense in the US | Point (station) | 2.5 km grid |
| Update / latency | **Daily** update → **not live** | Feed cache refreshed every minute; observation age up to ~1 h | Issued by NWS forecast offices; regenerated several times a day |
| Access & cost | Free (NCEI download, AWS Open Data) | Free; no key, `User-Agent` header required; rate limit not published | Free; same API |
| **Join keys needed** | **station ID + observation time** | **station ID** (+ time for history) | **lat/lon** (+ forecast valid time) |
| **Keys we have** | ❌ no location to pick a station · ❌ no date | ❌ no location | ❌ no lat/lon |

### 3.2 Traffic

| | **T1. TomTom Traffic Flow API** (live) | **T2. FHWA NPMRDS** (regional traffic index, historical) | **T3. TomTom Traffic Index** (city-level) |
|---|---|---|---|
| What it is | Real-time observed speed, free-flow speed and travel time per road segment | FHWA's national probe-vehicle dataset of speeds and travel times on the National Highway System; data from INRIX / TomTom / HERE | Annual city benchmark of congestion, travel time and speed |
| Variables | Current speed, free-flow speed, travel time, confidence; incidents via a separate endpoint | Speed and travel time for **trucks**, passenger cars, and all vehicles | City congestion level, average travel time per 10 km, rush-hour profiles |
| Temporal granularity | Live; **updated every minute** | **5-minute** bins (also 15 min / 1 h) | Annual, with typical hour-of-week profiles |
| Spatial granularity | Road segment | ~**400,000 TMC segments** of the NHS | City / metro area |
| Update / latency | Near real time | **Monthly** release (previous month) → **not live** | Annual → static |
| Access & cost | **Commercial** API key; free evaluation tier with limited coverage | Free to state DOTs / MPOs; **licence agreement** required (RITIS) | Public website; programmatic access by agreement |
| **Join keys needed** | **lat/lon or route geometry + time** | **TMC segment + 5-min timestamp** | **city** (+ hour-of-week for profiles) |
| **Keys we have** | ❌ no coordinates · ❌ no time | ❌ no route geometry · ❌ no date | ⚠️ only 6 broad regions, not cities · ⚠️ hour of day, but no weekday |

**Why NPMRDS is the recommended "regional traffic index":** it is free for public-sector use, has a **truck-specific** travel-time series (our fleet is trucks and vans), uses 5-minute resolution, and is the FHWA's official congestion measure. Its monthly latency rules it out for live scoring, but it is the right source for building historical "typical congestion" profiles.

## 4. Coverage

A true coverage map needs our depot locations, which we don't have. Below is a **qualitative coverage assessment** of each source against our six operational regions. For real coverage maps, see NCEI's GHCNh station map and the NPMRDS coverage map at npmrds.ritis.org.

| Region | W1 GHCNh | W2 NWS/METAR live | W3 NWS forecast | T1 TomTom Flow | T2 NPMRDS | T3 TomTom Index |
|---|---|---|---|---|---|---|
| West Coast | ● dense | ● dense | ● full grid | ● strong (metros) | ● NHS | ● many cities |
| Southwest | ● | ● | ● | ● metros, ◐ rural | ● NHS | ◐ fewer cities |
| **Mountain** | ◐ **sparse between airports** | ◐ sparse | ● full grid | ◐ **thin outside metros** | ◐ NHS only (long rural gaps) | ○ few cities |
| Midwest | ● | ● | ● | ● metros, ◐ rural | ● NHS | ◐ |
| Northeast | ● dense | ● dense | ● | ● strong | ● NHS | ● |
| Southeast | ● | ● | ● | ● metros, ◐ rural | ● NHS | ◐ |

● good · ◐ partial · ○ poor. The ratings are a judgement from each source's documented design (station-based vs gridded, NHS-only vs all roads, metro-focused), not a measured coverage statistic.

**Implications:**
1. The **Mountain** region, already our thinnest segment (134 legs, 19 late), is also where station-based weather and probe-based traffic are sparsest. External data would help it least.
2. **Gridded forecasts (W3)** are the only source with uniform coverage everywhere, but they need coordinates.

## 5. Latency estimates for live dispatch

| Source | Data freshness at t₀ | Retrieval time per leg (estimate) | Live dispatch? | Notes |
|---|---|---|---|---|
| Existing `weather_condition` (overnight NOAA join) | **~1 day old** (added overnight, after the leg) | — | ❌ **Not live as built** | The value in the extract arrives *after* the leg (Week 3 audit). A live equivalent is W2. |
| W1 GHCNh | 1+ day | — | ❌ | Training / backfill only |
| W2 NWS / METAR latest obs | ≤ ~60 min | ~0.2–1 s per HTTP call (estimate); cacheable per station for 10–20 min | ✅ | One call per station, shared across all legs from the same depot |
| W3 NWS gridpoint forecast | Hours (forecast cycle) | ~0.5–2 s (estimate; `/points` then forecast = 2 calls) | ✅ with caching | Cache per grid cell; prefetch for known depots |
| T1 TomTom Traffic Flow | ~1 min | ~0.1–0.5 s per segment query (estimate); many segments per route | ⚠️ **Borderline** | Cost grows with route length; needs route geometry. Feasible only with a pre-planned route and a cached corridor. |
| T2 NPMRDS | ~1 month | — | ❌ | Training / static profiles only |
| T3 TomTom Index | ~1 year | Instant (static table) | ✅ (static) | Only as a slow-changing profile |
| Region × hour profile (from T2 or W1) | N/A (typical conditions, not current) | **Instant** (in-memory lookup) | ✅ | The only external-derived feature joinable today |

Retrieval times marked "estimate" are planning assumptions, not measurements. They would be benchmarked from the production network before any live integration.

## 6. Proposed join keys

![Join-key map](figures/join_key_map.png)

| Source | Ideal join (what production would use) | Missing keys (**fixed constraint**) | Fallback join possible **today** |
|---|---|---|---|
| W1 GHCNh | `nearest_station(depot lat/lon)` + `departure_ts` rounded to hour | depot lat/lon, departure date | `region` → representative stations → **climatology by `region` × `departure_hour`** (e.g. share of hours with precipitation). No date, so not the actual weather on that day. |
| W2 NWS live obs | `nearest_station(depot)` at t₀ | depot lat/lon | None. Live join needs a location. |
| W3 NWS forecast | `gridpoint(destination lat/lon)` valid at expected arrival | destination lat/lon, timestamps | None |
| T1 TomTom Flow | route geometry segments at t₀ | origin/destination coordinates, route, timestamp | None |
| T2 NPMRDS | TMC segments on route × 5-min bin | route geometry, date | **`region` × `departure_hour` congestion profile**: median truck travel-time index on NHS segments within the region's states at that hour. Again coarse and not the actual day. |
| T3 TomTom Index | city × hour-of-week | city, weekday | `region` → mapped cities → **hour-of-day congestion profile** |

**Assumption for the region fallbacks:** each of our six regions is mapped to a set of US states (e.g. West Coast = CA, OR, WA). The data dictionary only calls `region` a "broad operational region", so this mapping is an assumption and would be confirmed with the dispatch team.

**Why the fallbacks are weak, stated up front:**
1. They describe **typical** conditions in a region at an hour, not the conditions a specific leg met.
2. **Six regions** are far coarser than any source's native grain (stations, 2.5 km cells, road segments).
3. `departure_hour` has its own problems (hour-23 clipping, time zone unconfirmed; Week 2 / Week 5), and the hour-23 legs are part of the cap cluster treated as an artifact.

Expected value is therefore **low**. These profiles mostly re-encode `region` × `departure_hour`, which the model already sees.

## 7. Recommendation for the rest of Week 6

1. **Build (task 2):** engineer features from the existing `weather_condition`, crossed with `region` and `leg_distance_km`, as agreed with the mentor. Log a before/after comparison that **reports non-extreme legs separately**, since that's where the model has no skill today.
2. **Optional fallback test:** a single `region` × `departure_hour` congestion-profile feature, to measure (and probably confirm) that coarse external profiles add nothing beyond what the model already sees. It would be built from published NPMRDS-style figures only if licensed data is accessible; otherwise it is documented as not testable.
3. **Trade-off report (task 3):** rank each signal group by lift against inference-time cost, using §5's latency classes. Flag W1, T2 and the existing overnight `weather_condition` as **not retrievable fast enough for live dispatch**.
4. **If location and timestamps ever became available** (currently ruled out): the order to integrate would be W2 (free, live, per-depot caching), then W3 (route-ahead conditions), then T1 (paid, borderline latency), with W1 and T2 for training history.

## 8. Sources consulted

- NOAA NCEI: GHCNh product page and metadata (daily update, replaces ISD); ISD service change notice (no updates beyond 24 Aug 2025); ISD on AWS Open Data.
- National Weather Service API documentation (`api.weather.gov`; stations, observations, gridpoint forecasts; rate limit not public).
- aviationweather.gov Data API (METAR cache refreshed every minute; most METARs hourly).
- TomTom Traffic API documentation (Traffic Flow updated every minute; Intermediate Traffic API; evaluation coverage) and TomTom Traffic Index "About".
- FHWA: NPMRDS overview (5-minute resolution, NHS coverage, monthly updates, licence required, truck and passenger travel times).
