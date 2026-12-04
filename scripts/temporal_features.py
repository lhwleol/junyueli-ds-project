"""Week 5 · Point-in-time (causal) lag and rolling-window features.

These features need columns the current extract does NOT have (timestamps, vehicle_id). They are
specified in docs/week5/temporal_feature_spec.md and implemented here so they are ready the moment
timestamps are recovered. tests/test_temporal_features.py checks on synthetic data that no feature
ever uses information from after the prediction time.

Required input columns (one row per leg):
    leg_id, region, vehicle_id,
    departure_ts   when the vehicle left the depot
    t0_ts          prediction time = when 20% of the leg distance is covered (week 1 framing)
    close_ts       when the leg was closed out, i.e. when its OUTCOME became known
    is_late        outcome (only usable for OTHER legs, and only if close_ts + label_lag <= t0)

THE CUTOFF RULE (every label-based feature):
    leg j's outcome may be used for leg i  <=>  close_ts_j + label_lag  <  t0_i   (strict)
and the lookback window is  [t0_i - window, t0_i).  Count-only features (no label) use the time the
fact happened (departure_ts_j < t0_i). External observations use their AVAILABILITY time.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED = ["leg_id", "region", "vehicle_id", "departure_ts", "t0_ts", "close_ts", "is_late"]


def _check(df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"temporal features need columns {missing} (not in the current extract)")
    if (df["t0_ts"] < df["departure_ts"]).any():
        raise ValueError("t0_ts must be at or after departure_ts")


def _window_counts(df, key, event_time, value, window, lag=pd.Timedelta(0)):
    """For each leg i: count and sum of `value` over OTHER rows j with the same `key` whose
    event_time_j + lag lies in [t0_i - window, t0_i). Strict upper bound, so a leg never sees an
    event at its own prediction instant. O(n log n) with searchsorted inside each group."""
    n = len(df)
    cnt, tot = np.zeros(n), np.zeros(n)
    pos = pd.Series(np.arange(n), index=df.index)
    for _, g in df.groupby(key, sort=False):
        ev = (g[event_time] + lag).to_numpy("datetime64[ns]")
        order = np.argsort(ev, kind="stable")
        ev_sorted = ev[order]
        vals = g[value].to_numpy(float)[order] if value else np.ones(len(g))
        csum = np.concatenate([[0.0], np.cumsum(vals)])
        t0 = g["t0_ts"].to_numpy("datetime64[ns]")
        hi = np.searchsorted(ev_sorted, t0, side="left")                       # events strictly before t0
        lo = np.searchsorted(ev_sorted, t0 - np.timedelta64(window), side="left") if window is not None \
            else np.zeros(len(g), dtype=int)
        idx = pos.loc[g.index].to_numpy()
        cnt[idx] = hi - lo
        tot[idx] = csum[hi] - csum[lo]
    return cnt, tot


def rolling_late_rate(df, key, window, min_history=20, prior_rate=None, prior_strength=20,
                      label_lag=pd.Timedelta(0), name=None):
    """Smoothed late rate of past legs in the same `key` (region / vehicle), outcomes known before t0.
    rate = (late + prior_rate * prior_strength) / (n + prior_strength); NaN-free cold start."""
    _check(df)
    n, late = _window_counts(df, key, "close_ts", "is_late", window, label_lag)
    if prior_rate is None:
        raise ValueError("prior_rate must come from TRAINING data only (e.g. the training-split late rate)")
    name = name or f"{key}_late_rate_{window}"
    out = pd.DataFrame(index=df.index)
    denom = n + prior_strength
    out[name] = np.where(denom > 0, (late + prior_rate * prior_strength) / np.where(denom > 0, denom, 1), prior_rate)
    out[f"{name}_n"] = n
    out[f"{name}_low_history"] = (n < min_history).astype(int)
    return out


def dispatch_volume(df, key="region", window=pd.Timedelta("2h"), name=None):
    """Number of legs in the same `key` that DEPARTED in [t0 - window, t0). No label involved."""
    _check(df)
    n, _ = _window_counts(df, key, "departure_ts", None, window)
    return pd.DataFrame({name or f"{key}_departures_last_{window}": n}, index=df.index)


def same_route_history(df, label_lag=pd.Timedelta(0)):
    """Within the same vehicle and calendar day of departure: how the route has gone so far.
    Only legs whose outcome is known (close_ts + lag < t0) count."""
    _check(df)
    d = df.assign(_day=df["departure_ts"].dt.normalize())
    key = ["vehicle_id", "_day"]
    n, late = _window_counts(d, key, "close_ts", "is_late", None, label_lag)
    out = pd.DataFrame(index=df.index)
    out["route_legs_closed_so_far"] = n
    out["route_late_so_far"] = late
    # outcome of the most recent closed leg on the route (or -1 if none yet) and minutes since it closed
    prev_late, since = np.full(len(df), -1.0), np.full(len(df), np.nan)
    pos = pd.Series(np.arange(len(df)), index=df.index)
    for _, g in d.groupby(key, sort=False):
        ev = (g["close_ts"] + label_lag).to_numpy("datetime64[ns]")
        order = np.argsort(ev, kind="stable")
        evs, lab = ev[order], g["is_late"].to_numpy(float)[order]
        t0 = g["t0_ts"].to_numpy("datetime64[ns]")
        k = np.searchsorted(evs, t0, side="left") - 1
        idx = pos.loc[g.index].to_numpy()
        has = k >= 0
        prev_late[idx[has]] = lab[k[has]]
        since[idx[has]] = (t0[has] - evs[k[has]]) / np.timedelta64(1, "m")
    out["route_prev_leg_late"] = prev_late
    out["route_minutes_since_prev_close"] = since
    return out


def calendar_features(df):
    """Cyclical calendar encodings of the departure time (no lookback, no label)."""
    t = df["departure_ts"]
    hour = t.dt.hour + t.dt.minute / 60
    dow, month = t.dt.dayofweek, t.dt.month
    return pd.DataFrame({
        "cal_hour_sin": np.sin(2 * np.pi * hour / 24), "cal_hour_cos": np.cos(2 * np.pi * hour / 24),
        "cal_dow_sin": np.sin(2 * np.pi * dow / 7), "cal_dow_cos": np.cos(2 * np.pi * dow / 7),
        "cal_month_sin": np.sin(2 * np.pi * (month - 1) / 12), "cal_month_cos": np.cos(2 * np.pi * (month - 1) / 12),
        "cal_is_weekend": (dow >= 5).astype(int),
    }, index=df.index)


def weather_asof(df, weather, availability_lag=pd.Timedelta("1h")):
    """Latest weather observation per region that was AVAILABLE before t0
    (obs_ts + availability_lag < t0). weather columns: region, obs_ts, severity."""
    w = weather.assign(available_ts=weather["obs_ts"] + availability_lag).sort_values("available_ts")
    left = df[["region", "t0_ts"]].reset_index().sort_values("t0_ts")
    m = pd.merge_asof(left, w[["region", "available_ts", "severity"]], left_on="t0_ts", right_on="available_ts",
                      by="region", direction="backward", allow_exact_matches=False)
    return m.set_index("index").loc[df.index, ["severity"]].rename(columns={"severity": "wx_severity_asof_t0"})


def build_temporal_features(df, prior_rate, weather=None, label_lag=pd.Timedelta(0)):
    """All temporal features from docs/week5/temporal_feature_spec.md, in one frame."""
    parts = [calendar_features(df),
             rolling_late_rate(df, "region", pd.Timedelta("7D"), prior_rate=prior_rate, label_lag=label_lag,
                               name="region_late_rate_7d"),
             rolling_late_rate(df, "region", pd.Timedelta("3h"), min_history=10, prior_rate=prior_rate,
                               label_lag=label_lag, name="region_late_rate_3h"),
             rolling_late_rate(df, "vehicle_id", pd.Timedelta("30D"), prior_rate=prior_rate, label_lag=label_lag,
                               name="vehicle_late_rate_30d"),
             dispatch_volume(df, "region", pd.Timedelta("2h"), name="region_departures_2h"),
             same_route_history(df, label_lag)]
    if weather is not None:
        parts.append(weather_asof(df, weather))
    return pd.concat(parts, axis=1)
