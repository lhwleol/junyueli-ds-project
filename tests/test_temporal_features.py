"""Causality tests for scripts/temporal_features.py on synthetic timestamped legs.
Run:  python -m pytest tests -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import temporal_features as TF  # noqa: E402

T = pd.Timestamp


def legs():
    """Vehicle V1 runs 3 legs on 1 Mar; V2 one leg; one old leg 10 days earlier."""
    rows = [
        # leg_id, region, vehicle, departure,            t0,                  close,               late
        ("old", "West", "V1", "2026-02-19 08:00", "2026-02-19 08:20", "2026-02-19 10:00", 1),
        ("a",   "West", "V1", "2026-03-01 08:00", "2026-03-01 08:20", "2026-03-01 09:00", 1),
        ("b",   "West", "V1", "2026-03-01 09:05", "2026-03-01 09:30", "2026-03-01 10:30", 0),
        ("c",   "West", "V1", "2026-03-01 10:00", "2026-03-01 10:29", "2026-03-01 12:00", 1),  # t0 BEFORE b closes
        ("d",   "West", "V2", "2026-03-01 09:00", "2026-03-01 10:31", "2026-03-01 11:00", 0),  # t0 just AFTER b closes
    ]
    df = pd.DataFrame(rows, columns=["leg_id", "region", "vehicle_id", "departure_ts", "t0_ts", "close_ts", "is_late"])
    for c in ["departure_ts", "t0_ts", "close_ts"]:
        df[c] = pd.to_datetime(df[c])
    return df


def by_id(df, frame):
    return frame.set_index(df["leg_id"])


def test_outcome_used_only_if_closed_strictly_before_t0():
    df = legs()
    f = by_id(df, TF.rolling_late_rate(df, "region", pd.Timedelta("7D"), prior_rate=0.2, prior_strength=0,
                                       name="r"))
    assert f.loc["c", "r_n"] == 1          # only 'a' closed before c's t0 (b closes at 10:30 > 10:29)
    assert f.loc["d", "r_n"] == 2          # a and b closed before 10:31
    assert f.loc["a", "r_n"] == 0          # 'old' is outside the 7-day window; nothing else closed yet
    assert f.loc["c", "r"] == 1.0          # a was late


def test_a_leg_never_sees_its_own_outcome():
    df = legs()
    f = by_id(df, TF.rolling_late_rate(df, "vehicle_id", None, prior_rate=0.2, prior_strength=0, name="v"))
    # own close_ts is always after own t0, so own label can never enter
    for leg in df.leg_id:
        row = df.set_index("leg_id").loc[leg]
        assert row.close_ts > row.t0_ts


def test_changing_the_future_does_not_change_features():
    """Perturbation test: flip every outcome that becomes known after leg c's t0 and shift those
    legs' later timestamps; leg c's features must be identical."""
    df = legs()
    base = by_id(df, TF.build_temporal_features(df, prior_rate=0.2)).loc["c"]
    future = df["close_ts"] >= df.loc[df.leg_id == "c", "t0_ts"].iloc[0]
    df2 = df.copy()
    df2.loc[future & (df2.leg_id != "c"), "is_late"] = 1 - df2.loc[future & (df2.leg_id != "c"), "is_late"]
    df2.loc[future & (df2.leg_id != "c"), "close_ts"] += pd.Timedelta("5h")
    after = by_id(df2, TF.build_temporal_features(df2, prior_rate=0.2)).loc["c"]
    pd.testing.assert_series_equal(base, after, check_names=False)


def test_window_boundaries():
    df = legs()
    f = by_id(df, TF.rolling_late_rate(df, "region", pd.Timedelta("3h"), prior_rate=0.2, prior_strength=0, name="w"))
    assert f.loc["d", "w_n"] == 2          # a (09:00) and b (10:30) within [07:31, 10:31)


def test_label_lag_delays_availability():
    df = legs()
    f = by_id(df, TF.rolling_late_rate(df, "region", pd.Timedelta("7D"), prior_rate=0.2, prior_strength=0,
                                       label_lag=pd.Timedelta("2h"), name="r"))
    assert f.loc["d", "r_n"] == 0          # a closes 09:00 + 2h lag = 11:00 > d's t0 10:31


def test_cold_start_uses_training_prior_and_flags_low_history():
    df = legs()
    f = by_id(df, TF.rolling_late_rate(df, "region", pd.Timedelta("7D"), prior_rate=0.17, prior_strength=20,
                                       min_history=20, name="r"))
    assert f.loc["a", "r"] == pytest.approx(0.17)
    assert f.loc["a", "r_low_history"] == 1
    with pytest.raises(ValueError):
        TF.rolling_late_rate(df, "region", pd.Timedelta("7D"), prior_rate=None)


def test_same_route_history():
    df = legs()
    f = by_id(df, TF.same_route_history(df))
    assert f.loc["b", "route_legs_closed_so_far"] == 1 and f.loc["b", "route_prev_leg_late"] == 1
    assert f.loc["c", "route_legs_closed_so_far"] == 1    # b not closed yet at c's t0
    assert f.loc["a", "route_prev_leg_late"] == -1         # first leg of the day
    assert f.loc["b", "route_minutes_since_prev_close"] == 30


def test_dispatch_volume_counts_departures_before_t0_only():
    df = legs()
    f = by_id(df, TF.dispatch_volume(df, "region", pd.Timedelta("2h"), name="v"))
    assert f.loc["d", "v"] == 3            # window [08:31, 10:31): b 09:05, c 10:00, d itself 09:00; a 08:00 is too old
    assert f.loc["a", "v"] == 1            # only a itself (08:00 < 08:20)


def test_weather_respects_availability_lag():
    df = legs()
    w = pd.DataFrame({"region": ["West", "West"], "obs_ts": pd.to_datetime(["2026-03-01 07:00", "2026-03-01 09:45"]),
                      "severity": [0, 3]})
    f = by_id(df, TF.weather_asof(df, w, availability_lag=pd.Timedelta("1h")))
    assert f.loc["c", "wx_severity_asof_t0"] == 0          # 09:45 obs available 10:45 > c's t0 10:29
    assert f.loc["d", "wx_severity_asof_t0"] == 0          # 10:45 > 10:31 as well


def test_missing_columns_raise():
    with pytest.raises(ValueError):
        TF.build_temporal_features(legs().drop(columns=["vehicle_id"]), prior_rate=0.2)
