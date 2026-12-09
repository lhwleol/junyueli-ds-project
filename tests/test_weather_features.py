import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import features as F  # noqa: E402
import weather_features as W  # noqa: E402


def _raw(**over):
    base = dict(leg_id=["L1", "L2", "L3", "L4"], region=["Midwest", "Mountain", None, "Midwest"],
                scheduled_window_minutes=[240, 240, 240, 240], leg_distance_km=[300.0, 50.0, 250.0, 1.0],
                departure_hour=[8, 9, 10, 11], weather_condition=["Snow", "Clear", None, "Fog"],
                avg_speed_kmh=[60.0, 50.0, 60.0, 40.0], vehicle_class=["Light Van"] * 4,
                stop_sequence_position=[3, 4, 5, 6], demand_spike_flag=[False] * 4,
                on_time_delivery=[0, 1, 1, 1], carrier_close_code=["X", "Y", "Y", "Y"])
    base.update(over)
    return pd.DataFrame(base)


def _build(raw):
    return W.add_weather_features(raw, F.build_features(raw))


def test_columns_added_and_target_last():
    out = _build(_raw())
    assert all(c in out.columns for c in W.WX_REGISTRY)
    assert out.columns[-1] == F.TARGET


def test_values():
    out = _build(_raw())
    assert out.loc[0, "wx__is_adverse"] == 1 and out.loc[1, "wx__is_adverse"] == 0
    assert np.isnan(out.loc[2, "wx__is_adverse"])                      # missing weather stays missing
    assert out.loc[0, "wx__region_condition"] == "Midwest|Snow"
    assert out.loc[2, "wx__region_condition"] == "missing|missing"
    assert out.loc[0, "wx__severity_x_distance"] == 2 * 300.0
    assert out.loc[0, "wx__adverse_long_leg"] == 1 and out.loc[3, "wx__adverse_long_leg"] == 0
    # 300 km at 60 km/h = 300 min; remaining 80% = 240 min; snow penalty 0.25 -> 240 * 0.25/0.75 = 80 min
    assert out.loc[0, "wx__expected_delay_min"] == pytest.approx(80.0)
    assert out.loc[1, "wx__expected_delay_min"] == 0.0                 # clear weather -> no delay
    assert np.isnan(out.loc[3, "wx__expected_delay_min"])              # short leg: early speed unusable
    assert out.loc[0, "wx__adj_slack_min"] == pytest.approx(240 - 300 - 80)


def test_row_wise_no_cross_row_dependence():
    raw = _raw()
    full = _build(raw)
    single = _build(raw.iloc[[0]])
    pd.testing.assert_series_equal(full.iloc[0][list(W.WX_REGISTRY)], single.iloc[0][list(W.WX_REGISTRY)])


def test_does_not_read_post_outcome_columns():
    a = _build(_raw())
    b = _build(_raw(carrier_close_code=["Z"] * 4, on_time_delivery=[1, 1, 1, 1]))
    pd.testing.assert_frame_equal(a[list(W.WX_REGISTRY)], b[list(W.WX_REGISTRY)])


def test_unknown_category_rejected():
    with pytest.raises(ValueError):
        _build(_raw(weather_condition=["Hail", "Clear", None, "Fog"]))


def test_penalty_table_covers_severity_table():
    assert set(W.SPEED_PENALTY) == set(F.WEATHER_SEVERITY)
