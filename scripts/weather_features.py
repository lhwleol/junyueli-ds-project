"""Week 6 · Weather-derived features (feature set v1.2.0 = v1.1.0 + this add-on).

External joins are not possible (no timestamp / coordinates; docs/week6/external_data_scoping.md),
so per mentor guidance the weather signal is engineered from the column we already have,
`weather_condition`, crossed with `region` and `leg_distance_km`.

All features are ROW-WISE: each value uses only that leg's own columns, so they are safe to compute
on any rows (no fitting, no label). They never read carrier_close_code / on_time_delivery.

Features
  wx__is_adverse            1 if condition is anything other than Clear (NaN if condition missing)
  wx__region_condition      categorical cross "region|condition" ("missing" parts kept explicit)
  wx__severity_x_distance   ordinal severity (0-3) x leg distance (km)
  wx__adverse_long_leg      1 if adverse weather AND leg >= LONG_LEG_KM
  wx__speed_penalty         assumed fractional speed loss for the condition (table below, NOT fitted)
  wx__expected_delay_min    extra minutes the remaining 80% of the leg would take at the penalised speed
  wx__adj_slack_min         window minus (implied travel time + expected weather delay)

SPEED_PENALTY is a documented planning assumption (order of magnitude of the speed reductions the
FHWA Road Weather Management Program reports for rain, snow and low visibility). It is fixed, not
learned from our labels, so it cannot leak the target.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import features as F

WEATHER_FEATURE_VERSION = "1.2.0"
LONG_LEG_KM = 200.0                      # ~ median leg distance (week 2 EDA)
REMAINING_SHARE = 0.8                    # prediction point t0 = 20% of the leg covered
SPEED_PENALTY = {"Clear": 0.00, "Light Rain": 0.05, "Fog": 0.10, "Heavy Rain": 0.15,
                 "Snow": 0.25, "Severe Storm": 0.30}

WX_REGISTRY: dict[str, tuple[str, str, str]] = {
    "wx__is_adverse":          ("weather", F.BINARY, "1 if condition is not Clear"),
    "wx__region_condition":    ("weather", F.CATEGORICAL, "region x weather condition cross"),
    "wx__severity_x_distance": ("weather", F.NUMERIC, "weather severity (0-3) x leg distance (km)"),
    "wx__adverse_long_leg":    ("weather", F.BINARY, f"1 if adverse weather and leg >= {LONG_LEG_KM:.0f} km"),
    "wx__speed_penalty":       ("weather", F.NUMERIC, "assumed fractional speed loss for the condition"),
    "wx__expected_delay_min":  ("weather", F.NUMERIC, "extra minutes for the remaining 80% of the leg at penalised speed"),
    "wx__adj_slack_min":       ("weather", F.NUMERIC, "window minus (implied travel + expected weather delay)"),
}
REGION_CROSS = ["wx__region_condition"]
DISTANCE_CROSS = ["wx__is_adverse", "wx__severity_x_distance", "wx__adverse_long_leg",
                  "wx__speed_penalty", "wx__expected_delay_min", "wx__adj_slack_min"]
FULL_REGISTRY = {**F.REGISTRY, **WX_REGISTRY}


def add_weather_features(raw: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
    """Return `feats` (output of features.build_features on the same rows) with the WX_REGISTRY columns added."""
    if not raw.index.equals(feats.index):
        raise ValueError("raw and feats must share the same index")
    out = feats.copy()
    wx = raw["weather_condition"]
    unknown = set(wx.dropna().unique()) - set(SPEED_PENALTY)
    if unknown:
        raise ValueError(f"unknown weather categories: {sorted(unknown)}")
    dist = raw["leg_distance_km"]
    sev = feats["wx__severity"]

    out["wx__is_adverse"] = (wx != "Clear").astype(float).where(wx.notna())
    out["wx__region_condition"] = raw["region"].fillna("missing").astype(str) + "|" + wx.fillna("missing").astype(str)
    out["wx__severity_x_distance"] = sev * dist
    out["wx__adverse_long_leg"] = ((out["wx__is_adverse"] == 1) & (dist >= LONG_LEG_KM)).astype(float) \
        .where(out["wx__is_adverse"].notna() & dist.notna())
    pen = wx.map(SPEED_PENALTY)
    out["wx__speed_penalty"] = pen
    remaining_min = REMAINING_SHARE * feats["veh__implied_travel_min"]          # NaN when early speed unusable
    out["wx__expected_delay_min"] = (remaining_min * pen / (1 - pen)).clip(0, F.MAX_TRAVEL_MIN)
    out["wx__adj_slack_min"] = feats["veh__window_slack_min"] - out["wx__expected_delay_min"]

    # keep the target as the last column, as in build_features
    if F.TARGET in out.columns:
        out = out[[c for c in out.columns if c != F.TARGET] + [F.TARGET]]
    return out
