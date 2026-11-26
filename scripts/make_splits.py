"""Week 4 · Create the train / validation / test split (60 / 20 / 20).

    python scripts/make_splits.py

Design (docs/week4/model_and_split_design.md):
  * TEST       = the sealed holdout file (600 legs, 20%). It is NOT read here - only its row count is
                 used for the summary - so no test information can influence model selection.
  * TRAIN/VAL  = the 2,400-leg training file split 1,800 / 600 (60% / 20% of all 3,000 legs).
  * There is no date or timestamp, so a split "by date" is impossible. leg_id order was tested in
    week 1 and is indistinguishable from a random shuffle, so it is not a time proxy either.
    The split is therefore STRATIFIED on is_late x extreme-value regime x region, with a fixed seed,
    so that the 19 Mountain late legs and the capped cluster are spread proportionally.
  * If timestamps are recovered, replace assign_random_stratified() with assign_by_date() (below).

Outputs: data/processed/splits_v1.csv (leg_id, split)
         docs/week4/split_summary.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
TRAIN_FILE = ROOT / "data" / "delivery_leg_telemetry_train.csv"
HOLDOUT_FILE = ROOT / "data" / "delivery_leg_telemetry_holdout.csv"
OUT_SPLITS = ROOT / "data" / "processed" / "splits_v1.csv"
OUT_SUMMARY = ROOT / "docs" / "week4" / "split_summary.csv"
SEED = 42
VAL_SIZE = 600
CAPS = {"leg_distance_km": 420, "avg_speed_kmh": 105, "scheduled_window_minutes": 480,
        "stop_sequence_position": 22, "departure_hour": 23}


def strata(df: pd.DataFrame) -> pd.Series:
    is_late = (1 - df["on_time_delivery"]).astype(str)
    extreme = (sum((df[c] == v) for c, v in CAPS.items()) > 0).astype(int).astype(str)
    region = df["region"].fillna("missing")
    s = is_late + "_" + extreme + "_" + region
    # merge strata too small to split (fewer than 5 legs) into is_late x extreme
    small = s.map(s.value_counts()) < 5
    s[small] = (is_late + "_" + extreme)[small]
    return s


def assign_random_stratified(df: pd.DataFrame) -> pd.Series:
    tr, va = train_test_split(df.index, test_size=VAL_SIZE, stratify=strata(df), random_state=SEED)
    return pd.Series("train", index=df.index).where(~df.index.isin(va), "validation")


def assign_by_date(df: pd.DataFrame, date_col: str, embargo_days: int = 1) -> pd.Series:
    """For when timestamps exist: oldest 75% of the training file's dates -> train, newest 25% -> validation,
    with an embargo gap so legs from the same day/route never sit on both sides. Not used yet."""
    d = pd.to_datetime(df[date_col]).dt.normalize()
    cut = d.quantile(0.75)
    split = pd.Series("train", index=df.index)
    split[d > cut + pd.Timedelta(days=embargo_days)] = "validation"
    split[(d > cut) & (d <= cut + pd.Timedelta(days=embargo_days))] = "embargo_dropped"
    return split


def main() -> None:
    df = pd.read_csv(TRAIN_FILE)
    df["split"] = assign_random_stratified(df)
    df["is_late"] = 1 - df["on_time_delivery"]
    df["extreme"] = (sum((df[c] == v) for c, v in CAPS.items()) > 0).astype(int)

    OUT_SPLITS.parent.mkdir(parents=True, exist_ok=True)
    df[["leg_id", "split"]].to_csv(OUT_SPLITS, index=False)

    n_test = sum(1 for _ in open(HOLDOUT_FILE)) - 1 if HOLDOUT_FILE.exists() else 600
    total = len(df) + n_test
    rows = []
    for name, g in df.groupby("split"):
        rows.append({"split": name, "legs": len(g), "share_of_all": len(g) / total,
                     "late": int(g.is_late.sum()), "late_rate": g.is_late.mean(),
                     "extreme_share": g.extreme.mean(),
                     "mountain_legs": int((g.region == "Mountain").sum()),
                     "mountain_late": int(((g.region == "Mountain") & (g.is_late == 1)).sum())})
    rows.append({"split": "test (sealed holdout, not read)", "legs": n_test, "share_of_all": n_test / total})
    summ = pd.DataFrame(rows)
    OUT_SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    summ.round(4).to_csv(OUT_SUMMARY, index=False)
    pd.set_option("display.width", 160)
    print(summ.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
