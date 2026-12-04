"""Week 5 · Temporal pattern identification (what CAN be seen without timestamps).

    python scripts/temporal_patterns.py

The extract has no date or timestamp, so day-of-week, seasonal and trend patterns cannot be
measured. Three time-like structures do exist and are analysed here, on the TRAIN split only
(validation and the sealed test set are not used):
  1. hour-of-day cycle      - late rate by departure_hour (all legs and non-extreme legs)
  2. within-day sequence    - late rate by stop_sequence_position (order of the leg in the route)
  3. record order (leg_id)  - is there any drift/trend across the sequence of records?
     (re-checks the week 1 finding on the train split; leg_id behaved like a random shuffle)

Outputs: docs/week5/temporal_patterns.csv, docs/week5/figures/temporal_patterns.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "delivery_leg_telemetry_train.csv"
SPLITS = ROOT / "data" / "processed" / "splits_v1.csv"
OUT = ROOT / "docs" / "week5"
CAPS = {"leg_distance_km": 420, "avg_speed_kmh": 105, "scheduled_window_minutes": 480,
        "stop_sequence_position": 22, "departure_hour": 23}


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def rate_table(df, col, label):
    rows = []
    for v, g in df.groupby(col):
        k, n = int(g.is_late.sum()), len(g)
        lo, hi = wilson(k, n)
        rows.append({"pattern": label, "value": v, "legs": n, "late": k, "late_rate": k / n, "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def main() -> None:
    df = pd.read_csv(RAW)
    if SPLITS.exists():
        df = df.merge(pd.read_csv(SPLITS), on="leg_id")
        df = df[df.split == "train"]
    df["is_late"] = 1 - df["on_time_delivery"]
    df["extreme"] = sum((df[c] == v) for c, v in CAPS.items()) > 0
    ne = df[~df.extreme]

    tables = [rate_table(df.dropna(subset=["departure_hour"]), "departure_hour", "hour (all legs)"),
              rate_table(ne.dropna(subset=["departure_hour"]), "departure_hour", "hour (non-extreme)"),
              rate_table(df.dropna(subset=["stop_sequence_position"]), "stop_sequence_position", "stop position (all legs)"),
              rate_table(ne.dropna(subset=["stop_sequence_position"]), "stop_sequence_position", "stop position (non-extreme)")]

    # leg_id order: trend + autocorrelation + runs test
    df["seq"] = df.leg_id.str.extract(r"(\d+)$", expand=False).astype(int)
    d = df.sort_values("seq")
    d["block"] = pd.qcut(d.seq, 10, labels=False)
    blk = d.groupby("block").is_late.agg(["count", "sum", "mean"]).reset_index()
    tables.append(pd.DataFrame({"pattern": "leg_id decile", "value": blk.block, "legs": blk["count"],
                                "late": blk["sum"], "late_rate": blk["mean"]}))
    trend = stats.spearmanr(d.seq, d.is_late)
    chi_p = stats.chi2_contingency(pd.crosstab(d.block, d.is_late))[1]
    ac1 = d.is_late.astype(float).autocorr(1)

    # cyclic test: does a sin/cos(hour) logistic fit beat a constant? (non-extreme legs)
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score, StratifiedKFold
    h = ne.dropna(subset=["departure_hour"])
    Xc = np.c_[np.sin(2 * np.pi * h.departure_hour / 24), np.cos(2 * np.pi * h.departure_hour / 24)]
    cyc_auc = cross_val_score(LogisticRegression(), Xc, h.is_late, scoring="roc_auc",
                              cv=StratifiedKFold(5, shuffle=True, random_state=42)).mean()
    hr_chi_p = stats.chi2_contingency(pd.crosstab(h.departure_hour, h.is_late))[1]
    st = ne.dropna(subset=["stop_sequence_position"])
    stop_rho = stats.spearmanr(st.stop_sequence_position, st.is_late)

    OUT.mkdir(parents=True, exist_ok=True)
    out = pd.concat(tables, ignore_index=True)
    out.round(4).to_csv(OUT / "temporal_patterns.csv", index=False)

    # figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, key, xl in [(axes[0], "hour", "departure_hour"), (axes[1], "stop position", "stop_sequence_position")]:
        for lab, col in [(f"{key} (all legs)", "#9aa5b1"), (f"{key} (non-extreme)", "#2a6fdb")]:
            t = out[out.pattern == lab]
            ax.errorbar(t.value, t.late_rate * 100, yerr=[((t.late_rate - t.ci_low) * 100).clip(lower=0), ((t.ci_high - t.late_rate) * 100).clip(lower=0)],
                        fmt="o-", ms=3, lw=1, capsize=2, color=col, label=lab.split("(")[1].rstrip(")"))
        ax.set_xlabel(xl); ax.set_ylabel("late rate (%) ± 95% CI"); ax.legend(frameon=False, fontsize=8)
    axes[0].set_title(f"Hour-of-day cycle\nnon-extreme: chi2 p={hr_chi_p:.2f}, sin/cos CV AUC={cyc_auc:.2f}", fontsize=9, loc="left")
    axes[1].set_title(f"Within-day route sequence\nnon-extreme: Spearman rho={stop_rho.statistic:+.3f}, p={stop_rho.pvalue:.2f}", fontsize=9, loc="left")
    t = out[out.pattern == "leg_id decile"]
    axes[2].bar(t.value, t.late_rate * 100, color="#2a9d8f")
    axes[2].axhline(df.is_late.mean() * 100, ls="--", color="grey")
    axes[2].set_xlabel("leg_id decile (record order)"); axes[2].set_ylabel("late rate (%)")
    axes[2].set_title(f"Record order (proxy for time?)\nSpearman trend p={trend.pvalue:.2f}, chi2 p={chi_p:.2f}, lag-1 r={ac1:+.3f}", fontsize=9, loc="left")
    for ax in axes:
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.suptitle("Temporal structure visible in the training split (1,800 legs) - no date or timestamp exists", fontsize=10, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(OUT / "figures" / "temporal_patterns.png", dpi=150); plt.close(fig)

    print(f"legs {len(df)}, non-extreme {len(ne)}")
    print(f"hour (non-extreme): chi2 p={hr_chi_p:.3f}, cyclic sin/cos CV ROC-AUC={cyc_auc:.3f}")
    print(f"stop position (non-extreme): Spearman rho={stop_rho.statistic:+.3f} p={stop_rho.pvalue:.3f}")
    print(f"leg_id order: Spearman trend rho={trend.statistic:+.3f} p={trend.pvalue:.3f}; decile chi2 p={chi_p:.3f}; lag-1 autocorr={ac1:+.3f}")
    allh = out[out.pattern == "hour (all legs)"].set_index("value")
    print("all-legs late rate hour 22 vs 23:", allh.loc[[22.0, 23.0], ["legs", "late_rate"]].round(3).to_dict())


if __name__ == "__main__":
    main()
