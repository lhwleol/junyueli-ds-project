"""Week 5 · Draw the temporal alignment diagram (docs/week5/figures/temporal_alignment.png).

    python scripts/temporal_alignment_diagram.py

Panel 1: which other legs' outcomes a prediction for leg c may use (the cutoff rule).
Panel 2: how the train / validation / test split would be laid out in time, with embargo gaps.
Uses the same synthetic legs as tests/test_temporal_features.py.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "week5" / "figures" / "temporal_alignment.png"
GREEN, RED, BLUE, GREY = "#2a9d8f", "#d1495b", "#2a6fdb", "#9aa5b1"


def main() -> None:
    legs = pd.DataFrame([
        ("a  (V1, earlier stop)", "08:00", "08:20", "09:00"),
        ("b  (V1, previous stop)", "09:05", "09:30", "10:30"),
        ("d  (V2, same region)", "09:00", "10:31", "11:00"),
        ("e  (V3, same region)", "06:30", "06:50", "07:10"),
        ("c  (V1)  <- leg being predicted", "10:00", "10:29", "12:00"),
    ], columns=["leg", "dep", "t0", "close"])
    day = "2026-03-01 "
    for col in ["dep", "t0", "close"]:
        legs[col] = pd.to_datetime(day + legs[col])
    t0 = legs.iloc[-1]["t0"]
    win = pd.Timedelta("3h")

    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(12, 7.2), gridspec_kw={"height_ratios": [3, 1.25]})
    ax.axvspan(t0 - win, t0, color=BLUE, alpha=0.07)
    ax.text(t0 - win + pd.Timedelta("3min"), 4.62, "lookback window [t0 - 3h, t0)", color=BLUE, fontsize=9, va="top")
    for i, r in legs.iterrows():
        y = 4 - i if i < 4 else 0
        target = i == 4
        ax.plot([r.dep, r.close], [y, y], color=GREY if not target else "#333", lw=6, solid_capstyle="butt", alpha=0.55)
        ax.plot(r.dep, y, "|", color="#333", ms=14)
        if target:
            ax.plot(r.t0, y, "D", color=BLUE, ms=9, zorder=5)
            ax.annotate("t0: prediction made\n(20% of leg covered)", xy=(r.t0, y), xytext=(r.t0 + pd.Timedelta("20min"), y + 0.55),
                        fontsize=8.5, arrowprops=dict(arrowstyle="->"))
            ax.plot(r.close, y, "s", color="#333", ms=7)
            ax.text(r.close, y - 0.35, "own outcome: never used", fontsize=8, ha="right", color="#333")
            continue
        used = r.close < t0 and r.close >= t0 - win
        old = r.close < t0 - win
        col = GREEN if used else (GREY if old else RED)
        ax.plot(r.close, y, "o", color=col, ms=10, zorder=5)
        why = ("known before t0, inside window -> USED" if used else
               "closed before the window -> not used (too old)" if old else
               "known AFTER t0 -> NOT USED (look-ahead)")
        if used:
            ax.text(r.close, y - 0.42, why, fontsize=8.5, color=col, ha="right")
        elif old:
            ax.text(r.close, y - 0.42, why, fontsize=8.5, color=col, ha="center")
        else:
            ax.text(r.close + pd.Timedelta("8min"), y - 0.42, why, fontsize=8.5, color=col, ha="left")
    ax.axvline(t0, color=BLUE, lw=1.5)
    ax.set_yticks(range(5), [legs.iloc[4].leg] + list(legs.iloc[:4].leg[::-1]))
    ax.set_ylim(-0.8, 4.8)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.set_xlim(pd.Timestamp(day + "06:00"), pd.Timestamp(day + "13:30"))
    ax.set_title("Cutoff rule: leg j's outcome may be used for leg i  <=>  close_j + label_lag  <  t0_i   (strict)\n"
                 "bar = departure -> close-out;  dot = moment the outcome becomes known", fontsize=10, loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    # panel 2: split in time
    segs = [("TRAIN (oldest 60% of dates)", 0, 60, GREEN), ("gap", 60, 62, GREY),
            ("VALIDATION (next ~20%)", 62, 81, BLUE), ("gap", 81, 83, GREY), ("TEST (newest ~17-20%)", 83, 100, RED)]
    for lab, a, b, c in segs:
        emb = lab == "gap"
        ax2.barh(0, b - a, left=a, color=c, alpha=0.4 if emb else 0.8, height=0.6)
        if emb:
            ax2.text((a + b) / 2, -0.45, "1-day\nembargo", ha="center", va="top", fontsize=7.5, color="#333")
        else:
            ax2.text((a + b) / 2, 0, lab, ha="center", va="center", fontsize=8.5, color="white")
    ax2.annotate("rolling features near a boundary may only look BACK;\nlegs in the embargo are dropped so the same day/route never spans two sets",
                 xy=(61, 0.32), xytext=(25, 0.75), fontsize=8.5, arrowprops=dict(arrowstyle="->"))
    ax2.set_xlim(0, 100); ax2.set_ylim(-1.0, 1.2); ax2.set_yticks([]); ax2.set_xlabel("time (share of the date range) ->")
    ax2.set_title("Split layout once timestamps exist (make_splits.assign_by_date)", fontsize=10, loc="left")
    for s in ("top", "right", "left"):
        ax2.spines[s].set_visible(False)
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=150)
    plt.close(fig)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
