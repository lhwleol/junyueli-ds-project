"""Week 6 · Draw the join-key feasibility map (docs/week6/figures/join_key_map.png).

    python scripts/join_key_diagram.py

Left: what each leg record has. Middle: the keys each external source needs. Right: the sources.
Green = key available, red = key missing (fixed project constraint), amber = only a coarse proxy.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "docs" / "week6" / "figures" / "join_key_map.png"
GREEN, RED, AMBER, GREY, INK = "#2a9d8f", "#d1495b", "#e9a03b", "#e9ecef", "#212529"


def box(ax, x, y, w, h, text, fc, ec=INK, fs=8.5, color=INK, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.015",
                                fc=fc, ec=ec, lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color,
            weight="bold" if bold else "normal")


def main() -> None:
    fig, ax = plt.subplots(figsize=(13, 7.4))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    ax.text(0.10, 0.965, "What a leg record has", ha="center", fontsize=10, weight="bold")
    ax.text(0.47, 0.965, "Join keys the sources need", ha="center", fontsize=10, weight="bold")
    ax.text(0.85, 0.965, "External sources", ha="center", fontsize=10, weight="bold")

    have = [("region  (6 broad regions)", AMBER), ("departure_hour  (0-23, no date)", AMBER),
            ("weather_condition  (pre-joined)", GREEN), ("leg_distance_km  (straight line)", GREEN),
            ("departure date / timestamp", RED), ("depot & destination lat/lon", RED),
            ("vehicle_id / route id", RED)]
    ys = [0.84, 0.74, 0.64, 0.54, 0.40, 0.30, 0.20]
    for (t, c), y in zip(have, ys):
        box(ax, 0.0, y, 0.20, 0.07, t, fc=c, color="white" if c != GREY else INK, fs=8)

    keys = {"time": (0.40, 0.78, "observation / event TIME\n(date + hour)"),
            "loc": (0.40, 0.58, "LOCATION\n(lat/lon -> station\nor road segment)"),
            "reg": (0.40, 0.38, "REGION or city\n(coarse area)"),
            "hod": (0.40, 0.18, "HOUR-OF-DAY only\n(typical profile, no date)")}
    kcol = {"time": RED, "loc": RED, "reg": AMBER, "hod": AMBER}
    for k, (x, y, t) in keys.items():
        box(ax, x, y, 0.15, 0.09, t, fc=kcol[k], color="white", fs=8)

    src = [("GHCNh hourly\n(NOAA, historical)", 0.84), ("NWS / METAR latest obs\n(live)", 0.72),
           ("NWS gridpoint forecast\n(live, 2.5 km grid)", 0.60), ("TomTom Traffic Flow\n(live, road segments)", 0.48),
           ("FHWA NPMRDS\n(historical, 5-min, NHS segments)", 0.36), ("TomTom Traffic Index\n(city-level annual)", 0.24)]
    for t, y in src:
        box(ax, 0.76, y, 0.19, 0.08, t, fc=GREY, fs=8)

    def arrow(x0, y0, x1, y1, c):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="->", color=c, lw=1.4, shrinkA=2, shrinkB=2))
    # leg fields -> keys
    arrow(0.20, 0.435, 0.40, 0.825, RED)      # date -> time
    arrow(0.20, 0.775, 0.40, 0.80, AMBER)     # hour -> time (partial)
    arrow(0.20, 0.335, 0.40, 0.625, RED)      # lat/lon -> location
    arrow(0.20, 0.875, 0.40, 0.425, AMBER)    # region -> region
    arrow(0.20, 0.775, 0.40, 0.225, AMBER)    # hour -> hour-of-day profile
    # keys -> sources
    for y in (0.88, 0.76, 0.64, 0.52, 0.40):
        arrow(0.55, 0.825, 0.76, y, RED)
    for y in (0.88, 0.76, 0.64, 0.52, 0.40):
        arrow(0.55, 0.625, 0.76, y + 0.005, RED)
    arrow(0.55, 0.425, 0.76, 0.28, AMBER)
    arrow(0.55, 0.425, 0.76, 0.86, AMBER)
    arrow(0.55, 0.225, 0.76, 0.39, AMBER)

    ax.text(0.47, 0.07, "Every time-specific join needs a date AND a location. Neither exists, so no source can be joined to an\n"
            "individual leg at its actual time. Only coarse region x hour-of-day 'typical conditions' profiles are joinable.",
            ha="center", fontsize=9, style="italic")
    for c, lab, x in [(GREEN, "available", 0.02), (AMBER, "coarse proxy only", 0.16), (RED, "missing (fixed constraint)", 0.33)]:
        ax.add_patch(FancyBboxPatch((x, 0.005), 0.02, 0.025, boxstyle="square,pad=0", fc=c, ec="none"))
        ax.text(x + 0.027, 0.017, lab, va="center", fontsize=8.5)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=150, bbox_inches="tight"); plt.close(fig)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
