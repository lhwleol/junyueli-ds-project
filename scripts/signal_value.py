"""Week 6 · Signal value attribution and integration trade-off.

    python scripts/signal_value.py          (~4 min)

LIFT  = leave-one-group-out ablation of the selected week 4 model (same HGB, same hyper-parameters):
        lift(group) = score(full set) - score(full set without the group); for the week 6 weather crosses,
        which are not in the selected set, lift = score(selected + crosses) - score(selected).
        Measured in three settings (paired, test split sealed):
          all legs        static validation (train 1,800 -> validation 600), paired bootstrap CI
          non-extreme     model trained & evaluated without capped / hour-23 rows, 5x5 repeated CV (PRIMARY:
                          caps are treated as a pipeline artifact)
          walk-forward    week 5 leg_id walk-forward, 6 folds, all legs
COST  = (a) measured: feature build + model scoring time per leg on this machine,
        (b) documented: data freshness at t0 and retrieval latency per source (docs/week6/external_data_scoping.md §5).
External sources that cannot be joined (no timestamp / coordinates) get no lift estimate: "not measurable".

Outputs: docs/week6/signal_value_lift.csv, docs/week6/signal_value_ranking.csv,
         docs/week6/figures/signal_value_tradeoff.png
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features as F  # noqa: E402
import retrain_weather as R  # noqa: E402
import walk_forward_cv as WF  # noqa: E402
import weather_features as W  # noqa: E402

warnings.filterwarnings("ignore")
SEED = 42
OUT, FIG = R.OUT, R.FIG
BASE = R.BASE

GROUPS = {   # group -> (features, in selected model?)
    "Route plan":            (["route__leg_distance_km", "route__stop_position", "route__window_min"], True),
    "Time of day":           (["time__departure_hour", "time__is_night"], True),
    "Vehicle & telematics":  (["veh__class", "veh__early_speed_kmh", "miss__early_speed"], True),
    "Weather (existing)":    (["wx__condition", "wx__severity", "wx__bad_weather_x_heavy"], True),
    "Weather crosses (wk 6)": (W.REGION_CROSS + W.DISTANCE_CROSS, False),
}

# documented inference-time cost (scoping doc §5); retrieval times are planning estimates, not measurements
COST = {
    "Route plan":             dict(source="Dispatch plan (internal)", freshness_at_t0="known before departure",
                                   retrieval="~0 (already in dispatch record)", money="none", live="yes"),
    "Time of day":            dict(source="Dispatch plan (internal)", freshness_at_t0="known before departure",
                                   retrieval="~0", money="none", live="yes"),
    "Vehicle & telematics":   dict(source="Telematics stream (internal)", freshness_at_t0="seconds-minutes",
                                   retrieval="< 1 s (internal stream)", money="none (existing)", live="yes"),
    "Weather (existing)":     dict(source="Overnight NOAA station join", freshness_at_t0="~1 day (added after the leg)",
                                   retrieval="n/a - batch", money="none", live="NO - too slow as built; live substitute = NWS/METAR"),
    "Weather crosses (wk 6)": dict(source="Derived from existing weather", freshness_at_t0="same as weather input",
                                   retrieval="same as weather input", money="none", live="NO - inherits overnight join"),
}
NOT_MEASURABLE = [  # external sources from the scoping doc: no lift estimate possible (missing join keys)
    ("NWS / METAR latest observations", "<= ~60 min", "~0.2-1 s per call, cacheable per station", "free", "yes",
     "depot lat/lon (station)"),
    ("NWS gridpoint forecast", "forecast cycle (hours)", "~0.5-2 s (2 calls), cacheable per grid cell", "free", "yes, with caching",
     "destination lat/lon, times"),
    ("TomTom Traffic Flow", "~1 min", "~0.1-0.5 s per segment x many segments", "commercial licence", "BORDERLINE",
     "route geometry, timestamp"),
    ("NOAA GHCNh (historical)", "1+ day", "batch download", "free", "NO - training/backfill only", "station + date"),
    ("FHWA NPMRDS (historical)", "~1 month", "batch (monthly release)", "licence (RITIS)", "NO - training/profiles only",
     "TMC segment + date"),
    ("TomTom Traffic Index", "~1 year", "static table", "agreement", "yes (static profile)", "city, weekday"),
    ("Temporal lag features (wk 5)", "would be minutes", "in-memory", "none", "yes, if timestamps existed",
     "departure/close-out timestamps, vehicle_id"),
]


def sets():
    s = {"FULL": BASE}
    for g, (cols, in_base) in GROUPS.items():
        s[g] = [c for c in BASE if c not in cols] if in_base else BASE + cols
    return s


def lift_sign(g):   # FULL - without (in base) | with - FULL (add-on)
    return 1 if GROUPS[g][1] else -1


def main() -> None:
    t0 = time.time()
    X, y, extreme, split, order = R.load()
    tr, va = split == "train", split == "validation"
    S = sets()
    rows = []

    # all legs, static validation
    preds = {n: R.fit_predict(c, X[tr], y[tr], X[va], with_threshold=False)[1] for n, c in S.items()}
    yv = y[va].to_numpy()
    for g in GROUPS:
        a, b = (preds[g], preds["FULL"]) if lift_sign(g) == 1 else (preds["FULL"], preds[g])
        bt = R.paired_boot(yv, a, b)
        for m, (mean, lo, hi) in bt.items():
            rows.append({"group": g, "setting": "all legs (static validation)", "metric": m, "lift": mean,
                         "ci95_low": lo, "ci95_high": hi})

    # non-extreme, 5x5 CV  and  walk-forward all legs
    keep = ~extreme
    Xn, yn = X[keep].reset_index(drop=True), y[keep].reset_index(drop=True)
    plans = [("non-extreme legs (5x5 CV)", Xn, yn,
              RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED).split(Xn, yn)),
             ("walk-forward (all legs)", X, y,
              WF.WalkForwardSplit(n_splits=6, initial_train=0.4, embargo=WF.EMBARGO_LEGS).split(order))]
    for setting, Xs, ys, folds in plans:
        sc = {n: {"pr_auc": [], "roc_auc": []} for n in S}
        for a, b in folds:
            for n, c in S.items():
                p = R.fit_predict(c, Xs.iloc[a], ys.iloc[a], Xs.iloc[b], with_threshold=False)[1]
                sc[n]["pr_auc"].append(average_precision_score(ys.iloc[b], p))
                sc[n]["roc_auc"].append(roc_auc_score(ys.iloc[b], p))
        for g in GROUPS:
            for m in ("pr_auc", "roc_auc"):
                d = lift_sign(g) * (np.array(sc["FULL"][m]) - np.array(sc[g][m]))
                mean, lo, hi, _ = R.fold_ci(d)
                rows.append({"group": g, "setting": setting, "metric": m, "lift": mean, "ci95_low": lo, "ci95_high": hi})

    lift = pd.DataFrame(rows)
    lift["verdict"] = np.where(lift.ci95_low > 0, "helps", np.where(lift.ci95_high < 0, "hurts", "no detectable lift"))
    lift.round(4).to_csv(OUT / "signal_value_lift.csv", index=False)

    # measured scoring cost per leg (features + preprocessing + predict), batch of 600 validation legs
    raw = pd.read_csv(R.T.RAW).merge(pd.read_csv(R.T.SPLITS), on="leg_id")
    raw_va = raw[raw.split == "validation"].drop(columns="split").reset_index(drop=True)
    full_pipe = R.fit_predict(S["FULL"], X[tr], y[tr], X[va], with_threshold=False)[0]
    wx_pipe = R.fit_predict(S["Weather crosses (wk 6)"], X[tr], y[tr], X[va], with_threshold=False)[0]
    def timed(fn, n=20):
        ts = []
        for _ in range(n):
            s = time.perf_counter(); fn(); ts.append(time.perf_counter() - s)
        return np.median(ts) / len(raw_va) * 1000
    ms_base = timed(lambda: full_pipe.predict_proba(F.build_features(raw_va)[S["FULL"]]))
    ms_wx = timed(lambda: wx_pipe.predict_proba(
        W.add_weather_features(raw_va, F.build_features(raw_va))[S["Weather crosses (wk 6)"]]))
    one = raw_va.iloc[[0]]
    single = []
    for _ in range(50):
        st = time.perf_counter(); full_pipe.predict_proba(F.build_features(one)[S["FULL"]])
        single.append(time.perf_counter() - st)
    ms_single = float(np.median(single) * 1000)          # one leg scored on its own (live-dispatch case)

    # ranking table: primary = non-extreme PR-AUC lift
    def get(g, setting, m="pr_auc"):
        r = lift[(lift.group == g) & (lift.setting == setting) & (lift.metric == m)].iloc[0]
        return r
    rank = []
    for g in GROUPS:
        ne, al, wf = get(g, "non-extreme legs (5x5 CV)"), get(g, "all legs (static validation)"), get(g, "walk-forward (all legs)")
        rank.append({"group": g, "features": len(GROUPS[g][0]), "in_selected_model": GROUPS[g][1],
                     "lift_pr_auc_nonextreme": ne.lift, "ne_ci95": f"[{ne.ci95_low:+.3f}, {ne.ci95_high:+.3f}]",
                     "ne_verdict": ne.verdict,
                     "lift_roc_auc_nonextreme": get(g, "non-extreme legs (5x5 CV)", "roc_auc").lift,
                     "lift_pr_auc_all_legs": al.lift, "all_ci95": f"[{al.ci95_low:+.3f}, {al.ci95_high:+.3f}]",
                     "lift_pr_auc_walk_forward": wf.lift, "wf_ci95": f"[{wf.ci95_low:+.3f}, {wf.ci95_high:+.3f}]",
                     **COST[g],
                     "scoring_ms_per_leg": round(ms_wx - ms_base, 4) if not GROUPS[g][1] else np.nan})
    rank = pd.DataFrame(rank).sort_values("lift_pr_auc_nonextreme", ascending=False)
    rank.insert(0, "rank", range(1, len(rank) + 1))
    ext = pd.DataFrame(NOT_MEASURABLE, columns=["group", "freshness_at_t0", "retrieval", "money", "live", "missing_join_keys"])
    ext["lift_pr_auc_nonextreme"] = "not measurable (cannot join)"
    ext["source"] = "external"
    out = pd.concat([rank, ext], ignore_index=True)
    out.round(4).to_csv(OUT / "signal_value_ranking.csv", index=False)
    pd.DataFrame([{"selected_model_batch_ms_per_leg": ms_base, "with_weather_crosses_batch_ms_per_leg": ms_wx,
                   "selected_model_single_leg_ms": ms_single}]).round(4).to_csv(OUT / "signal_value_scoring_cost.csv", index=False)

    figure(lift)
    print(rank.drop(columns=["source", "retrieval", "money"]).round(4).to_string())
    print(f"scoring: batch {ms_base:.3f} ms/leg, +crosses {ms_wx:.3f} ms/leg, single leg {ms_single:.1f} ms")
    print(f"done in {time.time() - t0:.0f}s")


def figure(lift):
    groups = list(GROUPS)
    live = {"Route plan": True, "Time of day": True, "Vehicle & telematics": True,
            "Weather (existing)": False, "Weather crosses (wk 6)": False}
    settings = ["non-extreme legs (5x5 CV)", "all legs (static validation)"]
    titles = ["Non-extreme legs (realistic; caps = artifact)", "All legs (only if caps were valid)"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    for ax, st, title in zip(axes, settings, titles):
        d = lift[(lift.setting == st) & (lift.metric == "pr_auc")].set_index("group").loc[groups]
        yy = np.arange(len(groups))
        for i, g in enumerate(groups):
            c = "#4c72b0" if live[g] else "#c44e52"
            ax.errorbar(d.loc[g, "lift"], i, xerr=[[d.loc[g, "lift"] - d.loc[g, "ci95_low"]],
                                                    [d.loc[g, "ci95_high"] - d.loc[g, "lift"]]],
                        fmt="o", color=c, capsize=4, ms=7)
        ax.axvline(0, color="k", lw=1)
        ax.set_yticks(yy, groups); ax.invert_yaxis()
        ax.set_xlabel("PR-AUC lift (95% CI)"); ax.set_title(title, fontsize=11)
    axes[0].plot([], [], "o", color="#4c72b0", label="available live at t0")
    axes[0].plot([], [], "o", color="#c44e52", label="NOT live (overnight batch join)")
    axes[0].legend(fontsize=8, loc="lower right")
    fig.suptitle("Signal value: lift of each feature group (leave-one-group-out; crosses = add-on)", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG / "signal_value_tradeoff.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
