"""Week 9 · Slice-based failure-mode mapping.

    python scripts/slice_analysis.py          (~2 min)

Predictions: the selected week 4 model config (HGB, reduced features v1.1.0), 5-fold x 2-repeat stratified
OUT-OF-FOLD on train + validation (2,400 legs; each leg scored twice by models that never saw it, scores
averaged). Calibrated probabilities are cross-fitted: in each outer fold an isotonic calibrator is fitted on
inner OOF scores of the training folds only. The test split stays closed (scored once in week 7).

Slices (brief): region, weather_condition, vehicle_class, time of day (departure_hour bands); "missing" kept
as its own slice. Each slice is evaluated on ALL legs (conditional view: caps valid) and on NON-EXTREME legs
(realistic view: caps = pipeline artifact).

Metrics per slice: legs, late, base rate, share of capped legs, ROC-AUC and PR-AUC (bootstrap 95% CI),
PR-AUC lift (= PR-AUC / base rate), recall / precision / false-negative rate at the operating rule
(calibrated p >= 0.65 = dispatcher "Likely late"), calibration gap (mean calibrated p - observed rate).
Degradation = slice metric - overall metric; a slice is flagged when its ROC-AUC CI lies entirely below the
overall ROC-AUC, or its recall CI lies entirely below overall recall.
Slices with < 30 legs or < 5 late legs get counts only ("too small").

Outputs: docs/week9/slice_metrics.csv, slice_worst.csv, oof_predictions.csv,
         figures/slice_roc_auc.png, figures/slice_recall_vs_capshare.png
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict

sys.path.insert(0, str(Path(__file__).resolve().parent))
import retrain_weather as R  # noqa: E402

warnings.filterwarnings("ignore")
SEED = 42
OUT = R.T.OUT.parent / "week9"
FIG = OUT / "figures"
N_BOOT = 1000
LIKELY_LATE = 0.65            # dispatcher "Likely late" rule (week 8)
MIN_LEGS, MIN_LATE = 30, 5


def time_band(h):
    if pd.isna(h):
        return "missing"
    h = int(h)
    if h == 23:
        return "23:00 (clipped/capped hour)"
    if h <= 5:
        return "night 00-05"
    if h <= 11:
        return "morning 06-11"
    if h <= 17:
        return "afternoon 12-17"
    return "evening 18-22"


def oof_predictions(X, y, cols):
    """Repeated OOF raw scores + cross-fitted isotonic calibration."""
    raw = np.zeros(len(y)); cal = np.zeros(len(y)); cnt = np.zeros(len(y))
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=SEED)
    for k, (tr, te) in enumerate(rskf.split(X, y)):
        Xt, yt = X.iloc[tr][cols], y.iloc[tr]
        inner = cross_val_predict(R.pipeline(cols), Xt, yt, method="predict_proba",
                                  cv=StratifiedKFold(5, shuffle=True, random_state=SEED + k))[:, 1]
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(inner, yt)
        m = R.pipeline(cols).fit(Xt, yt)
        s = m.predict_proba(X.iloc[te][cols])[:, 1]
        raw[te] += s; cal[te] += iso.predict(s); cnt[te] += 1
        print(f"  fold {k + 1}/10", flush=True)
    return raw / cnt, cal / cnt


def boot(y, s, rng):
    a, p = [], []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            a.append(roc_auc_score(y[i], s[i])); p.append(average_precision_score(y[i], s[i]))
    return np.percentile(a, [2.5, 97.5]), np.percentile(p, [2.5, 97.5])


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    ph = k / n; d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d; h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def slice_row(dim, val, view, d, rng):
    y, s, p = d.is_late.to_numpy(), d.score.to_numpy(), d.cal_p.to_numpy()
    n, k = len(d), int(y.sum())
    r = {"dimension": dim, "slice": val, "view": view, "legs": n, "late": k, "base_rate": k / n if n else np.nan,
         "capped_share": d.extreme.mean() if n else np.nan, "capped_share_of_late": d.extreme[d.is_late == 1].mean() if k else np.nan}
    flag = pred_late = p >= LIKELY_LATE
    tp = int((flag & (y == 1)).sum())
    r.update({"flagged": int(flag.sum()), "recall": tp / k if k else np.nan,
              "precision": tp / flag.sum() if flag.sum() else np.nan,
              "false_negative_rate": 1 - tp / k if k else np.nan,
              "calibration_gap": p.mean() - y.mean() if n else np.nan})
    r["recall_ci_low"], r["recall_ci_high"] = wilson(tp, k)
    if n >= MIN_LEGS and k >= MIN_LATE and k < n:
        (al, ah), (pl, ph) = boot(y, s, rng)
        r.update({"roc_auc": roc_auc_score(y, s), "roc_auc_ci_low": al, "roc_auc_ci_high": ah,
                  "pr_auc": average_precision_score(y, s), "pr_auc_ci_low": pl, "pr_auc_ci_high": ph})
        r["pr_auc_lift"] = r["pr_auc"] / r["base_rate"]
        r["status"] = "evaluated"
    else:
        r["status"] = "too small"
    return r


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    X, y, extreme, split, _ = R.load()
    raw = pd.read_csv(R.T.RAW).merge(pd.read_csv(R.T.SPLITS), on="leg_id")
    raw = raw[raw.split.isin(["train", "validation"])].reset_index(drop=True)
    assert (raw.split.to_numpy() == split).all()
    score, cal_p = oof_predictions(X, y, R.BASE)
    d = pd.DataFrame({"leg_id": raw.leg_id, "is_late": y.to_numpy(), "score": score, "cal_p": cal_p,
                      "extreme": extreme,
                      "region": raw.region.fillna("missing"), "weather_condition": raw.weather_condition.fillna("missing"),
                      "vehicle_class": raw.vehicle_class.fillna("missing"),
                      "time_of_day": raw.departure_hour.map(time_band)})
    d.round(5).to_csv(OUT / "oof_predictions.csv", index=False)

    rng = np.random.default_rng(SEED)
    rows = []
    for view, dv in (("all legs", d), ("non-extreme legs", d[~d.extreme])):
        rows.append(slice_row("overall", "overall", view, dv, rng))
        for dim in ("region", "weather_condition", "vehicle_class", "time_of_day"):
            for val, g in dv.groupby(dim):
                rows.append(slice_row(dim, val, view, g, rng))
    m = pd.DataFrame(rows)
    for view in m.view.unique():
        o = m[(m.view == view) & (m.dimension == "overall")].iloc[0]
        v = m.view == view
        m.loc[v, "roc_auc_delta"] = m.loc[v, "roc_auc"] - o.roc_auc
        m.loc[v, "pr_auc_lift_delta"] = m.loc[v, "pr_auc_lift"] - o.pr_auc_lift
        m.loc[v, "recall_delta"] = m.loc[v, "recall"] - o.recall
        m.loc[v, "roc_auc_degraded"] = m.loc[v, "roc_auc_ci_high"] < o.roc_auc
        m.loc[v, "recall_degraded"] = m.loc[v, "recall_ci_high"] < o.recall
    m.round(4).to_csv(OUT / "slice_metrics.csv", index=False)

    # worst slices (all-legs view, evaluated slices): rank by ROC-AUC delta, then recall delta
    w = m[(m.view == "all legs") & (m.status == "evaluated") & (m.dimension != "overall")].copy()
    w["degraded_any"] = w.roc_auc_degraded.astype(bool) | w.recall_degraded.astype(bool)
    w["severity"] = w.roc_auc_delta.rank() + w.recall_delta.rank()        # lower = worse on both
    w = w.sort_values(["degraded_any", "severity"], ascending=[False, True])
    w.head(8).round(4).to_csv(OUT / "slice_worst.csv", index=False)

    figures(m)
    cols = ["dimension", "slice", "legs", "late", "base_rate", "capped_share", "roc_auc", "roc_auc_ci_low",
            "roc_auc_ci_high", "pr_auc_lift", "recall", "recall_ci_high", "precision", "calibration_gap",
            "roc_auc_degraded", "recall_degraded", "status"]
    with pd.option_context("display.width", 260, "display.max_rows", 200):
        for view in m.view.unique():
            print(f"== {view}"); print(m[m.view == view][cols].round(3).to_string(index=False))
        print(w.head(8)[["dimension", "slice", "roc_auc_delta", "recall_delta", "degraded_any"]].round(3))


def figures(m):
    dims = ["region", "weather_condition", "vehicle_class", "time_of_day"]
    m = m.copy()
    m["label"] = m.dimension.str.replace("_", " ") + ": " + m.slice.astype(str)
    labels = list(m[(m.view == "all legs") & m.dimension.isin(dims)].label)[::-1]   # one shared row order
    pos = {lab: i for i, lab in enumerate(labels)}
    fig, axes = plt.subplots(1, 2, figsize=(14, 8.5), sharey=True)
    for ax, view in zip(axes, ["all legs", "non-extreme legs"]):
        d = m[(m.view == view) & m.dimension.isin(dims)].copy()
        d["y"] = d.label.map(pos)
        o = m[(m.view == view) & (m.dimension == "overall")].iloc[0]
        ok = (d.status == "evaluated").to_numpy()
        e = d[ok]
        col = np.where(e.roc_auc_degraded.fillna(False).astype(bool), "#c44e52", "#4c72b0")
        ax.errorbar(e.roc_auc, e.y, xerr=[e.roc_auc - e.roc_auc_ci_low, e.roc_auc_ci_high - e.roc_auc],
                    fmt="none", ecolor="#b0b0b0", capsize=2)
        ax.scatter(e.roc_auc, e.y, c=col, s=28, zorder=3)
        for yy in d.y[~ok]:
            ax.text(0.505, yy, "too small", va="center", fontsize=7, color="#888")
        for lab in set(labels) - set(d.label):
            ax.text(0.505, pos[lab], "no legs in this view", va="center", fontsize=7, color="#888")
        ax.axvline(o.roc_auc, color="k", lw=1, label=f"overall {o.roc_auc:.3f}")
        ax.axvline(0.5, color="#888", ls=":", lw=1, label="no skill (0.5)")
        ax.scatter([], [], c="#c44e52", s=28, label="CI entirely below overall")
        ax.set_xlim(0.3, 1.0); ax.set_xlabel("ROC-AUC (95% bootstrap CI)")
        ax.set_title(f"{view.capitalize()}", fontsize=11)
        ax.legend(fontsize=8, loc="upper left" if view == "all legs" else "lower right")
    axes[0].set_yticks(range(len(labels)), labels, fontsize=8)
    axes[0].set_ylim(-0.7, len(labels) - 0.3)
    fig.suptitle("Slice ROC-AUC: out-of-fold predictions on 2,400 train+validation legs", fontsize=12)
    fig.tight_layout(); fig.savefig(FIG / "slice_roc_auc.png", dpi=150); plt.close(fig)

    d = m[(m.view == "all legs") & m.dimension.isin(dims) & m.recall.notna()]
    fig, ax = plt.subplots(figsize=(8.5, 6))
    mk = {"region": "o", "weather_condition": "s", "vehicle_class": "^", "time_of_day": "D"}
    for dim, g in d.groupby("dimension"):
        ax.scatter(g.capped_share_of_late, g.recall, s=np.clip(g.legs / 6, 15, 300), marker=mk[dim], alpha=0.7,
                   label=dim.replace("_", " "))
        for _, r in g.iterrows():
            if r.recall_degraded or r.capped_share_of_late < 0.6:
                off = {"Clear": (8, 8), "Light Van": (8, -12), "morning 06-11": (-30, 10)}.get(str(r.slice), (4, 3))
                ax.annotate(str(r.slice), (r.capped_share_of_late, r.recall), fontsize=8, xytext=off,
                            textcoords="offset points")
    lim = [0, 1]; ax.plot(lim, lim, "k:", lw=1, label="recall = share of late legs that are capped")
    ax.set_xlabel("share of the slice's LATE legs that are capped"); ax.set_ylabel("recall of 'Likely late' (p >= 0.65)")
    ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02); ax.legend(fontsize=8, loc="upper left")
    ax.set_title("Recall per slice tracks how many of its late legs are capped (all legs view)", fontsize=11)
    fig.tight_layout(); fig.savefig(FIG / "slice_recall_vs_capshare.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    if "--figures-only" in sys.argv:
        figures(pd.read_csv(OUT / "slice_metrics.csv"))
    else:
        main()
