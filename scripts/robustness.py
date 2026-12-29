"""Week 9 · Robustness: temporal shift, simulated distribution shift, input-perturbation sensitivity.

    python scripts/robustness.py            (~3 min)

A. Pseudo-temporal shift. No real timestamps exist (fixed constraint), so leg_id order stands in for time.
   Train on the earliest 40% of train+validation legs (960), score 6 later windows of 240 legs each.
   Degradation = metric by window distance; compared with a random-split reference of the same size.
B. Simulated distribution shift (scenario curves). Out-of-fold predictions from scripts/slice_analysis.py
   (2,400 legs) are re-sampled so that one property of the evaluation population changes, holding
   P(late | leg) fixed (covariate shift) - except scenario 5, which changes the late rate (prior shift).
     1 capped-leg share  (the cap artifact being fixed upstream: 18% -> 0%)
     2 adverse-weather share (a wet / winter season)
     3 light-van share (fleet mix)
     4 night-departure share (00-05)
     5 late rate on non-extreme legs x0.5 ... x3 (more congestion)
   200 resamples per point; metrics: PR-AUC, ROC-AUC, recall / precision at calibrated p >= 0.65,
   calibration gap (mean calibrated p - observed rate).
C. Input-perturbation sensitivity. The selected model (models/grad_boosting__A_reduced.joblib, threshold 0.656)
   re-scores the 600 held-out VALIDATION legs after perturbing raw inputs, 10 seeds per setting:
     Gaussian noise (sd = level x column std; integer columns rounded), missing values, category swaps,
     speed-sensor bias, and "cap injection" (avg_speed set to its 105 km/h cap on a share of uncapped legs).
   Metrics: change in PR-AUC / ROC-AUC / recall / precision, and alert-flip rate (legs whose alert changes).
The test split stays closed.

Outputs: docs/week9/robustness_temporal.csv, robustness_shift_scenarios.csv, robustness_perturbations.csv,
         robustness_feature_ranking.csv, figures/temporal_degradation.png, figures/shift_scenarios.png,
         figures/perturbation_sensitivity.png
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features as F  # noqa: E402
import retrain_weather as R  # noqa: E402

warnings.filterwarnings("ignore")
SEED = 42
OUT = R.T.OUT.parent / "week9"
FIG = OUT / "figures"
THR = 0.6558                 # week 4 operating threshold on the raw score
LIKELY = 0.65                # calibrated "Likely late" rule (week 8)
N_RESAMPLE = 200
N_SEEDS = 10


def safe_auc(y, s):
    return (roc_auc_score(y, s), average_precision_score(y, s)) if 0 < y.sum() < len(y) else (np.nan, np.nan)


# ------------------------------------------------------------------ A. pseudo-temporal
def leg_order_evidence(y, extreme, order):
    """Is leg_id order a usable proxy for event time? Evidence recorded with every run.

    What a real time axis would show: drift in outcome rate or data mix along the order. What we find:
      - Spearman(leg order, is_late) and Spearman(leg order, capped) are ~0 with p > 0.4 (2,400 legs);
      - week 5 (docs/week5/walk_forward_results.md): walk-forward folds on leg_id deciles behave like random
        folds; the extract has no departure date, timestamp or close-out time (fixed project constraint).
    Conclusion: there is NO evidence that leg_id order approximates event time. The temporal test below can
    only show that the ID order hides no drift; it cannot measure real temporal degradation.
    """
    from scipy.stats import spearmanr
    rows = []
    for name, v in (("is_late", y.to_numpy()), ("capped (any cap)", extreme.astype(int))):
        rho, p = spearmanr(order.to_numpy(), v)
        rows.append({"variable": name, "spearman_rho_with_leg_order": rho, "p_value": p})
    ev = pd.DataFrame(rows)
    if (ev.spearman_rho_with_leg_order.abs() > 0.1).any():
        warnings.warn("leg_id order now correlates with outcome or cap share: revisit the time-proxy assumption",
                      stacklevel=2)
    return ev


def temporal(X, y, extreme, order):
    # leg_id order is used as pseudo-time. See leg_order_evidence(): there is no evidence it tracks event time,
    # so this test detects hidden ordering effects only, not real temporal drift.
    idx = np.argsort(order.to_numpy(), kind="stable")
    n0, w = int(0.4 * len(idx)), 240
    tr = idx[:n0]
    model = R.pipeline(R.BASE).fit(X.iloc[tr][R.BASE], y.iloc[tr])
    rng = np.random.default_rng(SEED)
    rows = []
    rest = idx[n0:]
    for k in range(len(rest) // w):
        te = rest[k * w:(k + 1) * w]
        s = model.predict_proba(X.iloc[te][R.BASE])[:, 1]
        yy, ex = y.iloc[te].to_numpy(), extreme[te]
        for view, m in (("all legs", np.ones(len(te), bool)), ("non-extreme legs", ~ex)):
            roc, pr = safe_auc(yy[m], s[m])
            b = []
            for _ in range(500):
                i = rng.choice(np.where(m)[0], m.sum())
                b.append(safe_auc(yy[i], s[i])[1])
            flag = s[m] >= THR
            rows.append({"window": k + 1, "legs_after_training": (k + 1) * w, "view": view, "legs": int(m.sum()),
                         "late": int(yy[m].sum()), "base_rate": yy[m].mean(), "capped_share": ex.mean(),
                         "pr_auc": pr, "pr_auc_ci_low": np.nanpercentile(b, 2.5), "pr_auc_ci_high": np.nanpercentile(b, 97.5),
                         "roc_auc": roc, "recall": (flag & (yy[m] == 1)).sum() / max(1, yy[m].sum()),
                         "precision": (flag & (yy[m] == 1)).sum() / flag.sum() if flag.sum() else np.nan})
    # random-split reference: same training size, random rows; score the rest
    ref = []
    for r in range(10):
        p = np.random.default_rng(r).permutation(len(idx))
        trr, ter = p[:n0], p[n0:]
        s = R.pipeline(R.BASE).fit(X.iloc[trr][R.BASE], y.iloc[trr]).predict_proba(X.iloc[ter][R.BASE])[:, 1]
        yy, ex = y.iloc[ter].to_numpy(), extreme[ter]
        ref.append({"all legs": safe_auc(yy, s)[1], "non-extreme legs": safe_auc(yy[~ex], s[~ex])[1]})
    t = pd.DataFrame(rows)
    refd = pd.DataFrame(ref)
    for view in ("all legs", "non-extreme legs"):
        t.loc[t.view == view, "random_split_pr_auc_mean"] = refd[view].mean()
        t.loc[t.view == view, "random_split_pr_auc_sd"] = refd[view].std()
    # trend test: Spearman of PR-AUC on window
    from scipy.stats import spearmanr
    for view in ("all legs", "non-extreme legs"):
        g = t[t.view == view]
        rho, pv = spearmanr(g.window, g.pr_auc)
        t.loc[t.view == view, "trend_spearman_rho"] = rho
        t.loc[t.view == view, "trend_p_value"] = pv
    return t


# ------------------------------------------------------------------ B. scenario resampling
def resample_metric(d, rng):
    y, s, p = d.is_late.to_numpy(), d.score.to_numpy(), d.cal_p.to_numpy()
    roc, pr = safe_auc(y, s)
    flag = p >= LIKELY
    tp = (flag & (y == 1)).sum()
    return {"pr_auc": pr, "roc_auc": roc, "recall": tp / max(1, y.sum()),
            "precision": tp / flag.sum() if flag.sum() else np.nan, "calibration_gap": p.mean() - y.mean(),
            "base_rate": y.mean(), "alert_rate": flag.mean()}


def scenarios(o):
    rng = np.random.default_rng(SEED)
    n = len(o)
    adverse = o.weather_condition.isin(["Fog", "Heavy Rain", "Light Rain", "Severe Storm", "Snow"]).to_numpy()
    groups = {
        "1 capped-leg share (cap artifact fixed upstream)": (o.extreme.to_numpy(), [0.0, 0.05, 0.10, 0.177, 0.25, 0.35]),
        "2 adverse-weather share (wet/winter season)": (adverse, [0.05, 0.15, 0.25, 0.288, 0.40, 0.60]),
        "3 light-van share (fleet mix)": (o.vehicle_class.eq("Light Van").to_numpy(), [0.30, 0.45, 0.60, 0.656, 0.75, 0.90]),
        "4 night-departure share 00-05 (schedule change)": (o.time_of_day.eq("night 00-05").to_numpy(), [0.05, 0.10, 0.192, 0.30, 0.40, 0.50]),
    }
    rows = []
    for name, (g, grid) in groups.items():
        current = g.mean()
        gi, oi = np.where(g)[0], np.where(~g)[0]
        for q in grid:
            k = int(round(q * n))
            for r in range(N_RESAMPLE):
                i = np.r_[rng.choice(gi, k), rng.choice(oi, n - k)]
                rows.append({"scenario": name, "level": q, "current_level": current, "rep": r,
                             **resample_metric(o.iloc[i], rng)})
    # 5: prior shift on non-extreme legs (late legs up/down-weighted), capped legs unchanged
    ne = ~o.extreme.to_numpy()
    late_ne, ok_ne, cap = np.where(ne & (o.is_late == 1))[0], np.where(ne & (o.is_late == 0))[0], np.where(~ne)[0]
    base = len(late_ne) / ne.sum()
    for mult in [0.5, 1.0, 1.5, 2.0, 3.0]:
        n_ne = ne.sum(); k_late = int(round(min(0.95, base * mult) * n_ne))
        for r in range(N_RESAMPLE):
            i = np.r_[rng.choice(late_ne, k_late), rng.choice(ok_ne, n_ne - k_late), rng.choice(cap, len(cap))]
            rows.append({"scenario": "5 late rate on non-extreme legs (x multiplier)", "level": mult,
                         "current_level": 1.0, "rep": r, **resample_metric(o.iloc[i], rng)})
    s = pd.DataFrame(rows)
    agg = s.groupby(["scenario", "level", "current_level"]).agg(
        **{f"{m}_{f}": (m, f2) for m in ["pr_auc", "roc_auc", "recall", "precision", "calibration_gap", "base_rate", "alert_rate"]
           for f, f2 in (("mean", "mean"), ("p05", lambda v: np.nanpercentile(v, 5)), ("p95", lambda v: np.nanpercentile(v, 95)))}
    ).reset_index()
    return agg


# ------------------------------------------------------------------ C. perturbations
NUMERIC = ["leg_distance_km", "avg_speed_kmh", "scheduled_window_minutes", "stop_sequence_position", "departure_hour"]
INTEGER = {"stop_sequence_position", "departure_hour", "scheduled_window_minutes"}
CATEG = ["weather_condition", "vehicle_class", "region"]


def score(model, raw):
    return model.predict_proba(F.build_features(raw)[R.BASE])[:, 1]


def perturb_numeric(raw, col, level, rng, sd):
    r = raw.copy()
    v = r[col].astype(float)
    v = v + rng.normal(0, level * sd, len(v))
    if col in INTEGER:
        v = v.round()
    if col == "departure_hour":
        v = v.clip(0, 23)
    elif col == "stop_sequence_position":
        v = v.clip(1, None)
    else:
        v = v.clip(lower=0.1)
    r[col] = v.where(raw[col].notna())
    return r


def perturbations(model, raw, y, ext):
    rng = np.random.default_rng(SEED)
    base_s = score(model, raw)
    base = {"all": safe_auc(y, base_s), "ne": safe_auc(y[~ext], base_s[~ext])}
    base_flag = base_s >= THR
    tp0 = int((base_flag & (y == 1)).sum())
    base["metrics"] = {"pr_auc": base["all"][1], "roc_auc": base["all"][0], "recall": tp0 / y.sum(),
                       "precision": tp0 / base_flag.sum(), "alerts": int(base_flag.sum()),
                       "false_alerts_on_ontime": int((base_flag & (y == 0)).sum()),
                       "nonextreme_pr_auc": base["ne"][1]}
    sds = {c: raw[c].std() for c in NUMERIC}
    rows = []

    def record(kind, feature, level, s):
        flag = s >= THR
        roc, pr = safe_auc(y, s)
        roc_n, pr_n = safe_auc(y[~ext], s[~ext])
        tp = (flag & (y == 1)).sum()
        rows.append({"perturbation": kind, "feature": feature, "level": level,
                     "pr_auc": pr, "d_pr_auc": pr - base["all"][1], "roc_auc": roc, "d_roc_auc": roc - base["all"][0],
                     "recall": tp / y.sum(), "precision": tp / flag.sum() if flag.sum() else np.nan,
                     "alert_flip_rate": (flag != base_flag).mean(), "alerts": int(flag.sum()),
                     "nonextreme_pr_auc": pr_n, "d_nonextreme_pr_auc": pr_n - base["ne"][1],
                     "false_alerts_on_ontime": int((flag & (y == 0)).sum())})

    for seed in range(N_SEEDS):
        rng = np.random.default_rng(1000 + seed)
        for col in NUMERIC:
            for lvl in [0.01, 0.05, 0.10, 0.25, 0.50]:
                record("gaussian noise (x column sd)", col, lvl, score(model, perturb_numeric(raw, col, lvl, rng, sds[col])))
        for col in NUMERIC + CATEG:
            for p in [0.05, 0.10, 0.25, 0.50]:
                r = raw.copy(); m = rng.random(len(r)) < p
                r.loc[m, col] = np.nan
                record("set missing (share of legs)", col, p, score(model, r))
        for col in CATEG:
            cats = raw[col].dropna().to_numpy()
            for p in [0.05, 0.10, 0.25, 0.50]:
                r = raw.copy(); m = (rng.random(len(r)) < p) & r[col].notna().to_numpy()
                r.loc[m, col] = rng.choice(cats, m.sum())
                record("category swap (share of legs)", col, p, score(model, r))
        for b in [-0.20, -0.10, -0.05, 0.05, 0.10, 0.20]:
            r = raw.copy(); r["avg_speed_kmh"] = r.avg_speed_kmh * (1 + b)
            record("speed sensor bias (relative)", "avg_speed_kmh", b, score(model, r))
        for p in [0.01, 0.05, 0.10, 0.20]:
            r = raw.copy(); cand = ~ext & r.avg_speed_kmh.notna().to_numpy()
            m = cand & (rng.random(len(r)) < p)
            r.loc[m, "avg_speed_kmh"] = F.CAPS["avg_speed_kmh"]
            record("cap injection: speed set to 105 (share of uncapped legs)", "avg_speed_kmh", p, score(model, r))
    p = pd.DataFrame(rows)
    agg = p.groupby(["perturbation", "feature", "level"]).agg(
        pr_auc=("pr_auc", "mean"), d_pr_auc=("d_pr_auc", "mean"), d_pr_auc_sd=("d_pr_auc", "std"),
        d_roc_auc=("d_roc_auc", "mean"), recall=("recall", "mean"), precision=("precision", "mean"),
        alert_flip_rate=("alert_flip_rate", "mean"), alerts=("alerts", "mean"),
        false_alerts_on_ontime=("false_alerts_on_ontime", "mean"),
        d_nonextreme_pr_auc=("d_nonextreme_pr_auc", "mean")).reset_index()
    return agg, base


def ranking(agg, baseline):
    """Rank features at a moderate, comparable level + worst swing over all levels.
    `baseline` = metrics of the UNPERTURBED validation legs (robustness_baseline.csv)."""
    mod = agg[((agg.perturbation.str.startswith("gaussian")) & (agg.level == 0.10)) |
              ((agg.perturbation.str.startswith("set missing")) & (agg.level == 0.10)) |
              ((agg.perturbation.str.startswith("category")) & (agg.level == 0.10))]
    rows = []
    for f, g in agg.groupby("feature"):
        m = mod[mod.feature == f]
        rows.append({"feature": f,
                     "d_pr_auc_noise_0.1sd": m[m.perturbation.str.startswith("gaussian")].d_pr_auc.mean() if f in NUMERIC else np.nan,
                     "d_pr_auc_missing_10pct": m[m.perturbation.str.startswith("set missing")].d_pr_auc.mean(),
                     "d_pr_auc_swap_10pct": m[m.perturbation.str.startswith("category")].d_pr_auc.mean() if f in CATEG else np.nan,
                     "alert_flip_rate_moderate_max": m.alert_flip_rate.max(),
                     "worst_d_pr_auc_any_level": g.d_pr_auc.min(),
                     "worst_setting": g.loc[g.d_pr_auc.idxmin(), "perturbation"] + f" @ {g.loc[g.d_pr_auc.idxmin(), 'level']}"})
    r = pd.DataFrame(rows)
    # operational swing: worst change in alert precision / recall over every setting touching the feature
    b = pd.Series(baseline)
    op = agg.groupby("feature").agg(worst_precision=("precision", "min"), worst_recall=("recall", "min"),
                                    max_false_alerts=("false_alerts_on_ontime", "max"), max_flip=("alert_flip_rate", "max"))
    op["d_precision_worst"] = op.worst_precision - b.precision
    op["d_recall_worst"] = op.worst_recall - b.recall
    op["extra_false_alerts_worst"] = op.max_false_alerts - b.false_alerts_on_ontime
    r = r.merge(op[["d_precision_worst", "d_recall_worst", "extra_false_alerts_worst", "max_flip"]], left_on="feature",
                right_index=True)
    r["moderate_worst"] = r[["d_pr_auc_noise_0.1sd", "d_pr_auc_missing_10pct", "d_pr_auc_swap_10pct"]].min(axis=1)
    return r.sort_values("moderate_worst").reset_index(drop=True)


# ------------------------------------------------------------------ figures
def figures(t, sc, agg, rank, base):
    # A
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    for ax, view in zip(axes, ["all legs", "non-extreme legs"]):
        g = t[t.view == view]
        ax.errorbar(g.legs_after_training, g.pr_auc, yerr=[g.pr_auc - g.pr_auc_ci_low, g.pr_auc_ci_high - g.pr_auc],
                    fmt="-o", color="#4c72b0", capsize=3, label="later window (trained on earliest 960 legs)")
        mu, sd = g.random_split_pr_auc_mean.iloc[0], g.random_split_pr_auc_sd.iloc[0]
        ax.axhspan(mu - 2 * sd, mu + 2 * sd, color="#dd8452", alpha=0.2, label="random-split reference (±2 sd)")
        out = (g.pr_auc < mu - 2 * sd) | (g.pr_auc > mu + 2 * sd)
        ax.scatter(g.legs_after_training[out], g.pr_auc[out], s=90, facecolors="none", edgecolors="#c44e52",
                   zorder=4, label="point estimate outside band")
        ax.plot(g.legs_after_training, g.base_rate, ":", color="k", label="base rate (no skill)")
        ax.set_xlabel("legs between end of training and the window (by leg_id order)")
        ax.set_ylabel("PR-AUC"); ax.set_ylim(0, 1)
        ax.set_title(f"{view.capitalize()} · trend rho = {g.trend_spearman_rho.iloc[0]:+.2f} (p = {g.trend_p_value.iloc[0]:.2f})", fontsize=10)
        ax.legend(fontsize=7.5, loc="center right" if view == "all legs" else "upper right")
    fig.suptitle("Pseudo-temporal shift: train early, score later windows (leg_id order stands in for time)", fontsize=11)
    fig.tight_layout(); fig.savefig(FIG / "temporal_degradation.png", dpi=150); plt.close(fig)

    # B
    names = sorted(sc.scenario.unique())
    fig, axes = plt.subplots(3, len(names), figsize=(4 * len(names), 9.5), sharey="row")
    for j, name in enumerate(names):
        g = sc[sc.scenario == name].sort_values("level")
        cur = g.current_level.iloc[0]
        for i, (m, lab, col) in enumerate((("pr_auc", "PR-AUC", "#4c72b0"), ("recall", "recall @ 'Likely late'", "#dd8452"),
                                           ("calibration_gap", "calibration gap (pred - obs)", "#c44e52"))):
            ax = axes[i, j]
            ax.plot(g.level, g[f"{m}_mean"], "-o", color=col, ms=4)
            ax.fill_between(g.level, g[f"{m}_p05"], g[f"{m}_p95"], color=col, alpha=0.2)
            if m == "pr_auc":
                ax.plot(g.level, g.base_rate_mean, ":", color="k", lw=1, label="base rate")
            if m == "calibration_gap":
                ax.axhline(0, color="k", lw=0.8)
            ax.axvline(cur, color="#888", ls="--", lw=1)
            if j == 0:
                ax.set_ylabel(lab)
            if i == 0:
                ax.set_title(name.split(" ", 1)[1], fontsize=9)
            if i == 2:
                ax.set_xlabel("x multiplier" if name.startswith("5") else "share in evaluation population")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Simulated distribution shift: degradation curves (dashed = today's level; band = 5-95% of 200 resamples)", fontsize=11)
    fig.tight_layout(); fig.savefig(FIG / "shift_scenarios.png", dpi=140); plt.close(fig)

    # C
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5))
    for ax, kind, xl in ((axes[0, 0], "gaussian noise (x column sd)", "noise sd (x column sd, log scale)"),
                         (axes[0, 1], "set missing (share of legs)", "share of legs set missing")):
        for f, g in agg[agg.perturbation == kind].groupby("feature"):
            g = g.sort_values("level")
            ax.plot(g.level, g.d_pr_auc, "-o", ms=3, label=f)
        ax.axhline(0, color="k", lw=0.8); ax.set_xlabel(xl); ax.set_title(kind, fontsize=10)
        ax.set_ylabel("change in PR-AUC (validation, all legs)")
        if kind.startswith("gaussian"):
            ax.set_xscale("log")
        ax.legend(fontsize=7, ncol=2)
    r = rank.sort_values("d_precision_worst", ascending=False).reset_index(drop=True)
    yy = np.arange(len(r))
    ax = axes[1, 0]
    ax.barh(yy - 0.2, r.moderate_worst, 0.4, color="#4c72b0", label="moderate (10% missing/swap, 0.1 sd noise)")
    ax.barh(yy + 0.2, r.worst_d_pr_auc_any_level, 0.4, color="#c44e52", label="worst setting tested")
    ax.set_yticks(yy, r.feature, fontsize=8); ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("change in PR-AUC"); ax.set_title("Ranking metric 1: PR-AUC swing (small everywhere)", fontsize=10)
    ax.legend(fontsize=7, loc="lower left")
    ax = axes[1, 1]
    ax.barh(yy, r.d_precision_worst, color="#dd8452")
    for yi, (dp, fa) in enumerate(zip(r.d_precision_worst, r.extra_false_alerts_worst)):
        ax.text(dp - 0.005, yi, f"+{fa:.0f} false alerts", va="center", ha="right", fontsize=7.5)
    ax.set_yticks(yy, r.feature, fontsize=8); ax.axvline(0, color="k", lw=0.8)
    ax.set_xlim(min(-0.3, r.d_precision_worst.min() - 0.1), 0.02)
    ax.set_xlabel("change in alert precision at the operating threshold (worst setting)")
    ax.set_title("Ranking metric 2: operational swing (alert precision)", fontsize=10)
    bm = base["metrics"]
    fig.suptitle(f"Input-perturbation sensitivity of the selected model on 600 validation legs (unperturbed baseline: "
                 f"PR-AUC {bm['pr_auc']:.3f}, precision {bm['precision']:.3f}, recall {bm['recall']:.3f}; 10 seeds)", fontsize=11)
    fig.tight_layout(); fig.savefig(FIG / "perturbation_sensitivity.png", dpi=150); plt.close(fig)


def redraw() -> None:
    figures(pd.read_csv(OUT / "robustness_temporal.csv"), pd.read_csv(OUT / "robustness_shift_scenarios.csv"),
            pd.read_csv(OUT / "robustness_perturbations.csv"), pd.read_csv(OUT / "robustness_feature_ranking.csv"),
            {"metrics": pd.read_csv(OUT / "robustness_baseline.csv").iloc[0].to_dict()})


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    X, y, extreme, split, order = R.load()
    leg_order_evidence(y, extreme, order).round(4).to_csv(OUT / "robustness_leg_order_evidence.csv", index=False)
    t = temporal(X, y, extreme, order)
    t.round(4).to_csv(OUT / "robustness_temporal.csv", index=False)
    o = pd.read_csv(OUT / "oof_predictions.csv")
    sc = scenarios(o)
    sc.round(4).to_csv(OUT / "robustness_shift_scenarios.csv", index=False)
    raw = pd.read_csv(R.T.RAW).merge(pd.read_csv(R.T.SPLITS), on="leg_id")
    raw_va = raw[raw.split == "validation"].drop(columns="split").reset_index(drop=True)
    yv = (1 - raw_va.on_time_delivery).to_numpy()
    ext = (sum((raw_va[c] == v) for c, v in F.CAPS.items()) > 0).to_numpy()
    model = joblib.load(R.T.MODELS / "grad_boosting__A_reduced.joblib")
    agg, base = perturbations(model, raw_va, yv, ext)
    agg.round(4).to_csv(OUT / "robustness_perturbations.csv", index=False)
    pd.DataFrame([base["metrics"]]).round(4).to_csv(OUT / "robustness_baseline.csv", index=False)
    rank = ranking(agg, base["metrics"])
    rank.round(4).to_csv(OUT / "robustness_feature_ranking.csv", index=False)
    figures(t, sc, agg, rank, base)
    with pd.option_context("display.width", 250, "display.max_rows", 300, "display.max_columns", 30):
        print(t[["window", "view", "legs", "late", "base_rate", "capped_share", "pr_auc", "pr_auc_ci_low", "pr_auc_ci_high",
                 "roc_auc", "recall", "random_split_pr_auc_mean", "trend_spearman_rho", "trend_p_value"]].round(3).to_string())
        print(sc[["scenario", "level", "pr_auc_mean", "pr_auc_p05", "pr_auc_p95", "roc_auc_mean", "recall_mean",
                  "precision_mean", "calibration_gap_mean", "base_rate_mean"]].round(3).to_string())
        print("baseline", base)
        print(agg[["perturbation", "feature", "level", "d_pr_auc", "d_pr_auc_sd", "recall", "precision", "alert_flip_rate",
                   "false_alerts_on_ontime"]].round(3).to_string())
        print(rank.round(3).to_string())
        print(pd.read_csv(OUT / 'robustness_leg_order_evidence.csv'))
        print(base['metrics'])


if __name__ == "__main__":
    redraw() if "--figures-only" in sys.argv else main()
