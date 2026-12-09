"""Week 6 · Weather feature integration and model retraining: before/after comparison.

    python scripts/retrain_weather.py          (~3-4 min)

BEFORE = the selected week 4 model: gradient boosting (lr 0.03, depth 5, early stopping, balanced),
         reduced 11-feature set v1.1.0 (already contains wx__condition, wx__severity, wx__bad_weather_x_heavy).
AFTER  = the same model and hyper-parameters + the 7 weather features of scripts/weather_features.py (v1.2.0).
Two partial sets isolate where any change comes from: +REGION_X (region x condition only) and
+DISTANCE_X (distance / delay features only). NO_WX (weather removed) shows what weather adds at all.

Evaluation settings (the test split stays sealed for week 7):
  S1 static, all legs     : fit on train split (1,800), score validation (600)  - comparable to week 4
  S2 static, non-extreme  : the S1 predictions, scored on non-extreme validation legs only
  S3 non-extreme model    : extreme (capped / hour-23) rows removed from train AND evaluation,
                            5x repeated stratified 5-fold CV on train+validation (1,976 legs, 100 late).
                            This is the realistic setting now that caps are treated as a pipeline artifact.
  S4 walk-forward         : the week 5 6-fold leg_id walk-forward (24-leg embargo), all legs and non-extreme.
Before/after differences are PAIRED (same rows / same folds). S1-S2 get a 2,000-resample paired bootstrap CI.

Outputs: docs/week6/experiment_log.csv           one row per feature set x setting (the experiment log)
         docs/week6/weather_before_after.csv      AFTER - BEFORE differences with CIs
         docs/week6/weather_cv_folds.csv          per-fold scores (S3, S4)
         docs/week6/weather_importance.csv        permutation importance of the AFTER model (validation)
         docs/week6/figures/weather_before_after.png
         models/grad_boosting__B_weather.joblib   (+ registry entry)
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from datetime import date
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features as F  # noqa: E402
import train_models as T  # noqa: E402
import walk_forward_cv as WF  # noqa: E402
import weather_features as W  # noqa: E402

warnings.filterwarnings("ignore")
SEED = 42
OUT = T.OUT.parent / "week6"
FIG = OUT / "figures"
N_BOOT = 2000

BASE = json.loads(T.REDUCED.read_text())["keep"]
EXISTING_WX = ["wx__condition", "wx__severity", "wx__bad_weather_x_heavy"]
FEATURE_SETS = {
    "NO_WX":       [c for c in BASE if c not in EXISTING_WX],
    "BEFORE":      BASE,
    "+REGION_X":   BASE + W.REGION_CROSS,
    "+DISTANCE_X": BASE + W.DISTANCE_CROSS,
    "AFTER":       BASE + W.REGION_CROSS + W.DISTANCE_CROSS,
}


# ------------------------------------------------------------------ model
def pipeline(cols: list[str]) -> Pipeline:
    """Same model as the week 4 selection; preprocessor typed from the v1.2.0 registry."""
    reg = W.FULL_REGISTRY
    num = [c for c in cols if reg[c][1] == F.NUMERIC]
    binr = [c for c in cols if reg[c][1] == F.BINARY]
    cat = [c for c in cols if reg[c][1] == F.CATEGORICAL]
    steps = [
        ("num", "passthrough", num),                                   # HGB handles NaN natively
        ("bin", "passthrough", binr),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="missing")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat),
    ]
    agg_in = ["veh__class", "veh__early_speed_kmh", "route__leg_distance_km"]
    if all(c in cols for c in agg_in):                                 # dropped with its inputs in group ablations
        steps.append(("veh_agg", F.VehicleClassAggregates(), agg_in))
    ct = ColumnTransformer([t for t in steps if t[2]], remainder="drop", verbose_feature_names_out=False)
    ct.set_output(transform="pandas")
    clf = HistGradientBoostingClassifier(class_weight="balanced", max_iter=500, early_stopping=True,
                                         validation_fraction=0.15, n_iter_no_change=20, scoring="loss",
                                         learning_rate=0.03, max_depth=5, random_state=SEED)
    return Pipeline([("prep", ct), ("clf", clf)])


def fit_predict(cols, Xtr, ytr, Xte, with_threshold=True):
    pipe = pipeline(cols)
    thr = WF.choose_threshold(pipe, Xtr[cols], ytr) if with_threshold else np.nan
    pipe.fit(Xtr[cols], ytr)
    return pipe, pipe.predict_proba(Xte[cols])[:, 1], thr


# ------------------------------------------------------------------ data
def load():
    raw = pd.read_csv(T.RAW).merge(pd.read_csv(T.SPLITS), on="leg_id")
    raw = raw[raw.split.isin(["train", "validation"])].reset_index(drop=True)       # test stays sealed
    extreme = (sum((raw[c] == v) for c, v in F.CAPS.items()) > 0).to_numpy()
    split = raw.pop("split").to_numpy()
    feats = W.add_weather_features(raw, F.build_features(raw))
    y = feats.pop(F.TARGET)
    X = feats.drop(columns=F.ID_COL)
    order = raw.leg_id.str.extract(r"(\d+)$", expand=False).astype(int)
    return X, y, extreme, split, order


def paired_boot(y, pa, pb, seed=SEED):
    """Bootstrap CI of (metric(pb) - metric(pa)) on the same resampled rows."""
    rng = np.random.default_rng(seed)
    y, pa, pb = map(np.asarray, (y, pa, pb))
    out = {"pr_auc": [], "roc_auc": []}
    n = len(y)
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        if y[i].sum() in (0, len(i)):
            continue
        out["pr_auc"].append(average_precision_score(y[i], pb[i]) - average_precision_score(y[i], pa[i]))
        out["roc_auc"].append(roc_auc_score(y[i], pb[i]) - roc_auc_score(y[i], pa[i]))
    return {k: (np.mean(v), *np.percentile(v, [2.5, 97.5])) for k, v in out.items()}


def fold_ci(d):
    d = np.asarray(d, float)
    from scipy import stats
    half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return d.mean(), d.mean() - half, d.mean() + half, float((d > 0).mean())


# ------------------------------------------------------------------ main
def main() -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    X, y, extreme, split, order = load()
    tr, va = split == "train", split == "validation"
    log, diffs, fold_rows, val_preds = [], [], [], {}

    # ---- S1 / S2: static validation (week 4 protocol)
    for name, cols in FEATURE_SETS.items():
        pipe, p, thr = fit_predict(cols, X[tr], y[tr], X[va])
        val_preds[name] = p
        for setting, mask in (("S1 static, all legs", np.ones(va.sum(), bool)),
                              ("S2 static, non-extreme legs", ~extreme[va])):
            m = WF.metrics(y[va].to_numpy()[mask], p[mask], thr)
            log.append({"setting": setting, "feature_set": name, "n_features": len(cols),
                        "n_eval": int(mask.sum()), "n_late": int(y[va].to_numpy()[mask].sum()), **m,
                        "threshold": thr, "boosting_iterations": int(pipe[-1].n_iter_)})
        if name == "AFTER":
            after_pipe = pipe
    for name in FEATURE_SETS:
        if name == "BEFORE":
            continue
        for setting, mask in (("S1 static, all legs", np.ones(va.sum(), bool)),
                              ("S2 static, non-extreme legs", ~extreme[va])):
            b = paired_boot(y[va].to_numpy()[mask], val_preds["BEFORE"][mask], val_preds[name][mask])
            for metric, (mean, lo, hi) in b.items():
                diffs.append({"setting": setting, "comparison": f"{name} - BEFORE", "metric": metric,
                              "diff": mean, "ci95_low": lo, "ci95_high": hi, "ci_method": f"paired bootstrap ({N_BOOT})",
                              "share_folds_positive": np.nan})

    # ---- S3: non-extreme model, repeated stratified CV on train+validation (no threshold needed)
    keep = ~extreme
    Xn, yn = X[keep].reset_index(drop=True), y[keep].reset_index(drop=True)
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
    s3 = {n: [] for n in FEATURE_SETS}
    for k, (a, b) in enumerate(rskf.split(Xn, yn)):
        for name, cols in FEATURE_SETS.items():
            _, p, _ = fit_predict(cols, Xn.iloc[a], yn.iloc[a], Xn.iloc[b], with_threshold=False)
            r = {"pr_auc": average_precision_score(yn.iloc[b], p), "roc_auc": roc_auc_score(yn.iloc[b], p)}
            s3[name].append(r)
            fold_rows.append({"setting": "S3 non-extreme model, 5x5 CV", "fold": k + 1, "feature_set": name,
                              "n_eval": len(b), "n_late": int(yn.iloc[b].sum()), **r})
    for name in FEATURE_SETS:
        df = pd.DataFrame(s3[name])
        log.append({"setting": "S3 non-extreme model, 5x5 CV", "feature_set": name,
                    "n_features": len(FEATURE_SETS[name]), "n_eval": len(Xn), "n_late": int(yn.sum()),
                    "pr_auc": df.pr_auc.mean(), "pr_auc_std": df.pr_auc.std(ddof=1),
                    "roc_auc": df.roc_auc.mean(), "roc_auc_std": df.roc_auc.std(ddof=1), "base_rate": yn.mean()})
        if name != "BEFORE":
            base = pd.DataFrame(s3["BEFORE"])
            for metric in ("pr_auc", "roc_auc"):
                mean, lo, hi, pos = fold_ci(df[metric] - base[metric])
                diffs.append({"setting": "S3 non-extreme model, 5x5 CV", "comparison": f"{name} - BEFORE",
                              "metric": metric, "diff": mean, "ci95_low": lo, "ci95_high": hi,
                              "ci_method": "paired folds, t-interval (25 folds; optimistic: folds overlap)",
                              "share_folds_positive": pos})

    # ---- S4: walk-forward (week 5 folds), all legs and non-extreme rows
    wf = WF.WalkForwardSplit(n_splits=6, initial_train=0.4, embargo=WF.EMBARGO_LEGS)
    for setting, Xs, ys, os_ in (("S4 walk-forward, all legs", X, y, order),
                                 ("S4 walk-forward, non-extreme model", Xn, yn,
                                  order[keep].reset_index(drop=True))):
        res = {n: [] for n in FEATURE_SETS}
        for k, (a, b) in enumerate(wf.split(os_)):
            for name, cols in FEATURE_SETS.items():
                _, p, _ = fit_predict(cols, Xs.iloc[a], ys.iloc[a], Xs.iloc[b], with_threshold=False)
                r = {"pr_auc": average_precision_score(ys.iloc[b], p), "roc_auc": roc_auc_score(ys.iloc[b], p)}
                res[name].append(r)
                fold_rows.append({"setting": setting, "fold": k + 1, "feature_set": name, "n_eval": len(b),
                                  "n_late": int(ys.iloc[b].sum()), **r})
        for name in FEATURE_SETS:
            df = pd.DataFrame(res[name])
            log.append({"setting": setting, "feature_set": name, "n_features": len(FEATURE_SETS[name]),
                        "n_eval": len(Xs), "n_late": int(ys.sum()), "pr_auc": df.pr_auc.mean(),
                        "pr_auc_std": df.pr_auc.std(ddof=1), "roc_auc": df.roc_auc.mean(),
                        "roc_auc_std": df.roc_auc.std(ddof=1)})
            if name != "BEFORE":
                base = pd.DataFrame(res["BEFORE"])
                for metric in ("pr_auc", "roc_auc"):
                    mean, lo, hi, pos = fold_ci(df[metric] - base[metric])
                    diffs.append({"setting": setting, "comparison": f"{name} - BEFORE", "metric": metric,
                                  "diff": mean, "ci95_low": lo, "ci95_high": hi,
                                  "ci_method": "paired folds, t-interval (6 folds)", "share_folds_positive": pos})

    # ---- experiment log
    log = pd.DataFrame(log)
    log.insert(0, "experiment_id", [f"W6-{i + 1:02d}" for i in range(len(log))])
    log.insert(1, "date", date.today().isoformat())
    log.insert(2, "model", "HGB lr0.03 depth5 balanced, early stopping")
    log["feature_version"] = np.where(log.feature_set.isin(["NO_WX", "BEFORE"]), F.FEATURE_VERSION,
                                      W.WEATHER_FEATURE_VERSION)
    log.round(4).to_csv(OUT / "experiment_log.csv", index=False)
    diffs = pd.DataFrame(diffs)
    diffs["verdict"] = np.where(diffs.ci95_low > 0, "improves", np.where(diffs.ci95_high < 0, "worse", "no detectable change"))
    diffs.round(4).to_csv(OUT / "weather_before_after.csv", index=False)
    pd.DataFrame(fold_rows).round(4).to_csv(OUT / "weather_cv_folds.csv", index=False)

    # ---- importance of the AFTER model on validation (non-extreme rows: where we need signal)
    cols = FEATURE_SETS["AFTER"]
    imp_rows = []
    for label, mask in (("all validation legs", np.ones(va.sum(), bool)), ("non-extreme validation legs", ~extreme[va])):
        pi = permutation_importance(after_pipe, X[va][cols][mask], y[va][mask], scoring="average_precision",
                                    n_repeats=20, random_state=SEED)
        for c, m, s in zip(cols, pi.importances_mean, pi.importances_std):
            imp_rows.append({"eval_rows": label, "feature": c, "new_in_week6": c in W.WX_REGISTRY,
                             "pr_auc_drop_mean": m, "pr_auc_drop_std": s})
    pd.DataFrame(imp_rows).sort_values(["eval_rows", "pr_auc_drop_mean"], ascending=[True, False]) \
        .round(4).to_csv(OUT / "weather_importance.csv", index=False)

    # ---- save the AFTER model (trained on the train split, like the week 4 models)
    path = T.MODELS / "grad_boosting__B_weather.joblib"
    joblib.dump(after_pipe, path)
    reg_path = T.MODELS / "model_registry.json"
    reg = json.loads(reg_path.read_text())
    s1 = log[(log.setting == "S1 static, all legs") & (log.feature_set == "AFTER")].iloc[0]
    reg[path.name] = {"family": "grad_boosting", "variant": "B_weather", "feature_version": W.WEATHER_FEATURE_VERSION,
                      "features": cols, "best_params": {"learning_rate": 0.03, "max_depth": 5},
                      "val_pr_auc": round(float(s1.pr_auc), 4), "operating_threshold": round(float(s1.threshold), 4),
                      "trained_on": "train split, 1800 legs (all)", "status": "candidate - not selected (see docs/week6/weather_feature_experiment.md)",
                      "sha256": T.sha(path), "size_kb": round(path.stat().st_size / 1024, 1)}
    reg_path.write_text(json.dumps(reg, indent=2))

    figure(log, diffs)
    print(log[["setting", "feature_set", "pr_auc", "roc_auc", "f1"]].round(4).to_string())
    print(diffs[diffs.comparison == "AFTER - BEFORE"].round(4).to_string())
    print(f"done in {time.time() - t0:.0f}s")


def figure(log, diffs):
    settings = ["S1 static, all legs", "S2 static, non-extreme legs", "S3 non-extreme model, 5x5 CV",
                "S4 walk-forward, non-extreme model"]
    short = ["All legs\nstatic val.", "Non-extreme legs\nsame model", "Non-extreme\nmodel, 5x5 CV",
             "Non-extreme\nmodel, walk-fwd"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.35, 1]})
    sets = ["NO_WX", "BEFORE", "AFTER"]
    colors = {"NO_WX": "#b0b0b0", "BEFORE": "#4c72b0", "AFTER": "#dd8452"}
    x = np.arange(len(settings)); w = 0.26
    for i, s in enumerate(sets):
        vals = [log[(log.setting == st) & (log.feature_set == s)].pr_auc.iloc[0] for st in settings]
        axes[0].bar(x + (i - 1) * w, vals, w, label=s.replace("NO_WX", "no weather").replace("BEFORE", "before (v1.1.0)")
                    .replace("AFTER", "after (+7 weather features)"), color=colors[s])
    rates = [log[(log.setting == st) & (log.feature_set == "BEFORE")].n_late.iloc[0] /
             log[(log.setting == st) & (log.feature_set == "BEFORE")].n_eval.iloc[0] for st in settings]
    for xi, r in zip(x, rates):
        axes[0].plot([xi - 1.5 * w, xi + 1.5 * w], [r, r], color="k", ls=":", lw=1.2)
    axes[0].plot([], [], color="k", ls=":", label="base rate (no skill)")
    axes[0].set_xticks(x, short, fontsize=8.5); axes[0].set_ylabel("PR-AUC (late class)")
    axes[0].set_title("PR-AUC before vs after weather features"); axes[0].legend(fontsize=8, loc="upper right")

    d = diffs[(diffs.comparison == "AFTER - BEFORE") & (diffs.metric == "pr_auc") & diffs.setting.isin(settings)]
    d = d.set_index("setting").loc[settings]
    axes[1].errorbar(d["diff"], np.arange(len(settings)), xerr=[d["diff"] - d.ci95_low, d.ci95_high - d["diff"]],
                     fmt="o", color="#dd8452", capsize=4)
    axes[1].axvline(0, color="k", lw=1)
    axes[1].set_yticks(np.arange(len(settings)), [s.replace("\n", " ") for s in short], fontsize=8.5)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("PR-AUC change, AFTER - BEFORE (95% CI)")
    axes[1].set_title("Lift from weather features (paired)")
    fig.tight_layout()
    fig.savefig(FIG / "weather_before_after.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
