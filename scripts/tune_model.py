"""Week 7 · Hyperparameter search for the selected model (executes docs/week7/tuning_plan.md).

    python scripts/tune_model.py            (~20-30 min on 2 cores)

Stage 1  random search: baseline + 60 sampled configs, 5-fold x 3-repeat stratified CV on the TRAIN split,
         train AND validation-fold PR-AUC logged for every fold (overfitting gap = train - CV).
Stage 2  re-score top 5 by CV + up to 3 "regularised equivalents" (within the noise floor of the best, smallest
         gap) + the other track's pick, against the baseline on 5-fold x 10-repeat CV with NEW seeds, paired.
Stage 3  selected config vs baseline: fit on the train split, score the validation split once (paired bootstrap).
Tracks   A = non-extreme legs (decides), B = all legs (conditional on the caps being valid).
Learning curves for baseline vs selected config, both tracks. The test split stays sealed.

Decision rule (plan sec. 6 + pre-run amendment A1, both fixed before this script was run):
  "better"            stage-2 paired gain CI excludes 0 AND mean gain > noise floor
  "less overfit" (A1) stage-2 paired gain CI lower bound > -noise floor (not meaningfully worse) AND
                      train-CV gap <= 50% of the baseline gap
  stage 3 sanity      validation paired-bootstrap gain upper bound > 0
  otherwise           keep the baseline.

Outputs (docs/week7/): tuning_trials.csv (tuning log, one row per trial), tuning_trial_folds.csv,
  tuning_rescoring.csv, tuning_validation.csv, selected_hyperparameters.json, learning_curves.csv,
  figures/learning_curves.png, figures/tuning_sensitivity.png, figures/tuning_gap_vs_cv.png
  models/grad_boosting__tuned_<track>.joblib for each track whose selection passes the rule.
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker  # noqa: E402
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score
from sklearn.model_selection import (ParameterSampler, RepeatedStratifiedKFold, cross_validate,
                                     learning_curve)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import retrain_weather as R  # noqa: E402
import walk_forward_cv as WF  # noqa: E402
import weather_features as W  # noqa: E402

warnings.filterwarnings("ignore")
SEED = 42
OUT = R.T.OUT.parent / "week7"
FIG = OUT / "figures"
N_TRIALS = 60
N_JOBS = 2
NOISE_FLOOR = {"A_nonextreme": 0.017, "B_all_legs": 0.005}        # measured, scripts/tuning_budget.py
FEATURE_SETS = {"v1.1.0": R.BASE, "v1.2.0": R.BASE + W.REGION_CROSS + W.DISTANCE_CROSS}
BASELINE = {"learning_rate": 0.03, "max_depth": 5, "max_leaf_nodes": 31, "min_samples_leaf": 20,
            "l2_regularization": 0.0, "max_features": 1.0, "class_weight": "balanced",
            "n_iter_no_change": 20, "validation_fraction": 0.15, "feature_set": "v1.1.0"}


# ------------------------------------------------------------------ search space (docs/week7/search_space.json)
class LogUniformInt:
    def __init__(self, lo, hi): self.d = stats.loguniform(lo, hi + 0.999)
    def rvs(self, random_state=None): return int(self.d.rvs(random_state=random_state))


class ZeroOrLogUniform:
    def __init__(self, p_zero, lo, hi): self.p, self.d = p_zero, stats.loguniform(lo, hi)
    def rvs(self, random_state=None):
        rng = np.random.default_rng(random_state.randint(2**31) if hasattr(random_state, "randint") else random_state)
        return 0.0 if rng.random() < self.p else float(self.d.rvs(random_state=rng.integers(2**31)))


SPACE = {
    "learning_rate": stats.loguniform(0.01, 0.3),
    "max_depth": [2, 3, 4, 5, 6, 8, None],
    "max_leaf_nodes": LogUniformInt(7, 63),
    "min_samples_leaf": LogUniformInt(5, 100),
    "l2_regularization": ZeroOrLogUniform(0.2, 1e-3, 10.0),
    "max_features": stats.uniform(0.3, 0.7),
    "class_weight": ["balanced", None],
    "n_iter_no_change": [10, 20, 50],
    "validation_fraction": [0.1, 0.15, 0.2],
    "feature_set": list(FEATURE_SETS),
}


def build(cfg):
    cols = FEATURE_SETS[cfg["feature_set"]]
    pipe = R.pipeline(cols)
    pipe.set_params(**{f"clf__{k}": v for k, v in cfg.items() if k != "feature_set"}, clf__max_iter=1000)
    return pipe, cols


def cv_score(cfg, X, y, cv):
    pipe, cols = build(cfg)
    s = time.perf_counter()
    r = cross_validate(pipe, X[cols], y, cv=cv, scoring="average_precision", return_train_score=True,
                       return_estimator=True, n_jobs=N_JOBS)
    return {"cv": r["test_score"], "train": r["train_score"], "seconds": time.perf_counter() - s,
            "iters": [e[-1].n_iter_ for e in r["estimator"]]}


def fmt(cfg):
    return json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in cfg.items()})


def ci(d):
    d = np.asarray(d, float)
    half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return d.mean(), d.mean() - half, d.mean() + half


# ------------------------------------------------------------------ main
def main() -> None:
    t_all = time.time()
    OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    X, y, extreme, split, _ = R.load()
    tr, va = split == "train", split == "validation"
    tracks = {"A_nonextreme": (tr & ~extreme, va & ~extreme), "B_all_legs": (tr, va)}
    configs = [dict(BASELINE)] + [dict(c) for c in ParameterSampler(SPACE, N_TRIALS, random_state=SEED)]

    # ---- stage 1
    trials, folds = [], []
    for track, (trm, _) in tracks.items():
        Xt, yt = X[trm].reset_index(drop=True), y[trm].reset_index(drop=True)
        cv1 = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
        for i, cfg in enumerate(configs):
            r = cv_score(cfg, Xt, yt, cv1)
            trials.append({"track": track, "trial": i, "is_baseline": i == 0, **cfg,
                           "cv_pr_auc_mean": r["cv"].mean(), "cv_pr_auc_std": r["cv"].std(ddof=1),
                           "train_pr_auc_mean": r["train"].mean(), "gap": r["train"].mean() - r["cv"].mean(),
                           "median_iterations": float(np.median(r["iters"])), "fit_seconds_total": r["seconds"],
                           "params_json": fmt(cfg)})
            folds += [{"track": track, "trial": i, "fold": k, "cv_pr_auc": c, "train_pr_auc": t}
                      for k, (c, t) in enumerate(zip(r["cv"], r["train"]))]
            pd.DataFrame(trials).to_csv(OUT / "tuning_trials.csv", index=False)       # saved as we go
            print(f"[{time.time() - t_all:5.0f}s] {track} trial {i:2d} cv {r['cv'].mean():.4f} "
                  f"train {r['train'].mean():.4f}", flush=True)
    trials = pd.DataFrame(trials)
    trials["rank_in_track"] = trials.groupby("track").cv_pr_auc_mean.rank(ascending=False, method="first").astype(int)
    trials.round(5).to_csv(OUT / "tuning_trials.csv", index=False)
    pd.DataFrame(folds).round(5).to_csv(OUT / "tuning_trial_folds.csv", index=False)

    # ---- stage 2 candidates per track
    cand = {}
    for track in tracks:
        t = trials[trials.track == track]
        best = t.cv_pr_auc_mean.max()
        top = t[~t.is_baseline].nlargest(5, "cv_pr_auc_mean").trial.tolist()
        eq = t[(~t.is_baseline) & (t.cv_pr_auc_mean >= best - NOISE_FLOOR[track]) & (~t.trial.isin(top))]
        reg = eq.nsmallest(3, "gap").trial.tolist()
        cand[track] = top + reg
    for track in tracks:                                   # cross-check: each track also re-scores the other's top 2
        other = [k for k in tracks if k != track][0]
        cand[track] = list(dict.fromkeys(cand[track] + cand[other][:2]))

    # ---- stage 2 re-scoring (new seeds, paired)
    resc, picks = [], {}
    for track, (trm, _) in tracks.items():
        Xt, yt = X[trm].reset_index(drop=True), y[trm].reset_index(drop=True)
        cv2 = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=2026)
        base = cv_score(configs[0], Xt, yt, cv2)
        base_gap = base["train"].mean() - base["cv"].mean()
        resc.append({"track": track, "trial": 0, "role": "baseline", "cv_pr_auc": base["cv"].mean(),
                     "train_pr_auc": base["train"].mean(), "gap": base_gap, "gain": 0.0,
                     "gain_ci_low": 0.0, "gain_ci_high": 0.0, "gap_vs_baseline": 1.0,
                     "passes_better": False, "passes_less_overfit": False, "params_json": fmt(configs[0])})
        for i in cand[track]:
            r = cv_score(configs[i], Xt, yt, cv2)
            m, lo, hi = ci(r["cv"] - base["cv"])
            gap = r["train"].mean() - r["cv"].mean()
            better = lo > 0 and m > NOISE_FLOOR[track]
            less_ov = lo > -NOISE_FLOOR[track] and gap <= 0.5 * base_gap
            resc.append({"track": track, "trial": i, "role": "candidate", "cv_pr_auc": r["cv"].mean(),
                         "train_pr_auc": r["train"].mean(), "gap": gap, "gain": m, "gain_ci_low": lo,
                         "gain_ci_high": hi, "gap_vs_baseline": gap / base_gap if base_gap else np.nan,
                         "passes_better": better, "passes_less_overfit": less_ov, "params_json": fmt(configs[i])})
            print(f"[{time.time() - t_all:5.0f}s] stage2 {track} trial {i} gain {m:+.4f} [{lo:+.4f},{hi:+.4f}] "
                  f"gap {gap:.3f} vs {base_gap:.3f}", flush=True)
    resc = pd.DataFrame(resc)
    resc.round(5).to_csv(OUT / "tuning_rescoring.csv", index=False)
    for track in tracks:
        c = resc[(resc.track == track) & (resc.role == "candidate")]
        if c.passes_better.any():
            picks[track] = (int(c[c.passes_better].nlargest(1, "cv_pr_auc").trial.iloc[0]), "better")
        elif c.passes_less_overfit.any():
            picks[track] = (int(c[c.passes_less_overfit].nlargest(1, "cv_pr_auc").trial.iloc[0]), "less overfit (A1)")
        else:
            picks[track] = (0, "baseline kept")

    # ---- stage 3 validation confirmation
    val_rows, selected = [], {}
    for track, (trm, vam) in tracks.items():
        i, why = picks[track]
        res = {}
        for name, cfg in (("baseline", configs[0]), ("selected", configs[i])):
            pipe, cols = build(cfg)
            thr = WF.choose_threshold(pipe, X[trm][cols], y[trm])
            pipe.fit(X[trm][cols], y[trm])
            p = pipe.predict_proba(X[vam][cols])[:, 1]
            res[name] = (pipe, p, thr)
            val_rows.append({"track": track, "model": name, "trial": 0 if name == "baseline" else i,
                             "train_pr_auc": average_precision_score(y[trm], pipe.predict_proba(X[trm][cols])[:, 1]),
                             **WF.metrics(y[vam].to_numpy(), p, thr), "threshold": thr,
                             "boosting_iterations": int(pipe[-1].n_iter_)})
        b = R.paired_boot(y[vam].to_numpy(), res["baseline"][1], res["selected"][1])
        m, lo, hi = b["pr_auc"]
        sanity = (i == 0) or hi > 0
        final_i = i if sanity else 0
        selected[track] = {"trial": final_i, "reason": why if sanity else "baseline kept (failed stage-3 sanity)",
                           "hyperparameters": configs[final_i],
                           "validation_pr_auc_gain_vs_baseline": [round(m, 4), round(lo, 4), round(hi, 4)],
                           "noise_floor": NOISE_FLOOR[track]}
        if final_i != 0:
            path = R.T.MODELS / f"grad_boosting__tuned_{track}.joblib"
            joblib.dump(res["selected"][0], path)
            selected[track]["model_file"] = str(path.relative_to(R.T.ROOT))
            selected[track]["operating_threshold"] = round(res["selected"][2], 4)
    pd.DataFrame(val_rows).round(4).to_csv(OUT / "tuning_validation.csv", index=False)
    (OUT / "selected_hyperparameters.json").write_text(json.dumps(
        {"decision_track": "A_nonextreme", "tracks": selected,
         "test_split": "sealed - not used in tuning"}, indent=2, default=str))

    # ---- learning curves: baseline vs selected, both tracks
    lc_rows = []
    for track, (trm, _) in tracks.items():
        Xt, yt = X[trm].reset_index(drop=True), y[trm].reset_index(drop=True)
        i = selected[track]["trial"] if selected[track]["trial"] != 0 else picks[track][0]
        if i == 0:   # nothing selected: show the most regularised stage-2 candidate so the curve still compares
            c = resc[(resc.track == track) & (resc.role == "candidate")]
            i = int(c.nsmallest(1, "gap").trial.iloc[0])
        for name, cfg in (("baseline", configs[0]), (f"trial {i}", configs[i])):
            pipe, cols = build(cfg)
            sizes, trs, tes = learning_curve(pipe, Xt[cols], yt, train_sizes=np.linspace(0.3, 1.0, 6),
                                             cv=RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=7),
                                             scoring="average_precision", n_jobs=N_JOBS, shuffle=True, random_state=SEED)
            for s, a, b in zip(sizes, trs, tes):
                lc_rows.append({"track": track, "config": name, "trial": 0 if name == "baseline" else i,
                                "train_rows": int(s), "train_mean": a.mean(), "train_std": a.std(),
                                "cv_mean": b.mean(), "cv_std": b.std()})
    lc = pd.DataFrame(lc_rows)
    lc.round(4).to_csv(OUT / "learning_curves.csv", index=False)
    figures(trials, lc, selected)
    print(json.dumps(selected, indent=1, default=str))
    print(f"total {time.time() - t_all:.0f}s")


def figures(trials, lc, selected):
    titles = {"A_nonextreme": "Track A: non-extreme legs (decides)", "B_all_legs": "Track B: all legs (if caps valid)"}
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, (track, d) in zip(axes, lc.groupby("track", sort=True)):
        for (name, g), col in zip(d.groupby("config", sort=False), ["#4c72b0", "#dd8452"]):
            if name != "baseline":
                name = f"{name} (selected)" if selected[track]["trial"] else f"{name} (most regularised, NOT selected)"
            ax.plot(g.train_rows, g.train_mean, "--o", color=col, ms=4, label=f"{name}: train")
            ax.plot(g.train_rows, g.cv_mean, "-o", color=col, ms=4, label=f"{name}: CV")
            ax.fill_between(g.train_rows, g.cv_mean - g.cv_std, g.cv_mean + g.cv_std, color=col, alpha=0.12)
        ax.set_title(titles[track], fontsize=11); ax.set_xlabel("training rows"); ax.set_ylabel("PR-AUC (late)")
        ax.set_ylim(0, 1.02); ax.legend(fontsize=8, loc="center right")
    fig.suptitle("Learning curves: baseline vs selected config (gap between dashed and solid = overfitting)", fontsize=12)
    fig.tight_layout(); fig.savefig(FIG / "learning_curves.png", dpi=150); plt.close(fig)

    dims = ["learning_rate", "max_depth", "max_leaf_nodes", "min_samples_leaf", "l2_regularization",
            "max_features", "class_weight", "n_iter_no_change", "validation_fraction", "feature_set"]
    fig, axes = plt.subplots(2, 5, figsize=(17, 6.5))
    for ax, dim in zip(axes.ravel(), dims):
        for track, col in (("A_nonextreme", "#c44e52"), ("B_all_legs", "#4c72b0")):
            t = trials[trials.track == track]
            v = t[dim]
            if dim in ("max_depth", "class_weight", "feature_set", "n_iter_no_change", "validation_fraction"):
                v = v.map(lambda a: 'None' if a is None or (isinstance(a, float) and np.isnan(a)) else str(int(a)) if isinstance(a, float) and a.is_integer() and dim == 'max_depth' else str(a))
                cats = sorted(v.unique()); xv = v.map({c: k for k, c in enumerate(cats)})
                ax.set_xticks(range(len(cats)), cats, fontsize=7, rotation=20)
                xv = xv + np.random.default_rng(0).uniform(-0.15, 0.15, len(xv))
            else:
                xv = v.replace(0, np.nan) if dim == "l2_regularization" else v
                if dim in ("learning_rate", "l2_regularization", "min_samples_leaf", "max_leaf_nodes"):
                    ax.set_xscale("log")
                    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.scatter(xv, t.cv_pr_auc_mean - t[t.is_baseline].cv_pr_auc_mean.iloc[0], s=12, color=col, alpha=0.7,
                       label="A non-extreme" if track.startswith("A") else "B all legs")
        ax.axhline(0, color="k", lw=0.8); ax.set_title(dim, fontsize=9)
    axes[0, 0].set_ylabel("CV PR-AUC minus baseline"); axes[1, 0].set_ylabel("CV PR-AUC minus baseline")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Stage 1 sensitivity: each trial's CV PR-AUC relative to the baseline config", fontsize=12)
    fig.tight_layout(); fig.savefig(FIG / "tuning_sensitivity.png", dpi=140); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, track in zip(axes, ["A_nonextreme", "B_all_legs"]):
        t = trials[trials.track == track]
        ax.scatter(t.gap, t.cv_pr_auc_mean, s=16, color="#8c8c8c", label="trials")
        b = t[t.is_baseline].iloc[0]
        ax.scatter(b.gap, b.cv_pr_auc_mean, s=80, marker="s", color="#4c72b0", label="baseline")
        s = selected[track]["trial"]
        if s:
            r = t[t.trial == s].iloc[0]
            ax.scatter(r.gap, r.cv_pr_auc_mean, s=120, marker="*", color="#dd8452", label=f"selected (trial {s})")
        ax.set_xlabel("overfitting gap (train - CV PR-AUC)"); ax.set_ylabel("CV PR-AUC")
        ax.set_title(titles[track], fontsize=11); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "tuning_gap_vs_cv.png", dpi=150); plt.close(fig)


def redraw() -> None:
    """Re-draw the figures from the saved CSV/JSON outputs (no re-fitting)."""
    sel = json.loads((OUT / "selected_hyperparameters.json").read_text())["tracks"]
    figures(pd.read_csv(OUT / "tuning_trials.csv"), pd.read_csv(OUT / "learning_curves.csv"), sel)


if __name__ == "__main__":
    redraw() if "--figures-only" in sys.argv else main()
