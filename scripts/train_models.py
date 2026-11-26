"""Week 4 · First full model training & iterative debugging.

    python scripts/train_models.py          (~5-10 min)

For each candidate family (logistic regression, random forest, gradient boosting) and each variant
  A = reduced feature set, all legs
  C = extreme rows EXCLUDED (no capped value, no hour-23 departure) from training and validation
following docs/week4/model_and_split_design.md (variant C revised after debug experiment D4):
  1. grid-search hyperparameters with 5-fold stratified CV INSIDE the 1,800-leg training split
     (scoring = PR-AUC, late class), recording train AND CV scores to expose over-fitting,
     plus fit time and any convergence warnings;
  2. refit the best configuration on all 1,800 training legs and score it on the 600 validation legs
     (all legs and non-extreme legs);
  3. save the fitted pipeline to models/ and log everything.
Also runs four explicit DEBUG experiments (D1 unscaled logistic regression, D2 unlimited-depth forest,
D3 boosting without early stopping, D4 "cap -> missing" neutralisation leaks through missingness)
and draws training curves.

The test set (holdout) is NOT touched here.

Outputs
  models/<family>__<variant>.joblib, models/model_registry.json
  docs/week4/experiment_log.csv            every configuration tried (one row per config)
  docs/week4/validation_scores.csv         best config per family x variant, scored on validation
  docs/week4/figures/learning_curves.png, hgb_iteration_curve.png, rf_depth_overfitting.png, lr_convergence.png
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, learning_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features as F  # noqa: E402

SEED = 42
ROOT = F.ROOT
RAW = ROOT / "data" / "delivery_leg_telemetry_train.csv"
SPLITS = ROOT / "data" / "processed" / "splits_v1.csv"
REDUCED = ROOT / "docs" / "week3" / "reduced_feature_set.json"
MODELS = ROOT / "models"
OUT = ROOT / "docs" / "week4"
FIG = OUT / "figures"
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


# ------------------------------------------------------------------ data
def load_variant(variant: str):
    raw = pd.read_csv(RAW)
    extreme = (sum((raw[c] == v) for c, v in F.CAPS.items()) > 0).values
    if variant == "D4_cap_to_missing":           # debug only: the first, flawed neutralisation attempt
        raw = raw.copy()
        for c, v in F.CAPS.items():
            raw.loc[raw[c] == v, c] = np.nan
    feats = F.build_features(raw)
    split = raw[["leg_id"]].merge(pd.read_csv(SPLITS), on="leg_id", how="left")["split"].values
    y = feats.pop(F.TARGET)
    X = feats.drop(columns=F.ID_COL)
    tr, va = split == "train", split == "validation"
    if variant == "C_extreme_excluded":
        tr, va = tr & ~extreme, va & ~extreme
    return X[tr], y[tr], X[va], y[va], extreme[tr], extreme[va]


def feature_list(family: str) -> list[str]:
    keep = json.loads(REDUCED.read_text())["keep"]
    if family == "logreg":                           # cyclical hour helps linear models (week 3 §5)
        keep = keep + ["time__hour_sin", "time__hour_cos"]
    return keep


def preprocessor(cols: list[str], scale: bool, impute_numeric: bool = True) -> ColumnTransformer:
    reg = F.REGISTRY
    num = [c for c in cols if reg[c][1] == F.NUMERIC]
    binr = [c for c in cols if reg[c][1] == F.BINARY]
    cat = [c for c in cols if reg[c][1] == F.CATEGORICAL]
    num_steps = []
    if impute_numeric:
        num_steps.append(("impute", SimpleImputer(strategy="median")))
    if scale:
        num_steps.append(("scale", StandardScaler()))
    transformers = [
        ("num", Pipeline(num_steps) if num_steps else "passthrough", num),
        ("bin", Pipeline([("impute", SimpleImputer(strategy="most_frequent"))]) if impute_numeric else "passthrough", binr),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="missing")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat),
    ]
    if "veh__class" in cols:
        transformers.append(("veh_agg", F.VehicleClassAggregates(),
                             ["veh__class", "veh__early_speed_kmh", "route__leg_distance_km"]))
    ct = ColumnTransformer([t for t in transformers if t[2]], remainder="drop", verbose_feature_names_out=False)
    ct.set_output(transform="pandas")
    return ct


# ------------------------------------------------------------------ candidates
def candidates(family: str):
    cols = feature_list(family)
    if family == "logreg":
        pipe = Pipeline([("prep", preprocessor(cols, scale=True)),
                         ("clf", LogisticRegression(class_weight="balanced", max_iter=2000))])
        grid = {"clf__C": [0.01, 0.1, 1.0, 10.0]}
    elif family == "random_forest":
        pipe = Pipeline([("prep", preprocessor(cols, scale=False)),
                         ("clf", RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                        random_state=SEED, n_jobs=-1))])
        grid = {"clf__max_depth": [4, 6, 8, None], "clf__min_samples_leaf": [5, 20, 50]}
    elif family == "grad_boosting":
        # native missing-value handling: numeric NaNs are passed through, not imputed
        pipe = Pipeline([("prep", preprocessor(cols, scale=False, impute_numeric=False)),
                         ("clf", HistGradientBoostingClassifier(
                             class_weight="balanced", max_iter=500, early_stopping=True,
                             validation_fraction=0.15, n_iter_no_change=20, scoring="loss",
                             random_state=SEED))])
        grid = {"clf__learning_rate": [0.03, 0.1], "clf__max_depth": [3, 5]}
    else:
        raise ValueError(family)
    return pipe, grid, cols


def scores(y, p, thr=0.5):
    pred = (p >= thr).astype(int)
    return {"pr_auc": average_precision_score(y, p), "roc_auc": roc_auc_score(y, p),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0), "f1": f1_score(y, pred, zero_division=0)}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ------------------------------------------------------------------ debug experiments
def debug_experiments(Xtr, ytr, log: list):
    """Three deliberate 'what goes wrong' runs that justify the final configuration."""
    cols = feature_list("logreg")
    # D1: logistic regression WITHOUT scaling, default max_iter -> convergence problems
    curve = []
    for scale, max_iter in [(False, 100), (False, 1000), (True, 100)]:
        pipe = Pipeline([("prep", preprocessor(cols, scale=scale)),
                         ("clf", LogisticRegression(class_weight="balanced", max_iter=max_iter))])
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", ConvergenceWarning)
            t = time.time(); pipe.fit(Xtr[cols], ytr); fit_s = time.time() - t
        n_warn = sum(issubclass(x.category, ConvergenceWarning) for x in w)
        n_iter = int(pipe[-1].n_iter_[0])
        cv = cross_val_ap(pipe, Xtr[cols], ytr)
        curve.append((f"scale={scale}\nmax_iter={max_iter}", n_iter, max_iter, n_warn))
        log.append({"experiment": f"DEBUG D1 logreg scale={scale} max_iter={max_iter}", "family": "logreg",
                    "variant": "A_reduced", "params": json.dumps({"scale": scale, "max_iter": max_iter, "C": 1.0}),
                    "cv_pr_auc_mean": cv[0], "cv_pr_auc_std": cv[1], "train_pr_auc_mean": np.nan,
                    "fit_seconds": fit_s, "convergence_warnings": n_warn, "iterations_used": n_iter,
                    "note": "converged" if n_warn == 0 else "did NOT converge (hit max_iter)"})
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    labels = [c[0] for c in curve]
    ax.bar(labels, [c[1] for c in curve], color=["#d1495b" if c[3] else "#2a9d8f" for c in curve])
    for i, c in enumerate(curve):
        ax.text(i, c[1], f"{c[1]} iters\n{'NOT converged' if c[3] else 'converged'}", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("solver iterations used"); ax.set_title("D1 · Logistic regression convergence: scaling fixes it", loc="left", fontsize=10)
    ax.set_ylim(0, max(c[1] for c in curve) * 1.3)
    fig.tight_layout(); fig.savefig(FIG / "lr_convergence.png", dpi=150); plt.close(fig)

    # D2: random forest depth -> over-fitting gap
    cols = feature_list("random_forest")
    rows = []
    for depth in [2, 4, 6, 8, 12, None]:
        pipe = Pipeline([("prep", preprocessor(cols, scale=False)),
                         ("clf", RandomForestClassifier(n_estimators=300, max_depth=depth, min_samples_leaf=1,
                                                        class_weight="balanced", random_state=SEED, n_jobs=-1))])
        tr_s, cv_s = [], []
        for a, b in CV.split(Xtr, ytr):
            pipe.fit(Xtr.iloc[a][cols], ytr.iloc[a])
            tr_s.append(average_precision_score(ytr.iloc[a], pipe.predict_proba(Xtr.iloc[a][cols])[:, 1]))
            cv_s.append(average_precision_score(ytr.iloc[b], pipe.predict_proba(Xtr.iloc[b][cols])[:, 1]))
        rows.append((str(depth), np.mean(tr_s), np.mean(cv_s)))
        log.append({"experiment": f"DEBUG D2 random_forest max_depth={depth} min_samples_leaf=1", "family": "random_forest",
                    "variant": "A_reduced", "params": json.dumps({"max_depth": depth, "min_samples_leaf": 1}),
                    "cv_pr_auc_mean": np.mean(cv_s), "cv_pr_auc_std": np.std(cv_s), "train_pr_auc_mean": np.mean(tr_s),
                    "note": f"train-CV gap {np.mean(tr_s) - np.mean(cv_s):.3f}"})
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    x = np.arange(len(rows))
    ax.plot(x, [r[1] for r in rows], "o-", color="#d1495b", label="train PR-AUC")
    ax.plot(x, [r[2] for r in rows], "o-", color="#2a6fdb", label="CV PR-AUC")
    ax.set_xticks(x, [r[0] for r in rows]); ax.set_xlabel("max_depth (min_samples_leaf=1)")
    ax.set_ylabel("PR-AUC (late class)"); ax.set_ylim(0.6, 1.02); ax.legend(frameon=False)
    ax.set_title("D2 · Random forest: deeper trees memorise the training folds", loc="left", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / "rf_depth_overfitting.png", dpi=150); plt.close(fig)

    # D3: gradient boosting with vs without early stopping -> iteration curve
    cols = feature_list("grad_boosting")
    prep = preprocessor(cols, scale=False, impute_numeric=False)
    Xp = prep.fit_transform(Xtr[cols], ytr)
    hgb = HistGradientBoostingClassifier(class_weight="balanced", learning_rate=0.1, max_depth=5, max_iter=500,
                                         early_stopping=True, validation_fraction=0.15, n_iter_no_change=500,
                                         scoring="loss", random_state=SEED).fit(Xp, ytr)
    tr_loss, va_loss = -hgb.train_score_, -hgb.validation_score_
    best = int(np.argmin(va_loss))
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.plot(tr_loss, color="#d1495b", label="training loss")
    ax.plot(va_loss, color="#2a6fdb", label="internal validation loss (15% of train)")
    ax.axvline(best, color="#333", ls="--", lw=1)
    ax.annotate(f"best iteration {best}\n(early stopping with patience 20 stops near here)",
                xy=(best, va_loss[best]), xytext=(best + 40, va_loss[best] + 0.05), fontsize=8,
                arrowprops=dict(arrowstyle="->"))
    ax.set_xlabel("boosting iteration"); ax.set_ylabel("log loss"); ax.legend(frameon=False, fontsize=8)
    ax.set_title("D3 · Gradient boosting: validation loss turns up while training loss keeps falling", loc="left", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / "hgb_iteration_curve.png", dpi=150); plt.close(fig)
    log.append({"experiment": "DEBUG D3 grad_boosting lr=0.1 depth=5 500 iterations, no effective early stop",
                "family": "grad_boosting", "variant": "A_reduced",
                "params": json.dumps({"learning_rate": 0.1, "max_depth": 5, "max_iter": 500}),
                "train_pr_auc_mean": np.nan, "cv_pr_auc_mean": np.nan,
                "iterations_used": len(tr_loss) - 1,
                "note": f"internal-val loss minimum at iteration {best} ({va_loss[best]:.3f}); "
                        f"at iteration {len(va_loss) - 1}: {va_loss[-1]:.3f} -> over-fits without early stopping"})


def debug_cap_to_missing(log: list):
    """D4: first attempt at a cap-free variant replaced capped values with NaN. Check whether the
    signal really disappears or just moves into the missingness pattern."""
    Xtr, ytr, *_ = load_variant("D4_cap_to_missing")
    raw = pd.read_csv(RAW)
    tr_ids = pd.read_csv(SPLITS).query("split == 'train'").leg_id
    r = raw[raw.leg_id.isin(tr_ids)].copy()
    for c, v in F.CAPS.items():
        r.loc[r[c] == v, c] = np.nan
    n_miss = r[list(F.CAPS)].isna().sum(axis=1).clip(upper=3)
    late_by_nmiss = (1 - r["on_time_delivery"]).groupby(n_miss).mean().round(3).to_dict()
    for family in ["logreg", "random_forest", "grad_boosting"]:
        pipe, grid, cols = candidates(family)
        params = {"logreg": {"clf__C": 0.1}, "random_forest": {"clf__max_depth": 6, "clf__min_samples_leaf": 5},
                  "grad_boosting": {"clf__learning_rate": 0.03, "clf__max_depth": 3}}[family]
        pipe.set_params(**params)
        cv = cross_val_ap(pipe, Xtr[cols], ytr)
        log.append({"experiment": f"DEBUG D4 {family} caps replaced by NaN", "family": family,
                    "variant": "D4_cap_to_missing",
                    "params": json.dumps({k.replace("clf__", ""): v for k, v in params.items()}),
                    "cv_pr_auc_mean": cv[0], "cv_pr_auc_std": cv[1], "train_pr_auc_mean": np.nan,
                    "note": f"signal NOT removed: late rate by number of missing core values {late_by_nmiss}"})


def cross_val_ap(pipe, X, y):
    s = []
    for a, b in CV.split(X, y):
        pipe.fit(X.iloc[a], y.iloc[a])
        s.append(average_precision_score(y.iloc[b], pipe.predict_proba(X.iloc[b])[:, 1]))
    return float(np.mean(s)), float(np.std(s))


# ------------------------------------------------------------------ main
def main() -> None:
    warnings.filterwarnings("ignore", category=UserWarning)
    MODELS.mkdir(exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    log, val_rows, registry, best_pipes = [], [], {}, {}

    for variant in ["A_reduced", "C_extreme_excluded"]:
        Xtr, ytr, Xva, yva, ext_tr, ext_va = load_variant(variant)
        if variant == "A_reduced":
            debug_experiments(Xtr, ytr, log)
            debug_cap_to_missing(log)
        for family in ["logreg", "random_forest", "grad_boosting"]:
            pipe, grid, cols = candidates(family)
            gs = GridSearchCV(pipe, grid, scoring="average_precision", cv=CV, return_train_score=True,
                              refit=True, n_jobs=1)
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always", ConvergenceWarning)
                gs.fit(Xtr[cols], ytr)
            n_warn = sum(issubclass(x.category, ConvergenceWarning) for x in w)
            r = gs.cv_results_
            for i, params in enumerate(r["params"]):
                log.append({"experiment": f"GRID {family} {variant}", "family": family, "variant": variant,
                            "params": json.dumps({k.replace("clf__", ""): v for k, v in params.items()}),
                            "cv_pr_auc_mean": r["mean_test_score"][i], "cv_pr_auc_std": r["std_test_score"][i],
                            "train_pr_auc_mean": r["mean_train_score"][i],
                            "fit_seconds": r["mean_fit_time"][i], "rank": int(r["rank_test_score"][i]),
                            "convergence_warnings": n_warn if i == gs.best_index_ else np.nan,
                            "note": "BEST" if i == gs.best_index_ else ""})
            best = gs.best_estimator_
            if family == "grad_boosting":
                log[-len(r["params"]) + gs.best_index_]["iterations_used"] = int(best[-1].n_iter_)
            p = best.predict_proba(Xva[cols])[:, 1]
            all_s, ne_s = scores(yva, p), scores(yva[~ext_va], p[~ext_va])   # in C, every row is non-extreme
            p_tr = best.predict_proba(Xtr[cols])[:, 1]
            val_rows.append({"family": family, "variant": variant,
                             "best_params": json.dumps({k.replace("clf__", ""): v for k, v in gs.best_params_.items()}),
                             "cv_pr_auc": gs.best_score_, "train_pr_auc_refit": average_precision_score(ytr, p_tr),
                             **{f"val_{k}": v for k, v in all_s.items()},
                             **{f"val_nonextreme_{k}": v for k, v in ne_s.items()}})
            path = MODELS / f"{family}__{variant}.joblib"
            joblib.dump(best, path, compress=3)
            registry[path.name] = {"family": family, "variant": variant, "feature_version": F.FEATURE_VERSION,
                                   "features": cols, "best_params": {k.replace("clf__", ""): v for k, v in gs.best_params_.items()},
                                   "cv_pr_auc": round(float(gs.best_score_), 4),
                                   "val_pr_auc": round(float(all_s["pr_auc"]), 4),
                                   "val_f1_at_0.5": round(float(all_s["f1"]), 4),
                                   "trained_on": f"train split, {len(ytr)} legs ({'all' if variant == 'A_reduced' else 'non-extreme only'})",
                                   "sha256": sha(path), "size_kb": round(path.stat().st_size / 1024, 1)}
            best_pipes[(family, variant)] = (best, cols, Xtr, ytr)

    # learning curves for the best model of each family (variant A)
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), sharey=True)
    for ax, family in zip(axes, ["logreg", "random_forest", "grad_boosting"]):
        best, cols, Xtr, ytr = best_pipes[(family, "A_reduced")]
        sizes, tr_s, cv_s = learning_curve(best, Xtr[cols], ytr, cv=CV, scoring="average_precision",
                                           train_sizes=np.linspace(0.15, 1.0, 6), n_jobs=1, shuffle=True,
                                           random_state=SEED)
        for s, col, lab in [(tr_s, "#d1495b", "train"), (cv_s, "#2a6fdb", "CV")]:
            ax.plot(sizes, s.mean(1), "o-", color=col, label=lab)
            ax.fill_between(sizes, s.mean(1) - s.std(1), s.mean(1) + s.std(1), color=col, alpha=.15)
        ax.set_title(family, fontsize=10); ax.set_xlabel("training legs")
    axes[0].set_ylabel("PR-AUC (late class)"); axes[0].legend(frameon=False)
    fig.suptitle("Learning curves, best configuration per family (variant A, 5-fold CV inside the training split)",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(FIG / "learning_curves.png", dpi=150); plt.close(fig)

    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(log).round(4).to_csv(OUT / "experiment_log.csv", index=False)
    vs = pd.DataFrame(val_rows).round(4)
    vs.to_csv(OUT / "validation_scores.csv", index=False)
    (MODELS / "model_registry.json").write_text(json.dumps(registry, indent=2))

    pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 60)
    print(pd.DataFrame(log)[["experiment", "params", "train_pr_auc_mean", "cv_pr_auc_mean", "note"]].round(3).to_string(index=False))
    print()
    print(vs[["family", "variant", "best_params", "cv_pr_auc", "train_pr_auc_refit", "val_pr_auc", "val_f1",
              "val_precision", "val_recall", "val_nonextreme_pr_auc", "val_nonextreme_f1"]].to_string(index=False))
    print({k: v["size_kb"] for k, v in registry.items()})


if __name__ == "__main__":
    main()
