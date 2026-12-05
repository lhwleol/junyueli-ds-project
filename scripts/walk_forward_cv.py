"""Week 5 · Walk-forward cross-validation, retraining and comparison with the static split.

    python scripts/walk_forward_cv.py          (~2 min)

1. WalkForwardSplit: expanding-window, forward-only CV with an embargo gap (tested in
   tests/test_walk_forward.py on synthetic timestamped data). Works on any order column.
2. The selected model (gradient boosting, lr 0.03, depth 5, early stopping; reduced 11 features)
   is RETRAINED in every fold; the decision threshold is re-chosen in every fold from inner
   out-of-fold predictions on that fold's training data (max F1 subject to precision >= 0.50).
3. Data: train + validation splits together (2,400 legs). The test set stays sealed.
   ORDER: the extract has no timestamp; fold boundaries are leg_id-order DECILES (6 folds, 24-leg embargo).
   The only available order is leg_id, which week 1 and week 5
   showed behaves like a random shuffle. So this is walk-forward IN FORM; it measures how the model
   behaves as training data accumulates, not how it degrades over real time.
4. Shift stress tests stand in for "the future looks different": leave-one-region-out, surge shift,
   weather shift.
5. Compared with the static week 4 evaluation (validation split).
6. Saves the final fold's model (its "updated weights") + feature importances.

Outputs: docs/week5/walk_forward_cv_results.csv (per fold + mean + std: PR-AUC, ROC-AUC, F1, ...),
         docs/week5/walk_forward_nonextreme_folds.csv (same folds, extreme rows excluded),
         docs/week5/walk_forward_folds.csv, walk_forward_summary.csv, shift_stress_tests.csv,
         final_fold_importance.csv, figures/walk_forward.png
         models/grad_boosting__walkforward_final_fold.joblib (+ entry in models/model_registry.json)
"""
from __future__ import annotations

import hashlib
import json
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features as F  # noqa: E402
import train_models as T  # noqa: E402

warnings.filterwarnings("ignore")
SEED = 42
OUT, FIG, MODELS = T.OUT.parent / "week5", T.OUT.parent / "week5" / "figures", T.MODELS
PRECISION_FLOOR = 0.50
EMBARGO_LEGS = 24
BEST_PARAMS = {"clf__learning_rate": 0.03, "clf__max_depth": 5}


# ------------------------------------------------------------------ splitter
@dataclass
class WalkForwardSplit:
    """Expanding-window walk-forward CV.

    Rows are ordered by `order` (a timestamp or any sortable key). The first `initial_train` share
    of rows is the first training window; the rest is cut into `n_splits` consecutive test blocks.
    Fold k trains on everything BEFORE block k (minus an embargo) and tests on block k.
    embargo: number of rows (int) or a time gap (pd.Timedelta, when order is a datetime) removed
    from the END of each training window, so neighbours of the test block never train the model.
    """
    n_splits: int = 5
    initial_train: float = 0.4
    embargo: int | pd.Timedelta = 0

    def split(self, order):
        order = pd.Series(np.asarray(order))
        idx = np.argsort(order.to_numpy(), kind="stable")
        n = len(idx)
        start = int(round(self.initial_train * n))
        bounds = np.linspace(start, n, self.n_splits + 1).round().astype(int)
        o_sorted = order.to_numpy()[idx]
        for k in range(self.n_splits):
            a, b = bounds[k], bounds[k + 1]
            if isinstance(self.embargo, pd.Timedelta):
                cutoff = o_sorted[a] - np.timedelta64(self.embargo)
                tr_end = int(np.searchsorted(o_sorted[:a], cutoff, side="left"))
            else:
                tr_end = max(0, a - int(self.embargo))
            yield idx[:tr_end], idx[a:b]

    def get_n_splits(self, *_):
        return self.n_splits


# ------------------------------------------------------------------ model helpers
def model():
    pipe, _, cols = T.candidates("grad_boosting")
    pipe.set_params(**BEST_PARAMS)
    return pipe, cols


def choose_threshold(pipe, X, y) -> float:
    oof = cross_val_predict(clone(pipe), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                            method="predict_proba")[:, 1]
    prec, rec, thr = precision_recall_curve(y, oof)
    prec, rec = prec[:-1], rec[:-1]
    ok = np.where(prec >= PRECISION_FLOOR)[0]
    if not len(ok):
        return 0.5
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    return float(thr[ok[np.argmax(f1[ok])]])


def metrics(y, p, thr):
    y, p = np.asarray(y), np.asarray(p)
    pred = (p >= thr).astype(int)
    pos = y.sum()
    return {"pr_auc": average_precision_score(y, p) if pos else np.nan,
            "roc_auc": roc_auc_score(y, p) if 0 < pos < len(y) else np.nan,
            "precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0), "brier": brier_score_loss(y, p), "base_rate": y.mean()}


def fit_eval(Xtr, ytr, Xte, yte, ext_te):
    pipe, cols = model()
    thr = choose_threshold(pipe, Xtr[cols], ytr)
    pipe.fit(Xtr[cols], ytr)
    p = pipe.predict_proba(Xte[cols])[:, 1]
    m = metrics(yte, p, thr)
    ne = metrics(np.asarray(yte)[~ext_te], p[~ext_te], thr)
    return pipe, cols, thr, m, ne


def load():
    raw = pd.read_csv(T.RAW)
    splits = pd.read_csv(T.SPLITS)
    raw = raw.merge(splits, on="leg_id")
    raw = raw[raw.split.isin(["train", "validation"])].reset_index(drop=True)   # test stays sealed
    extreme = (sum((raw[c] == v) for c, v in F.CAPS.items()) > 0).to_numpy()
    feats = F.build_features(raw.drop(columns="split"))
    y = feats.pop(F.TARGET)
    X = feats.drop(columns=F.ID_COL)
    order = raw.leg_id.str.extract(r"(\d+)$", expand=False).astype(int)
    return raw, X, y, extreme, order


def summarise(df, cols):
    rows = []
    for c in cols:
        v = df[c].dropna()
        half = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan
        rows.append({"metric": c, "mean": v.mean(), "std": v.std(ddof=1), "ci95_low": v.mean() - half,
                     "ci95_high": v.mean() + half, "min": v.min(), "max": v.max(), "n_folds": len(v)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ main
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    raw, X, y, extreme, order = load()

    # 1. walk-forward over the only available order (leg_id), with a 25-row embargo
    # Fold boundaries = leg_id-order DECILES (time proxy): fold k trains on deciles 1..(3+k) and tests on
    # decile 4+k  ->  6 folds, each test block = one decile (240 legs). Embargo: the last 24 legs (1% of
    # the data) before each test decile are dropped - a row-count stand-in for the 1-day time embargo
    # (pd.Timedelta("1D")), which WalkForwardSplit already supports and tests for when timestamps exist.
    wf = WalkForwardSplit(n_splits=6, initial_train=0.4, embargo=EMBARGO_LEGS)
    fold_rows, final = [], None
    for k, (tr, te) in enumerate(wf.split(order)):
        pipe, cols, thr, m, ne = fit_eval(X.iloc[tr], y.iloc[tr], X.iloc[te], y.iloc[te], extreme[te])
        fold_rows.append({"fold": k + 1, "train_legs": len(tr), "test_legs": len(te), "test_late": int(y.iloc[te].sum()),
                          "leg_id_train_max": int(order.iloc[tr].max()), "leg_id_test_min": int(order.iloc[te].min()),
                          "leg_id_test_max": int(order.iloc[te].max()), "threshold": thr,
                          "boosting_iterations": int(pipe[-1].n_iter_),
                          **m, **{f"nonextreme_{kk}": vv for kk, vv in ne.items()}})
        final = (pipe, cols, thr, tr, te, k + 1)
    folds = pd.DataFrame(fold_rows)
    folds.round(4).to_csv(OUT / "walk_forward_folds.csv", index=False)
    metric_cols = ["pr_auc", "roc_auc", "precision", "recall", "f1", "brier", "nonextreme_pr_auc", "nonextreme_f1",
                   "threshold", "boosting_iterations"]
    summ = summarise(folds, metric_cols)

    # 1a. compact results table required by the code review: per fold + mean + std rows
    res_cols = ["pr_auc", "roc_auc", "f1", "precision", "recall", "brier"]
    res = folds[["fold", "train_legs", "test_legs", "test_late"] + res_cols].copy()
    res["fold"] = res["fold"].astype(str)
    res = pd.concat([res,
                     pd.DataFrame([{"fold": "mean", **{c: folds[c].mean() for c in res_cols}},
                                   {"fold": "std", **{c: folds[c].std(ddof=1) for c in res_cols}}])],
                    ignore_index=True)
    res.round(4).to_csv(OUT / "walk_forward_cv_results.csv", index=False)
    res.round(4).to_csv(OUT / "walk_forward_results.csv", index=False)      # name requested by code review

    # 1b. same walk-forward folds with the extreme (capped / hour-23) rows removed from train AND test:
    #     the honest estimate if the caps turn out to be a pipeline artifact
    ne_rows = []
    keep = ~extreme
    Xn, yn, on = X[keep].reset_index(drop=True), y[keep].reset_index(drop=True), order[keep].reset_index(drop=True)
    for k, (tr, te) in enumerate(wf.split(on)):
        _, _, thr, m, _ = fit_eval(Xn.iloc[tr], yn.iloc[tr], Xn.iloc[te], yn.iloc[te], np.zeros(len(te), bool))
        ne_rows.append({"fold": str(k + 1), "train_legs": len(tr), "test_legs": len(te),
                        "test_late": int(yn.iloc[te].sum()), **{c: m[c] for c in res_cols + ["base_rate"]}})
    ne_df = pd.DataFrame(ne_rows)
    ne_df = pd.concat([ne_df, pd.DataFrame([{"fold": "mean", **{c: ne_df[c].mean() for c in res_cols + ["base_rate"]}},
                                            {"fold": "std", **{c: ne_df[c].std(ddof=1) for c in res_cols + ["base_rate"]}}])],
                      ignore_index=True)
    ne_df.round(4).to_csv(OUT / "walk_forward_nonextreme_folds.csv", index=False)

    # 2. static references
    static = json.loads((T.OUT / "selected_model.json").read_text())["validation"]
    static_row = {"metric": "static week 4 validation split", **{k: static.get(k) for k in ["pr_auc", "roc_auc", "precision", "recall", "f1", "brier"]}}
    rs = []
    for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y)):
        _, _, thr, m, ne = fit_eval(X.iloc[tr], y.iloc[tr], X.iloc[te], y.iloc[te], extreme[te])
        rs.append({"fold": k + 1, **m, "nonextreme_pr_auc": ne["pr_auc"], "nonextreme_f1": ne["f1"], "threshold": thr})
    rs = pd.DataFrame(rs)
    rs.round(4).to_csv(OUT / "random_cv_folds.csv", index=False)
    comp = pd.DataFrame([
        {"scheme": "Walk-forward, 6 expanding folds (leg_id deciles)",
         **{f"{c}_mean": folds[c].mean() for c in ["pr_auc", "f1", "precision", "recall", "brier", "nonextreme_pr_auc"]},
         **{f"{c}_std": folds[c].std(ddof=1) for c in ["pr_auc", "f1"]}},
        {"scheme": "Random stratified 5-fold CV (same 2,400 legs)",
         **{f"{c}_mean": rs[c].mean() for c in ["pr_auc", "f1", "precision", "recall", "brier", "nonextreme_pr_auc"]},
         **{f"{c}_std": rs[c].std(ddof=1) for c in ["pr_auc", "f1"]}},
        {"scheme": "Static split: week 4 validation (single 600-leg set)",
         **{f"{c}_mean": static.get(c) for c in ["pr_auc", "f1", "precision", "recall", "brier"]}},
    ])
    summ.round(4).to_csv(OUT / "walk_forward_summary.csv", index=False)
    comp.round(4).to_csv(OUT / "cv_scheme_comparison.csv", index=False)

    # 3. shift stress tests
    stress = []
    regions = raw.region.fillna("missing")
    for r in sorted(regions.unique()):
        te = (regions == r).to_numpy(); tr = ~te
        _, _, thr, m, ne = fit_eval(X[tr], y[tr], X[te], y[te], extreme[te])
        stress.append({"test": "leave-one-region-out", "train_on": "all other regions", "test_on": r,
                       "test_legs": int(te.sum()), "test_late": int(y[te].sum()), **m, "nonextreme_pr_auc": ne["pr_auc"]})
    spike = raw.demand_spike_flag.astype(str).str.lower()
    for a, b in [("false", "true"), ("true", "false")]:
        tr, te = (spike == a).to_numpy(), (spike == b).to_numpy()
        _, _, thr, m, ne = fit_eval(X[tr], y[tr], X[te], y[te], extreme[te])
        stress.append({"test": "surge shift", "train_on": f"demand_spike={a}", "test_on": f"demand_spike={b}",
                       "test_legs": int(te.sum()), "test_late": int(y[te].sum()), **m, "nonextreme_pr_auc": ne["pr_auc"]})
    wx = raw.weather_condition
    for a_name, a_mask, b_name, b_mask in [("Clear", wx == "Clear", "non-Clear", wx.notna() & (wx != "Clear")),
                                           ("non-Clear", wx.notna() & (wx != "Clear"), "Clear", wx == "Clear")]:
        tr, te = a_mask.to_numpy(), b_mask.to_numpy()
        _, _, thr, m, ne = fit_eval(X[tr], y[tr], X[te], y[te], extreme[te])
        stress.append({"test": "weather shift", "train_on": a_name, "test_on": b_name,
                       "test_legs": int(te.sum()), "test_late": int(y[te].sum()), **m, "nonextreme_pr_auc": ne["pr_auc"]})
    stress = pd.DataFrame(stress)
    stress.round(4).to_csv(OUT / "shift_stress_tests.csv", index=False)

    # 4. final-fold model ("updated weights")
    pipe, cols, thr, tr, te, k = final
    path = MODELS / "grad_boosting__walkforward_final_fold.joblib"
    joblib.dump(pipe, path, compress=3)
    reg_path = MODELS / "model_registry.json"
    reg = json.loads(reg_path.read_text())
    reg[path.name] = {"family": "grad_boosting", "variant": "A_reduced", "feature_version": F.FEATURE_VERSION,
                      "features": cols, "best_params": {"learning_rate": 0.03, "max_depth": 5},
                      "trained_on": f"walk-forward fold {k}: {len(tr)} legs (train+validation splits, leg_id <= {int(order.iloc[tr].max())})",
                      "boosting_iterations": int(pipe[-1].n_iter_), "threshold": round(thr, 4),
                      "fold_test": {kk: round(float(v), 4) for kk, v in fold_rows[-1].items() if kk in ("pr_auc", "f1", "precision", "recall")},
                      "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "size_kb": round(path.stat().st_size / 1024, 1)}
    reg_path.write_text(json.dumps(reg, indent=2))
    Xte, yte = X.iloc[te][cols], y.iloc[te]
    pi = permutation_importance(pipe, Xte, yte, scoring="average_precision", n_repeats=20, random_state=SEED)
    imp = pd.DataFrame({"feature": cols, "importance_mean": pi.importances_mean, "importance_std": pi.importances_std})
    w4 = pd.read_csv(T.ROOT / "docs" / "week3" / "permutation_importance_main.csv").set_index("feature")["mean"]
    imp["week3_importance"] = imp.feature.map(w4)
    imp = imp.sort_values("importance_mean", ascending=False)
    imp.round(4).to_csv(OUT / "final_fold_importance.csv", index=False)

    # 5. figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    ax = axes[0]
    for k2, (tr2, te2) in enumerate(wf.split(order)):
        ax.barh(k2, len(tr2), color="#2a9d8f", height=0.6)
        ax.barh(k2, EMBARGO_LEGS, left=len(tr2), color="#d9d9d9", height=0.6)
        ax.barh(k2, len(te2), left=len(tr2) + EMBARGO_LEGS, color="#d1495b", height=0.6)
    ax.set_yticks(range(wf.n_splits), [f"fold {i + 1}" for i in range(wf.n_splits)]); ax.invert_yaxis()
    ax.set_xlabel("legs in leg_id order"); ax.set_title("Walk-forward folds: train (green), embargo (grey), test (red)", fontsize=9, loc="left")
    ax = axes[1]
    ax.plot(folds.fold, folds.pr_auc, "o-", color="#2a6fdb", label="PR-AUC")
    ax.plot(folds.fold, folds.f1, "s-", color="#2a9d8f", label="F1")
    ax.axhline(static["pr_auc"], ls=":", color="#2a6fdb"); ax.axhline(static["f1"], ls=":", color="#2a9d8f")
    ax.text(6.3, static["pr_auc"], "static PR-AUC", fontsize=7, va="center", color="#2a6fdb")
    ax.text(6.3, static["f1"], "static F1", fontsize=7, va="center", color="#2a9d8f")
    ax.set_xticks(folds.fold); ax.set_xlabel("fold (more training data ->)"); ax.set_ylim(0.5, 1.0); ax.set_xlim(0.7, 7.0)
    ax.set_title("Per-fold scores vs static week 4 validation (dotted)", fontsize=9, loc="left"); ax.legend(frameon=False, fontsize=8)
    ax = axes[2]
    s = stress.copy()
    s["label"] = np.where(s.test.str.startswith("leave"), "hold out " + s.test_on, s.train_on + "  ->  " + s.test_on)
    ax.barh(range(len(s)), s.pr_auc, color=["#9aa5b1" if t.startswith("leave") else "#e9a03b" for t in s.test])
    ax.axvline(folds.pr_auc.mean(), color="#2a6fdb", ls="--"); ax.text(folds.pr_auc.mean(), -0.9, "walk-forward mean", fontsize=7, color="#2a6fdb", ha="center")
    ax.set_yticks(range(len(s)), s.label, fontsize=7.5); ax.invert_yaxis(); ax.set_xlim(0, 1)
    ax.set_xlabel("PR-AUC on the shifted test set"); ax.set_title("Shift stress tests (train -> test)", fontsize=9, loc="left")
    for a in axes:
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    fig.tight_layout(); fig.savefig(FIG / "walk_forward.png", dpi=150); plt.close(fig)

    pd.set_option("display.width", 230)
    print(res.round(3).to_string(index=False)); print()
    print(ne_df.round(3).to_string(index=False)); print()
    print(folds[["fold", "train_legs", "test_legs", "test_late", "threshold", "boosting_iterations", "pr_auc", "f1", "precision", "recall", "brier", "nonextreme_pr_auc", "nonextreme_f1"]].round(3).to_string(index=False))
    print(); print(summ.round(3).to_string(index=False))
    print(); print(comp.round(3).to_string(index=False))
    print(); print(rs.round(3).to_string(index=False))
    print(); print(stress[["test", "train_on", "test_on", "test_legs", "test_late", "pr_auc", "f1", "precision", "recall", "nonextreme_pr_auc"]].round(3).to_string(index=False))
    print(); print(imp.round(4).to_string(index=False))
    print(reg[path.name])


if __name__ == "__main__":
    main()
