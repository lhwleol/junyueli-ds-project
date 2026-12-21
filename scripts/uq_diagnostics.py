"""Week 8 · Evidence for the uncertainty-quantification method choice.

    python scripts/uq_diagnostics.py          (~1 min)

Model: the week 4 selected model (HGB, reduced features v1.1.0, class_weight balanced).
Calibration data: 5-fold out-of-fold (OOF) predictions on the TRAIN split (1,800 legs).
Evaluation data: the VALIDATION split (600 legs). The test split has already been used once (week 7)
and is not touched.

Compares, on validation:
  raw scores                      calibration error of the current probabilities
  Platt / isotonic calibration    fitted on train OOF
  Venn-Abers (inductive)          calibrated probability + a per-leg interval [p0, p1]
  split conformal (LAC)           prediction sets at alpha = 0.10, marginal and class-conditional (Mondrian)
  bootstrap ensemble (20 models)  per-leg spread of the predicted probability
Each is reported for all legs, capped ("extreme") legs and non-extreme legs.

Outputs: docs/week8/uq_calibration.csv, uq_conformal.csv, uq_ensemble.csv, figures/uq_reliability.png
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
from sklearn.base import clone
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

sys.path.insert(0, str(Path(__file__).resolve().parent))
import retrain_weather as R  # noqa: E402

warnings.filterwarnings("ignore")
SEED = 42
OUT = R.T.OUT.parent / "week8"
FIG = OUT / "figures"
ALPHA = 0.10
N_ENSEMBLE = 20


def ece(y, p, bins=10):
    """Expected calibration error with equal-frequency bins."""
    y, p = np.asarray(y), np.asarray(p)
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    return sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any())


def venn_abers(cal_s, cal_y, test_s):
    """Inductive Venn-Abers predictor: returns p0, p1 per test score and the merged probability."""
    p0, p1 = np.empty(len(test_s)), np.empty(len(test_s))
    for i, s in enumerate(test_s):
        for lab, store in ((0, p0), (1, p1)):
            ir = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
            ir.fit(np.r_[cal_s, s], np.r_[cal_y, lab])
            store[i] = ir.predict([s])[0]
    return p0, p1, p1 / (1 - p0 + p1)


def conformal_sets(cal_p, cal_y, test_p, alpha, mondrian):
    """LAC split conformal for binary labels; nonconformity = 1 - p(true class)."""
    def q(scores):
        n = len(scores)
        return np.quantile(scores, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n), method="higher")
    s_cal = np.where(cal_y == 1, 1 - cal_p, cal_p)
    if mondrian:
        q1, q0 = q(s_cal[cal_y == 1]), q(s_cal[cal_y == 0])
    else:
        q1 = q0 = q(s_cal)
    inc_late = (1 - test_p) <= q1
    inc_ontime = test_p <= q0
    return inc_late, inc_ontime


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    X, y, extreme, split, _ = R.load()
    tr, va = split == "train", split == "validation"
    cols = R.BASE
    model = joblib.load(R.T.MODELS / "grad_boosting__A_reduced.joblib")       # fitted on the train split
    oof = cross_val_predict(R.pipeline(cols), X[tr][cols], y[tr],
                            cv=StratifiedKFold(5, shuffle=True, random_state=SEED), method="predict_proba")[:, 1]
    ytr, yva = y[tr].to_numpy(), y[va].to_numpy()
    pva = model.predict_proba(X[va][cols])[:, 1]
    ext_va = extreme[va]

    # ---- calibration methods (fit on train OOF, apply to validation)
    logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))  # noqa: E731
    platt = LogisticRegression(C=1e6).fit(logit(oof).reshape(-1, 1), ytr)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(oof, ytr)
    p0, p1, pva_va = venn_abers(oof, ytr, pva)
    probs = {"raw (class_weight=balanced)": pva,
             "Platt (sigmoid)": platt.predict_proba(logit(pva).reshape(-1, 1))[:, 1],
             "isotonic": iso.predict(pva),
             "Venn-Abers (merged)": pva_va}
    rows = []
    for name, p in probs.items():
        for seg, m in (("all legs", np.ones(len(yva), bool)), ("extreme (capped) legs", ext_va),
                       ("non-extreme legs", ~ext_va)):
            rows.append({"method": name, "segment": seg, "legs": int(m.sum()), "late": int(yva[m].sum()),
                         "observed_late_rate": yva[m].mean(), "mean_predicted": p[m].mean(),
                         "ece": ece(yva[m], p[m]), "brier": brier_score_loss(yva[m], p[m]),
                         "log_loss": log_loss(yva[m], np.clip(p[m], 1e-6, 1 - 1e-6), labels=[0, 1]),
                         "roc_auc": roc_auc_score(yva[m], p[m])})
    width = p1 - p0
    for seg, m in (("all legs", np.ones(len(yva), bool)), ("extreme (capped) legs", ext_va),
                   ("non-extreme legs", ~ext_va)):
        rows.append({"method": "Venn-Abers interval width (p1 - p0)", "segment": seg, "legs": int(m.sum()),
                     "mean_predicted": width[m].mean(), "ece": np.nan})
    cal = pd.DataFrame(rows)
    cal.round(4).to_csv(OUT / "uq_calibration.csv", index=False)

    # ---- split conformal prediction sets
    crow = []
    for mondrian in (False, True):
        il, io = conformal_sets(oof, ytr, pva, ALPHA, mondrian)
        kind = np.select([il & ~io, io & ~il, il & io], ["{late}", "{on-time}", "{late, on-time}"], "empty")
        covered = np.where(yva == 1, il, io)
        for seg, m in (("all legs", np.ones(len(yva), bool)), ("extreme (capped) legs", ext_va),
                       ("non-extreme legs", ~ext_va)):
            r = {"variant": "Mondrian (class-conditional)" if mondrian else "marginal", "alpha": ALPHA,
                 "segment": seg, "legs": int(m.sum()), "coverage_all": covered[m].mean(),
                 "coverage_late_legs": covered[m & (yva == 1)].mean() if (m & (yva == 1)).any() else np.nan,
                 "coverage_ontime_legs": covered[m & (yva == 0)].mean()}
            for k in ("{late}", "{on-time}", "{late, on-time}", "empty"):
                r[f"share {k}"] = (kind[m] == k).mean()
            crow.append(r)
    pd.DataFrame(crow).round(4).to_csv(OUT / "uq_conformal.csv", index=False)

    # ---- bootstrap ensemble spread
    rng = np.random.default_rng(SEED)
    Xtr, ytr_s = X[tr][cols].reset_index(drop=True), y[tr].reset_index(drop=True)
    ens = []
    for b in range(N_ENSEMBLE):
        i = rng.integers(0, len(Xtr), len(Xtr))
        m = R.pipeline(cols).set_params(clf__random_state=b).fit(Xtr.iloc[i], ytr_s.iloc[i])
        ens.append(m.predict_proba(X[va][cols])[:, 1])
    ens = np.array(ens)
    sd = ens.std(axis=0)
    err = np.abs(yva - ens.mean(axis=0))
    erow = []
    for seg, m in (("all legs", np.ones(len(yva), bool)), ("extreme (capped) legs", ext_va),
                   ("non-extreme legs", ~ext_va)):
        erow.append({"segment": seg, "legs": int(m.sum()), "mean_prob_sd": sd[m].mean(),
                     "median_prob_sd": np.median(sd[m]), "p90_prob_sd": np.quantile(sd[m], 0.9),
                     "spearman_sd_vs_abs_error": pd.Series(sd[m]).corr(pd.Series(err[m]), method="spearman")})
    pd.DataFrame(erow).round(4).to_csv(OUT / "uq_ensemble.csv", index=False)

    # ---- reliability diagram
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, (seg, m) in zip(axes, (("All validation legs", np.ones(len(yva), bool)),
                                   ("Non-extreme validation legs", ~ext_va))):
        for (name, p), col in zip(probs.items(), ["#c44e52", "#4c72b0", "#55a868", "#dd8452"]):
            edges = np.quantile(p[m], np.linspace(0, 1, 9))
            idx = np.clip(np.searchsorted(edges, p[m], side="right") - 1, 0, 7)
            xs = [p[m][idx == b].mean() for b in range(8) if (idx == b).any()]
            ys = [yva[m][idx == b].mean() for b in range(8) if (idx == b).any()]
            ax.plot(xs, ys, "-o", ms=4, color=col, label=f"{name} (ECE {ece(yva[m], p[m]):.3f})")
        ax.plot([0, 1], [0, 1], "k:", lw=1, label="perfect calibration")
        ax.set_xlabel("predicted probability of late"); ax.set_ylabel("observed late rate")
        ax.set_title(seg, fontsize=11); ax.legend(fontsize=7.5, loc="upper left")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    fig.suptitle("Reliability on validation: calibrators fitted on train out-of-fold predictions", fontsize=12)
    fig.tight_layout(); fig.savefig(FIG / "uq_reliability.png", dpi=150); plt.close(fig)

    with pd.option_context("display.width", 250):
        print(cal.round(4).to_string()); print(pd.DataFrame(crow).round(3).to_string())
        print(pd.DataFrame(erow).round(4).to_string())


if __name__ == "__main__":
    main()
