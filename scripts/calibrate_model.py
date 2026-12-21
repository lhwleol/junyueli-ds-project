"""Week 8 · Fit the calibration layers and validate them on held-out data.

    python scripts/calibrate_model.py          (~1 min)

Calibration data : 5-fold out-of-fold scores of the selected model's config on the TRAIN split (1,800 legs).
Held-out data    : the VALIDATION split (600 legs), never used to fit any calibration layer.
                   (The test split was spent in week 7 and is not touched.)
Base model       : models/grad_boosting__A_reduced.joblib (unchanged; fitted on the train split).

Outputs
  models/calibrated_late_risk_v1.joblib                       deployable wrapper (scripts/calibration.py)
  docs/week8/calibration_metrics.csv                          raw vs Platt vs isotonic vs Venn-Abers
  docs/week8/coverage_table.csv                               coverage for alpha 0.20 / 0.10 / 0.05, 3 variants
  docs/week8/interval_check.csv                               Venn-Abers interval vs observed rate, by bin
  docs/week8/confidence_check.csv                             accuracy by confidence band
  docs/week8/validation_predictions.csv                       wrapper output on validation
  docs/week8/figures/reliability_diagrams.png, coverage_by_alpha.png
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calibration as C  # noqa: E402
import retrain_weather as R  # noqa: E402

warnings.filterwarnings("ignore")
SEED = 42
OUT = R.T.OUT.parent / "week8"
FIG = OUT / "figures"
ALPHAS = (0.20, 0.10, 0.05)
SEGS = (("all legs", None), ("extreme (capped)", "extreme"), ("non-extreme", "non-extreme"))


def ece(y, p, bins=10):
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    return sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any())


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    ph = k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    raw_all = pd.read_csv(R.T.RAW).merge(pd.read_csv(R.T.SPLITS), on="leg_id")
    raw_all = raw_all[raw_all.split.isin(["train", "validation"])].reset_index(drop=True)
    X, y, extreme, split, _ = R.load()                       # same row order as raw_all
    assert (raw_all.split.to_numpy() == split).all()
    tr, va = split == "train", split == "validation"
    cols = R.BASE
    base = joblib.load(R.T.MODELS / "grad_boosting__A_reduced.joblib")

    # ---- calibration data: train OOF scores
    oof = cross_val_predict(R.pipeline(cols), X[tr][cols], y[tr], method="predict_proba",
                            cv=StratifiedKFold(5, shuffle=True, random_state=SEED))[:, 1]
    ytr, yva = y[tr].to_numpy(), y[va].to_numpy()
    seg_tr, seg_va = C.segment_of(raw_all[tr]), C.segment_of(raw_all[va])

    model = C.CalibratedLateRiskModel(base_model=base, feature_columns=cols, alpha=0.10)
    model.fit_calibration(oof, ytr, seg_tr)
    path = R.T.MODELS / "calibrated_late_risk_v1.joblib"
    joblib.dump(model, path)

    pred = model.predict(raw_all[va].reset_index(drop=True))
    assert np.allclose(pred.base_score, base.predict_proba(X[va][cols])[:, 1])
    pred["is_late"] = yva
    pred.round(5).to_csv(OUT / "validation_predictions.csv", index=False)

    # ---- calibration comparison (all fitted on train OOF only)
    s = pred.base_score.to_numpy()
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))  # noqa: E731
    platt = LogisticRegression(C=1e6).fit(lg(oof).reshape(-1, 1), ytr)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(oof, ytr)
    probs = {"raw score": s, "Platt": platt.predict_proba(lg(s).reshape(-1, 1))[:, 1],
             "isotonic": iso.predict(s), "Venn-Abers (deployed)": pred.late_probability.to_numpy()}
    rows = []
    for name, p in probs.items():
        for sname, sv in SEGS:
            m = np.ones(len(yva), bool) if sv is None else (seg_va == sv)
            rows.append({"method": name, "segment": sname, "legs": int(m.sum()), "late": int(yva[m].sum()),
                         "observed_rate": yva[m].mean(), "mean_predicted": p[m].mean(), "ece": ece(yva[m], p[m]),
                         "brier": brier_score_loss(yva[m], p[m]),
                         "log_loss": log_loss(yva[m], np.clip(p[m], 1e-6, 1 - 1e-6), labels=[0, 1]),
                         "roc_auc": roc_auc_score(yva[m], p[m]), "distinct_values": len(np.unique(np.round(p[m], 6)))})
    cm = pd.DataFrame(rows)
    cm.round(4).to_csv(OUT / "calibration_metrics.csv", index=False)

    # ---- coverage table: 3 variants x 3 alphas x segments x class
    variants = {"marginal (one group)": np.full(len(ytr), "all"),
                "Mondrian by class": np.full(len(ytr), "all"),
                "Mondrian by segment x class (deployed)": seg_tr}
    cov = []
    for vname, cal_seg in variants.items():
        if vname.startswith("marginal"):
            # one pooled group: nonconformity of the true label, ignoring class
            a_cal = np.sort(np.where(ytr == 1, 1 - oof, oof))
            def pvals(sc, _a=a_cal):
                out = np.empty((len(sc), 2))
                for lab in (0, 1):
                    a = 1 - sc if lab == 1 else sc
                    out[:, lab] = (len(_a) - np.searchsorted(_a, a, side="left") + 1) / (len(_a) + 1)
                return out
            pv = pvals(s)
        else:
            mc = C.MondrianConformal().fit(oof, ytr, cal_seg)
            pv = mc.p_values(s, seg_va if "segment" in vname else np.full(len(s), "all"))
        for alpha in ALPHAS:
            ins = pv > alpha
            covered = np.where(yva == 1, ins[:, 1], ins[:, 0])
            size = ins.sum(1)
            for sname, sv in SEGS:
                for cname, cm_ in (("both classes", np.ones(len(yva), bool)), ("late legs", yva == 1),
                                   ("on-time legs", yva == 0)):
                    m = (np.ones(len(yva), bool) if sv is None else (seg_va == sv)) & cm_
                    k, n = int(covered[m].sum()), int(m.sum())
                    lo, hi = wilson(k, n)
                    cov.append({"variant": vname, "alpha": alpha, "target_coverage": 1 - alpha, "segment": sname,
                                "class": cname, "legs": n, "covered": k, "coverage": k / n if n else np.nan,
                                "coverage_ci_low": lo, "coverage_ci_high": hi,
                                "meets_target_within_ci": (hi >= 1 - alpha) if n else np.nan,
                                "mean_set_size": size[m].mean() if n else np.nan,
                                "share_singleton": (size[m] == 1).mean() if n else np.nan,
                                "share_both": (size[m] == 2).mean() if n else np.nan,
                                "share_empty": (size[m] == 0).mean() if n else np.nan})
    cov = pd.DataFrame(cov)
    cov.round(4).to_csv(OUT / "coverage_table.csv", index=False)

    # ---- Venn-Abers interval check: does the observed rate fall inside [p0, p1] per bin?
    p, p0, p1 = pred.late_probability.to_numpy(), pred.late_prob_low.to_numpy(), pred.late_prob_high.to_numpy()
    bins = pd.qcut(p, 8, duplicates="drop")
    ic = []
    for b, g in pd.DataFrame({"p": p, "p0": p0, "p1": p1, "y": yva, "bin": bins}).groupby("bin", observed=True):
        lo, hi = wilson(int(g.y.sum()), len(g))
        ic.append({"probability_bin": str(b), "legs": len(g), "mean_p0": g.p0.mean(), "mean_p": g.p.mean(),
                   "mean_p1": g.p1.mean(), "observed_rate": g.y.mean(), "observed_ci_low": lo, "observed_ci_high": hi,
                   "interval_overlaps_observed_ci": (g.p0.mean() <= hi) and (g.p1.mean() >= lo)})
    pd.DataFrame(ic).round(4).to_csv(OUT / "interval_check.csv", index=False)

    # ---- confidence score check: accuracy of the point prediction by confidence band
    correct = (pred.point_prediction == np.where(yva == 1, "late", "on-time")).to_numpy()
    band = pd.cut(pred.confidence, [0.5, 0.8, 0.9, 0.95, 1.0001], right=False,
                  labels=["0.50-0.80", "0.80-0.90", "0.90-0.95", ">= 0.95"])
    cc = []
    for sname, sv in SEGS:
        m = np.ones(len(yva), bool) if sv is None else (seg_va == sv)
        for b in band.cat.categories:
            mm = m & (band == b).to_numpy()
            if mm.any():
                lo, hi = wilson(int(correct[mm].sum()), int(mm.sum()))
                cc.append({"segment": sname, "confidence_band": b, "legs": int(mm.sum()),
                           "mean_confidence": pred.confidence[mm].mean(), "accuracy": correct[mm].mean(), "accuracy_ci_low": lo, "accuracy_ci_high": hi,
                           "share_predicted_late": (pred.point_prediction[mm] == "late").mean()})
    pd.DataFrame(cc).round(4).to_csv(OUT / "confidence_check.csv", index=False)

    dec = pd.crosstab([pred.segment, pred.decision], np.where(yva == 1, "late", "on-time"))
    dec["legs"] = dec.sum(1); dec["late_rate"] = dec.get("late", 0) / dec.legs
    dec.round(4).to_csv(OUT / "decision_table.csv")
    print(dec.round(3).to_string())
    meta = {"artifact": str(path.relative_to(R.T.ROOT)), "base_model": "models/grad_boosting__A_reduced.joblib",
            "calibration_data": "train split, 5-fold OOF scores (1,800 legs)", "held_out": "validation split (600 legs)",
            "conformal_groups": model.conformal.group_sizes(), "default_alpha": 0.10,
            "decision_counts_validation": pred.decision.value_counts().to_dict()}
    (OUT / "calibrated_model_card.json").write_text(json.dumps(meta, indent=2))
    figures(probs, yva, seg_va, cov)

    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(cm.round(4).to_string())
        print(cov[(cov.variant.str.contains("deployed"))][["alpha", "segment", "class", "legs", "coverage",
              "coverage_ci_low", "coverage_ci_high", "mean_set_size", "share_both", "share_empty"]].round(3).to_string())
        print(pd.DataFrame(ic).round(3).to_string()); print(pd.DataFrame(cc).round(3).to_string())
        print(json.dumps(meta, indent=1))


def figures(probs, y, seg, cov):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), gridspec_kw={"height_ratios": [3, 1]}, sharex="col")
    for j, (title, m) in enumerate((("All validation legs", np.ones(len(y), bool)),
                                    ("Non-extreme validation legs", seg == "non-extreme"))):
        ax, axh = axes[0, j], axes[1, j]
        for (name, p), col in zip(probs.items(), ["#c44e52", "#4c72b0", "#55a868", "#dd8452"]):
            pm, ym = p[m], y[m]
            edges = np.unique(np.quantile(pm, np.linspace(0, 1, 9)))
            idx = np.clip(np.searchsorted(edges, pm, side="right") - 1, 0, len(edges) - 2)
            xs = [pm[idx == b].mean() for b in range(len(edges) - 1) if (idx == b).any()]
            ys = [ym[idx == b].mean() for b in range(len(edges) - 1) if (idx == b).any()]
            ax.plot(xs, ys, "-o", ms=4, color=col, lw=2.2 if "deployed" in name else 1.2,
                    label=f"{name} (ECE {ece(ym, pm):.3f})")
            if name in ("raw score", "Venn-Abers (deployed)"):
                axh.hist(pm, bins=np.linspace(0, 1, 41), color=col, alpha=0.5, label=name)
        ax.plot([0, 1], [0, 1], "k:", lw=1, label="perfect calibration")
        ax.set_ylabel("observed late rate"); ax.set_title(title, fontsize=11)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.legend(fontsize=8, loc="upper left")
        axh.set_xlabel("predicted probability of late"); axh.set_ylabel("legs"); axh.legend(fontsize=7)
    fig.suptitle("Reliability diagrams on held-out validation legs (calibrators fitted on train out-of-fold scores)",
                 fontsize=12)
    fig.tight_layout(); fig.savefig(FIG / "reliability_diagrams.png", dpi=150); plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
    for ax, v in zip(axes, cov.variant.unique()):
        d = cov[(cov.variant == v) & (cov["class"] != "both classes")]
        for (sname, cname), g in d.groupby(["segment", "class"], sort=False):
            g = g.sort_values("target_coverage")
            ax.errorbar(g.target_coverage + (0.004 if cname == "late legs" else -0.004)
                        + {"all legs": 0, "extreme (capped)": 0.0015, "non-extreme": -0.0015}[sname],
                        g.coverage, yerr=[g.coverage - g.coverage_ci_low, g.coverage_ci_high - g.coverage],
                        fmt="o" if cname == "late legs" else "s", capsize=3, ms=4,
                        color={"all legs": "#4c72b0", "extreme (capped)": "#dd8452", "non-extreme": "#c44e52"}[sname],
                        mfc="white" if cname == "on-time legs" else None, label=f"{sname}, {cname}")
        ax.plot([0.78, 0.97], [0.78, 0.97], "k:", lw=1)
        ax.set_title(v, fontsize=10); ax.set_xlabel("target coverage (1 - alpha)")
        ax.set_xticks([0.8, 0.9, 0.95]); ax.set_ylim(0, 1.05)
    axes[0].set_ylabel("observed coverage on validation (95% Wilson CI)")
    axes[2].legend(fontsize=7, loc="lower left")
    fig.suptitle("Coverage of conformal prediction sets by class and segment (dotted = target)", fontsize=12)
    fig.tight_layout(); fig.savefig(FIG / "coverage_by_alpha.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
