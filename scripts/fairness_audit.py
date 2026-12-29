"""Week 9 · Fairness audit: per-zone (region) disparity in who gets proactive late alerts.

    python scripts/fairness_audit.py            (~10 s; needs docs/week9/oof_predictions.csv from slice_analysis.py)

Predictions: out-of-fold scores on 2,400 train+validation legs (scripts/slice_analysis.py), operating rule =
dispatcher "Likely late" (calibrated p >= 0.65, week 8). The test split stays closed.

Per zone (region), and as an appendix per vehicle class / weather / time of day, both views (all legs;
non-extreme legs):
  recall (TPR) and false-negative rate (FNR = 1 - recall), with Wilson 95% CIs
  equal opportunity difference EOD = recall(zone) - recall(all other zones), with a Newcombe (Wilson-based)
      95% CI for the difference;  FNR gap = FNR(zone) - FNR(overall);  FNR ratio = FNR(zone) / FNR(overall)
  false-positive rate and precision (Wilson CIs), FPR gap vs other zones
  Fisher exact test zone vs other zones (recall and FPR); Holm correction across the zones of a dimension
  "significantly worse" = Holm-adjusted p < 0.05 for recall AND recall below the other zones
Diagnostics: share of the zone's late legs that are capped, recall on capped / uncapped late legs, and the
number of capped columns per capped late leg (explains gaps that cap share alone does not).

Outputs: docs/week9/fairness_zone_metrics.csv, fairness_other_slices.csv, fairness_zone_diagnostics.csv,
         figures/fairness_fnr_by_zone.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features as F  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "week9"
FIG = OUT / "figures"
LIKELY = 0.65
ALPHA = 0.05


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    ph = k / n; d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d; h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def newcombe(k1, n1, k2, n2):
    """95% CI for p1 - p2 from Wilson intervals (Newcombe 1998, method 10)."""
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson(k1, n1); l2, u2 = wilson(k2, n2)
    d = p1 - p2
    return d - np.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + np.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


def holm(p):
    p = np.asarray(p, float); n = len(p); order = np.argsort(p)
    adj = np.empty(n); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (n - rank) * p[i])); adj[i] = run
    return adj


def audit(d, dim):
    """One row per group of `dim`, comparing each group with all other groups and with the overall."""
    late, ok = d[d.is_late == 1], d[d.is_late == 0]
    tp_all, n_late_all = int(late.flag.sum()), len(late)
    overall_recall = tp_all / n_late_all
    overall_fpr = ok.flag.mean()
    rows = []
    for g, gd in d.groupby(dim):
        gl, go = gd[gd.is_late == 1], gd[gd.is_late == 0]
        rl, ro = late[late[dim] != g], ok[ok[dim] != g]
        tp, n1 = int(gl.flag.sum()), len(gl)
        if n1 == 0:
            continue
        tp_r, n_r = int(rl.flag.sum()), len(rl)
        fp, n0 = int(go.flag.sum()), len(go)
        fp_r, n0_r = int(ro.flag.sum()), len(ro)
        rec, rec_rest = tp / n1, tp_r / n_r
        lo, hi = wilson(tp, n1)
        dlo, dhi = newcombe(tp, n1, tp_r, n_r)
        p_rec = fisher_exact([[tp, n1 - tp], [tp_r, n_r - tp_r]])[1]
        p_fpr = fisher_exact([[fp, n0 - fp], [fp_r, n0_r - fp_r]])[1] if n0 and n0_r else np.nan
        flagged = int(gd.flag.sum())
        plo, phi = wilson(tp, flagged) if flagged else (np.nan, np.nan)
        flo, fhi = wilson(fp, n0)
        rows.append({
            "dimension": dim, "group": g, "legs": len(gd), "late": n1, "flagged": flagged,
            "recall": rec, "recall_ci_low": lo, "recall_ci_high": hi,
            "fnr": 1 - rec, "fnr_ci_low": 1 - hi, "fnr_ci_high": 1 - lo,
            "recall_other_groups": rec_rest, "overall_recall": overall_recall,
            "equal_opportunity_diff": rec - rec_rest, "eod_ci_low": dlo, "eod_ci_high": dhi,
            "fnr_gap_vs_overall": (1 - rec) - (1 - overall_recall),
            "fnr_ratio_vs_overall": (1 - rec) / (1 - overall_recall) if overall_recall < 1 else np.nan,
            "p_recall_fisher": p_rec,
            "fpr": fp / n0 if n0 else np.nan, "fpr_ci_low": flo, "fpr_ci_high": fhi, "overall_fpr": overall_fpr,
            "fpr_gap_vs_other_groups": (fp / n0 - fp_r / n0_r) if n0 and n0_r else np.nan, "p_fpr_fisher": p_fpr,
            "precision": tp / flagged if flagged else np.nan, "precision_ci_low": plo, "precision_ci_high": phi,
        })
    r = pd.DataFrame(rows)
    r["p_recall_holm"] = holm(r.p_recall_fisher)
    r["p_fpr_holm"] = holm(r.p_fpr_fisher.fillna(1))
    r["significantly_worse_recall"] = (r.p_recall_holm < ALPHA) & (r.equal_opportunity_diff < 0)
    r["significantly_better_recall"] = (r.p_recall_holm < ALPHA) & (r.equal_opportunity_diff > 0)
    r["significantly_higher_fpr"] = (r.p_fpr_holm < ALPHA) & (r.fpr_gap_vs_other_groups > 0)
    r["verdict"] = np.select(
        [r.significantly_worse_recall, r.significantly_better_recall, (r.p_recall_fisher < ALPHA) & (r.equal_opportunity_diff < 0),
         (r.p_recall_fisher < ALPHA) & (r.equal_opportunity_diff > 0)],
        ["WORSE (significant after Holm)", "better (significant after Holm)",
         "worse (unadjusted p < 0.05 only)", "better (unadjusted p < 0.05 only)"], "no significant gap")
    return r


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    o = pd.read_csv(OUT / "oof_predictions.csv")
    o["flag"] = o.cal_p >= LIKELY
    raw = pd.read_csv(ROOT / "data" / "delivery_leg_telemetry_train.csv")
    caps = raw[["leg_id"] + list(F.CAPS)].copy()
    caps["n_caps"] = sum((raw[c] == v).astype(int) for c, v in F.CAPS.items())
    for c, v in F.CAPS.items():
        caps[f"cap_{c}"] = raw[c] == v
    o = o.merge(caps[["leg_id", "n_caps"] + [f"cap_{c}" for c in F.CAPS]], on="leg_id")

    zone = []
    for view, d in (("all legs", o), ("non-extreme legs", o[~o.extreme])):
        r = audit(d, "region"); r.insert(0, "view", view); zone.append(r)
    zone = pd.concat(zone, ignore_index=True)
    zone.round(4).to_csv(OUT / "fairness_zone_metrics.csv", index=False)

    other = []
    for view, d in (("all legs", o), ("non-extreme legs", o[~o.extreme])):
        for dim in ("vehicle_class", "weather_condition", "time_of_day"):
            r = audit(d, dim); r.insert(0, "view", view); other.append(r)
    other = pd.concat(other, ignore_index=True)
    other.round(4).to_csv(OUT / "fairness_other_slices.csv", index=False)

    # diagnostics: why does a zone miss late legs?
    late = o[o.is_late == 1]
    diag = []
    for g, gd in late.groupby("region"):
        cap = gd[gd.extreme]
        row = {"region": g, "late": len(gd), "capped_share_of_late": gd.extreme.mean(),
               "recall_capped_late": cap.flag.mean() if len(cap) else np.nan, "capped_late": len(cap),
               "recall_uncapped_late": gd[~gd.extreme].flag.mean(), "uncapped_late": int((~gd.extreme).sum()),
               "single_cap_share_of_capped_late": (cap.n_caps == 1).mean() if len(cap) else np.nan,
               "mean_caps_per_capped_late": cap.n_caps.mean() if len(cap) else np.nan}
        for c in F.CAPS:
            row[f"capped_late_with_{c}"] = cap[f"cap_{c}"].mean() if len(cap) else np.nan
        diag.append(row)
    capped_late = late[late.extreme]
    diag.append({"region": "ALL", "late": len(late), "capped_share_of_late": late.extreme.mean(),
                 "recall_capped_late": capped_late.flag.mean(), "capped_late": len(capped_late),
                 "recall_uncapped_late": late[~late.extreme].flag.mean(), "uncapped_late": int((~late.extreme).sum()),
                 "single_cap_share_of_capped_late": (capped_late.n_caps == 1).mean(),
                 "mean_caps_per_capped_late": capped_late.n_caps.mean(),
                 **{f"capped_late_with_{c}": capped_late[f"cap_{c}"].mean() for c in F.CAPS}})
    # recall of single-cap vs multi-cap late legs, all zones
    for k, lab in ((1, "single-cap"), (2, "multi-cap")):
        m = (capped_late.n_caps == 1) if k == 1 else (capped_late.n_caps >= 2)
        diag.append({"region": f"ALL ({lab} late legs)", "late": int(m.sum()), "recall_capped_late": capped_late[m].flag.mean()})
    diag = pd.DataFrame(diag)
    diag.round(4).to_csv(OUT / "fairness_zone_diagnostics.csv", index=False)

    figure(zone)
    with pd.option_context("display.width", 260, "display.max_columns", 40):
        print(zone[["view", "group", "legs", "late", "recall", "recall_ci_low", "recall_ci_high", "fnr", "fnr_ratio_vs_overall",
                    "equal_opportunity_diff", "eod_ci_low", "eod_ci_high", "p_recall_fisher", "p_recall_holm", "fpr",
                    "fpr_gap_vs_other_groups", "p_fpr_holm", "precision", "verdict"]].round(3).to_string())
        print(diag.round(3).to_string())
        print(other[other.verdict != "no significant gap"][["view", "dimension", "group", "late", "recall", "fnr",
              "fnr_ratio_vs_overall", "equal_opportunity_diff", "p_recall_holm", "verdict"]].round(3).to_string())


def figure(zone):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    for ax, view in zip(axes, ["all legs", "non-extreme legs"]):
        z = zone[zone.view == view].reset_index(drop=True)
        yy = np.arange(len(z))[::-1]
        col = np.where(z.significantly_worse_recall, "#c44e52", np.where(z.significantly_better_recall, "#55a868", "#4c72b0"))
        ax.errorbar(z.fnr, yy, xerr=[z.fnr - z.fnr_ci_low, z.fnr_ci_high - z.fnr], fmt="none", ecolor="#b0b0b0", capsize=3)
        ax.scatter(z.fnr, yy, c=col, s=40, zorder=3)
        for y_, r in zip(yy, z.itertuples()):
            ax.text(r.fnr_ci_high + 0.02, y_, f"{r.late} late · FNR x{r.fnr_ratio_vs_overall:.1f}", va="center", fontsize=7.5)
        ov = 1 - z.overall_recall.iloc[0]
        ax.axvline(ov, color="k", lw=1, label=f"overall FNR {ov:.2f}")
        ax.set_yticks(yy, z.group); ax.set_xlim(0, 1.42)
        ax.set_xlabel("false-negative rate: late legs NOT alerted (Wilson 95% CI)")
        ax.set_title(f"{view.capitalize()}", fontsize=11)
        ax.scatter([], [], c="#c44e52", label="significantly worse (Holm)")
        ax.legend(fontsize=8, loc="lower right" if view == "all legs" else "lower left")
    fig.suptitle("Fairness audit by zone: who misses out on proactive late alerts ('Likely late', p >= 0.65)", fontsize=11)
    fig.tight_layout(); fig.savefig(FIG / "fairness_fnr_by_zone.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
