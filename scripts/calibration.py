"""Week 8 · Calibrated late-risk model: probabilities, intervals, prediction sets and confidence scores.

Wraps the selected gradient-boosting model (fitted, unchanged) with two post-processing layers:

1. Venn-Abers calibration (Vovk & Petej, 2014) = isotonic regression fitted twice per leg, once with the leg
   added as on-time (-> p0) and once as late (-> p1). [p0, p1] is a probability INTERVAL; the merged value
   p = p1 / (1 - p0 + p1) is the calibrated late probability.
2. Mondrian split-conformal p-values, one calibration group per (segment, true class), with
   segment = capped ("extreme") vs non-extreme leg. For a candidate label y the nonconformity is
   a(x, y) = 1 - score(y | x) on the base model's score, and
        p_value(y) = (#{calibration a >= a(x, y) in the group of (segment(x), y)} + 1) / (n_group + 1).
   Prediction set at level alpha = {y : p_value(y) > alpha}; under exchangeability it contains the true label
   with probability >= 1 - alpha within EACH (segment, class) group.
   Credibility = largest p-value (low = the leg looks unlike calibration legs of either class).

Confidence score = max(p, 1 - p) with p the Venn-Abers late probability: the calibrated probability that the
point prediction (late if p >= 0.5, else on-time) is correct. NOT the conformal "1 - second p-value": with
class-conditional p-values and a 5% late rate that quantity behaves like a likelihood ratio, not a probability
of being right (validated week 8: legs with that "confidence" >= 0.95 were right 10% of the time).

Decision rule (alpha = 0.10 by default; ALERT_MIN_PROB = the project's 0.50 precision floor from week 1):
   {late} and late_probability >= 0.50  -> "alert"
   {on-time}                            -> "no alert"
   {late, on-time}, or {late} with p < 0.50
                                        -> "unsure: standard monitoring"  (the model cannot tell)
   {}                                   -> "unsure: atypical leg"         (unlike calibration legs of both classes)
The probability condition was added after validation (week 8): in a segment with no skill, the conformal set
excludes ~alpha of on-time legs by chance, and alerting on those would give base-rate precision (5%).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

import features as F

LABELS = ("on-time", "late")
ALERT_MIN_PROB = 0.50


def segment_of(raw: pd.DataFrame) -> np.ndarray:
    """'extreme' if any column sits at its documented cap value, else 'non-extreme'."""
    hit = np.zeros(len(raw), bool)
    for col, cap in F.CAPS.items():
        hit |= (raw[col] == cap).to_numpy()
    return np.where(hit, "extreme", "non-extreme")


class VennAbers:
    """Inductive Venn-Abers predictor on a 1-d score."""

    def fit(self, scores, y):
        self.s_ = np.asarray(scores, float)
        self.y_ = np.asarray(y, int)
        return self

    def predict_interval(self, scores):
        scores = np.asarray(scores, float)
        p0, p1 = np.empty(len(scores)), np.empty(len(scores))
        for i, s in enumerate(scores):
            xs = np.r_[self.s_, s]
            for lab, out in ((0, p0), (1, p1)):
                ir = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
                ir.fit(xs, np.r_[self.y_, lab])
                out[i] = ir.predict([s])[0]
        merged = p1 / (1.0 - p0 + p1)
        return p0, p1, merged


class MondrianConformal:
    """Split-conformal p-values with one calibration group per (segment, class)."""

    def fit(self, scores, y, segments):
        scores, y, segments = np.asarray(scores, float), np.asarray(y, int), np.asarray(segments)
        self.groups_ = {}
        for seg in np.unique(segments):
            for lab in (0, 1):
                m = (segments == seg) & (y == lab)
                a = 1.0 - scores[m] if lab == 1 else scores[m]          # nonconformity of the TRUE label
                self.groups_[(seg, lab)] = np.sort(a)
        return self

    def p_values(self, scores, segments):
        scores, segments = np.asarray(scores, float), np.asarray(segments)
        pv = np.empty((len(scores), 2))
        for lab in (0, 1):
            a = 1.0 - scores if lab == 1 else scores
            for seg in np.unique(segments):
                cal = self.groups_.get((seg, lab))
                if cal is None or len(cal) == 0:
                    raise ValueError(f"no calibration legs for segment={seg!r}, label={lab}")
                m = segments == seg
                n_ge = len(cal) - np.searchsorted(cal, a[m], side="left")      # #{cal >= a}
                pv[m, lab] = (n_ge + 1) / (len(cal) + 1)
        return pv

    def group_sizes(self):
        return {f"{s}|{LABELS[l]}": len(v) for (s, l), v in self.groups_.items()}


@dataclass
class CalibratedLateRiskModel:
    """Base model + Venn-Abers + Mondrian conformal. Input: raw leg rows (training-file columns)."""
    base_model: object
    feature_columns: list
    alpha: float = 0.10
    venn_abers: VennAbers = field(default_factory=VennAbers)
    conformal: MondrianConformal = field(default_factory=MondrianConformal)
    version: str = "calibrated_late_risk v1.0 (week 8)"

    def fit_calibration(self, cal_scores, cal_y, cal_segments):
        self.venn_abers.fit(cal_scores, cal_y)
        self.conformal.fit(cal_scores, cal_y, cal_segments)
        return self

    def base_scores(self, raw: pd.DataFrame) -> np.ndarray:
        feats = F.build_features(raw)
        return self.base_model.predict_proba(feats[self.feature_columns])[:, 1]

    def predict(self, raw: pd.DataFrame, alpha: float | None = None) -> pd.DataFrame:
        alpha = self.alpha if alpha is None else alpha
        s = self.base_scores(raw)
        seg = segment_of(raw)
        p0, p1, p = self.venn_abers.predict_interval(s)
        pv = self.conformal.p_values(s, seg)
        in_set = pv > alpha
        sets = np.select([in_set[:, 1] & ~in_set[:, 0], in_set[:, 0] & ~in_set[:, 1], in_set.all(1)],
                         ["{late}", "{on-time}", "{late, on-time}"], "{}")
        decision = pd.Series(sets).map({"{late}": "alert", "{on-time}": "no alert",
                                        "{late, on-time}": "unsure: standard monitoring",
                                        "{}": "unsure: atypical leg"}).to_numpy()
        decision = np.where((decision == "alert") & (p < ALERT_MIN_PROB), "unsure: standard monitoring", decision)
        order = np.sort(pv, axis=1)
        out = pd.DataFrame({
            "leg_id": raw["leg_id"].to_numpy() if "leg_id" in raw else np.arange(len(raw)),
            "segment": seg,
            "late_probability": p, "late_prob_low": p0, "late_prob_high": p1,
            "p_value_late": pv[:, 1], "p_value_ontime": pv[:, 0],
            "point_prediction": np.where(p >= 0.5, "late", "on-time"),
            "confidence": np.maximum(p, 1.0 - p), "credibility": order[:, 1],
            f"prediction_set_{int(round((1 - alpha) * 100))}": sets,
            "decision": decision, "base_score": s,
        })
        return out
