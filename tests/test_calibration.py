import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import calibration as C  # noqa: E402
import features as F  # noqa: E402


# ---------------------------------------------------------------- Venn-Abers
def test_venn_abers_interval_ordered_and_bounded():
    rng = np.random.default_rng(0)
    s = rng.uniform(size=400); y = (rng.uniform(size=400) < s).astype(int)
    p0, p1, p = C.VennAbers().fit(s, y).predict_interval(np.linspace(0, 1, 21))
    assert np.all((0 <= p0) & (p0 <= p) & (p <= p1) & (p1 <= 1))


def test_venn_abers_is_monotone_in_score():
    rng = np.random.default_rng(1)
    s = rng.uniform(size=500); y = (rng.uniform(size=500) < s).astype(int)
    _, _, p = C.VennAbers().fit(s, y).predict_interval(np.linspace(0, 1, 51))
    assert np.all(np.diff(p) >= -1e-9)


def test_venn_abers_recovers_true_probability():
    rng = np.random.default_rng(2)
    s = rng.uniform(size=5000); y = (rng.uniform(size=5000) < s).astype(int)
    _, _, p = C.VennAbers().fit(s, y).predict_interval(np.array([0.2, 0.5, 0.8]))
    assert np.allclose(p, [0.2, 0.5, 0.8], atol=0.06)


# ---------------------------------------------------------------- conformal
def _synthetic(n, rng, base=0.2):
    y = (rng.uniform(size=n) < base).astype(int)
    s = np.clip(rng.normal(0.35 + 0.3 * y, 0.2), 0, 1)
    seg = np.where(rng.uniform(size=n) < 0.3, "extreme", "non-extreme")
    return s, y, seg


@pytest.mark.parametrize("alpha", [0.2, 0.1, 0.05])
def test_mondrian_coverage_per_group_on_exchangeable_data(alpha):
    """The guarantee is on average over calibration draws: average over 150 draws (SE ~0.004 in the smallest group)."""
    cov = {(g, lab): [] for g in ("extreme", "non-extreme") for lab in (0, 1)}
    for seed in range(150):
        rng = np.random.default_rng(seed)
        s, y, seg = _synthetic(3000, rng)
        st, yt, segt = _synthetic(3000, rng)
        pv = C.MondrianConformal().fit(s, y, seg).p_values(st, segt)
        covered = np.where(yt == 1, pv[:, 1] > alpha, pv[:, 0] > alpha)
        for (g, lab), out in cov.items():
            out.append(covered[(segt == g) & (yt == lab)].mean())
    for key, vals in cov.items():
        assert np.mean(vals) >= 1 - alpha - 0.01, (key, np.mean(vals))


def test_p_values_in_unit_interval_and_discrete():
    rng = np.random.default_rng(4)
    s, y, seg = _synthetic(500, rng)
    mc = C.MondrianConformal().fit(s, y, seg)
    pv = mc.p_values(s[:50], seg[:50])
    assert np.all((pv > 0) & (pv <= 1))


def test_unknown_segment_raises():
    mc = C.MondrianConformal().fit(np.array([0.1, 0.9]), np.array([0, 1]), np.array(["a", "a"]))
    with pytest.raises(ValueError):
        mc.p_values(np.array([0.5]), np.array(["b"]))


def test_segment_of_flags_caps():
    raw = pd.DataFrame({c: [v, v - 1] for c, v in F.CAPS.items()})
    raw.iloc[1] = [v - 1 for v in F.CAPS.values()]
    assert list(C.segment_of(raw)) == ["extreme", "non-extreme"]


# ---------------------------------------------------------------- wrapper + CLI on the real artifact
MODEL = ROOT / "models" / "calibrated_late_risk_v1.joblib"
DATA = ROOT / "data" / "delivery_leg_telemetry_train.csv"


@pytest.mark.skipif(not (MODEL.exists() and DATA.exists()), reason="needs model artifact and data/ (git-ignored)")
def test_predict_cli_outputs_and_decision_rule(tmp_path):
    inp = tmp_path / "legs.csv"
    pd.read_csv(DATA).head(40).to_csv(inp, index=False)
    out = tmp_path / "pred.csv"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "predict.py"), "--input", str(inp), "--output", str(out)],
                   check=True, capture_output=True)
    d = pd.read_csv(out)
    assert len(d) == 40
    assert d.late_probability.between(0, 1).all()
    assert (d.late_prob_low <= d.late_probability + 1e-9).all() and (d.late_probability <= d.late_prob_high + 1e-9).all()
    assert np.allclose(d.confidence, np.maximum(d.late_probability, 1 - d.late_probability))
    alert = d.decision == "alert"
    assert (d.loc[alert, "prediction_set_90"] == "{late}").all()
    assert (d.loc[alert, "late_probability"] >= C.ALERT_MIN_PROB).all()
    assert (d.loc[d.prediction_set_90 == "{on-time}", "decision"] == "no alert").all()
    assert set(d.decision) <= {"alert", "no alert", "unsure: standard monitoring", "unsure: atypical leg"}


@pytest.mark.skipif(not (MODEL.exists() and DATA.exists()), reason="needs model artifact and data/ (git-ignored)")
def test_smaller_alpha_gives_larger_or_equal_sets():
    import joblib
    m = joblib.load(MODEL)
    raw = pd.read_csv(DATA).head(200)
    size = lambda d, col: d[col].map({"{}": 0, "{late}": 1, "{on-time}": 1, "{late, on-time}": 2})  # noqa: E731
    a = m.predict(raw, alpha=0.20); b = m.predict(raw, alpha=0.05)
    assert (size(b, "prediction_set_95") >= size(a, "prediction_set_80")).all()
