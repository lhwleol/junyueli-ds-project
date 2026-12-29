import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import fairness_audit as FA  # noqa: E402


def test_wilson_known_values():
    lo, hi = FA.wilson(7, 19)                      # Mountain recall
    assert lo == pytest.approx(0.191, abs=0.002) and hi == pytest.approx(0.590, abs=0.002)
    assert FA.wilson(0, 17)[0] == 0.0 and FA.wilson(17, 17)[1] == 1.0


def test_newcombe_contains_point_and_is_ordered():
    lo, hi = FA.newcombe(7, 19, 293, 396)
    d = 7 / 19 - 293 / 396
    assert lo < d < hi and -1 <= lo and hi <= 1


def test_holm_matches_definition():
    adj = FA.holm([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06])


def test_audit_flags_only_the_worse_group():
    rng = np.random.default_rng(0)
    rows = []
    for g, rec in (("A", 0.8), ("B", 0.8), ("C", 0.2)):
        for _ in range(200):
            late = rng.random() < 0.5
            rows.append({"zone": g, "is_late": int(late), "flag": bool(late and rng.random() < rec)})
    r = FA.audit(pd.DataFrame(rows), "zone").set_index("group")
    assert r.loc["C", "significantly_worse_recall"]
    assert not r.loc["A", "significantly_worse_recall"] and not r.loc["B", "significantly_worse_recall"]
    assert r.loc["C", "fnr"] == pytest.approx(1 - r.loc["C", "recall"])
