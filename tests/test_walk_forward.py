"""Tests for the WalkForwardSplit in scripts/walk_forward_cv.py.   Run: python -m pytest tests -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from walk_forward_cv import WalkForwardSplit  # noqa: E402


def shuffled_times(n=100, seed=0):
    t = pd.date_range("2026-01-01", periods=n, freq="h")
    return pd.Series(t).sample(frac=1, random_state=seed).reset_index(drop=True)


def test_train_always_strictly_before_test():
    t = shuffled_times()
    for tr, te in WalkForwardSplit(n_splits=4, initial_train=0.4).split(t):
        assert t.iloc[tr].max() < t.iloc[te].min()


def test_folds_expand_and_tests_are_disjoint_and_cover_the_tail():
    t = shuffled_times()
    folds = list(WalkForwardSplit(n_splits=5, initial_train=0.5).split(t))
    sizes = [len(tr) for tr, _ in folds]
    assert sizes == sorted(sizes) and sizes[0] < sizes[-1]
    tests = np.concatenate([te for _, te in folds])
    assert len(tests) == len(set(tests)) == 50                     # last 50% covered exactly once


def test_row_embargo_leaves_a_gap():
    t = shuffled_times()
    for tr, te in WalkForwardSplit(n_splits=3, initial_train=0.4, embargo=5).split(t):
        gap = (t.iloc[te].min() - t.iloc[tr].max()) / pd.Timedelta("1h")
        assert gap >= 6                                             # 5 rows removed -> 6-hour step


def test_time_embargo_leaves_a_gap():
    t = shuffled_times()
    for tr, te in WalkForwardSplit(n_splits=3, initial_train=0.4, embargo=pd.Timedelta("1D")).split(t):
        assert t.iloc[te].min() - t.iloc[tr].max() > pd.Timedelta("1D")


def test_works_with_integer_order():
    order = pd.Series([5, 1, 4, 2, 3, 9, 7, 8, 6, 10])
    for tr, te in WalkForwardSplit(n_splits=2, initial_train=0.4).split(order):
        assert order.iloc[tr].max() < order.iloc[te].min()
