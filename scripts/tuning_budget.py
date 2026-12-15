"""Week 7 · Benchmark for the tuning plan: fit cost per trial and the CV noise floor.

    python scripts/tuning_budget.py          (~2 min)

1. Fit time of the selected model (HGB, reduced features v1.1.0) across the corners of the planned
   search space (slow = small learning rate + deep trees; fast = large learning rate + shallow trees),
   on the two data sets the tuning will use: train split, all legs (1,800) and train split, non-extreme legs.
2. Noise floor: the baseline config scored with 5-fold CV under 10 different shuffles. The spread
   (std across shuffles) is the smallest improvement a tuned config must beat to count as real.
Uses the train split only. Validation is kept for one confirmation run; the test split stays sealed.

Output: docs/week7/tuning_budget_benchmark.csv, docs/week7/tuning_noise_floor.csv
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import retrain_weather as R  # noqa: E402

warnings.filterwarnings("ignore")
OUT = R.T.OUT.parent / "week7"
CORNERS = {
    "baseline (lr 0.03, depth 5)":        dict(learning_rate=0.03, max_depth=5, max_leaf_nodes=31, min_samples_leaf=20),
    "slow corner (lr 0.01, depth 8)":     dict(learning_rate=0.01, max_depth=8, max_leaf_nodes=63, min_samples_leaf=5),
    "fast corner (lr 0.3, depth 2)":      dict(learning_rate=0.3, max_depth=2, max_leaf_nodes=7, min_samples_leaf=100),
    "mid (lr 0.1, depth 4)":              dict(learning_rate=0.1, max_depth=4, max_leaf_nodes=15, min_samples_leaf=20),
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    X, y, extreme, split, _ = R.load()
    tr = split == "train"
    data = {"train, all legs": (X[tr], y[tr]), "train, non-extreme legs": (X[tr & ~extreme], y[tr & ~extreme])}
    cols = R.BASE
    rows = []
    for dname, (Xs, ys) in data.items():
        for cname, params in CORNERS.items():
            times, iters = [], []
            for rep in range(5):
                pipe = R.pipeline(cols)
                pipe.set_params(**{f"clf__{k}": v for k, v in params.items()}, clf__max_iter=1000)
                s = time.perf_counter(); pipe.fit(Xs[cols], ys); times.append(time.perf_counter() - s)
                iters.append(pipe[-1].n_iter_)
            rows.append({"data": dname, "rows": len(Xs), "late": int(ys.sum()), "config": cname,
                         "fit_seconds_median": np.median(times), "fit_seconds_max": np.max(times),
                         "boosting_iterations": int(np.median(iters))})
    bench = pd.DataFrame(rows)
    bench.round(3).to_csv(OUT / "tuning_budget_benchmark.csv", index=False)

    noise = []
    for dname, (Xs, ys) in data.items():
        for seed in range(10):
            sc = cross_val_score(R.pipeline(cols), Xs[cols], ys, scoring="average_precision",
                                 cv=StratifiedKFold(5, shuffle=True, random_state=seed))
            noise.append({"data": dname, "cv_seed": seed, "cv_pr_auc": sc.mean()})
    noise = pd.DataFrame(noise)
    noise.round(4).to_csv(OUT / "tuning_noise_floor.csv", index=False)
    print(bench.round(3).to_string())
    print(noise.groupby("data").cv_pr_auc.agg(["mean", "std", "min", "max"]).round(4))


if __name__ == "__main__":
    main()
