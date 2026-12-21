"""Week 8 · Inference: score delivery legs with calibrated late risk, interval, prediction set and confidence.

    python scripts/predict.py --input data/new_legs.csv --output predictions.csv [--alpha 0.10]

Input  : CSV with the training-file columns (leg_id, region, scheduled_window_minutes, leg_distance_km,
         departure_hour, weather_condition, avg_speed_kmh, vehicle_class, stop_sequence_position,
         demand_spike_flag). Outcome columns (on_time_delivery, carrier_close_code) are ignored if present.
Output : one row per leg with
   late_probability          calibrated probability the leg is late (Venn-Abers)
   late_prob_low / _high     Venn-Abers interval [p0, p1] for that probability
   point_prediction          late if late_probability >= 0.5, else on-time
   confidence                max(p, 1 - p): calibrated probability that point_prediction is right
   p_value_late / _ontime    Mondrian conformal p-values (segment x class)
   credibility               largest p-value (low = atypical leg)
   prediction_set_<level>    conformal set at the chosen alpha, e.g. prediction_set_90
   decision                  alert / no alert / unsure: standard monitoring / unsure: atypical leg
   segment                   extreme (capped values) / non-extreme
Model  : models/calibrated_late_risk_v1.joblib (built by scripts/calibrate_model.py).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calibration  # noqa: E402,F401  (needed to unpickle the wrapper)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models" / "calibrated_late_risk_v1.joblib"
DROP = ["on_time_delivery", "carrier_close_code"]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--model", default=DEFAULT_MODEL, type=Path)
    ap.add_argument("--alpha", type=float, default=None, help="miscoverage level, default 0.10 (90%% sets)")
    a = ap.parse_args(argv)
    if a.alpha is not None and not 0 < a.alpha < 1:
        ap.error("--alpha must be between 0 and 1")
    raw = pd.read_csv(a.input)
    raw = raw.drop(columns=[c for c in DROP if c in raw.columns])     # outcomes are never model inputs
    model = joblib.load(a.model)
    out = model.predict(raw, alpha=a.alpha)
    out.to_csv(a.output, index=False)
    print(f"scored {len(out)} legs -> {a.output}")
    print(out.decision.value_counts().to_string())


if __name__ == "__main__":
    main()
