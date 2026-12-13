"""Compare every synthetic-suite result CSV between main and the branch, ignoring timing columns."""
import sys
from pathlib import Path
import pandas as pd
A, B = Path(sys.argv[1]), Path(sys.argv[2])
dirs = ["hardened_v1_2b", "time_semantics_calibration_v1", "temporal_calibration_v3", "categorical_calibration_v1", "box_calibration_v1",
        "scatter_calibration_v1", "cross_chart_calibration_v2", "binary_rate_calibration_v1", "simpson_calibration_v1",
        "heatmap_calibration_v1", "binned_rate_calibration_v1", "rate_bar_noise_calibration_v1", "irregular_seasonality_v1",
        "irregular_seasonality_v2", "red_noise_seasonality_v1"] + sys.argv[3:]
TIMING = ("elapsed", "seconds", "runtime", "time_s", "duration")
for d in dirs:
    pa, pb = A / "evaluation/results" / d, B / "evaluation/results" / d
    if not pa.exists():
        print("missing", d); continue
    for f in sorted(pa.glob("*.csv")):
        x, y = pd.read_csv(f), pd.read_csv(pb / f.name)
        keep = [c for c in x.columns if not any(t in c.lower() for t in TIMING)]
        dropped = [c for c in x.columns if c not in keep]
        same = x[keep].equals(y[keep]) if list(x.columns) == list(y.columns) else False
        if not same:
            diff = (x[keep] != y[keep]) & ~(x[keep].isna() & y[keep].isna())
            cols = [c for c in keep if diff[c].any()]
            print(f"DIFF {d}/{f.name}: columns {cols}, rows {int(diff.any(axis=1).sum())}")
        else:
            print(f"same {d}/{f.name}" + (f" (ignoring {dropped})" if dropped else ""))
