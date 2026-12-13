# ruff: noqa: E402, E731, B905
# Archived development prototype from the histogram-scoring audit (December 2026).
# Not part of Visift; kept as research history. See README.md here.
import warnings

warnings.filterwarnings("ignore")
import sys

sys.path.insert(0, "/tmp/claude-0/hist_audit")
import pandas as pd
from methods import score_b, score_baseline

from evaluation.real_world.confirmation_expectations import CONFIRMATION_DATASETS
from evaluation.real_world.expectations import DATASET_DIR, REAL_WORLD_DATASETS
from evaluation.real_world.holdout_expectations import HOLDOUT_DATASETS

t = pd.read_csv("/tmp/claude-0/hist_audit/real_hist.csv").reset_index(drop=True)
frames = {
    d.name: pd.read_csv(DATASET_DIR / d.filename)
    for d in (*REAL_WORLD_DATASETS, *HOLDOUT_DATASETS, *CONFIRMATION_DATASETS)
}
out = []
for i, r in t.iterrows():
    x = (
        pd.to_numeric(frames[r.dataset][r.col], errors="coerce")
        .dropna()
        .to_numpy(float)
    )
    b = score_b(x, 0)
    bl = score_baseline(x)
    out.append(
        {
            "idx": i,
            "dataset": r.dataset,
            "col": r.col,
            "cur_score": r.score,
            "b_flag": b["flag"],
            "b_mass": b["mass"],
            "b_features": b["features"],
            "base_flag": bl["flag"],
            "base_d": bl["d"],
        }
    )
pd.DataFrame(out).to_csv("/tmp/claude-0/hist_audit/real_b.csv", index=False)
print("ok")
