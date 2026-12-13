# ruff: noqa: E402, E731, B905
# Archived development prototype from the histogram-scoring audit (December 2026).
# Not part of Visift; kept as research history. See README.md here.
import warnings

warnings.filterwarnings("ignore")
import sys

sys.path.insert(0, "/tmp/claude-0/hist_audit")
import pandas as pd
from method_r import score_r, stability

from evaluation.real_world.confirmation_expectations import CONFIRMATION_DATASETS
from evaluation.real_world.expectations import DATASET_DIR, REAL_WORLD_DATASETS
from evaluation.real_world.holdout_expectations import HOLDOUT_DATASETS

j = pd.read_csv("/tmp/claude-0/hist_audit/real_joined.csv")
frames = {
    d.name: pd.read_csv(DATASET_DIR / d.filename)
    for d in (*REAL_WORLD_DATASETS, *HOLDOUT_DATASETS, *CONFIRMATION_DATASETS)
}
rf, rm, rfe, rst = [], [], [], []
for r in j.itertuples():
    x = (
        pd.to_numeric(frames[r.dataset][r.col], errors="coerce")
        .dropna()
        .to_numpy(float)
    )
    s = score_r(x)
    rf.append(s["flag"])
    rm.append(s["mass"])
    rfe.append(s["features"])
    rst.append(stability(x))
j["r_flag"], j["r_mass"], j["r_features"], j["r_stable"] = rf, rm, rfe, rst
j.to_csv("/tmp/claude-0/hist_audit/real_r.csv", index=False)
print("ok")
