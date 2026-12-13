# ruff: noqa: E402, E731, B905
# Archived development prototype from the histogram-scoring audit (December 2026).
# Not part of Visift; kept as research history. See README.md here.
import warnings

warnings.filterwarnings("ignore")
import sys

import numpy as np
import pandas as pd

from evaluation.real_world.confirmation_expectations import CONFIRMATION_DATASETS
from evaluation.real_world.expectations import DATASET_DIR, REAL_WORLD_DATASETS
from evaluation.real_world.holdout_expectations import HOLDOUT_DATASETS
from visift.profiler import profile_dataset
from visift.scoring.histogram import score_histogram

sys.path.insert(0, "/tmp/claude-0/hist_audit")
from sweep import hist  # noqa (re-runs sweep? no: guarded below)

rows = []
for d in (*REAL_WORLD_DATASETS, *HOLDOUT_DATASETS, *CONFIRMATION_DATASETS):
    df = pd.read_csv(DATASET_DIR / d.filename)
    p = profile_dataset(df)
    for cp in p["column_profiles"]:
        if cp["semantic_type"] not in ("numeric_continuous", "numeric_discrete"):
            continue
        c = cp["name"]
        r = score_histogram(df, {"chart": "histogram", "x": c}, p)
        s = r["statistics"]
        x = pd.to_numeric(df[c], errors="coerce").dropna()
        mode_share = x.value_counts(normalize=True).iloc[0] if len(x) else np.nan
        drv = max(
            (
                ("asym", s["shape_score"]),
                ("outlier", s["outlier_score"]),
                ("multi", s["multimodality_score"]),
            ),
            key=lambda t: t[1],
        )
        rows.append(
            (
                d.name,
                c,
                r["score"],
                r["components"]["signal"],
                drv[0] if drv[1] > 0 else "none",
                round(mode_share, 3),
                len(x),
                x.nunique(),
            )
        )
t = pd.DataFrame(
    rows,
    columns=[
        "dataset",
        "col",
        "score",
        "signal",
        "driver",
        "mode_share",
        "n",
        "unique",
    ],
)
print(
    len(t),
    "numeric histograms; median score",
    t.score.median(),
    "; share >=50:",
    round((t.score >= 50).mean(), 2),
    "; >=65:",
    round((t.score >= 65).mean(), 2),
)
print("driver counts:", t.driver.value_counts().to_dict())
print("signal==0 count:", (t.signal == 0).sum())
print(t[t.signal == 0].to_string())
print(
    t[
        t.col.isin(
            [
                "precip",
                "rownames",
                "Unnamed: 0",
                "hour",
                "visib",
                "wind_dir",
                "year",
                "month",
                "day",
            ]
        )
    ].to_string()
)
t.to_csv("/tmp/claude-0/hist_audit/real_hist.csv", index=False)
# point-mass cliff
rng = np.random.default_rng(3)
print(
    "point-mass share -> score (n=5000):",
    {
        f: hist(np.where(rng.random(5000) < f, 0, rng.exponential(1, 5000)))[0]
        for f in (0.5, 0.8, 0.85, 0.88, 0.9, 0.92, 0.95, 0.98)
    },
)
