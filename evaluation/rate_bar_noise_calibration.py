"""
How often outcome-rate bars score well on pure noise.

    python -m evaluation.rate_bar_noise_calibration

A measurement of the binary-rate scorer as it is, not a gate: a category
column independent of a yes/no outcome, with 2, 3, 5 and 8 equally likely
groups, outcome rates of 10%, 30% and 50%, and n = 100, 300, 1,000 and
5,000, 500 seeds per cell. It reports the share scoring >= 50 ("Moderate")
and >= 65 ("Strong") in each cell, the bar the box-plot gates and the
heatmap pre-registration hold themselves to (at most 1% and never).

The grid is the one the binned-rate pre-registration (#21) used, so its
false-positive result can be compared with the scorer it builds on. A
first look used 200 other seeds per cell; the seeds here were not used
before this script was committed.

Outputs evaluation/results/rate_bar_noise_calibration_v1/null.csv.
"""

import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from visift.scoring.bar import score_bar_chart
from visift.types import DatasetProfile

OUT = Path(__file__).resolve().parent / "results" / "rate_bar_noise_calibration_v1"

GROUPS = (2, 3, 5, 8)
RATES = (0.1, 0.3, 0.5)
SIZES = (100, 300, 1000, 5000)
SEEDS = range(500)
CANDIDATE = {"chart": "bar", "x": "segment", "y": "outcome", "aggregation": "mean"}
PROFILE: DatasetProfile = {  # type: ignore[typeddict-item]
    "rows": 0,
    "columns": 2,
    "column_profiles": [
        {"name": "segment", "semantic_type": "categorical"},
        {"name": "outcome", "semantic_type": "boolean"},
    ],
}


def score(segment: np.ndarray, outcome: np.ndarray) -> float:
    frame = pd.DataFrame(
        {
            "segment": [f"g{value}" for value in segment],
            "outcome": np.where(outcome, "yes", "no"),
        }
    )
    return float(score_bar_chart(frame, CANDIDATE, PROFILE)["score"])  # type: ignore[arg-type]


def null_grid() -> pd.DataFrame:
    rows = []
    for groups, rate, n in itertools.product(GROUPS, RATES, SIZES):
        scores = []
        for seed in SEEDS:
            rng = np.random.default_rng([seed, groups, int(rate * 100), n, 2029])
            segment = rng.integers(0, groups, n)
            outcome = rng.random(n) < rate
            scores.append(score(segment, outcome))
        s = np.array(scores)
        rows.append(
            {
                "groups": groups,
                "outcome_rate": rate,
                "n": n,
                "seeds": len(s),
                "share_ge_50": float((s >= 50).mean()),
                "share_ge_65": float((s >= 65).mean()),
                "p99": float(np.percentile(s, 99)),
                "max": float(s.max()),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    null = null_grid()
    null.to_csv(OUT / "null.csv", index=False)

    table = null.pivot_table(
        index=["groups", "outcome_rate"], columns="n", values="share_ge_50"
    )
    print("Share of pure-noise rate bars scoring >= 50 (500 seeds per cell)")
    print((table * 100).round(1).to_string())
    print()

    over = null[null["share_ge_50"] > 0.01]
    strong = null[null["share_ge_65"] > 0]
    print(f"Cells above 1% scoring >= 50: {len(over)} of {len(null)}")
    print(f"Cells with any score >= 65: {len(strong)} of {len(null)}")
    print(f"Highest score: {null['max'].max():.2f}")


if __name__ == "__main__":
    main()
