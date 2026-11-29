"""
Heatmap calibration: false positives on independent category columns and
detection of planted associations.

    python -m evaluation.heatmap_calibration

Criteria 1 and 2 of evaluation/heatmap_preregistration.md:

1. Independent columns, shapes 2 x 2, 3 x 4 and 5 x 8, even and skewed
   margins (one category holds 60% of rows), n = 100, 300, 1,000 and
   5,000, 500 seeds per cell: score >= 50 in at most 1% of every cell and
   never >= 65.
2. Planted associations with population Cramér's V of 0.3 and 0.5, even
   margins, n = 300, 1,000 and 5,000, 100 seeds per cell: median score
   >= 65 at V = 0.5 in every cell, and >= 50 at V = 0.3 for n >= 1,000.

Outputs evaluation/results/heatmap_calibration_v1/{null,detection}.csv.
"""

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from visift.scoring.heatmap import score_heatmap
from visift.types import DatasetProfile

OUT = Path(__file__).resolve().parent / "results" / "heatmap_calibration_v1"

SHAPES = ((2, 2), (3, 4), (5, 8))
NULL_SIZES = (100, 300, 1000, 5000)
DETECTION_SIZES = (300, 1000, 5000)
NULL_SEEDS = range(500)
DETECTION_SEEDS = range(100)
CANDIDATE = {"chart": "heatmap", "x": "a", "y": "b"}
PROFILE: DatasetProfile = {  # type: ignore[typeddict-item]
    "rows": 0,
    "columns": 2,
    "column_profiles": [
        {"name": "a", "semantic_type": "categorical"},
        {"name": "b", "semantic_type": "categorical"},
    ],
}


def margins(categories: int, skewed: bool) -> np.ndarray:
    if not skewed:
        return np.full(categories, 1 / categories)
    rest = 0.4 / (categories - 1)
    return np.array([0.6] + [rest] * (categories - 1))


def score(a: np.ndarray, b: np.ndarray) -> float:
    frame = pd.DataFrame({"a": [f"a{v}" for v in a], "b": [f"b{v}" for v in b]})
    return float(score_heatmap(frame, CANDIDATE, PROFILE)["score"])  # type: ignore[arg-type]


def population_v(weight: float, rows: int, columns: int) -> float:
    """Cramér's V of: a uniform; b = a with probability weight, else uniform."""

    table = np.full((rows, columns), (1 - weight) / (rows * columns))
    for category in range(rows):
        table[category, category] += weight / rows
    expected = np.outer(table.sum(axis=1), table.sum(axis=0))
    used = expected > 0
    phi_squared = float(((table - expected)[used] ** 2 / expected[used]).sum())
    return float(np.sqrt(phi_squared / (min(rows, columns) - 1)))


def mixture_weight(target_v: float, rows: int, columns: int) -> float:
    return float(brentq(lambda w: population_v(w, rows, columns) - target_v, 0, 0.999))


def null_grid() -> pd.DataFrame:
    rows = []
    for (r, c), skewed, n in itertools.product(SHAPES, (False, True), NULL_SIZES):
        scores = []
        for seed in NULL_SEEDS:
            rng = np.random.default_rng([seed, r, c, n, int(skewed), 31])
            a = rng.choice(r, n, p=margins(r, skewed))
            b = rng.choice(c, n, p=margins(c, skewed))
            scores.append(score(a, b))
        s = np.array(scores)
        rows.append(
            {
                "shape": f"{r}x{c}",
                "margins": "skewed" if skewed else "even",
                "n": n,
                "seeds": len(s),
                "share_ge_50": float((s >= 50).mean()),
                "share_ge_65": float((s >= 65).mean()),
                "p95": float(np.percentile(s, 95)),
                "max": float(s.max()),
            }
        )
    return pd.DataFrame(rows)


def detection_grid() -> pd.DataFrame:
    rows = []
    for (r, c), target_v, n in itertools.product(SHAPES, (0.3, 0.5), DETECTION_SIZES):
        weight = mixture_weight(target_v, r, c)
        scores = []
        for seed in DETECTION_SEEDS:
            rng = np.random.default_rng([seed, r, c, n, int(target_v * 10), 37])
            a = rng.integers(0, r, n)
            follows = rng.random(n) < weight
            b = np.where(follows, a, rng.integers(0, c, n))
            scores.append(score(a, b))
        s = np.array(scores)
        rows.append(
            {
                "shape": f"{r}x{c}",
                "population_v": target_v,
                "mixture_weight": round(weight, 4),
                "n": n,
                "seeds": len(s),
                "median": float(np.median(s)),
                "share_ge_50": float((s >= 50).mean()),
                "share_ge_65": float((s >= 65).mean()),
            }
        )
    return pd.DataFrame(rows)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    passed = True

    null = null_grid()
    null.to_csv(OUT / "null.csv", index=False)
    print("1. Independent columns (need <= 1% scoring >= 50 per cell, none >= 65)")
    print(null.to_string(index=False))
    ok = bool((null["share_ge_50"] <= 0.01).all() and (null["share_ge_65"] == 0).all())
    passed &= ok
    print(f"   {'PASS' if ok else 'FAIL'}\n")

    detection = detection_grid()
    detection.to_csv(OUT / "detection.csv", index=False)
    print("2. Planted associations (median >= 65 at V=0.5; >= 50 at V=0.3, n >= 1,000)")
    print(detection.to_string(index=False))
    strong = detection[detection["population_v"] == 0.5]
    moderate = detection[(detection["population_v"] == 0.3) & (detection["n"] >= 1000)]
    ok = bool((strong["median"] >= 65).all() and (moderate["median"] >= 50).all())
    passed &= ok
    print(f"   {'PASS' if ok else 'FAIL'}")

    print("ALL PASS" if passed else "FAILED")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
