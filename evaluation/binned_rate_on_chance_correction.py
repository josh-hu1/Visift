"""
Binned-rate bars (#21) scored by the chance-corrected binary-rate scorer
(#37): #21's noise and power grids, unchanged except for the seeds.

    python -m evaluation.binned_rate_on_chance_correction

Plan, committed before running: evaluation/binned_rate_on_chance_correction.md.
Fresh seeds (tags 2032 noise, 2033 power) are the verdict; #21's original
seeds are run as a like-for-like comparison with its table.

Outputs evaluation/results/binned_rate_on_chance_correction_v1/*.csv.
"""

import itertools
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.binned_rate_calibration import _score

OUT = (
    Path(__file__).resolve().parent / "results" / "binned_rate_on_chance_correction_v1"
)

Seeder = Callable[[int], np.random.Generator]

FRESH_NULL: Seeder = lambda seed: np.random.default_rng([seed, 2032])  # noqa: E731
FRESH_POWER: Seeder = lambda seed: np.random.default_rng([seed, 2033])  # noqa: E731
ORIGINAL_NULL: Seeder = lambda seed: np.random.default_rng(seed)  # noqa: E731
ORIGINAL_POWER: Seeder = lambda seed: np.random.default_rng(10_000 + seed)  # noqa: E731


def null_grid(rng_for: Seeder, seeds: int = 500) -> pd.DataFrame:
    """#21's criterion 1 grid (evaluation/binned_rate_calibration.null_grid)."""

    rows = []
    for base, n in itertools.product((0.10, 0.30, 0.50), (100, 300, 1000, 5000)):
        scores = []
        for seed in range(seeds):
            rng = rng_for(seed)
            x = rng.normal(40, 10, n).round(1)
            y = rng.random(n) < base
            scores.append(_score(x, y))
        s = np.array(scores)
        rows.append(
            {
                "base_rate": base,
                "n": n,
                "seeds": seeds,
                "share_ge_50": float((s >= 50).mean()),
                "share_ge_65": float((s >= 65).mean()),
                "max": float(s.max()),
                "p95": float(np.percentile(s, 95)),
            }
        )
    return pd.DataFrame(rows)


def power_grid(rng_for: Seeder, seeds: int = 100) -> pd.DataFrame:
    """#21's criterion 2 grid (evaluation/binned_rate_calibration.power_grid)."""

    shapes = {"u_shape": lambda x: (2 * x - 1) ** 2, "linear": lambda x: x}
    rows = []
    for (shape, f), lift, n in itertools.product(
        shapes.items(), (0.10, 0.20, 0.30), (300, 1000, 5000)
    ):
        scores = []
        for seed in range(seeds):
            rng = rng_for(seed)
            x = rng.random(n)
            y = rng.random(n) < 0.10 + lift * f(x)
            scores.append(_score((x * 100).round(2), y))
        s = np.array(scores)
        rows.append(
            {
                "shape": shape,
                "lift": lift,
                "n": n,
                "seeds": seeds,
                "share_ge_50": float((s >= 50).mean()),
                "median": float(np.median(s)),
            }
        )
    return pd.DataFrame(rows)


def _verdict(null: pd.DataFrame) -> str:
    passed = (null["share_ge_50"] <= 0.01).all() and (null["share_ge_65"] == 0).all()
    return "PASS" if passed else "FAIL"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for label, rng_for in (("fresh", FRESH_NULL), ("original", ORIGINAL_NULL)):
        null = null_grid(rng_for)
        null.to_csv(OUT / f"null_{label}_seeds.csv", index=False)
        print(f"Null, {label} seeds:")
        print(null.to_string(index=False))
        print(f"Criterion 1 ({label} seeds): {_verdict(null)}\n", flush=True)

    for label, rng_for in (("fresh", FRESH_POWER), ("original", ORIGINAL_POWER)):
        power = power_grid(rng_for)
        power.to_csv(OUT / f"power_{label}_seeds.csv", index=False)
        print(f"Power, {label} seeds (share scoring >= 50):")
        print(power.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
