"""
Near-duplicate twins with far-out values: criteria 1 and 2 of
evaluation/near_duplicate_anomaly_preregistration.md.

    python -m evaluation.near_duplicate_anomaly_calibration

Synthetic twin pairs: a from Normal, log-normal or uniform; b = f(a) + noise
with f linear, exponential or a cube root (as width to carat), noise Normal
or Student-t(3), scaled so the pair passes Spearman >= 0.97 (pairs that fail
are discarded and counted). Amendment 1: new seeds, tag 4211 (the
original rule's run used 4210; its results stay in near_duplicate_anomaly_v1).

1. Null: nothing planted. The twin (b) is unfolded, i.e. far_out_rows(b, a)
   >= 1, in at most 5% of pairs per cell (500 seeds).
2. Detection: k = 1, 5 or 20 rows of b replaced by an impossible value (0 for
   a positive column, or 8 x its maximum). The twin is unfolded in at least
   95% of pairs per cell (200 seeds).

Writes evaluation/results/near_duplicate_anomaly_v2/{null,detection}.csv.
"""

import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from visift.redundancy import SPEARMAN_NEAR_DUPLICATE, far_out_rows

OUT = Path(__file__).resolve().parent / "results" / "near_duplicate_anomaly_v2"
TAG = 4211  # amendment 1; v1 (the original rule) used 4210
SIZES = (200, 1000, 10000)
SOURCES = ("normal", "lognormal", "uniform")
LINKS = ("linear", "exp", "cube_root")
NOISES = ("normal", "t3")
NULL_SEEDS = range(500)
DETECTION_SEEDS = range(200)
PLANTED = (1, 5, 20)
KINDS = ("zero", "huge")


def _source(rng: np.random.Generator, kind: str, n: int) -> np.ndarray:
    if kind == "normal":
        return rng.normal(10, 2, n)
    if kind == "lognormal":
        return rng.lognormal(0, 0.5, n)
    return rng.uniform(1, 5, n)


def _twin(rng: np.random.Generator, a: np.ndarray, link: str, noise: str) -> np.ndarray:
    if link == "linear":
        b = 3 * a + 1
    elif link == "exp":
        b = np.exp((a - a.mean()) / a.std())
    else:
        b = 6 * np.cbrt(a)
    scale = 0.03 * np.std(b)
    e = rng.normal(0, 1, len(a)) if noise == "normal" else rng.standard_t(3, len(a))
    b = b + scale * e
    # Keep the column positive so "0" is impossible, as for a width.
    return b - b.min() + 0.5 * np.std(b)


def _pair(seed_parts: list[int], n: int, source: str, link: str, noise: str):
    rng = np.random.default_rng([*seed_parts, TAG])
    a = _source(rng, source, n)
    b = _twin(rng, a, link, noise)
    rho = pd.Series(a).rank().corr(pd.Series(b).rank())
    return rng, a, b, rho


def null_grid() -> pd.DataFrame:
    rows = []
    for n, source, link, noise in itertools.product(SIZES, SOURCES, LINKS, NOISES):
        unfolded = kept = discarded = 0
        for seed in NULL_SEEDS:
            _, a, b, rho = _pair(
                [seed, n, SOURCES.index(source), LINKS.index(link), 1],
                n,
                source,
                link,
                noise,
            )
            if abs(rho) < SPEARMAN_NEAR_DUPLICATE:
                discarded += 1
                continue
            kept += 1
            df = pd.DataFrame({"a": a, "b": b})
            unfolded += far_out_rows(df, "b", "a") >= 1
        rows.append(
            {
                "n": n,
                "source": source,
                "link": link,
                "noise": noise,
                "pairs": kept,
                "discarded": discarded,
                "unfolded_share": unfolded / kept if kept else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def detection_grid() -> pd.DataFrame:
    rows = []
    for n, source, link, k, kind in itertools.product(
        SIZES, SOURCES, LINKS, PLANTED, KINDS
    ):
        unfolded = kept = 0
        for seed in DETECTION_SEEDS:
            rng, a, b, rho = _pair(
                [seed, n, SOURCES.index(source), LINKS.index(link), 2],
                n,
                source,
                link,
                "normal",
            )
            if abs(rho) < SPEARMAN_NEAR_DUPLICATE:
                continue
            rows_hit = rng.choice(n, size=k, replace=False)
            b = b.copy()
            b[rows_hit] = 0.0 if kind == "zero" else 8 * b.max()
            kept += 1
            df = pd.DataFrame({"a": a, "b": b})
            unfolded += far_out_rows(df, "b", "a") >= 1
        rows.append(
            {
                "n": n,
                "source": source,
                "link": link,
                "planted": k,
                "kind": kind,
                "pairs": kept,
                "unfolded_share": unfolded / kept if kept else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    null = null_grid()
    null.to_csv(OUT / "null.csv", index=False)
    worst = null["unfolded_share"].max()
    print(null.to_string(index=False))
    print(
        f"\nCriterion 1 (unfolded <= 5% per cell, nothing planted): "
        f"{'PASS' if worst <= 0.05 else 'FAIL'} (worst cell {worst:.1%}; "
        f"{int(null['discarded'].sum())} pairs discarded for Spearman < 0.97)"
    )

    detection = detection_grid()
    detection.to_csv(OUT / "detection.csv", index=False)
    weakest = detection["unfolded_share"].min()
    print()
    print(detection.to_string(index=False))
    print(
        f"\nCriterion 2 (unfolded >= 95% per cell, values planted): "
        f"{'PASS' if weakest >= 0.95 else 'FAIL'} (weakest cell {weakest:.1%})"
    )


if __name__ == "__main__":
    main()
