"""
Twin distribution check: does a near-duplicate column's own distribution
reach the ranking?

    python -m evaluation.twin_distribution_check --label before   # on main
    python -m evaluation.twin_distribution_check --label after    # with the fix

Criteria 1 to 3 of evaluation/twin_distribution_preregistration.md. Each
table has a base column ``base``, a rank twin ``twin`` (a monotone function
of ``base`` with 1% multiplicative noise), an outcome ``outcome`` that
depends on ``base``, three independent numeric columns and one category
column. In the contaminated conditions a few rows of ``twin`` only get
impossible values: zeros, or values 5 to 10 times its largest value.

Grid: n = 300, 2,000 and 20,000; base lognormal, gamma or normal; twin
linear, cube root or log of the base; contamination none, zeros, extremes
or both; 4 seeds per cell (432 tables). Seeds start at 20261212 and were
never used before this check.

Outputs evaluation/results/twin_distribution_check_v1/<label>/tables.csv
and summary.csv.
"""

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from visift.pipeline import analyze

OUT = Path(__file__).resolve().parent / "results" / "twin_distribution_check_v1"

SIZES = (300, 2000, 20000)
BASES = ("lognormal", "gamma", "normal")
TRANSFORMS = ("linear", "cube_root", "log")
CONTAMINATION = ("none", "zeros", "extremes", "both")
SEEDS = range(4)
SEED_OFFSET = 20261212


def base_values(kind: str, n: int, rng: np.random.Generator) -> np.ndarray:
    if kind == "lognormal":
        return rng.lognormal(0.0, 0.5, n)
    if kind == "gamma":
        return rng.gamma(2.0, 1.0, n) + 0.1
    return np.clip(rng.normal(50.0, 10.0, n), 1.0, None)


def twin_values(base: np.ndarray, kind: str, rng: np.random.Generator) -> np.ndarray:
    if kind == "linear":
        values = 3.0 + 2.0 * base
    elif kind == "cube_root":
        values = 4.0 * np.cbrt(base)
    else:
        values = 5.0 + np.log(base)
    return values * (1.0 + rng.normal(0.0, 0.01, len(base)))


def contaminate(
    twin: np.ndarray, condition: str, rng: np.random.Generator
) -> np.ndarray:
    twin = twin.copy()
    if condition == "none":
        return twin

    k = max(2, round(0.001 * len(twin)))
    rows = rng.choice(len(twin), size=2 * k, replace=False)
    zero_rows, extreme_rows = rows[:k], rows[k:]
    top = float(twin.max())

    if condition in ("zeros", "both"):
        twin[zero_rows] = 0.0
    if condition in ("extremes", "both"):
        twin[extreme_rows] = top * rng.uniform(5.0, 10.0, k)

    return twin


def make_table(
    n: int, base_kind: str, transform: str, condition: str, seed: int
) -> pd.DataFrame:
    rng = np.random.default_rng(SEED_OFFSET + seed)
    base = base_values(base_kind, n, rng)
    twin = contaminate(twin_values(base, transform, rng), condition, rng)
    spread = float(np.std(base))

    return pd.DataFrame(
        {
            "base": base,
            "twin": twin,
            "outcome": base + rng.normal(0.0, spread, n),
            "noise_1": rng.normal(0.0, 1.0, n),
            "noise_2": rng.normal(0.0, 1.0, n),
            "noise_3": rng.normal(0.0, 1.0, n),
            "group": rng.choice(["a", "b", "c", "d"], n),
        }
    )


def rank_of(recommendations: list, predicate) -> float:
    for position, recommendation in enumerate(recommendations, start=1):
        if predicate(recommendation):
            return float(position)
    return float("nan")


def evaluate(frame: pd.DataFrame) -> dict:
    analysis = analyze(frame)
    recommendations = analysis["recommendations"]
    twins = any(
        note["kind"] == "near_duplicate_numeric"
        and set(note["columns"]) == {"base", "twin"}
        for note in analysis["notes"]
    )

    def histogram_of(column: str):
        return lambda r: r["chart"] == "histogram" and r["x"] == column

    def relationship(r) -> bool:
        return r.get("y") is not None and {r["x"], r["y"]} in (
            {"base", "outcome"},
            {"twin", "outcome"},
        )

    twin_histogram = next(
        (
            c
            for c in analysis["scored"]
            if c["chart"] == "histogram" and c["x"] == "twin"
        ),
        None,
    )

    return {
        "twin_detected": twins,
        "twin_histogram_rank": rank_of(recommendations, histogram_of("twin")),
        "twin_histogram_score": (
            float(twin_histogram["score"]) if twin_histogram else float("nan")
        ),
        "base_histogram_rank": rank_of(recommendations, histogram_of("base")),
        "relationship_rank": rank_of(recommendations, relationship),
        "recommendations": len(recommendations),
    }


def run() -> pd.DataFrame:
    rows = []
    grid = list(itertools.product(SIZES, BASES, TRANSFORMS, CONTAMINATION, SEEDS))

    for index, (n, base_kind, transform, condition, seed) in enumerate(grid, 1):
        frame = make_table(n, base_kind, transform, condition, seed)
        rows.append(
            {
                "n": n,
                "base": base_kind,
                "transform": transform,
                "contamination": condition,
                "seed": SEED_OFFSET + seed,
                **evaluate(frame),
            }
        )
        if index % 36 == 0:
            print(f"{index}/{len(grid)} tables", file=sys.stderr)

    return pd.DataFrame(rows)


def summarize(tables: pd.DataFrame) -> pd.DataFrame:
    detected = tables[tables["twin_detected"]].copy()
    detected["contaminated"] = detected["contamination"] != "none"
    detected["twin_histogram_ranked"] = detected["twin_histogram_rank"].notna()
    detected["twin_histogram_top10"] = detected["twin_histogram_rank"] <= 10

    return (
        detected.groupby(["contaminated", "n"])
        .agg(
            tables=("seed", "size"),
            twin_histogram_ranked=("twin_histogram_ranked", "mean"),
            twin_histogram_top10=("twin_histogram_top10", "mean"),
            twin_histogram_median_rank=("twin_histogram_rank", "median"),
            relationship_median_rank=("relationship_rank", "median"),
            relationship_worst_rank=("relationship_rank", "max"),
            base_histogram_median_rank=("base_histogram_rank", "median"),
        )
        .reset_index()
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", choices=("before", "after"), required=True)
    out = OUT / parser.parse_args().label

    tables = run()
    summary = summarize(tables)

    out.mkdir(parents=True, exist_ok=True)
    tables.to_csv(out / "tables.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)

    undetected = int((~tables["twin_detected"]).sum())
    print(f"Twin pairs not flagged as near-duplicates (excluded): {undetected}")
    print(summary.to_string(index=False))
    print(f"Saved {out}/")


if __name__ == "__main__":
    main()
