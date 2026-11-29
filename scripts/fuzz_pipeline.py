"""Throw odd tables at the whole pipeline and report anything that crashes.

Run from anywhere: python scripts/fuzz_pipeline.py [--tables 300] [--start 0]

Each table has 1 to 5 columns drawn from a list of awkward kinds (all
missing, constant, infinite values, numbers mixed with text, a single
category, money and percent strings, unicode, odd column names) and 1 to
300 rows, with a random outcome column half the time. Every table goes
through analyze(), and its top five charts through the renderer, the
takeaway and the exported code, then through visift.recommend() and
visift.report(). Failures are grouped by where they were raised. Tables
are seeded by their number, so a failure can be replayed with --start.
"""

import argparse
import sys
import tempfile
import traceback
import warnings
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import visift  # noqa: E402
from visift.export import chart_code  # noqa: E402
from visift.insight import plain_english_insight  # noqa: E402
from visift.pipeline import analyze  # noqa: E402
from visift.visualization.renderer import render_candidate  # noqa: E402

ODD_NAMES = ("", " ", "a b", "x.y", "日付")


def column_kinds(rng: np.random.Generator, n: int) -> dict[str, Callable[[], object]]:
    return {
        "num": lambda: rng.normal(0, 1, n),
        "int_small": lambda: rng.integers(0, 4, n),
        "const": lambda: np.full(n, 7.0),
        "allnan": lambda: np.full(n, np.nan),
        "mostlynan": lambda: np.where(
            rng.random(n) < 0.95, np.nan, rng.normal(0, 1, n)
        ),
        "cat": lambda: rng.choice(["a", "b", "c"], n),
        "cat_nan": lambda: np.where(
            rng.random(n) < 0.5, None, rng.choice(["x", "y"], n)
        ),
        "highcard": lambda: np.array([f"id{i}" for i in range(n)]),
        "bool": lambda: rng.random(n) < 0.3,
        "yesno": lambda: rng.choice(["yes", "no"], n),
        "bool_one": lambda: np.array([True] * n),
        "date": lambda: pd.date_range("2020-01-01", periods=n, freq="D").values,
        "date_dup": lambda: pd.to_datetime(
            rng.choice(pd.date_range("2020-01-01", periods=3).values, n)
        ),
        "mixed": lambda: np.array([1, "a", 2.5, None] * (n // 4 + 1), dtype=object)[:n],
        "inf": lambda: np.where(rng.random(n) < 0.1, np.inf, rng.normal(0, 1, n)),
        "unicode": lambda: rng.choice(["é", "日本", "🙂"], n),
        "year": lambda: rng.integers(1990, 2020, n),
        "money": lambda: np.array([f"${v:,.2f}" for v in rng.uniform(0, 1e4, n)]),
        "pct": lambda: np.array([f"{v:.1f}%" for v in rng.uniform(0, 100, n)]),
        "huge": lambda: rng.normal(0, 1, n) * 1e300,
        "tiny_var": lambda: 1 + rng.normal(0, 1e-12, n),
    }


def make_table(number: int) -> tuple[pd.DataFrame, str | None]:
    rng = np.random.default_rng([number, 7])
    n = int(rng.choice([1, 2, 3, 5, 12, 40, 300]))
    kinds = column_kinds(rng, n)
    picked = rng.choice(list(kinds), size=int(rng.integers(1, 6)), replace=True)
    data = {}
    for i, kind in enumerate(picked):
        name = f"{kind}_{i}" if rng.random() < 0.8 else ODD_NAMES[i % 5] + str(i)
        data[name] = kinds[str(kind)]()
    df = pd.DataFrame(data)
    target = str(rng.choice(list(df.columns))) if rng.random() < 0.5 else None
    return df, target


def run(df: pd.DataFrame, target: str | None, out: Path) -> str:
    """Run every stage; return the stage that is running when one fails."""

    stage = "analyze"
    analysis = analyze(df, target=target)
    for chart in analysis["recommendations"][:5]:
        stage = f"render {chart['chart']}"
        render_candidate(df, chart)
        stage = f"takeaway {chart['chart']}"
        plain_english_insight(df, chart)
        stage = f"export {chart['chart']}"
        chart_code(chart, "data.csv", df)
    stage = "recommend"
    for recommendation in visift.recommend(df, target=target, top=5):
        recommendation.figure()
        recommendation.code()
    stage = "report"
    visift.report(df, out / "report.html", target=target)
    return stage


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tables", type=int, default=300)
    parser.add_argument("--start", type=int, default=0)
    args = parser.parse_args()
    warnings.filterwarnings("ignore")

    failures: dict[tuple[str, str, str], list[str]] = {}
    with tempfile.TemporaryDirectory() as folder:
        for number in range(args.start, args.start + args.tables):
            df, target = make_table(number)
            stage = "analyze"
            try:
                stage = run(df, target, Path(folder))
            except Exception as error:  # noqa: BLE001 - collecting every crash
                frame = traceback.extract_tb(error.__traceback__)[-1]
                where = f"{frame.filename.split('/src/')[-1]}:{frame.lineno}"
                key = (stage, type(error).__name__, where)
                failures.setdefault(key, []).append(
                    f"table {number} ({len(df)} rows, columns {list(df.columns)}, "
                    f"target {target!r}): {str(error)[:120]}"
                )

    for (stage, kind, where), cases in sorted(
        failures.items(), key=lambda i: -len(i[1])
    ):
        print(f"{len(cases)} x {kind} in {stage} at {where}")
        print(f"   first: {cases[0]}")
    total = sum(len(cases) for cases in failures.values())
    print(f"{total} of {args.tables} tables failed")
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main())
