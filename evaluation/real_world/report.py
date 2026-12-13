"""
Real-world comparison table: baseline vs Visift before Phase 2 vs Visift now.

    python -m evaluation.real_world.benchmark --ranker all   # runs everything
    python -m evaluation.real_world.report                   # table only
    python -m evaluation.real_world.report --suite holdout   # held-out set

Reads the saved expected_insight_ranks.csv files (relationship insights
only; see load) and writes
evaluation/results/real_world_comparison.csv (or, for the held-out suite,
real_world_holdout_comparison.csv) plus Markdown tables.
"""

import argparse
from pathlib import Path

import pandas as pd

from evaluation.real_world.benchmark import SUITES

METRICS = {
    "recall_at_3": "R@3",
    "recall_at_5": "R@5",
    "recall_at_10": "R@10",
    "mean_reciprocal_expected_rank": "MRR",
}

DATASET_LABELS = {
    "palmer_penguins": "Palmer Penguins",
    "uci_bike_sharing_day": "Bike Sharing",
    "titanic3": "Titanic",
    "uci_bank_marketing": "Bank Marketing",
}

HOLDOUT_DATASET_LABELS = {
    "restaurant_tips": "Restaurant Tips",
    "diamonds": "Diamonds",
    "auto_mpg": "Auto MPG",
    "pima_diabetes": "Pima Diabetes",
}

CONFIRMATION_DATASET_LABELS = {
    "cars93": "Cars93",
    "us_economics": "US Economics",
    "black_cherry_trees": "Black Cherry Trees",
    "nyc_weather_2013": "NYC Weather 2013",
}

SUITE_LABELS = {
    "original": DATASET_LABELS,
    "holdout": HOLDOUT_DATASET_LABELS,
    "confirmation": CONFIRMATION_DATASET_LABELS,
}

# (column label, ranker, target mode). The Phase 1 engine had no target
# mode, so its plain ranking is the 'before' number in both modes.
SYSTEMS = (
    ("Baseline", "baseline", False),
    ("Visift before Phase 2", "legacy", False),
    ("Visift now", "visift", False),
    ("Baseline (target)", "baseline", True),
    ("Visift before Phase 2 (no target mode)", "legacy", False),
    ("Visift now (target)", "visift", True),
)

OUTPUT = Path("evaluation/results/real_world_comparison.csv")

OUTPUTS = {
    "original": OUTPUT,
    "holdout": Path("evaluation/results/real_world_holdout_comparison.csv"),
    "confirmation": Path("evaluation/results/real_world_confirmation_comparison.csv"),
}


def _metrics(ranks: pd.Series) -> dict[str, float]:
    found = ranks.notna()
    return {
        "recall_at_3": float((found & (ranks <= 3)).mean()),
        "recall_at_5": float((found & (ranks <= 5)).mean()),
        "recall_at_10": float((found & (ranks <= 10)).mean()),
        "mean_reciprocal_expected_rank": float(
            ranks.map(lambda r: 1.0 / r if pd.notna(r) else 0.0).mean()
        ),
    }


def load(suite_name: str = "original") -> pd.DataFrame:
    """
    Ranking metrics over the relationship insights (two or more columns),
    recomputed from each system's expected_insight_ranks.csv so that older
    result files and the current ones use the same definition. Visift lists
    single-column (distribution) insights unranked since the unscored
    distributions change, so they are not part of these metrics.
    """

    rows = []
    results_dirs = SUITES[suite_name][1]

    for label, ranker, target_mode in SYSTEMS:
        ranks = pd.read_csv(
            results_dirs[(ranker, target_mode)] / "expected_insight_ranks.csv"
        )
        ranks = ranks[ranks["variables"].astype(str).str.contains(r"\|")]
        mode = (
            "target"
            if label.endswith("(target)") or "target mode" in label
            else "no-target"
        )
        system = label.replace(" (target)", "").replace(" (no target mode)", "")

        for dataset, part in ranks.groupby("dataset", sort=False):
            rows.append(
                {
                    "mode": mode,
                    "system": system,
                    "dataset": dataset,
                    "expected_insights": len(part),
                    **_metrics(part["rank"].astype(float)),
                }
            )

        rows.append(
            {
                "mode": mode,
                "system": system,
                "dataset": "all",
                "expected_insights": len(ranks),
                **_metrics(ranks["rank"].astype(float)),
            }
        )

    return pd.DataFrame(rows)


def markdown(table: pd.DataFrame, mode: str, suite_name: str = "original") -> str:
    labels = SUITE_LABELS[suite_name]
    part = table[table["mode"] == mode]
    systems = list(dict.fromkeys(part["system"]))
    header = "| Dataset | " + " | ".join(
        f"{system} {short}" for system in systems for short in METRICS.values()
    )
    lines = [header + " |", "|---|" + "---:|" * (len(systems) * len(METRICS))]

    for dataset in [*labels, "all"]:
        cells = []
        for system in systems:
            row = part[(part["system"] == system) & (part["dataset"] == dataset)].iloc[
                0
            ]
            for metric in METRICS:
                value = row[metric]
                cells.append(
                    f"{value:.3f}" if metric.startswith("mean") else f"{value:.0%}"
                )
        total = int(row["expected_insights"])
        name = labels.get(dataset, f"**All {total} insights**")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")

    return "\n".join(lines)


def main(suite_name: str = "original") -> None:
    table = load(suite_name)
    output = OUTPUTS[suite_name]
    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output, index=False)

    for mode in ("no-target", "target"):
        print(f"\n{mode.upper()} MODE\n")
        print(markdown(table, mode, suite_name))

    print(f"\nSaved {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=tuple(SUITES), default="original")
    main(parser.parse_args().suite)
