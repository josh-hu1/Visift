"""
Real-world comparison table: baseline, Visift before Phase 2, Visift before
unscored distributions, and Visift now.

    python -m evaluation.real_world.benchmark --ranker all   # runs everything
    python -m evaluation.real_world.report                   # table only
    python -m evaluation.real_world.report --suite holdout   # held-out set

Reads the saved expected_insight_ranks.csv files (relationship insights
only; see load) in two views and writes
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
    "capacity_recall_at_3": "CR@3",
    "capacity_recall_at_5": "CR@5",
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
    ("Visift before unscored distributions", "pre-distributions", False),
    ("Visift now", "visift", False),
    ("Baseline (target)", "baseline", True),
    ("Visift before Phase 2 (no target mode)", "legacy", False),
    ("Visift before unscored distributions (target)", "pre-distributions", True),
    ("Visift now (target)", "visift", True),
)

# Two views of the same runs.
# "listed": the rank in the list each system shows, which for the older
#   systems includes the single-column charts ranked in between. Changes
#   in what the list holds (a ranking change) show up here.
# "two-column": the rank among two-column charts only, so every system is
#   judged on the same kind of chart. Only a change in how charts are
#   scored or ordered against each other shows up here.
VIEWS = {"listed": "rank", "two-column": "pair_rank"}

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


CAPACITY_KS = (3, 5, 10)


def _capacity_recall(ranks: pd.DataFrame, column: str) -> dict[str, float]:
    """
    Capacity-adjusted recall: hits in the top k over the most that could be
    there. A dataset with n expected insights can place at most min(k, n)
    of them in a top k, so CR@k = sum of hits@k / sum of min(k, n), summed
    over the datasets in `ranks`. It is 100% when every dataset's top k is
    as full of expected insights as its answer key allows. Reported next to
    R@k, not instead of it.
    """

    result = {}
    for k in CAPACITY_KS:
        hits = capacity = 0
        for _, part in ranks.groupby("dataset", sort=False):
            values = part[column].astype(float)
            hits += int((values.notna() & (values <= k)).sum())
            capacity += min(k, len(part))
        result[f"capacity_recall_at_{k}"] = (
            hits / capacity if capacity else float("nan")
        )
    return result


def load(suite_name: str = "original") -> pd.DataFrame:
    """
    Ranking metrics over the relationship insights (two or more columns),
    recomputed from each system's expected_insight_ranks.csv so that older
    result files and the current ones use the same definition. Visift lists
    single-column (distribution) insights unranked since the unscored
    distributions change, so they are not part of these metrics.
    Capacity-adjusted recall (CR@k, see _capacity_recall) is added next to
    R@k.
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

        for view, column in VIEWS.items():
            parts = [*ranks.groupby("dataset", sort=False), ("all", ranks)]
            for dataset, part in parts:
                rows.append(
                    {
                        "view": view,
                        "mode": mode,
                        "system": system,
                        "dataset": dataset,
                        "expected_insights": len(part),
                        **_metrics(part[column].astype(float)),
                        **_capacity_recall(part, column),
                    }
                )

    return pd.DataFrame(rows)


def markdown(
    table: pd.DataFrame, mode: str, suite_name: str = "original", view: str = "listed"
) -> str:
    labels = SUITE_LABELS[suite_name]
    part = table[(table["mode"] == mode) & (table["view"] == view)]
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

    for view in VIEWS:
        for mode in ("no-target", "target"):
            print(f"\n{mode.upper()} MODE, {view.upper()} VIEW\n")
            print(markdown(table, mode, suite_name, view))

    print(f"\nSaved {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=tuple(SUITES), default="original")
    main(parser.parse_args().suite)
