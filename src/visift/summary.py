"""
Key findings: a short, deterministic summary of one analysis.

Built only from what the pipeline computed (rankings, scores, takeaways,
paradoxes, dataset notes), with fixed sentence templates. No model writes
it and nothing is inferred beyond the evidence, so the same data always
gives the same summary.
"""

from collections.abc import Mapping
from typing import Any

import pandas as pd

from visift.insight import plain_english_insight
from visift.pipeline import Analysis
from visift.scoring.engine import recommendation_strength
from visift.semantic_types import UnclearOffsets
from visift.types import Recommendation
from visift.visualization.renderer import humanize_column_name, visualization_title

MODERATE = 50.0
MAX_DRIVERS = 3


def _other_column(recommendation: Recommendation, target: str) -> str:
    y = recommendation.get("y")
    return y if recommendation["x"] == target and y is not None else recommendation["x"]


def _join(items: list[str]) -> str:
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def key_findings(
    analysis: Analysis | Mapping[str, Any], df: pd.DataFrame, target: str | None = None
) -> list[str]:
    """
    Up to six plain sentences, most important first. analysis needs
    profile, recommendations, paradoxes, notes and candidates; drivers are
    derived from the target when absent.
    """

    findings: list[str] = []
    ranked = analysis["recommendations"]
    all_drivers = analysis.get("drivers")
    if all_drivers is None:
        all_drivers = [
            r
            for r in ranked
            if target is not None
            and r.get("y") is not None
            and target in (r["x"], r["y"])
        ]
    drivers = [d for d in all_drivers if d["score"] >= MODERATE]

    if target is not None and drivers:
        # One entry per column: its best chart (drivers are in score order).
        best: dict[str, Recommendation] = {}
        for driver in drivers:
            best.setdefault(_other_column(driver, target), driver)
        names = [
            f"{humanize_column_name(column)} "
            f"({recommendation_strength(driver['score']).lower()})"
            for column, driver in list(best.items())[:MAX_DRIVERS]
        ]
        findings.append(
            f"The strongest drivers of {humanize_column_name(target)}: {_join(names)}."
        )
        findings.append(plain_english_insight(df, drivers[0]))
    elif target is not None:
        findings.append(
            f"No chart involving {humanize_column_name(target)} reaches Moderate "
            "(score 50); its relationships with the other columns look weak."
        )
    elif ranked:
        top = ranked[0]
        findings.append(
            f"The strongest pattern: {visualization_title(top, df)} "
            f"({recommendation_strength(top['score'])}, {top['score']:.1f})."
        )
        findings.append(plain_english_insight(df, top))

    paradoxes = analysis["paradoxes"]
    if paradoxes:
        first = paradoxes[0]
        example = (
            f"{humanize_column_name(first['x'])} vs {humanize_column_name(first['y'])} "
            f"by {humanize_column_name(first['group'])}"
        )
        findings.append(
            f"{len(paradoxes)} relationship{'s' if len(paradoxes) > 1 else ''} "
            f"reverse{'' if len(paradoxes) > 1 else 's'} within groups "
            f"(Simpson's paradox), e.g. {example}: the overall trend misleads."
        )

    notes = analysis["notes"]
    if notes:
        pairs = [" / ".join(map(str, note["columns"])) for note in notes]
        findings.append(
            f"Kept out of the ranking as redundant or trivially related: {_join(pairs)}."
        )

    unclear = [
        str(column["name"])
        for column in analysis["profile"]["column_profiles"]
        if column.get("type_note") == UnclearOffsets.NOTE
    ]
    if unclear:
        findings.append(
            f"Not read as dates, because of {UnclearOffsets.NOTE}: {_join(unclear)}. "
            "Write an offset such as +01:00 after every date, or remove the time zone "
            "from all of them."
        )

    strong = sum(1 for r in ranked if r["score"] >= MODERATE)
    findings.append(
        f"{strong} of {len(ranked)} ranked charts score Moderate or better "
        f"(from {len(analysis['candidates'])} candidates)."
    )

    return findings
