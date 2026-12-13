"""
Distributions: one chart per column, unscored, in the dataset's column order.

Histograms (numeric columns) and count bars (category columns) are listed
apart from the ranked relationships and are not scored. Two attempts to
score how interesting a distribution is failed their pre-registered checks
(see docs/research/histogram_scoring), so Visift no longer claims an order:
every eligible column gets its chart, in the order of the file, with a
factual takeaway and no strength words.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd

from visift.candidate_generator import CATEGORY_TYPES, NUMERIC_TYPES, get_semantic_type
from visift.insight import _named_group, _percent, _percents, _values
from visift.types import DatasetProfile, DistributionChart
from visift.value_normalization import coerce_numeric_or_boolean
from visift.visualization.renderer import humanize_column_name, is_currency_column

# A value is named in the takeaway when at least this share of rows hold it
# ("0 is the most common value (93% of rows)"). Presentation only: nothing is
# ranked or flagged by it.
COMMON_VALUE_SHARE = 0.10


def distribution_charts(
    df: pd.DataFrame, profile: DatasetProfile
) -> list[DistributionChart]:
    """
    One chart per eligible column, in column order: a histogram for each
    numeric column and a count bar for each category column (the same
    eligibility as candidate generation). Near-duplicate columns are not
    folded: each keeps its own chart.
    """

    charts: list[DistributionChart] = []
    for column in df.columns:
        semantic_type = get_semantic_type(profile, column)
        if semantic_type in NUMERIC_TYPES:
            charts.append({"chart": "histogram", "x": column})
        elif semantic_type in CATEGORY_TYPES:
            charts.append({"chart": "bar", "x": column, "aggregation": "count"})
    return charts


def distribution_takeaway(df: pd.DataFrame, chart: Mapping[str, Any]) -> str:
    """Plain facts about one column: no judgement of how interesting it is."""

    if chart["chart"] == "histogram":
        return _numeric_takeaway(df, chart["x"])
    return _count_takeaway(df, chart["x"])


def _numeric_takeaway(df: pd.DataFrame, column: str) -> str:
    name = humanize_column_name(column)
    raw = df[column]
    values = pd.to_numeric(coerce_numeric_or_boolean(raw), errors="coerce")
    values = values[values.abs() != float("inf")].dropna()
    rows = len(raw)
    if values.empty:
        return f"No usable {name} values were available."

    currency = is_currency_column(column)
    whole = bool((values == values.round()).all()) and not currency

    def pair(low: float, high: float) -> tuple[str, str]:
        # Whole-number columns read as whole numbers ("0 and 1", not "0.0").
        if whole and low == round(low) and high == round(high):
            return f"{int(low):,}", f"{int(high):,}"
        return _values(low, high, currency=currency)

    low, high = pair(float(values.min()), float(values.max()))
    if values.min() == values.max():
        sentences = [f"Every {name} value is {low}."]
    else:
        q1, q3 = pair(float(values.quantile(0.25)), float(values.quantile(0.75)))
        # Each figure is rounded on its own, like the range: a median of 0
        # next to a mean of 0.0045 reads "0.0", not "0.0000".
        median = pair(float(values.median()), float(values.median()))[0]
        mean = _values(float(values.mean()), float(values.mean()), currency=currency)[0]
        middle = (
            f"at least half of values are {q1}"
            if q1 == q3
            else f"the middle half of values lies between {q1} and {q3}"
        )
        sentences = [
            f"{name} ranges from {low} to {high}, with a median of {median} "
            f"(mean {mean}); {middle}."
        ]

        counts = values.value_counts()
        share = counts.iloc[0] / rows
        if counts.iloc[0] > 1 and share >= COMMON_VALUE_SHARE:
            common = pair(float(counts.index[0]), float(counts.index[0]))[0]
            sentences.append(
                f"{common} is the most common value ({_percent(share)} of rows)."
            )

    missing = rows - len(values)
    if missing:
        sentences.append(_missing(missing, rows))
    return " ".join(sentences)


def _count_takeaway(df: pd.DataFrame, column: str) -> str:
    name = humanize_column_name(column)
    counts = df[column].dropna().value_counts()
    if counts.empty:
        return f"No usable {name} values were available."
    if len(counts) == 1:
        return f"Every {name} value is {_named_group(name, counts.index[0])}."
    if counts.max() == counts.min():
        return f"All {len(counts)} {name} categories have the same number of rows."

    shares = counts / len(df)
    largest = _named_group(name, counts.index[0])
    smallest = _named_group(name, counts.index[-1])
    largest_share, smallest_share = _percents(shares.iloc[0], shares.iloc[-1])
    text = (
        f"{name} has {len(counts)} categories: {largest} is the most common "
        f"({largest_share} of rows) and {smallest} the least common "
        f"({smallest_share})."
    )
    missing = int(df[column].isna().sum())
    if missing:
        text += " " + _missing(missing, len(df))
    return text


def _missing(missing: int, rows: int) -> str:
    if missing / rows < 0.01:
        verb = "has" if missing == 1 else "have"
        return f"{missing:,} of {rows:,} rows {verb} no value."
    return f"{_percent(missing / rows)} of rows have no value."
