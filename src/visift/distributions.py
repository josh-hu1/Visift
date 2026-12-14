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
from visift.row_usage import column_faults
from visift.types import DatasetProfile, DistributionChart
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
    # The same checks as the charts' row accounting: each row is empty, not
    # a number, infinite or a usable value (yes/no text reads as 1/0, as
    # before). The histogram's display trimming is not applied here.
    (converted, empty, unreadable, infinite) = column_faults(raw, "numeric_or_boolean")
    usable = ~(empty | unreadable | infinite)
    values = pd.to_numeric(converted[usable], errors="coerce")
    rows = len(raw)
    faults = _faults(int(empty.sum()), int(unreadable.sum()), int(infinite.sum()), rows)
    if values.empty:
        return f"No usable {name} values were available." + (
            f" {faults}" if faults else ""
        )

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

    if faults:
        sentences.append(faults)
    return " ".join(sentences)


def _count_takeaway(df: pd.DataFrame, column: str) -> str:
    name = humanize_column_name(column)
    raw = df[column]
    # As the count bar reads the column: +/-inf in a numeric column is no
    # category (text such as "inf" stays a label).
    (_, empty, _, infinite) = column_faults(raw, "any")
    counts = raw[~(empty | infinite)].value_counts()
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
    faults = _faults(int(empty.sum()), 0, int(infinite.sum()), len(df))
    if faults:
        text += " " + faults
    return text


def _faults(empty: int, unreadable: int, infinite: int, rows: int) -> str:
    """
    One sentence naming each kind of unusable value with its count, zero
    counts left out: "17% of rows have no value; 2 of 300 rows hold a
    non-numeric value." Empty when every row holds a usable value. The kinds
    don't overlap, so their counts add up to the rows left out.
    """

    clauses = []
    for count, singular, plural in (
        (empty, "has no value", "have no value"),
        (unreadable, "holds a non-numeric value", "hold a non-numeric value"),
        (infinite, "holds an infinite value", "hold an infinite value"),
    ):
        if not count:
            continue
        if count / rows < 0.01:
            verb = singular if count == 1 else plural
            clauses.append(f"{count:,} of {rows:,} rows {verb}")
        else:
            clauses.append(f"{_percent(count / rows)} of rows {plural}")

    return "; ".join(clauses) + "." if clauses else ""
