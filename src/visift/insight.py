"""
Plain-English takeaways for recommendations ("Average Bill Length (mm) is
highest for Chinstrap and lowest for Adelie.").

Used by the app, the HTML report, the CLI and the notebook API, so every
surface says the same thing about a chart.
"""

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from visift.binning import binned_rate_table
from visift.value_normalization import (
    coerce_numeric_or_boolean,
    finite_frame,
    means_are_rates,
)
from visift.visualization.renderer import (
    heatmap_shares,
    humanize_column_name,
    is_currency_column,
)

__all__ = ["plain_english_insight"]


def relationship_strength(value: float) -> str:
    """
    Convert an absolute relationship value
    into plain-English wording.
    """

    value = abs(value)

    if value >= 0.70:
        return "strong"

    if value >= 0.40:
        return "moderate"

    if value >= 0.20:
        return "weak"

    return "very weak"


def signal_strength(value: float) -> str:
    """
    Convert a calibrated 0-100 pattern signal into
    concise plain-English wording.
    """

    if value >= 80:
        return "strong"

    if value >= 60:
        return "moderate"

    if value >= 40:
        return "noticeable"

    if value >= 20:
        return "weak"

    return "very weak"


# ==================================================
# PLAIN-ENGLISH INSIGHT GENERATION
# ==================================================


def scatter_insight(candidate: Mapping[str, Any]) -> str:
    """
    Generate a plain-English explanation for
    a scatterplot recommendation.

    The takeaway follows the signal that actually
    drives the scorer: linear/monotonic association
    or nonlinear dependence.
    """

    x = humanize_column_name(candidate["x"])

    y = humanize_column_name(candidate["y"])

    statistics = candidate.get("statistics", {})

    linear_signal = statistics.get("linear_signal", 0)

    nonlinear_signal = statistics.get("nonlinear_signal", 0)

    pearson = statistics.get("pearson", 0)

    spearman = statistics.get("spearman", 0)

    selected_method = statistics.get("selected_correlation_method")

    if selected_method not in ("pearson", "spearman"):
        selected_method = "pearson" if abs(pearson) >= abs(spearman) else "spearman"

    strongest = pearson if selected_method == "pearson" else spearman

    # The scorer's explanation names Spearman when it picks it; say so too.
    label = "correlation" if selected_method == "pearson" else "rank correlation"

    direction = "higher" if strongest > 0 else "lower"

    # -----------------------------------
    # Nonlinear relationship
    # -----------------------------------

    if nonlinear_signal > linear_signal:
        strength = signal_strength(nonlinear_signal)

        if max(abs(pearson), abs(spearman)) < 0.20 or strongest == 0:
            return (
                f"{x} and {y} show a {strength} nonlinear "
                f"relationship that is not well summarized "
                f"by a straight-line trend."
            )

        # Give the direction and the correlation too: Temp and Atemp
        # (correlation 0.99) are close to a straight line even when a
        # curve fits them a little better.
        return (
            f"Higher {x} tends to be associated with {direction} {y} "
            f"({label} {strongest:.2f}), and a curve fits the pattern "
            f"better than a straight line ({strength} relationship)."
        )

    # -----------------------------------
    # Linear / monotonic relationship
    # -----------------------------------

    strength = relationship_strength(strongest)

    if strongest > 0:
        return (
            f"Higher {x} tends to be associated with "
            f"higher {y}, with a {strength} positive "
            f"relationship ({label} {strongest:.2f})."
        )

    if strongest < 0:
        return (
            f"Higher {x} tends to be associated with "
            f"lower {y}, with a {strength} negative "
            f"relationship ({label} {strongest:.2f})."
        )

    return f"{x} and {y} show little evidence of a consistent relationship."


# Calendar cycles, in days, that a detected period is named after.
NAMED_PERIODS = (
    ("daily", 0.9, 1.1),
    ("weekly", 6.5, 7.5),
    ("monthly", 28.0, 31.5),
    ("quarterly", 88.0, 93.0),
    ("yearly", 360.0, 370.0),
)


def _cycle(days: float) -> tuple[str | None, str]:
    """
    A detected period in days as (calendar name or None, length): (
    "yearly", "366 days"), ("daily", "24 hours"), (None, "45 days").
    """

    length = f"{days * 24:.0f} hours" if days < 1.5 else f"{days:.0f} days"
    for name, low, high in NAMED_PERIODS:
        if low <= days <= high:
            return name, length
    return None, length


def line_insight(candidate: Mapping[str, Any]) -> str:
    """
    Generate a plain-English explanation for
    a line-chart recommendation.

    Supports:
        - trend
        - seasonality
        - level shift
        - volatility shift
    """

    x = humanize_column_name(candidate["x"])

    y = humanize_column_name(candidate["y"])

    statistics = candidate["statistics"]

    signal = candidate["components"]["signal"]

    dominant_pattern = statistics.get("dominant_pattern", "trend")

    # -----------------------------------
    # General strength wording
    # -----------------------------------

    if signal >= 80:
        strength = "strong"

    elif signal >= 60:
        strength = "moderate"

    elif signal >= 40:
        strength = "noticeable"

    else:
        strength = "weak"

    # ==================================================
    # SEASONALITY
    # ==================================================

    if dominant_pattern == "seasonality":
        period_observations = statistics.get("seasonal_period_observations", 0)

        autocorrelation = statistics.get("seasonal_autocorrelation", 0)

        period_days = statistics.get("seasonal_period_temporal_units", 0)

        if statistics.get("time_unit") == "days" and period_days > 0:
            name, length = _cycle(period_days)
            if name is not None:
                return (
                    f"{y} shows a {strength} repeating pattern over {x}, "
                    f"recurring roughly {name} (every {length}, "
                    f"autocorrelation {autocorrelation:.2f})."
                )
            return (
                f"{y} shows a {strength} repeating pattern over {x}, "
                f"recurring about every {length} "
                f"(autocorrelation {autocorrelation:.2f})."
            )

        if period_observations and period_observations > 0:
            period_display = f"{period_observations:.0f}"

            return (
                f"{y} shows a {strength} repeating pattern "
                f"over {x}, recurring approximately every "
                f"{period_display} observations "
                f"(autocorrelation {autocorrelation:.2f})."
            )

        return f"{y} shows a {strength} repeating seasonal pattern over {x}."

    # ==================================================
    # VOLATILITY SHIFT
    # ==================================================

    if dominant_pattern == "volatility_shift":
        dispersion_ratio = statistics.get("volatility_dispersion_ratio", 1)

        split_fraction = statistics.get("volatility_split_fraction", 0)

        start = statistics.get("volatility_from")

        direction = statistics.get("volatility_direction")

        if start is not None and direction is not None:
            when = _named_group(x, start)
            if direction == "up":
                return (
                    f"{y} shows a {strength} change in variability over {x}: "
                    f"from around {when} it swings about {dispersion_ratio:.1f}× "
                    f"as widely as before."
                )
            return (
                f"{y} shows a {strength} change in variability over {x}: it "
                f"swings about {dispersion_ratio:.1f}× as widely before around "
                f"{when} as after."
            )

        if split_fraction and split_fraction > 0:
            split_percent = split_fraction * 100

            return (
                f"{y} shows a {strength} change in variability "
                f"over {x}. Dispersion differs by about "
                f"{dispersion_ratio:.1f}× across temporal regimes, "
                f"with the strongest shift near "
                f"{split_percent:.0f}% of the way through the series."
            )

        return (
            f"{y} shows a {strength} change in variability "
            f"over {x}, with dispersion differing by about "
            f"{dispersion_ratio:.1f}× across temporal regimes."
        )

    # ==================================================
    # LEVEL SHIFT
    # ==================================================

    if dominant_pattern == "level_shift":
        effect_size = statistics.get("level_shift_effect_size", 0)

        split_fraction = statistics.get("level_shift_split_fraction", 0)

        step = statistics.get("level_shift_step")

        start = statistics.get("level_shift_from")

        before = statistics.get("level_shift_before_mean")

        after = statistics.get("level_shift_after_mean")

        if step and start is not None and before is not None and after is not None:
            before_text, after_text = _values(
                before, after, currency=is_currency_column(candidate["y"])
            )
            # The step is measured against the series' own linear trend, so
            # the plain averages on each side are given too: they can differ
            # much less, or even the other way, when the trend runs against
            # the step.
            return (
                f"{y} shows a {strength} step {'up' if step > 0 else 'down'} "
                f"over {x} around {_named_group(x, start)}, once its overall "
                f"trend is allowed for (average {before_text} before, "
                f"{after_text} after)."
            )

        if split_fraction and split_fraction > 0:
            split_percent = split_fraction * 100

            return (
                f"{y} shows a {strength} persistent change in level "
                f"over {x}, with the strongest shift occurring near "
                f"{split_percent:.0f}% of the way through the series "
                f"(standardized effect {effect_size:.2f})."
            )

        return f"{y} shows a {strength} persistent level shift over {x}."

    # ==================================================
    # TREND
    # ==================================================

    direction = statistics.get("direction", "flat")

    pearson = statistics.get("pearson", 0)

    spearman = statistics.get("spearman", 0)

    strongest_correlation = max(abs(pearson), abs(spearman))

    start_value = statistics.get("trend_start_value")

    end_value = statistics.get("trend_end_value")

    start = statistics.get("trend_start")

    end = statistics.get("trend_end")

    if (
        direction in ("upward", "downward")
        and None not in (start_value, end_value, start, end)
        and (end_value > start_value) == (direction == "upward")
    ):
        start_text, end_text = _values(
            start_value, end_value, currency=is_currency_column(candidate["y"])
        )
        return (
            f"{y} shows a {strength} {direction} trend over {x}, from about "
            f"{start_text} ({_named_group(x, start)}) to about {end_text} "
            f"({_named_group(x, end)}) on a straight-line fit (correlation "
            f"{strongest_correlation:.2f})."
        )

    if direction == "upward":
        return (
            f"{y} shows a {strength} upward trend over {x}, "
            f"with a temporal correlation of approximately "
            f"{strongest_correlation:.2f}."
        )

    if direction == "downward":
        return (
            f"{y} shows a {strength} downward trend over {x}, "
            f"with a temporal correlation of approximately "
            f"{strongest_correlation:.2f}."
        )

    return f"{y} shows little evidence of a consistent directional trend over {x}."


def format_group_label(value: object) -> str:
    """
    Format category labels cleanly.

    Float values that represent whole numbers
    are shown without a decimal.
    """

    if isinstance(value, float):
        if value.is_integer():
            return str(int(value))

    return str(value)


def box_insight(df: pd.DataFrame, candidate: Mapping[str, Any]) -> str:
    """
    Generate a plain-English explanation for
    a grouped box plot.

    The takeaway follows the dominant grouped-
    distribution signal when available:
        - location
        - dispersion
        - differential outliers
    """

    x = candidate["x"]
    y = candidate["y"]

    x_name = humanize_column_name(x)

    y_name = humanize_column_name(y)

    statistics = candidate.get("statistics", {})

    location_score = statistics.get("location_score", 0)

    dispersion_score = statistics.get("dispersion_score", 0)

    outlier_score = statistics.get("outlier_score", 0)

    dominant = max(
        [
            ("location", location_score),
            ("dispersion", dispersion_score),
            ("outliers", outlier_score),
        ],
        key=lambda item: item[1],
    )[0]

    # -----------------------------------
    # Dispersion differences
    # -----------------------------------

    if dominant == "dispersion" and dispersion_score > 0:
        return _spread_takeaway(df, x, y, statistics)

    # -----------------------------------
    # Differential outlier behavior
    # -----------------------------------

    if dominant == "outliers" and outlier_score > 0:
        return _outlier_takeaway(df, x, y, statistics)

    # -----------------------------------
    # Location / median differences
    # -----------------------------------

    clean = df[[x, y]].dropna().copy()

    if clean.empty:
        return (
            "The available data is insufficient to describe the grouped distributions."
        )

    medians = clean.groupby(x)[y].median().sort_values()

    if len(medians) <= 1:
        return f"There is only one usable {x_name} group."

    lowest_group = _named_group(x_name, medians.index[0])

    highest_group = _named_group(x_name, medians.index[-1])

    lowest_display, highest_display = _values(
        medians.iloc[0], medians.iloc[-1], currency=is_currency_column(y)
    )

    if medians.iloc[0] == medians.iloc[-1]:
        return (
            f"{y_name} has the same median ({lowest_display}) in every {x_name} group."
        )

    if len(medians) == 2:
        return (
            f"The median {y_name} is {highest_display} for {highest_group} "
            f"against {lowest_display} for {lowest_group}."
        )

    return (
        f"Group medians for {y_name} vary across {x_name}, "
        f"ranging from about {lowest_display} for "
        f"{lowest_group} to {highest_display} for "
        f"{highest_group}."
    )


def _group_quartiles(
    df: pd.DataFrame, x: str, y: str
) -> dict[object, tuple[np.ndarray, float, float]]:
    """
    y's values, Q1 and Q3 in each x group of at least 8 rows with some
    spread: the groups the box scorer compares, with its quartiles.
    """

    clean = df[[x, y]].dropna()
    values = pd.to_numeric(clean[y], errors="coerce")
    groups = {}
    for label, group in values.groupby(clean[x], observed=True):
        numbers = group.dropna().to_numpy(dtype=float)
        if len(numbers) < 8:
            continue
        q1, q3 = np.percentile(numbers, [25.0, 75.0])
        if q3 > q1:
            groups[label] = (numbers, float(q1), float(q3))
    return groups


def _spread_degree(ratio: float) -> str:
    # Judged on the ratio as shown, so "1.5×" always reads the same way.
    ratio = round(ratio, 1)
    if ratio >= 2:
        return "much more"
    if ratio >= 1.5:
        return "more"
    return "a little more"


def _spread_takeaway(
    df: pd.DataFrame, x: str, y: str, statistics: Mapping[str, Any]
) -> str:
    """Which group's values are most spread out, against the least."""

    x_name = humanize_column_name(x)
    y_name = humanize_column_name(y)
    spreads = {
        label: q3 - q1 for label, (_, q1, q3) in _group_quartiles(df, x, y).items()
    }

    if len(spreads) < 2:
        ratio = statistics.get("dispersion_ratio", 1)
        return (
            f"{y_name} is {_spread_degree(ratio)} spread out in some {x_name} "
            f"groups than others: the widest middle half of values covers a "
            f"range about {ratio:.1f}× the narrowest."
        )

    widest = max(spreads, key=spreads.__getitem__)
    narrowest = min(spreads, key=spreads.__getitem__)
    ratio = spreads[widest] / spreads[narrowest]
    return (
        f"Across {x_name} groups, {y_name} is {_spread_degree(ratio)} spread "
        f"out for {_named_group(x_name, widest)} than for "
        f"{_named_group(x_name, narrowest)}: the middle half of values covers "
        f"a range about {ratio:.1f}× as wide."
    )


def _outlier_takeaway(
    df: pd.DataFrame, x: str, y: str, statistics: Mapping[str, Any]
) -> str:
    """Which group has the most potential outliers, against a typical group."""

    x_name = humanize_column_name(x)
    y_name = humanize_column_name(y)
    rates = {}
    for label, (numbers, q1, q3) in _group_quartiles(df, x, y).items():
        fence = 1.5 * (q3 - q1)
        outside = (numbers < q1 - fence) | (numbers > q3 + fence)
        rates[label] = float(np.count_nonzero(outside)) / len(numbers)

    if len(rates) < 2:
        highest = statistics.get("maximum_group_outlier_rate", 0)
        typical = highest - statistics.get("outlier_rate_disparity", 0)
        return (
            f"Across {x_name} groups, potential outliers in {y_name} reach "
            f"{highest:.1%} of one group's rows, against {typical:.1%} in a "
            f"typical group."
        )

    group = max(rates, key=rates.__getitem__)
    if len(rates) == 2:
        other = min(rates, key=rates.__getitem__)
        share = f"{rates[other]:.1%}" if rates[other] else "none"
        against = f"{share} for {_named_group(x_name, other)}"
    else:
        against = f"{float(np.median(list(rates.values()))):.1%} in a typical group"
    return (
        f"Across {x_name} groups, potential outliers in {y_name} are most "
        f"common for {_named_group(x_name, group)} ({rates[group]:.1%} of its "
        f"rows, against {against})."
    )


def histogram_insight(candidate: Mapping[str, Any]) -> str:
    """
    Generate a plain-English explanation for
    a histogram.

    The takeaway follows the strongest calibrated
    distribution signal:
        - asymmetric shape
        - unusual tail observations
        - multimodality
    """

    x = humanize_column_name(candidate["x"])

    statistics = candidate.get("statistics", {})

    signal = candidate.get("components", {}).get("signal", 0)

    if signal < 15:
        return (
            f"The distribution of {x} appears fairly ordinary, "
            f"with no strong distributional pattern detected."
        )

    shape_score = statistics.get("shape_score", 0)

    outlier_score = statistics.get("outlier_score", 0)

    multimodality_score = statistics.get("multimodality_score", 0)

    # -----------------------------------
    # Multimodality
    # -----------------------------------

    if (
        multimodality_score >= max(shape_score, outlier_score)
        and multimodality_score > 0
    ):
        strength = signal_strength(multimodality_score)

        separation = statistics.get("multimodality_component_separation", 0)

        smaller_weight = statistics.get("multimodality_smaller_component_weight", 0)

        low = statistics.get("multimodality_lower_center")

        high = statistics.get("multimodality_upper_center")

        lower_weight = statistics.get("multimodality_lower_weight")

        if low is not None and high is not None and lower_weight is not None:
            low_text, high_text = _values(
                low, high, currency=is_currency_column(candidate["x"])
            )
            return (
                f"{x} looks like a mix of two groups, centered around "
                f"{low_text} and {high_text} ({strength} evidence); about "
                f"{_percent(lower_weight)} of values are in the lower group."
            )

        if separation > 0 and smaller_weight > 0:
            return (
                f"The distribution of {x} shows {strength} "
                f"evidence of multiple modes, with the "
                f"fitted components separated by about "
                f"{separation:.1f} standard deviations."
            )

        return (
            f"The distribution of {x} shows {strength} "
            f"evidence of multiple modes or clusters."
        )

    # -----------------------------------
    # Outlier / tail behavior
    # -----------------------------------

    if outlier_score > shape_score and outlier_score > 0:
        outlier_rate = statistics.get("outlier_rate", 0) * 100

        return (
            f"The distribution of {x} has unusually many values far out in "
            f"its tails: about {outlier_rate:.1f}% are potential outliers."
        )

    # -----------------------------------
    # Shape / asymmetry
    # -----------------------------------

    skewness = statistics.get("skewness", 0)

    tail_asymmetry = statistics.get("tail_asymmetry", 0)

    outlier_rate = statistics.get("outlier_rate", 0) * 100

    # Prefer robust tail asymmetry for direction when
    # it is meaningfully different from zero.
    direction_value = tail_asymmetry if abs(tail_asymmetry) >= 0.10 else skewness

    if direction_value >= 0.75:
        shape = "noticeably right-skewed"

    elif direction_value <= -0.75:
        shape = "noticeably left-skewed"

    elif abs(direction_value) >= 0.30:
        shape = "slightly asymmetric"

    else:
        shape = "fairly symmetric"

    if outlier_rate >= 5:
        outlier_text = (
            f"and contains a notable share of potential outliers ({outlier_rate:.1f}%)."
        )

    elif outlier_rate > 0:
        outlier_text = f"with relatively few potential outliers ({outlier_rate:.1f}%)."

    else:
        outlier_text = "with no potential outliers."

    return f"The distribution of {x} is {shape} {outlier_text}"


def binned_rate_insight(df: pd.DataFrame, candidate: Mapping[str, Any]) -> str:
    """
    "Y is highest for Age 61–95 (42%) and lowest for Age 33–38 (8%), against
    12% overall; it is higher at both ends." The last clause appears when the lowest
    (or highest) bin is an interior one and both end bins sit on the other
    side of it, i.e. the pattern a monotonic statistic would miss.
    """

    x_name = humanize_column_name(candidate["x"])
    y_name = humanize_column_name(candidate["y"])
    table = binned_rate_table(df, candidate["x"], candidate["y"])

    if table is None:
        return f"{x_name} has too few distinct values to split into bins."

    rates = [float(rate) for rate in table["rate"]]
    high = rates.index(max(rates))
    low = rates.index(min(rates))
    last = len(rates) - 1

    # A yes/no outcome's mean is a rate: worded like the other rate
    # takeaways, with the overall rate for scale.
    counts = table["count"].astype(float)
    overall = float((table["rate"] * counts).sum() / counts.sum())
    highest_rate, lowest_rate, overall_rate = _percents(
        rates[high], rates[low], overall
    )
    sentence = (
        f"{y_name} is highest for {x_name} {table['bin'][high]} "
        f"({highest_rate}) and lowest for {x_name} {table['bin'][low]} "
        f"({lowest_rate}), against {overall_rate} overall"
    )

    if 0 < low < last and min(rates[0], rates[last]) > rates[low]:
        sentence += "; it is higher at both ends"
    elif 0 < high < last and max(rates[0], rates[last]) < rates[high]:
        sentence += "; it peaks in the middle"

    return sentence + "."


def bar_insight(df: pd.DataFrame, candidate: Mapping[str, Any]) -> str:
    """
    Generate a plain-English explanation for
    a bar-chart recommendation.
    """

    x = candidate["x"]

    x_name = humanize_column_name(x)

    aggregation = candidate.get("aggregation", "count")

    if aggregation == "binned_rate":
        return binned_rate_insight(df, candidate)

    # -----------------------------------
    # Count bar
    # -----------------------------------

    if aggregation == "count":
        counts = df[x].dropna().value_counts()

        if counts.empty:
            return f"No usable {x_name} values were available."

        if counts.max() == counts.min():
            return f"{x_name} categories appear evenly represented."

        largest = _named_group(x_name, counts.index[0])

        smallest = _named_group(x_name, counts.index[-1])

        shares = counts / counts.sum()

        largest_share, smallest_share = _percents(shares.iloc[0], shares.iloc[-1])

        signal = candidate.get("components", {}).get("signal", 0)

        strength = signal_strength(signal)

        return (
            f"{x_name} categories show a {strength} "
            f"frequency imbalance: {largest} is the most "
            f"common ({largest_share} of rows), while {smallest} is the "
            f"least common ({smallest_share})."
        )

    # -----------------------------------
    # Mean bar
    # -----------------------------------

    y = candidate["y"]

    y_name = humanize_column_name(y)

    clean = df[[x, y]].copy()

    clean[y] = coerce_numeric_or_boolean(clean[y])

    clean = clean.dropna(subset=[x, y])

    means = clean.groupby(x)[y].mean().sort_values()

    if means.empty:
        return "No usable values were available for this comparison."

    if len(means) == 1:
        return f"There is only one usable {x_name} group."

    lowest_group = _named_group(x_name, means.index[0])
    highest_group = _named_group(x_name, means.index[-1])

    if means_are_rates(clean[y]):
        # A yes/no outcome: its mean is a rate, so say it as one.
        if means.iloc[0] == means.iloc[-1]:
            return (
                f"{y_name} is the same ({_percent(means.iloc[0])}) "
                f"for every {x_name} group."
            )
        highest_rate, lowest_rate, overall_rate = _percents(
            means.iloc[-1], means.iloc[0], clean[y].mean()
        )
        if len(means) == 2:
            return (
                f"{y_name} is {highest_rate} for {highest_group} "
                f"against {lowest_rate} for {lowest_group} "
                f"({overall_rate} overall)."
            )
        return (
            f"{y_name} is highest for {highest_group} ({highest_rate}) "
            f"and lowest for {lowest_group} ({lowest_rate}), "
            f"against {overall_rate} overall."
        )

    lowest_value, highest_value = _values(
        means.iloc[0], means.iloc[-1], currency=is_currency_column(y)
    )

    if means.iloc[0] == means.iloc[-1]:
        return (
            f"Average {y_name} is the same ({lowest_value}) for every {x_name} group."
        )

    if len(means) == 2:
        return (
            f"Average {y_name} is {highest_value} for {highest_group} against "
            f"{lowest_value} for {lowest_group}."
        )

    return (
        f"Average {y_name} is highest for {highest_group} ({highest_value}) "
        f"and lowest for {lowest_group} ({lowest_value})."
    )


def heatmap_insight(df: pd.DataFrame, candidate: Mapping[str, Any]) -> str:
    """
    "100% of rows with Species Chinstrap have Island Dream, against 36% of
    all rows (moderate association, Cramér's V 0.66)." The cell picked is the one whose share
    within its x category stands furthest above that y category's overall
    share. Without a reliable association, says the spread is similar.
    """

    x_name = humanize_column_name(candidate["x"])
    y_name = humanize_column_name(candidate["y"])
    statistics = candidate.get("statistics", {})
    cramers_v = float(statistics.get("cramers_v", 0))

    counts, shares = heatmap_shares(df, candidate["x"], candidate["y"])

    if counts.empty or candidate.get("components", {}).get("signal", 0) <= 0:
        return f"{y_name} is spread about the same way in every {x_name} group."

    overall = counts.sum(axis=1) / counts.to_numpy().sum()
    lift = shares.sub(overall, axis=0)
    y_category, x_category = lift.stack().idxmax()

    within, across = _percents(
        float(shares.loc[y_category, x_category]), float(overall[y_category])
    )

    return (
        f"{within} of rows with {x_name} "
        f"{format_group_label(x_category)} have {y_name} "
        f"{format_group_label(y_category)}, against "
        f"{across} of all rows "
        f"({relationship_strength(cramers_v)} association, "
        f"Cramér's V {cramers_v:.2f})."
    )


def _named_group(x_name: str, value: object) -> str:
    """A group label, with the column name in front when the label is a
    number or a single character ("Pclass 1" rather than "1", "Embarked C"
    rather than "C")."""

    label = format_group_label(value)
    if len(label) == 1:
        return f"{x_name} {label}"
    try:
        float(label)
    except ValueError:
        return label
    return f"{x_name} {label}"


def _values(low: float, high: float, *, currency: bool = False) -> tuple[str, str]:
    """
    Two values to compare: one decimal for 1 or more, two significant digits
    below 1 (0.71 and 0.30, not 0.7 and 0.3), and zero shown like the other
    value; for currency, whole dollars from $100 and cents below. Both get
    more decimals (up to six more) while they would otherwise read the same.
    """

    low_decimals = _decimals(low if low != 0 else high, currency)
    high_decimals = _decimals(high if high != 0 else low, currency)
    for extra in range(7):
        if extra:
            low_decimals = high_decimals = max(low_decimals, high_decimals) + 1
        low_text = f"{low:,.{low_decimals}f}"
        high_text = f"{high:,.{high_decimals}f}"
        if low == high or _read(low_text) != _read(high_text):
            break

    if currency:
        # Plain text; the app escapes "$" where it renders Markdown.
        return _dollars(low_text), _dollars(high_text)
    return low_text, high_text


def _decimals(value: float, currency: bool) -> int:
    size = abs(value)
    if currency:
        return 0 if size >= 100 else 2
    if size >= 1 or size == 0:
        return 1
    return 1 - math.floor(math.log10(size))


def _read(text: str) -> float:
    return float(text.replace(",", ""))


def _dollars(text: str) -> str:
    return f"-${text[1:]}" if text.startswith("-") else f"${text}"


def _percent(share: float) -> str:
    """A share as a percentage, with one decimal near 0% and 100% so a rate
    that is neither never reads as one ("<0.1%" and ">99.9%" where even one
    decimal would round to 0.0% or 100.0%)."""

    if 0 < share < 0.0005:
        return "<0.1%"
    if 0.9995 <= share < 1:
        return ">99.9%"
    if 0 < share < 0.01 or 0.99 < share < 1:
        return f"{share:.1%}"
    return f"{share:.0%}"


def _percents(high: float, low: float, *others: float) -> tuple[str, ...]:
    """Percentages for two different shares (and any others alongside them),
    with a decimal added while the two would read as equal: "14.4% ... 14.1%",
    not "14% ... 14%"."""

    texts = tuple(_percent(share) for share in (high, low, *others))
    decimals = 1
    while high != low and texts[0] == texts[1] and decimals <= 4:
        texts = tuple(f"{share:.{decimals}%}" for share in (high, low, *others))
        decimals += 1
    return texts


def plain_english_insight(df: pd.DataFrame, candidate: Mapping[str, Any]) -> str:
    """
    Generate the most useful plain-English
    takeaway for a recommendation.
    """

    # The rows the score was computed from: +/-inf in a numeric column is
    # read as a missing value (issue #70).
    # (Scatter, line and histogram takeaways read only the scores, so callers
    # may pass no table for them.)
    if df is not None:
        columns = [candidate.get(key) for key in ("x", "y", "group")]
        df = finite_frame(df, [c for c in columns if c is not None])

    chart = candidate["chart"]

    if chart == "scatter":
        return scatter_insight(candidate)

    if chart == "line":
        return line_insight(candidate)

    if chart == "box":
        return box_insight(df, candidate)

    if chart == "histogram":
        return histogram_insight(candidate)

    if chart == "bar":
        return bar_insight(df, candidate)

    if chart == "heatmap":
        return heatmap_insight(df, candidate)

    return (
        "This visualization was selected because "
        "it combines strong chart suitability with "
        "a potentially useful pattern."
    )
