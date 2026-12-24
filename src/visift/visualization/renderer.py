import math
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from visift.binning import binned_rate_table
from visift.row_usage import SEPARATOR, RowUsage, usable_rows, wrap_parts
from visift.scoring.heatmap import contingency_table
from visift.semantic_types import calendar_levels
from visift.value_normalization import means_are_rates, offsets_differ

# ==================================================
# THEME
# ==================================================

NEON_GREEN = "#39FF14"
NEON_GREEN_SOFT = "#7CFF5B"
TEXT_LIGHT = "#E8FFE8"
TEXT_MUTED = "#9CB39C"
BG_BLACK = "#000000"
BG_PANEL = "#050505"
GRID_COLOR = "#1A1A1A"

# Distinct, bright-on-black colors for grouped charts (one per group).
GROUP_COLORS = (
    "#39FF14",  # neon green
    "#FF4FD8",  # magenta
    "#33C7FF",  # sky blue
    "#FFB000",  # amber
    "#B388FF",  # lavender
    "#FF5C5C",  # coral
    "#00E5C0",  # teal
    "#F4F4F4",  # near white
)


# ==================================================
# HISTOGRAM DISPLAY SETTINGS
# ==================================================

# Fraction trimmed from a tail when an extreme
# outlier would otherwise destroy the chart scale.
HISTOGRAM_TRIM_QUANTILE = 0.01

# A tail is considered extreme only when the
# distance from the percentile boundary to the
# extreme value is much larger than the central
# 98% span.
HISTOGRAM_EXTREME_TAIL_MULTIPLIER = 4.0

# Do not automatically trim very small datasets.
HISTOGRAM_MIN_TRIM_SAMPLE = 100


def apply_plot_theme(fig: go.Figure) -> go.Figure:
    """
    Apply the shared black + neon-green
    Plotly appearance.
    """

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=BG_BLACK,
        plot_bgcolor=BG_BLACK,
        font=dict(color=TEXT_LIGHT),
        title_font=dict(color=NEON_GREEN, size=18),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=TEXT_LIGHT)),
        xaxis=dict(
            gridcolor=GRID_COLOR,
            zerolinecolor=GRID_COLOR,
            linecolor=GRID_COLOR,
            tickfont=dict(color=TEXT_MUTED),
            title_font=dict(color=TEXT_LIGHT),
        ),
        yaxis=dict(
            gridcolor=GRID_COLOR,
            zerolinecolor=GRID_COLOR,
            linecolor=GRID_COLOR,
            tickfont=dict(color=TEXT_MUTED),
            title_font=dict(color=TEXT_LIGHT),
        ),
    )

    return fig


# ==================================================
# DISPLAY HELPERS
# ==================================================

CURRENCY_TERMS = {
    "revenue",
    "profit",
    "price",
    "cost",
    "sales",
    "spend",
    "income",
    "salary",
    "amount",
    "budget",
    "expense",
}


# A trailing unit token is shown in parentheses: body_mass_g -> "Body Mass (g)".
# Conservative on purpose: single letters are ambiguous ("x", "h"), except g,
# and "min" is left out because temp_min / temp_max usually mean minimum.
UNIT_SUFFIXES = {
    "mm": "mm",
    "cm": "cm",
    "km": "km",
    "g": "g",
    "kg": "kg",
    "mg": "mg",
    "lb": "lb",
    "lbs": "lbs",
    "oz": "oz",
    "ms": "ms",
    "sec": "sec",
    "hr": "hr",
    "hrs": "hrs",
    "pct": "%",
    "usd": "USD",
    "kwh": "kWh",
}


def humanize_column_name(name: object) -> str:
    """
    Convert a raw column name into a cleaner human-readable label. A trailing
    unit (from UNIT_SUFFIXES) becomes a parenthesized suffix:
    bill_depth_mm -> "Bill Depth (mm)", growth_pct -> "Growth (%)".
    """

    words = str(name).replace("_", " ").split()
    unit = UNIT_SUFFIXES.get(words[-1].lower()) if len(words) >= 2 else None

    if unit is None:
        return str(name).replace("_", " ").strip().title()

    return f"{' '.join(words[:-1]).title()} ({unit})"


def is_currency_column(column_name: object) -> bool:
    """
    Infer whether a numeric column likely
    represents currency based on its name.
    """

    name = str(column_name).lower()

    return any(term in name for term in CURRENCY_TERMS)


# A yes/no outcome's average, drawn as a rate.
RATE_TICK_FORMAT = ".0%"


def rate_axis_title(column: object) -> str:
    """Axis title of a yes/no outcome's rate: "Churned rate"."""

    return f"{humanize_column_name(column)} rate"


def is_rate_chart(df: pd.DataFrame, candidate: Mapping[str, Any]) -> bool:
    """
    True for a bar of a yes/no outcome's average, drawn as a rate (percent
    ticks, "{Outcome} rate"): every binned-rate bar, and a mean bar whose
    outcome values (the chart's usable rows) are all 1 or 0.
    """

    if candidate.get("chart") != "bar" or "y" not in candidate:
        return False
    aggregation = candidate.get("aggregation", "count")
    if aggregation == "count":
        return False
    if aggregation == "binned_rate":
        return True
    return means_are_rates(mean_bar_data(df, candidate).frame[candidate["y"]])


def visualization_title(
    candidate: Mapping[str, Any], df: pd.DataFrame | None = None
) -> str:
    """
    Generate a user-facing visualization title. With df, a bar of a yes/no
    outcome's average is titled as the rate it shows ("Churned rate by
    Region"); binned-rate bars always are.
    """

    chart = candidate["chart"]

    x = humanize_column_name(candidate["x"])

    y = humanize_column_name(candidate["y"]) if "y" in candidate else None

    if chart == "scatter":
        return f"{y} vs {x}"

    if chart == "line":
        return f"{y} Over {x}"

    if chart == "histogram":
        return f"Distribution of {x}"

    if chart == "box":
        return f"{y} by {x}"

    if chart == "bar":
        if candidate.get("aggregation") == "binned_rate":
            return f"{y} rate by {x} (binned)"

        if df is not None and is_rate_chart(df, candidate):
            return f"{y} rate by {x}"

        if "y" in candidate:
            return f"Average {y} by {x}"

        return f"{x} Distribution"

    if chart == "heatmap":
        return f"{y} by {x}"

    return "Visualization"


# ==================================================
# NUMBER FORMATTING
# ==================================================


def numeric_tick_format(series: pd.Series) -> str:
    """
    Choose an axis tick format based on the
    magnitude of the numeric values.
    """

    clean = pd.to_numeric(series, errors="coerce").dropna()

    if clean.empty:
        return ",.2f"

    maximum = clean.abs().max()

    if maximum >= 10000:
        return ".3s"

    if maximum >= 1000:
        return ",.0f"

    if maximum >= 100:
        return ",.0f"

    if maximum >= 10:
        return ",.1f"

    return ",.2f"


def hover_number_format(series: pd.Series) -> str:
    """
    Choose a more precise number format for
    hover tooltips.
    """

    clean = pd.to_numeric(series, errors="coerce").dropna()

    if clean.empty:
        return ",.2f"

    integer_like = (clean - clean.round()).abs().max() < 1e-9

    if integer_like:
        return ",.0f"

    return ",.2f"


def hover_numeric_value(column_name: str, series: pd.Series, variable: str) -> str:
    """
    Construct a Plotly hover-template value
    for a numeric variable.
    """

    number_format = hover_number_format(series)

    prefix = "$" if is_currency_column(column_name) else ""

    return f"{prefix}%{{{variable}:{number_format}}}"


def apply_numeric_axis_format(
    fig: go.Figure, axis: str, column_name: str, series: pd.Series
) -> None:
    """
    Apply clean number formatting to one
    Plotly axis.
    """

    tick_format = numeric_tick_format(series)

    prefix = "$" if is_currency_column(column_name) else ""

    settings = {"tickformat": tick_format, "tickprefix": prefix}

    if axis == "x":
        fig.update_xaxes(**settings)

    elif axis == "y":
        fig.update_yaxes(**settings)


# ==================================================
# SCATTERPLOT
# ==================================================


def calculate_linear_trend(data: pd.DataFrame, x: str, y: str) -> dict[str, Any] | None:
    """
    Calculate a simple OLS linear trendline
    and R-squared without requiring statsmodels.
    """

    if len(data) < 3:
        return None

    if data[x].nunique() <= 1 or data[y].nunique() <= 1:
        return None

    x_values = data[x]
    y_values = data[y]

    x_mean = x_values.mean()
    y_mean = y_values.mean()

    denominator = ((x_values - x_mean) ** 2).sum()

    if denominator == 0:
        return None

    slope = ((x_values - x_mean) * (y_values - y_mean)).sum() / denominator

    intercept = y_mean - slope * x_mean

    predictions = slope * x_values + intercept

    total_variation = ((y_values - y_mean) ** 2).sum()

    residual_variation = ((y_values - predictions) ** 2).sum()

    r_squared: float

    if total_variation == 0:
        r_squared = 0

    else:
        r_squared = 1 - residual_variation / total_variation

    line_x = [x_values.min(), x_values.max()]

    line_y = [slope * line_x[0] + intercept, slope * line_x[1] + intercept]

    return {"x": line_x, "y": line_y, "r_squared": r_squared}


def prepare_grouped_scatter(
    df: pd.DataFrame, candidate: Mapping[str, Any]
) -> go.Figure:
    """
    Scatter colored by a grouping column, with an OLS trend line per group
    and a dashed overall trend line: the Simpson's paradox view.
    """

    x = candidate["x"]
    y = candidate["y"]
    group = candidate["group"]

    data = grouped_scatter_data(df, candidate)
    clean = data.frame

    fig = go.Figure()
    groups = sorted(clean[group].unique())

    for index, level in enumerate(groups):
        part = clean[clean[group] == level]
        color = GROUP_COLORS[index % len(GROUP_COLORS)]

        fig.add_trace(
            go.Scatter(
                x=part[x],
                y=part[y],
                mode="markers",
                name=f"{level}",
                legendgroup=level,
                marker=dict(color=color, size=7, opacity=0.6, line=dict(width=0)),
                hovertemplate=(
                    f"<b>{humanize_column_name(group)}</b>: {level}<br>"
                    f"<b>{humanize_column_name(x)}</b>: %{{x}}<br>"
                    f"<b>{humanize_column_name(y)}</b>: %{{y}}<extra></extra>"
                ),
            )
        )

        trend = calculate_linear_trend(part, x, y)

        if trend is not None:
            fig.add_trace(
                go.Scatter(
                    x=trend["x"],
                    y=trend["y"],
                    mode="lines",
                    name=f"{level} trend",
                    legendgroup=level,
                    showlegend=False,
                    line=dict(color=color, width=3),
                    hoverinfo="skip",
                )
            )

    overall = calculate_linear_trend(clean, x, y)

    if overall is not None:
        fig.add_trace(
            go.Scatter(
                x=overall["x"],
                y=overall["y"],
                mode="lines",
                name="All rows (overall trend)",
                line=dict(color=TEXT_LIGHT, width=2, dash="dash"),
                hoverinfo="skip",
            )
        )

    fig.update_layout(
        title=f"{humanize_column_name(x)} vs {humanize_column_name(y)} "
        f"by {humanize_column_name(group)}",
        xaxis_title=humanize_column_name(x),
        yaxis_title=humanize_column_name(y),
        legend_title_text=humanize_column_name(group),
    )

    apply_numeric_axis_format(fig, "x", x, clean[x])
    apply_numeric_axis_format(fig, "y", y, clean[y])

    attach_row_usage(fig, data.usage)

    return fig


def prepare_scatter(df: pd.DataFrame, candidate: Mapping[str, Any]) -> go.Figure:
    """
    Build a scatterplot with a linear trendline.

    Very large datasets are sampled for rendering
    performance, but the trendline is calculated
    using the complete dataset.
    """

    x = candidate["x"]
    y = candidate["y"]

    # Usable rows, the drawn sample (at most SCATTER_MAX_POINTS) and the
    # trend line fitted on every usable row.
    data = scatter_data(df, candidate)

    clean = data.frame

    display_data = data.plot

    opacity = 0.45 if len(display_data) > 1000 else 0.72

    fig = px.scatter(
        display_data,
        x=x,
        y=y,
        title=visualization_title(candidate, df),
        labels={x: humanize_column_name(x), y: humanize_column_name(y)},
        render_mode="auto",
    )

    # -----------------------------------
    # Neon scatter points
    # -----------------------------------

    fig.update_traces(
        marker=dict(color=NEON_GREEN, size=7, opacity=opacity, line=dict(width=0)),
        selector=dict(mode="markers"),
    )

    x_hover = hover_numeric_value(x, clean[x], "x")

    y_hover = hover_numeric_value(y, clean[y], "y")

    fig.update_traces(
        hovertemplate=(
            f"<b>{humanize_column_name(x)}</b>: "
            f"{x_hover}"
            "<br>"
            f"<b>{humanize_column_name(y)}</b>: "
            f"{y_hover}"
            "<extra></extra>"
        ),
        selector=dict(mode="markers"),
    )

    # -----------------------------------
    # Linear trendline
    # -----------------------------------

    trend = data.extra["trend"]

    if trend is not None:
        fig.add_trace(
            go.Scatter(
                x=trend["x"],
                y=trend["y"],
                mode="lines",
                name=(f"Linear trend (R² = {trend['r_squared']:.2f})"),
                line=dict(color=NEON_GREEN_SOFT, width=2, dash="dash"),
                hoverinfo="skip",
            )
        )

    # -----------------------------------
    # Axis formatting
    # -----------------------------------

    apply_numeric_axis_format(fig, "x", x, clean[x])

    apply_numeric_axis_format(fig, "y", y, clean[y])

    # The row line (render_candidate) says how many points are drawn.
    attach_row_usage(fig, data.usage)

    return fig


# ==================================================
# LINE CHART
# ==================================================


def prepare_datetime_line_data(
    clean: pd.DataFrame, x: str, y: str
) -> tuple[pd.DataFrame, str | None]:
    """
    Sort and optionally aggregate datetime data
    to make dense line charts easier to read.

    Returns:
        data
        aggregation label
    """

    (result, label, _) = datetime_line_points(clean, x, y)

    return (result, label)


def datetime_line_points(
    clean: pd.DataFrame, x: str, y: str
) -> tuple[pd.DataFrame, str | None, int]:
    """
    prepare_datetime_line_data plus the number of weeks or months with no
    rows (they get no point, so the line runs straight across them).
    """

    clean = clean.sort_values(x)

    unique_points = clean[x].nunique()

    # -----------------------------------
    # Sparse time series:
    # preserve original observations.
    # -----------------------------------

    if unique_points <= 100:
        # groupby(as_index=False)[y].mean() is a DataFrame; the stubs say Series.
        result = clean.groupby(x, as_index=False)[y].mean().sort_values(x)  # type: ignore[call-overload]

        return (result, None, 0)

    date_span = (clean[x].max() - clean[x].min()).days

    # -----------------------------------
    # Long / dense time series:
    # monthly average.
    # Medium-density time series:
    # weekly average.
    # -----------------------------------

    if date_span > 365 or unique_points > 180:
        (rule, label) = ("MS", "Monthly average")

    else:
        (rule, label) = ("W", "Weekly average")

    periods = clean.set_index(x)[y].resample(rule).mean()

    result = periods.dropna().reset_index()

    return (result, label, int(periods.isna().sum()))


def prepare_line(df: pd.DataFrame, candidate: Mapping[str, Any]) -> go.Figure:
    """
    Build a temporal line chart.

    Dense datetime series are automatically
    aggregated for readability.
    """

    x = candidate["x"]
    y = candidate["y"]

    # Numeric temporal values such as year are averaged per value; dates
    # per value, week or month (datetime_line_points).
    data = line_data(df, candidate)

    plot_data = data.plot

    aggregation_label = data.extra["aggregation_label"]

    datetime_axis = data.extra["datetime_axis"]

    x_label = humanize_column_name(x)

    if data.extra["in_utc"]:
        x_label = f"{x_label} (UTC)"

    title = visualization_title(candidate, df)

    if aggregation_label:
        title = f"{title}<br><sup>{aggregation_label}</sup>"

    fig = px.line(
        plot_data,
        x=x,
        y=y,
        title=title,
        labels={x: x_label, y: humanize_column_name(y)},
        markers=(len(plot_data) <= 60),
    )

    # -----------------------------------
    # Neon line
    # -----------------------------------

    fig.update_traces(
        line=dict(color=NEON_GREEN, width=3), marker=dict(color=NEON_GREEN, size=6)
    )

    y_hover = hover_numeric_value(y, plot_data[y], "y")

    if datetime_axis:
        if aggregation_label == "Monthly average":
            x_hover = "%{x|%b %Y}"

        else:
            x_hover = "%{x|%b %d, %Y}"

    else:
        x_hover = "%{x}"

    fig.update_traces(
        hovertemplate=(
            f"<b>{x_label}</b>: "
            f"{x_hover}"
            "<br>"
            f"<b>{humanize_column_name(y)}</b>: "
            f"{y_hover}"
            "<extra></extra>"
        )
    )

    if datetime_axis:
        fig.update_xaxes(type="date")

    apply_numeric_axis_format(fig, "y", y, plot_data[y])

    fig.update_layout(hovermode="x unified")

    attach_row_usage(fig, data.usage)

    return fig


# ==================================================
# HISTOGRAM
# ==================================================


def histogram_bin_count(series: pd.Series) -> int:
    """
    Estimate a useful histogram bin count using
    the Freedman-Diaconis rule.

    Falls back to square-root binning when needed.
    """

    clean = pd.to_numeric(series, errors="coerce").dropna()

    n = len(clean)

    if n < 2:
        return 10

    q1 = clean.quantile(0.25)

    q3 = clean.quantile(0.75)

    iqr = q3 - q1

    data_range = clean.max() - clean.min()

    if iqr > 0 and data_range > 0:
        bin_width = 2 * iqr * (n ** (-1 / 3))

        if bin_width > 0:
            bins = math.ceil(data_range / bin_width)

        else:
            bins = int(math.sqrt(n))

    else:
        bins = int(math.sqrt(n))

    return max(10, min(bins, 60))


def prepare_histogram_display_data(
    series: pd.Series,
) -> tuple[pd.Series, dict[str, Any]]:
    """
    Prepare histogram data for visualization.

    Extremely distant tails can make an otherwise
    informative histogram collapse into one visible
    bar. When that happens, trim only the displayed
    range while preserving the full dataset for
    scoring.

    Trimming is intentionally conservative. A tail
    is only hidden when its distance from the central
    distribution is much larger than the span of the
    central 98% of observations.
    """

    clean = pd.to_numeric(series, errors="coerce").dropna()

    # Infinite values can't be drawn on an axis; the scorer still sees them.
    clean = clean[clean.abs() != math.inf]

    info: dict[str, Any] = {
        "trimmed": False,
        "trim_lower": False,
        "trim_upper": False,
        "lower_bound": None,
        "upper_bound": None,
        "excluded_below": 0,
        "excluded_above": 0,
        "excluded_total": 0,
    }

    if len(clean) < HISTOGRAM_MIN_TRIM_SAMPLE or clean.nunique() < 3:
        return (clean, info)

    lower_quantile = HISTOGRAM_TRIM_QUANTILE

    upper_quantile = 1 - HISTOGRAM_TRIM_QUANTILE

    lower_bound = clean.quantile(lower_quantile)

    upper_bound = clean.quantile(upper_quantile)

    central_span = upper_bound - lower_bound

    if not math.isfinite(float(central_span)) or central_span <= 0:
        return (clean, info)

    minimum = clean.min()
    maximum = clean.max()

    lower_tail_distance = lower_bound - minimum

    upper_tail_distance = maximum - upper_bound

    trim_lower = lower_tail_distance > (
        HISTOGRAM_EXTREME_TAIL_MULTIPLIER * central_span
    )

    trim_upper = upper_tail_distance > (
        HISTOGRAM_EXTREME_TAIL_MULTIPLIER * central_span
    )

    if not (trim_lower or trim_upper):
        return (clean, info)

    mask = pd.Series(True, index=clean.index)

    if trim_lower:
        mask &= clean >= lower_bound

    if trim_upper:
        mask &= clean <= upper_bound

    display_data = clean[mask]

    # -----------------------------------
    # Safety fallback:
    # never trim into an unusable plot.
    # -----------------------------------

    if len(display_data) < 10 or display_data.nunique() < 2:
        return (clean, info)

    excluded_below = int((clean < lower_bound).sum()) if trim_lower else 0

    excluded_above = int((clean > upper_bound).sum()) if trim_upper else 0

    info = {
        "trimmed": True,
        "trim_lower": trim_lower,
        "trim_upper": trim_upper,
        "lower_bound": (float(lower_bound) if trim_lower else None),
        "upper_bound": (float(upper_bound) if trim_upper else None),
        "excluded_below": excluded_below,
        "excluded_above": excluded_above,
        "excluded_total": (excluded_below + excluded_above),
    }

    return (display_data, info)


def format_histogram_bound(column_name: str, value: float) -> str:
    """
    Format a histogram display boundary for
    a user-facing annotation.
    """

    prefix = "$" if is_currency_column(column_name) else ""

    if abs(value) >= 100:
        formatted = f"{value:,.0f}"

    elif abs(value) >= 10:
        formatted = f"{value:,.1f}"

    else:
        formatted = f"{value:,.2f}"

    return f"{prefix}{formatted}"


def histogram_display_note(column_name: str, info: dict[str, Any]) -> str | None:
    """
    Generate a transparent explanation when
    extreme observations are omitted only from
    histogram rendering.
    """

    if not info["trimmed"]:
        return None

    excluded = info["excluded_total"]

    observation_word = "observation" if excluded == 1 else "observations"

    # -----------------------------------
    # Upper tail only
    # -----------------------------------

    if info["trim_upper"] and not info["trim_lower"]:
        upper = format_histogram_bound(column_name, info["upper_bound"])

        return (
            "Display limited to the "
            f"99th percentile (≤ {upper}); "
            f"{excluded:,} extreme "
            f"{observation_word} hidden."
        )

    # -----------------------------------
    # Lower tail only
    # -----------------------------------

    if info["trim_lower"] and not info["trim_upper"]:
        lower = format_histogram_bound(column_name, info["lower_bound"])

        return (
            "Display limited from the "
            f"1st percentile (≥ {lower}); "
            f"{excluded:,} extreme "
            f"{observation_word} hidden."
        )

    # -----------------------------------
    # Both tails
    # -----------------------------------

    lower = format_histogram_bound(column_name, info["lower_bound"])

    upper = format_histogram_bound(column_name, info["upper_bound"])

    return (
        "Display limited to the central "
        f"98% ({lower} to {upper}); "
        f"{excluded:,} extreme "
        f"{observation_word} hidden."
    )


def prepare_histogram(df: pd.DataFrame, candidate: Mapping[str, Any]) -> go.Figure:
    """
    Build a histogram with automatic
    distribution-aware binning.

    Extremely distant tails are omitted only
    from the displayed histogram when they would
    otherwise destroy the useful visual scale.

    The recommendation scorer still receives
    the complete, unmodified dataset.
    """

    x = candidate["x"]

    data = histogram_data(df, candidate)

    (display_data, display_info) = (data.plot, data.extra["display_info"])

    nbins = histogram_bin_count(display_data)

    plot_data = pd.DataFrame({x: display_data})

    fig = px.histogram(
        plot_data,
        x=x,
        nbins=nbins,
        title=visualization_title(candidate, df),
        labels={x: humanize_column_name(x), "count": "Count"},
    )

    # -----------------------------------
    # Neon histogram bars
    # -----------------------------------

    fig.update_traces(
        marker=dict(color=NEON_GREEN, line=dict(color=BG_BLACK, width=1)), opacity=0.82
    )

    x_hover = hover_numeric_value(x, display_data, "x")

    fig.update_traces(
        hovertemplate=(
            f"<b>{humanize_column_name(x)}</b>: "
            f"{x_hover}"
            "<br>"
            "<b>Count</b>: %{y:,}"
            "<extra></extra>"
        )
    )

    apply_numeric_axis_format(fig, "x", x, display_data)

    fig.update_yaxes(tickformat=",d", title="Count")

    # Display-only trimming is stated in the row line (render_candidate),
    # apart from the rows excluded for empty or unreadable values.
    fig.update_layout(meta={"histogram_trimmed": display_info["trimmed"]})

    attach_row_usage(fig, data.usage)

    return fig


# ==================================================
# CALENDAR AXES
# ==================================================


def apply_calendar_axis(fig: go.Figure, series: pd.Series) -> None:
    """
    Give a month, quarter or day-of-month axis one labelled tick per level,
    in calendar order (1, 2, ..., 31), rather than a numeric scale that
    labels only some of them.
    """

    levels = calendar_levels(series)

    if levels is None:
        return

    fig.update_xaxes(
        type="category",
        categoryorder="array",
        categoryarray=levels,
        tickmode="array",
        tickvals=levels,
        ticktext=[format_group_tick(level) for level in levels],
        tickangle=0,
        tickfont=dict(size=10 if len(levels) > 12 else 12),
    )


def format_group_tick(value: Any) -> str:
    """A whole number without a trailing .0 (7, not 7.0)."""

    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)

    return str(int(number)) if number.is_integer() else str(value)


# ==================================================
# BOX PLOT
# ==================================================


def box_category_order(clean: pd.DataFrame, x: str, y: str) -> list[Any]:
    """
    Determine a sensible category order.

    Numeric/ordinal groups preserve their natural
    order. Text categories are ordered by median.
    """

    if pd.api.types.is_bool_dtype(clean[x]):
        return sorted(clean[x].dropna().unique())

    if pd.api.types.is_numeric_dtype(clean[x]):
        return sorted(clean[x].dropna().unique())

    medians = clean.groupby(x)[y].median().sort_values(ascending=False)

    return list(medians.index)


def prepare_box(df: pd.DataFrame, candidate: Mapping[str, Any]) -> go.Figure:
    """
    Build a grouped box plot with sensible
    category ordering.
    """

    x = candidate["x"]
    y = candidate["y"]

    data = box_data(df, candidate)

    clean = data.frame

    category_order = data.extra["category_order"]

    fig = px.box(
        clean,
        x=x,
        y=y,
        points="outliers",
        title=visualization_title(candidate, df),
        labels={x: humanize_column_name(x), y: humanize_column_name(y)},
        category_orders={x: category_order},
    )

    # -----------------------------------
    # Neon box plot
    # -----------------------------------

    fig.update_traces(
        marker=dict(color=NEON_GREEN),
        line=dict(color=NEON_GREEN, width=2),
        fillcolor=("rgba(57,255,20,0.28)"),
    )

    apply_numeric_axis_format(fig, "y", y, clean[y])

    apply_calendar_axis(fig, clean[x])

    attach_row_usage(fig, data.usage)

    return fig


# ==================================================
# BAR CHART
# ==================================================


def prepare_bar(df: pd.DataFrame, candidate: Mapping[str, Any]) -> go.Figure:
    """
    Build either:

    - category count bar chart
    - category + numeric mean bar chart
    """

    x = candidate["x"]

    aggregation = candidate.get("aggregation", "count")

    # -----------------------------------
    # Count bar chart
    # -----------------------------------

    if aggregation == "count":
        data = count_bar_data(df, candidate)

        counts = data.plot

        fig = px.bar(
            counts,
            x=x,
            y="count",
            title=visualization_title(candidate, df),
            labels={x: humanize_column_name(x), "count": "Count"},
        )

        # -----------------------------------
        # Neon bars
        # -----------------------------------

        fig.update_traces(
            marker=dict(color=NEON_GREEN, line=dict(color=NEON_GREEN_SOFT, width=1)),
            opacity=0.85,
        )

        fig.update_traces(
            hovertemplate=(
                f"<b>{humanize_column_name(x)}</b>: "
                "%{x}"
                "<br>"
                "<b>Count</b>: %{y:,}"
                "<extra></extra>"
            )
        )

        fig.update_yaxes(tickformat=",d")

        apply_calendar_axis(fig, df[x])

        attach_row_usage(fig, data.usage)

        return fig

    # -----------------------------------
    # Binned-rate bar chart
    # -----------------------------------

    if aggregation == "binned_rate":
        return prepare_binned_rate_bar(df, candidate)

    # -----------------------------------
    # Category + numeric mean bar chart
    # -----------------------------------

    y = candidate["y"]

    data = mean_bar_data(df, candidate)

    clean = data.frame

    grouped = data.plot

    # The average of a yes/no outcome is its rate: shown as one, in percent.
    rate = means_are_rates(clean[y])
    y_name = rate_axis_title(y) if rate else f"Average {humanize_column_name(y)}"

    fig = px.bar(
        grouped,
        x=x,
        y=y,
        title=visualization_title(candidate, df),
        labels={x: humanize_column_name(x), y: y_name},
    )

    # -----------------------------------
    # Neon bars
    # -----------------------------------

    fig.update_traces(
        marker=dict(color=NEON_GREEN, line=dict(color=NEON_GREEN_SOFT, width=1)),
        opacity=0.85,
    )

    y_hover = "%{y:.1%}" if rate else hover_numeric_value(y, grouped[y], "y")

    fig.update_traces(
        hovertemplate=(
            f"<b>{humanize_column_name(x)}</b>: "
            "%{x}"
            "<br>"
            f"<b>{y_name}</b>: "
            f"{y_hover}"
            "<extra></extra>"
        )
    )

    if rate:
        fig.update_yaxes(tickformat=RATE_TICK_FORMAT, rangemode="tozero")
    else:
        apply_numeric_axis_format(fig, "y", y, grouped[y])

    apply_calendar_axis(fig, clean[x])

    attach_row_usage(fig, data.usage)

    return fig


def prepare_binned_rate_bar(
    df: pd.DataFrame, candidate: Mapping[str, Any]
) -> go.Figure:
    """Outcome rate by quantile bin of a numeric column, bins in order."""

    x = candidate["x"]
    y = candidate["y"]
    x_name = humanize_column_name(x)
    y_name = rate_axis_title(y)
    data = binned_rate_data(df, candidate)
    table = data.plot

    if table is None:
        table = pd.DataFrame({"bin": [], "rate": [], "count": []})

    fig = px.bar(
        table,
        x="bin",
        y="rate",
        title=visualization_title(candidate, df),
        labels={"bin": f"{x_name} (quantile bins)", "rate": y_name},
        custom_data=["count"],
    )

    fig.update_traces(
        marker=dict(color=NEON_GREEN, line=dict(color=NEON_GREEN_SOFT, width=1)),
        opacity=0.85,
        hovertemplate=(
            f"<b>{x_name}</b>: %{{x}}<br>"
            f"<b>{y_name}</b>: %{{y:.1%}}<br>"
            "<b>Rows</b>: %{customdata[0]:,}<extra></extra>"
        ),
    )
    fig.update_xaxes(type="category")
    fig.update_yaxes(tickformat=RATE_TICK_FORMAT, rangemode="tozero")

    attach_row_usage(fig, data.usage)

    return fig


# ==================================================
# HEATMAP (two category columns)
# ==================================================

HEATMAP_LOW = "#0B1F0B"
HEATMAP_HIGH = "#1F9E3A"
HEATMAP_MAX_ANNOTATED_CATEGORIES = 12


def heatmap_shares(
    df: pd.DataFrame, x: str, y: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    (counts, shares): the cross-tabulation of y (rows) by x (columns) over
    the rows where both are present, and each cell as a share of its x
    category, so every column sums to 1.
    """

    counts = contingency_table(df, x, y)
    totals = counts.sum(axis=0).replace(0, 1)

    return counts, counts / totals


def prepare_heatmap(df: pd.DataFrame, candidate: Mapping[str, Any]) -> go.Figure:
    """
    How the categories of y are spread within each category of x: each
    column of cells sums to 100%. Hover gives the row count behind a cell.
    """

    x = candidate["x"]
    y = candidate["y"]
    x_name = humanize_column_name(x)
    y_name = humanize_column_name(y)

    data = heatmap_data(df, candidate)
    counts, shares = data.plot

    x_labels = [str(value) for value in counts.columns]
    y_labels = [str(value) for value in counts.index]
    z = shares.to_numpy(dtype=float)
    n = counts.to_numpy()

    hover = [
        [
            (
                f"<b>{x_name}</b>: {x_labels[j]}<br>"
                f"<b>{y_name}</b>: {y_labels[i]}<br>"
                f"<b>Rows</b>: {int(n[i, j]):,}<br>"
                f"<b>Share of {x_name} {x_labels[j]}</b>: {z[i, j]:.0%}"
            )
            for j in range(len(x_labels))
        ]
        for i in range(len(y_labels))
    ]

    annotate = (
        len(x_labels) <= HEATMAP_MAX_ANNOTATED_CATEGORIES
        and len(y_labels) <= HEATMAP_MAX_ANNOTATED_CATEGORIES
    )
    text = [[f"{value:.0%}" if annotate else "" for value in row] for row in z]

    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=x_labels,
            y=y_labels,
            zmin=0,
            zmax=1,
            colorscale=[[0.0, HEATMAP_LOW], [1.0, HEATMAP_HIGH]],
            colorbar=dict(
                title=dict(text=f"Share of<br>{x_name}", font=dict(color=TEXT_LIGHT)),
                tickformat=".0%",
                tickfont=dict(color=TEXT_MUTED),
                outlinewidth=0,
            ),
            text=text,
            texttemplate="%{text}",
            textfont=dict(color=TEXT_LIGHT, size=12),
            customdata=hover,
            hovertemplate="%{customdata}<extra></extra>",
            xgap=2,
            ygap=2,
        )
    )

    apply_plot_theme(fig)
    fig.update_layout(
        title=visualization_title(candidate, df),
        height=int(min(720, max(360, 160 + 36 * len(y_labels)))),
    )
    fig.update_xaxes(type="category", showgrid=False, title_text=x_name)
    fig.update_yaxes(
        type="category", showgrid=False, autorange="reversed", title_text=y_name
    )

    attach_row_usage(fig, data.usage)

    return fig


# ==================================================
# CHART DATA AND ROW USAGE
# ==================================================

# A scatter draws at most this many points, a fixed-seed random sample of
# the usable rows; its trend line is fitted on all of them.
SCATTER_MAX_POINTS = 5000
SCATTER_SAMPLE_SEED = 42


@dataclass(frozen=True)
class ChartData:
    """
    What a chart is drawn from, prepared once.

    frame: the usable rows (chart columns only, converted as drawn).
    plot: what is drawn from them (a display sample, an aggregated frame,
        histogram values, a bin table, (counts, shares)); see each *_data.
    usage: the row accounting, computed from frame and plot.
    extra: other prepared values the figure needs (trend line, ordering).
    """

    frame: pd.DataFrame
    plot: Any
    usage: RowUsage
    extra: Mapping[str, Any] = field(default_factory=dict)


def _usable(
    df: pd.DataFrame, kinds: Mapping[Any, Any]
) -> tuple[pd.DataFrame, RowUsage]:
    """usable_rows with display names, and a RowUsage with no marks yet."""

    clean, excluded = usable_rows(df, kinds, humanize_column_name)

    return clean, RowUsage(available=len(df), used=len(clean), excluded=excluded)


def _count(value: int, singular: str, plural: str | None = None) -> str:
    return f"{value:,} {singular if value == 1 else (plural or singular + 's')}"


def scatter_data(df: pd.DataFrame, candidate: Mapping[str, Any]) -> ChartData:
    """Usable rows, the drawn sample, and the trend line over every usable row."""

    x = candidate["x"]
    y = candidate["y"]

    clean, usage = _usable(df, {x: "numeric", y: "numeric"})

    sampled = len(clean) > SCATTER_MAX_POINTS

    display = (
        clean.sample(n=SCATTER_MAX_POINTS, random_state=SCATTER_SAMPLE_SEED)
        if sampled
        else clean
    )

    trend = calculate_linear_trend(clean, x, y)

    if sampled:
        usage = replace(
            usage,
            drawn=len(display),
            trend_rows=len(clean) if trend is not None else None,
        )

    return ChartData(clean, display, usage, {"trend": trend})


def grouped_scatter_data(df: pd.DataFrame, candidate: Mapping[str, Any]) -> ChartData:
    """Usable rows (x, y and the group), the group as text; every row drawn."""

    group = candidate["group"]

    clean, usage = _usable(
        df, {candidate["x"]: "numeric", candidate["y"]: "numeric", group: "any"}
    )
    clean[group] = clean[group].astype(str)

    return ChartData(clean, clean, usage)


def line_data(df: pd.DataFrame, candidate: Mapping[str, Any]) -> ChartData:
    """
    Usable rows, then the mean of y per x value (numbers such as a year, or
    dates with at most 100 distinct values) or per week or month.
    """

    x = candidate["x"]
    y = candidate["y"]

    numeric_x = pd.api.types.is_numeric_dtype(df[x]) and not pd.api.types.is_bool_dtype(
        df[x]
    )

    clean, usage = _usable(
        df, {x: "numeric" if numeric_x else "datetime", y: "numeric"}
    )

    empty_periods = 0

    if numeric_x:
        plot = clean.groupby(x, as_index=False)[y].mean().sort_values(x)
        label = None

    else:
        (plot, label, empty_periods) = datetime_line_points(clean, x, y)

    points = len(plot)

    if label is None:
        aggregation = (
            f"averaged into {_count(points, 'point')}, "
            f"one per {humanize_column_name(x)}"
            if usage.used > points
            else None
        )
        period = None

    else:
        period = "month" if label == "Monthly average" else "week"
        aggregation = f"averaged into {_count(points, f'{period}ly point')}"

    usage = replace(
        usage,
        aggregation=aggregation,
        marks=points if aggregation else None,
        empty_periods=empty_periods,
        period=period,
    )

    return ChartData(
        clean,
        plot,
        usage,
        {
            "aggregation_label": label,
            "datetime_axis": not numeric_x,
            # The dates don't show the times in the file: their UTC offsets differ.
            "in_utc": not numeric_x and offsets_differ(df[x], clean[x]),
        },
    )


def histogram_data(df: pd.DataFrame, candidate: Mapping[str, Any]) -> ChartData:
    """
    Usable values, then the displayed values: far tails beyond the display
    range are left off the drawing (prepare_histogram_display_data).
    """

    x = candidate["x"]

    clean, usage = _usable(df, {x: "numeric"})

    (display, info) = prepare_histogram_display_data(clean[x])

    not_drawn: list[tuple[str, int]] = []

    if info["trimmed"] and info["excluded_below"]:
        lower = format_histogram_bound(x, info["lower_bound"])
        not_drawn.append(
            (f"below the displayed range (from {lower})", info["excluded_below"])
        )

    if info["trimmed"] and info["excluded_above"]:
        upper = format_histogram_bound(x, info["upper_bound"])
        not_drawn.append(
            (f"above the displayed range (up to {upper})", info["excluded_above"])
        )

    usage = replace(
        usage,
        used=len(display),
        not_drawn=tuple(not_drawn),
        aggregation="counted into bins",
    )

    return ChartData(clean, display, usage, {"display_info": info})


def box_data(df: pd.DataFrame, candidate: Mapping[str, Any]) -> ChartData:
    """Usable rows; one box per x category."""

    x = candidate["x"]
    y = candidate["y"]

    clean, usage = _usable(df, {x: "any", y: "numeric"})

    boxes = int(clean[x].nunique())

    usage = replace(
        usage,
        aggregation=(
            f"summarized into {_count(boxes, 'box', 'boxes')}, "
            f"one per {humanize_column_name(x)}"
        ),
        marks=boxes,
    )

    return ChartData(
        clean, clean, usage, {"category_order": box_category_order(clean, x, y)}
    )


def count_bar_data(df: pd.DataFrame, candidate: Mapping[str, Any]) -> ChartData:
    """Rows with an x value, counted per category."""

    x = candidate["x"]

    clean, usage = _usable(df, {x: "any"})

    counts = clean[x].value_counts().rename_axis(x).reset_index(name="count")

    # Numeric/ordinal categories should
    # preserve natural ordering.
    if pd.api.types.is_numeric_dtype(counts[x]):
        counts = counts.sort_values(x)

    else:
        counts = counts.sort_values("count", ascending=False)

    usage = replace(
        usage,
        aggregation=(
            f"counted into {_count(len(counts), 'bar')}, "
            f"one per {humanize_column_name(x)}"
        ),
        marks=len(counts),
    )

    return ChartData(clean, counts, usage)


def mean_bar_data(df: pd.DataFrame, candidate: Mapping[str, Any]) -> ChartData:
    """Usable rows (yes/no text read as 1/0), averaged per x category."""

    x = candidate["x"]
    y = candidate["y"]

    clean, usage = _usable(df, {x: "any", y: "numeric_or_boolean"})

    grouped = clean.groupby(x, as_index=False)[y].mean()

    # Numeric categories such as ordinal
    # ratings should remain naturally ordered.
    if pd.api.types.is_numeric_dtype(grouped[x]):
        grouped = grouped.sort_values(x)

    else:
        grouped = grouped.sort_values(y, ascending=False)

    usage = replace(
        usage,
        aggregation=(
            f"averaged into {_count(len(grouped), 'bar')}, "
            f"one per {humanize_column_name(x)}"
        ),
        marks=len(grouped),
    )

    return ChartData(clean, grouped, usage)


def binned_rate_data(df: pd.DataFrame, candidate: Mapping[str, Any]) -> ChartData:
    """
    Usable rows, averaged per quantile bin of x (binned_rate_table). plot is
    None when no bins can be formed; the usable rows are then not drawn.
    """

    x = candidate["x"]
    y = candidate["y"]

    clean, usage = _usable(df, {x: "numeric", y: "numeric_or_boolean"})

    table = binned_rate_table(clean, x, y)

    if table is None:
        if len(clean) and not set(clean[y].unique()) <= {0, 1}:
            reason = f"{humanize_column_name(y)} values other than 0 and 1"
        else:
            reason = f"too few distinct {humanize_column_name(x)} values for bins"

        usage = replace(
            usage, used=0, not_drawn=((reason, len(clean)),) if len(clean) else ()
        )

        return ChartData(clean, None, usage)

    usage = replace(
        usage,
        aggregation=(
            f"averaged into {_count(len(table), 'quantile bin')} "
            f"of {humanize_column_name(x)}"
        ),
        marks=len(table),
    )

    return ChartData(clean, table, usage)


def heatmap_data(df: pd.DataFrame, candidate: Mapping[str, Any]) -> ChartData:
    """Rows with both values, cross-tabulated; plot is (counts, shares)."""

    x = candidate["x"]
    y = candidate["y"]

    clean, usage = _usable(df, {x: "any", y: "any"})

    counts, shares = heatmap_shares(clean, x, y)

    cells = int(counts.size)

    usage = replace(
        usage,
        aggregation=(
            f"counted into {_count(cells, 'cell')}, each a share of its "
            f"{humanize_column_name(x)} column"
        ),
        marks=cells,
    )

    return ChartData(clean, (counts, shares), usage)


def chart_data(df: pd.DataFrame, candidate: Mapping[str, Any]) -> ChartData:
    """The data and row usage of any chart render_candidate draws."""

    chart = candidate["chart"]

    if chart == "scatter" and candidate.get("group"):
        return grouped_scatter_data(df, candidate)

    if chart == "scatter":
        return scatter_data(df, candidate)

    if chart == "line":
        return line_data(df, candidate)

    if chart == "histogram":
        return histogram_data(df, candidate)

    if chart == "box":
        return box_data(df, candidate)

    if chart == "bar":
        aggregation = candidate.get("aggregation", "count")

        if aggregation == "count":
            return count_bar_data(df, candidate)

        if aggregation == "binned_rate":
            return binned_rate_data(df, candidate)

        return mean_bar_data(df, candidate)

    if chart == "heatmap":
        return heatmap_data(df, candidate)

    raise ValueError(f"Unsupported chart type: {chart}")


def row_usage(df: pd.DataFrame, candidate: Mapping[str, Any]) -> RowUsage:
    """The row accounting of a chart, without building the figure."""

    return chart_data(df, candidate).usage


# The chart's header, written as the Plotly title anchored at the figure's
# left edge: the title (unless the page shows it as a heading) and, below it,
# the row line in small muted type. Plotly grows the top margin to fit it
# (title.automargin), and the legend sits under the plot, where Plotly grows
# the bottom margin to fit however many rows it wraps to. Nothing in the top
# margin depends on the legend or on the width, so nothing overlaps.
#
# Plotly can't wrap text, so both are wrapped by characters: the title to
# TITLE_WRAP_CHARACTERS, and the row line to CARD_WRAP_CHARACTERS when the
# chart can be narrow (a phone, a board column or a report grid card: about
# 300 px of text at 11 px).
CARD_WRAP_CHARACTERS = 44
TITLE_WRAP_CHARACTERS = 34
EXPORT_TITLE_WRAP_CHARACTERS = 60
AXIS_TITLE_WRAP_CHARACTERS = 28
ROW_LINE_SIZE = 11
TITLE_SIZE = 18


def attach_row_usage(fig: go.Figure, usage: RowUsage) -> None:
    """
    Store usage in fig.layout.meta["row_usage"] (beside any other meta) and
    write it under the title (see set_header).
    """

    meta = dict(fig.layout.meta) if isinstance(fig.layout.meta, dict) else {}
    meta["row_usage"] = usage.to_dict()
    fig.update_layout(meta=meta)


def _wrap_title(title: str, width: int) -> str:
    """Each <br>-separated line of title wrapped to about width characters
    at spaces (a word longer than width keeps its own line)."""

    lines: list[str] = []
    for line in title.split("<br>"):
        current = ""
        for word in line.split(" "):
            candidate = f"{current} {word}" if current else word
            if current and len(candidate) > width:
                lines.append(current)
                current = word
            else:
                current = candidate
        lines.append(current)
    return "<br>".join(lines)


def row_line(fig: go.Figure, wrap: int | None = None) -> list[str]:
    """The figure's row line, wrapped (to wrap characters, or the default)."""

    meta = fig.layout.meta if isinstance(fig.layout.meta, dict) else {}
    text = meta.get("row_usage", {}).get("text")
    if not text:
        return []
    parts = text.split(SEPARATOR)
    return wrap_parts(parts) if wrap is None else wrap_parts(parts, wrap)


def chart_title(fig: go.Figure) -> str:
    """The chart's own title (without the row line), as its builder set it."""

    meta = fig.layout.meta if isinstance(fig.layout.meta, dict) else {}
    if "title" in meta:
        return str(meta["title"])
    return str(fig.layout.title.text or "")


def _header_layout(text: str, heading: bool) -> dict[str, Any]:
    return {
        "text": text,
        "xref": "container",
        "x": 0,
        "xanchor": "left",
        "yref": "paper",
        "y": 1,
        "yanchor": "bottom",
        "pad": {"l": 10, "b": 8},
        "automargin": True,
        "font": (
            {"size": TITLE_SIZE, "color": NEON_GREEN}
            if heading
            else {"size": ROW_LINE_SIZE, "color": TEXT_MUTED}
        ),
    }


def _full_header(heading: str, rows: str) -> dict[str, Any]:
    """The title over the row line (in small muted type)."""

    if heading and rows:
        text = (
            f"{heading}<br><span style='font-size:{ROW_LINE_SIZE}px;"
            f"color:{TEXT_MUTED}'>{rows}</span>"
        )
    else:
        text = heading or rows
    return _header_layout(text, bool(heading))


def set_header(fig: go.Figure, *, title: bool = True, wrap: int | None = None) -> None:
    """
    Write the header: the chart's title (when title is True; pages that show
    it as a heading pass False) over the row line, wrapped to wrap characters
    (CARD_WRAP_CHARACTERS for a chart that can be narrow). Call it again to
    change either; it always starts from the chart's own title.

    With title False, the full header (title included) is kept in
    fig.layout.meta["export_title"]: a downloaded image uses it (see
    visift.visualization.png_export), so a PNG always names its chart.
    """

    meta = dict(fig.layout.meta) if isinstance(fig.layout.meta, dict) else {}
    own = chart_title(fig)
    meta["title"] = own

    rows = "<br>".join(row_line(fig, wrap))

    if title:
        meta.pop("export_title", None)
        shown = _full_header(_wrap_title(own, TITLE_WRAP_CHARACTERS), rows)
    else:
        # The downloaded image is PNG_WIDTH (900 px) wide whatever the
        # screen, so its header wraps to the default widths.
        meta["export_title"] = _full_header(
            _wrap_title(own, EXPORT_TITLE_WRAP_CHARACTERS), "<br>".join(row_line(fig))
        )
        shown = _header_layout(rows, False)

    fig.update_layout(meta=meta, title=shown, margin={"t": 10})


# ==================================================
# COMMON RENDERER
# ==================================================


def render_candidate(df: pd.DataFrame, candidate: Mapping[str, Any]) -> go.Figure:
    """
    Convert a recommendation into a
    polished Plotly visualization.
    """

    chart = candidate["chart"]

    if chart == "scatter" and candidate.get("group"):
        fig = prepare_grouped_scatter(df, candidate)

    elif chart == "scatter":
        fig = prepare_scatter(df, candidate)

    elif chart == "line":
        fig = prepare_line(df, candidate)

    elif chart == "histogram":
        fig = prepare_histogram(df, candidate)

    elif chart == "box":
        fig = prepare_box(df, candidate)

    elif chart == "bar":
        fig = prepare_bar(df, candidate)

    elif chart == "heatmap":
        fig = prepare_heatmap(df, candidate)

    else:
        raise ValueError(f"Unsupported chart type: {chart}")

    # -----------------------------------
    # Shared dimensions / spacing: the
    # title, the row line and the legend
    # share the top margin.
    # -----------------------------------

    fig.update_layout(
        margin={"l": 25, "r": 25, "b": 10},
        legend={
            "orientation": "h",
            "xref": "container",
            "yref": "container",
            "yanchor": "bottom",
            "y": 0,
            "xanchor": "left",
            "x": 0,
            # A legend title above the entries leaves them the full width.
            "title": {"side": "top"},
        },
    )

    # -----------------------------------
    # Apply dark neon theme
    # -----------------------------------

    fig = apply_plot_theme(fig)

    # A long axis title wraps rather than running past a short plot (a
    # narrow chart, or one whose header and legend take several lines).
    for axis in (fig.layout.xaxis, fig.layout.yaxis):
        text = axis.title.text
        if text and len(text) > AXIS_TITLE_WRAP_CHARACTERS and "<br>" not in text:
            axis.title.text = _wrap_title(text, AXIS_TITLE_WRAP_CHARACTERS)

    set_header(fig)

    # Keep grids subtle rather than
    # overwhelming the neon data.

    fig.update_xaxes(showgrid=False)

    fig.update_yaxes(showgrid=True, gridcolor=GRID_COLOR, zeroline=False)

    return fig


# ==================================================
# CORRELATION OVERVIEW
# ==================================================

# Diverging pair for rho: red for negative, blue for positive, a neutral gray
# at 0 (the dark-surface steps of the validated reference palette).
RHO_NEGATIVE = "#eb6263"
RHO_NEUTRAL = "#383838"
RHO_POSITIVE = "#338ced"

# Write the value in each cell only while the cells are large enough.
OVERVIEW_MAX_ANNOTATED_COLUMNS = 12


def render_correlation_overview(overview: Mapping[str, Any]) -> go.Figure:
    """
    Heatmap of visift.overview.correlation_overview(): Spearman rho between
    numeric columns, clustered, diagonal blank. Hover gives rho and the
    number of rows behind it.
    """

    columns = list(overview["columns"])
    rho = overview["rho"]
    rows = overview["rows"]
    labels = [humanize_column_name(c) for c in columns]
    z = rho.to_numpy(dtype=float)

    hover = [
        [
            (
                f"{labels[i]} vs {labels[j]}<br>"
                + (
                    f"ρ = {z[i, j]:+.2f} (n = {int(rows.iat[i, j]):,})"
                    if math.isfinite(z[i, j])
                    else ("same column" if i == j else "too few shared rows")
                )
            )
            for j in range(len(columns))
        ]
        for i in range(len(columns))
    ]

    annotate = len(columns) <= OVERVIEW_MAX_ANNOTATED_COLUMNS
    text = [
        [f"{value:.2f}" if annotate and math.isfinite(value) else "" for value in row]
        for row in z
    ]

    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=labels,
            y=labels,
            zmin=-1,
            zmax=1,
            colorscale=[[0.0, RHO_NEGATIVE], [0.5, RHO_NEUTRAL], [1.0, RHO_POSITIVE]],
            colorbar=dict(
                title=dict(text="Spearman ρ", font=dict(color=TEXT_LIGHT)),
                tickvals=[-1, -0.5, 0, 0.5, 1],
                tickfont=dict(color=TEXT_MUTED),
                outlinewidth=0,
            ),
            text=text,
            texttemplate="%{text}",
            textfont=dict(color=TEXT_LIGHT, size=11),
            customdata=hover,
            hovertemplate="%{customdata}<extra></extra>",
            xgap=2,
            ygap=2,
            hoverongaps=False,
        )
    )

    size = len(columns)
    apply_plot_theme(fig)
    fig.update_layout(
        title="Correlation overview (Spearman ρ)",
        height=int(min(820, max(380, 140 + 30 * size))),
        margin=dict(l=10, r=10, t=60, b=10),
    )
    fig.update_xaxes(showgrid=False, tickangle=-45, side="bottom")
    fig.update_yaxes(showgrid=False, autorange="reversed")

    return fig
