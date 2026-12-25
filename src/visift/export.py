"""
Exports: a runnable pandas + Plotly snippet per chart, and a one-page HTML
report.

chart_code() reproduces the chart's *data* exactly as
visift.visualization.renderer prepares it (aggregation, ordering, datetime
resampling, histogram bins and display trimming, scatter sampling, trend
lines). Data-dependent choices the renderer makes at draw time (which
resampling, which sort, which trimming bounds) are resolved when the snippet
is generated and written into it as literals, which keeps snippets short.
Styling and theme are left out.
"""

import html
import math
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from typing import Any

import pandas as pd

import visift
from visift.distributions import distribution_takeaway
from visift.explain import score_breakdown
from visift.scoring.engine import (
    chart_display_name,
    recommendation_strength,
    summary_reasons,
)
from visift.value_normalization import (
    NO_DATE_PATTERN,
    TIME_RANGE_PATTERN,
    ZERO_OFFSET_WORD,
    clock_only_mask,
    infinite_mask,
    means_are_rates,
)
from visift.visualization.png_export import PNG_TITLE_SCRIPT, png_filename, png_options
from visift.visualization.renderer import (
    CARD_WRAP_CHARACTERS,
    RATE_TICK_FORMAT,
    SCATTER_MAX_POINTS,
    ChartData,
    chart_data,
    chart_title,
    histogram_bin_count,
    rate_axis_title,
    render_candidate,
    set_header,
    visualization_title,
)

REPO_URL = "https://github.com/josh-hu1/Visift"

__all__ = ["SCATTER_MAX_POINTS", "chart_code", "html_report"]

_BOOLEAN_PAIRS = (
    ({"yes", "no"}, {"yes": 1.0, "no": 0.0}),
    ({"true", "false"}, {"true": 1.0, "false": 0.0}),
    ({"y", "n"}, {"y": 1.0, "n": 0.0}),
    ({"on", "off"}, {"on": 1.0, "off": 0.0}),
    ({"1", "0"}, {"1": 1.0, "0": 0.0}),
)


# --------------------------------------------------
# Code snippets
# --------------------------------------------------


def _header(
    title: str, source_name: str, plotly: str = "import plotly.express as px"
) -> list[str]:
    return [
        f"# {title}",
        "import pandas as pd",
        plotly,
        "",
        f"df = pd.read_csv({source_name!r})",
    ]


def _has_infinite(df: pd.DataFrame, columns: Sequence[Any]) -> bool:
    """True when a column, read as numbers, holds +/-inf (the chart drops it)."""

    return any(
        bool((pd.to_numeric(df[c], errors="coerce").abs() == math.inf).any())
        for c in columns
    )


def _finite_rows(df: pd.DataFrame, columns: Sequence[Any]) -> list[str]:
    """The line that drops rows with +/-inf in columns, when there are any."""

    if not _has_infinite(df, columns):
        return []

    selected = repr(list(columns))
    return [
        f"data = data[(data[{selected}].abs() != float('inf')).all(axis=1)]"
        "  # infinite values are left out"
    ]


def _finite_labels(df: pd.DataFrame, columns: Sequence[Any]) -> list[str]:
    """
    The line that drops rows with +/-inf in numeric columns used as
    categories, when there are any (text such as "inf" stays a label).
    """

    infinite = [c for c in columns if infinite_mask(df[c]).any()]
    if not infinite:
        return []

    selected = repr(infinite)
    return [
        f"data = data[(data[{selected}].abs() != float('inf')).all(axis=1)]"
        "  # infinite values are left out"
    ]


def _numeric_conversion(series: pd.Series, column: Any) -> str:
    """Code that converts a column the way coerce_numeric_or_boolean does."""

    c = repr(column)

    if pd.api.types.is_bool_dtype(series):
        return f"data[{c}] = data[{c}].astype(float)"

    if pd.api.types.is_numeric_dtype(series):
        return f"data[{c}] = pd.to_numeric(data[{c}], errors='coerce')"

    observed = set(series.astype("string").str.strip().str.lower().dropna().unique())

    for pair, mapping in _BOOLEAN_PAIRS:
        if observed == pair:
            return (
                f"data[{c}] = data[{c}].astype('string').str.strip().str.lower()"
                f".map({mapping!r}).astype(float)"
            )

    return f"data[{c}] = pd.to_numeric(data[{c}], errors='coerce')"


def _trend_function() -> list[str]:
    # The renderer's calculate_linear_trend: no line for fewer than 3 rows or
    # when x or y doesn't vary.
    return [
        "def trend(d):  # least-squares line from the smallest to the largest x",
        "    sx, sy = d['x'], d['y']",
        "    if len(d) < 3 or sx.nunique() < 2 or sy.nunique() < 2 or ((sx - sx.mean()) ** 2).sum() == 0:",
        "        return None  # too few rows, or x or y doesn't vary: no line, as in the app",
        "    slope = ((sx - sx.mean()) * (sy - sy.mean())).sum() / ((sx - sx.mean()) ** 2).sum()",
        "    intercept = sy.mean() - slope * sx.mean()",
        "    return [sx.min(), sx.max()], [slope * v + intercept for v in (sx.min(), sx.max())]",
    ]


def _scatter_code(
    candidate: Mapping[str, Any], df: pd.DataFrame, data: ChartData
) -> list[str]:
    x, y = candidate["x"], candidate["y"]
    lines = [
        f"data = df[[{x!r}, {y!r}]].apply(pd.to_numeric, errors='coerce').dropna()",
        *_finite_rows(df, [x, y]),
        "data.columns = ['x', 'y']",
        "",
        *_trend_function(),
        "",
    ]
    if data.usage.drawn is not None:
        lines.append(
            f"shown = data.sample(n={SCATTER_MAX_POINTS}, random_state=42)  "
            "# trend still uses every row"
        )
    else:
        lines.append("shown = data")
    lines += [
        f"fig = px.scatter(shown, x='x', y='y', labels={{'x': {x!r}, 'y': {y!r}}})",
        "if (line := trend(data)) is not None:",
        "    fig.add_scatter(x=line[0], y=line[1], mode='lines', name='Linear trend')",
    ]
    return lines


def _grouped_scatter_code(candidate: Mapping[str, Any], df: pd.DataFrame) -> list[str]:
    x, y, g = candidate["x"], candidate["y"], candidate["group"]
    return [
        f"data = df[[{x!r}, {y!r}, {g!r}]].copy()",
        f"data[[{x!r}, {y!r}]] = data[[{x!r}, {y!r}]].apply(pd.to_numeric, errors='coerce')",
        "data = data.dropna()",
        *_finite_rows(df, [x, y]),
        *_finite_labels(df, [g]),
        "data.columns = ['x', 'y', 'group']",
        "data['group'] = data['group'].astype(str)",
        "",
        *_trend_function(),
        "",
        "fig = go.Figure()",
        "for level in sorted(data['group'].unique()):",
        "    part = data[data['group'] == level]",
        "    fig.add_scatter(x=part['x'], y=part['y'], mode='markers', name=level)",
        "    if (line := trend(part)) is not None:",
        "        fig.add_scatter(x=line[0], y=line[1], mode='lines', name=f'{level} trend')",
        "if (line := trend(data)) is not None:",
        "    fig.add_scatter(x=line[0], y=line[1], mode='lines', name='All rows', line={'dash': 'dash'})",
        f"fig.update_layout(xaxis_title={x!r}, yaxis_title={y!r}, legend_title={g!r})",
    ]


def _line_code(
    candidate: Mapping[str, Any], df: pd.DataFrame, data: ChartData
) -> list[str]:
    x, y = candidate["x"], candidate["y"]
    lines = [
        f"data = df[[{x!r}, {y!r}]].copy()",
        f"data[{y!r}] = pd.to_numeric(data[{y!r}], errors='coerce')",
    ]

    if not data.extra["datetime_axis"]:
        lines += [
            f"data[{x!r}] = pd.to_numeric(data[{x!r}], errors='coerce')",
            f"data = data.dropna(subset=[{x!r}, {y!r}])",
            *_finite_rows(df, [x, y]),
            f"data = data.groupby({x!r}, as_index=False)[{y!r}].mean().sort_values({x!r})",
        ]
        rows = df[x].nunique()
    else:
        label = data.extra["aggregation_label"]

        # As in the chart, some texts that pandas would read are not dates.
        for pattern, what in (
            (NO_DATE_PATTERN, "a time with no date"),
            (TIME_RANGE_PATTERN, "a range of times"),
        ):
            if clock_only_mask(df[x], pattern).any():
                lines.append(
                    f"data[{x!r}] = data[{x!r}].mask(data[{x!r}].astype(str)"
                    f".str.fullmatch({pattern!r}, case=False))"
                    f"  # {what} isn't a date"
                )
        utc = ""

        if data.extra["in_utc"]:
            utc = ", utc=True"
            if df[x].astype(str).str.contains(ZERO_OFFSET_WORD).any():
                lines.append(
                    f"data[{x!r}] = data[{x!r}].str.replace({ZERO_OFFSET_WORD!r}, "
                    "'+00:00', regex=True)  # as the other UTC offsets are written"
                )
        lines += [
            f"data[{x!r}] = pd.to_datetime(data[{x!r}], errors='coerce'{utc})"
            + ("  # the UTC offsets differ" if utc else ""),
            f"data = data.dropna(subset=[{x!r}, {y!r}]).sort_values({x!r})",
            *_finite_rows(df, [y]),
        ]

        if label is None:
            lines.append(
                f"data = data.groupby({x!r}, as_index=False)[{y!r}].mean().sort_values({x!r})"
            )
            rows = len(data.plot)
        else:
            rule, word = (
                ("MS", "monthly") if label == "Monthly average" else ("W", "weekly")
            )
            lines.append(
                f"data = data.set_index({x!r})[{y!r}].resample({rule!r}).mean()"
                f".dropna().reset_index()  # {word} average"
            )
            rows = 0  # resampled: no markers

    markers = 0 < rows <= 60
    labels = f", labels={{{x!r}: {f'{x} (UTC)'!r}}}" if data.extra["in_utc"] else ""
    lines.append(f"fig = px.line(data, x={x!r}, y={y!r}, markers={markers}{labels})")
    return lines


def _histogram_code(
    candidate: Mapping[str, Any], df: pd.DataFrame, data: ChartData
) -> list[str]:
    x = candidate["x"]
    display, info = data.plot, data.extra["display_info"]
    bins = histogram_bin_count(display)

    lines = [f"values = pd.to_numeric(df[{x!r}], errors='coerce').dropna()"]

    if _has_infinite(df, [x]):
        lines.append(
            "values = values[values.abs() != float('inf')]  # infinity can't be drawn"
        )

    if info["trimmed"]:
        conditions = []
        if info["trim_lower"]:
            conditions.append(f"(values >= {info['lower_bound']!r})")
        if info["trim_upper"]:
            conditions.append(f"(values <= {info['upper_bound']!r})")
        lines.append(
            f"values = values[{' & '.join(conditions)}]  "
            f"# {info['excluded_total']} extreme values hidden from the display"
        )

    lines.append(f"fig = px.histogram(values.to_frame(), x={x!r}, nbins={bins})")
    return lines


def _box_code(
    candidate: Mapping[str, Any], df: pd.DataFrame, data: ChartData
) -> list[str]:
    x, y = candidate["x"], candidate["y"]
    order = [_python_value(v) for v in data.extra["category_order"]]

    return [
        f"data = df[[{x!r}, {y!r}]].copy()",
        f"data[{y!r}] = pd.to_numeric(data[{y!r}], errors='coerce')",
        f"data = data.dropna(subset=[{x!r}, {y!r}])",
        *_finite_rows(df, [y]),
        *_finite_labels(df, [x]),
        f"fig = px.box(data, x={x!r}, y={y!r}, points='outliers',",
        f"             category_orders={{{x!r}: {order!r}}})",
    ]


def _bar_code(candidate: Mapping[str, Any], df: pd.DataFrame) -> list[str]:
    x = candidate["x"]

    if candidate.get("aggregation", "count") == "count":
        sort = (
            f"sort_values({x!r})"
            if pd.api.types.is_numeric_dtype(df[x].dropna())
            else "sort_values('count', ascending=False)"
        )
        if infinite_mask(df[x]).any():
            values = [
                f"values = df[{x!r}].dropna()",
                "values = values[values.abs() != float('inf')]"
                "  # infinite values are left out",
                f"counts = values.value_counts().rename_axis({x!r})"
                ".reset_index(name='count')",
            ]
        else:
            values = [
                f"counts = df[{x!r}].dropna().value_counts().rename_axis({x!r})"
                ".reset_index(name='count')"
            ]
        return [
            *values,
            f"counts = counts.{sort}",
            f"fig = px.bar(counts, x={x!r}, y='count')",
        ]

    y = candidate["y"]

    if candidate.get("aggregation") == "binned_rate":
        return [
            f"data = df[[{x!r}, {y!r}]].copy()",
            f"data[{x!r}] = pd.to_numeric(data[{x!r}], errors='coerce')",
            _numeric_conversion(df[y], y),
            f"data = data.dropna(subset=[{x!r}, {y!r}])",
            *_finite_rows(df, [x, y]),
            "# Quintiles of x; each bin labeled by its smallest and largest value",
            f"data['bin'] = pd.qcut(data[{x!r}], 5, labels=False, duplicates='drop')",
            f"rates = data.groupby('bin').agg(low=({x!r}, 'min'), "
            f"high=({x!r}, 'max'), rate=({y!r}, 'mean')).reset_index()",
            "",
            "def bound(v):",
            "    v = float(v)",
            "    return f'{v:,.0f}' if abs(v) >= 100 or v.is_integer() else f'{v:.3g}'",
            "",
            "rates['label'] = [f'{bound(lo)}–{bound(hi)}' "
            "for lo, hi in zip(rates['low'], rates['high'])]",
            "fig = px.bar(rates, x='label', y='rate')",
            "fig.update_xaxes(type='category')",
            _rate_axis_line(y),
        ]

    sort = (
        f"sort_values({x!r})"
        if pd.api.types.is_numeric_dtype(df[x].dropna())
        else f"sort_values({y!r}, ascending=False)"
    )
    return [
        f"data = df[[{x!r}, {y!r}]].copy()",
        _numeric_conversion(df[y], y),
        f"data = data.dropna(subset=[{x!r}, {y!r}])",
        *_finite_rows(df, [y]),
        *_finite_labels(df, [x]),
        f"means = data.groupby({x!r}, as_index=False)[{y!r}].mean().{sort}",
        f"fig = px.bar(means, x={x!r}, y={y!r})",
        *(
            [_rate_axis_line(y)]
            if means_are_rates(chart_data(df, candidate).frame[y])
            else []
        ),
    ]


def _rate_axis_line(y: Any) -> str:
    """A yes/no outcome's average is its rate: percent ticks, "{Y} rate"."""

    return (
        f"fig.update_yaxes(tickformat={RATE_TICK_FORMAT!r}, "
        f"title_text={rate_axis_title(y)!r}, rangemode='tozero')"
    )


def _heatmap_code(candidate: Mapping[str, Any], df: pd.DataFrame) -> list[str]:
    x, y = candidate["x"], candidate["y"]
    return [
        f"data = df[[{x!r}, {y!r}]].dropna()",
        *_finite_labels(df, [x, y]),
        f"counts = pd.crosstab(data[{y!r}], data[{x!r}])",
        f"shares = counts / counts.sum()  # each {x} category sums to 100%",
        "fig = px.imshow(shares, zmin=0, zmax=1, text_auto='.0%', aspect='auto',",
        "                color_continuous_scale='Greens')",
    ]


def _python_value(value: Any) -> Any:
    """numpy scalars -> plain Python values so repr() is valid code."""

    return value.item() if hasattr(value, "item") else value


def chart_code(
    candidate: Mapping[str, Any],
    source_name: str,
    df: pd.DataFrame,
    data: ChartData | None = None,
) -> str:
    """
    A self-contained pandas + Plotly snippet that rebuilds the chart from the
    CSV called source_name. Only pandas and plotly are imported (numpy is not
    needed); no visift import. The rows it keeps are the chart's (the row
    line is repeated as a comment). data: the chart's prepared data, when
    the caller already has it (renderer.chart_data).
    """

    chart = candidate["chart"]
    title = visualization_title(candidate, df)
    plotly = "import plotly.express as px"
    data = chart_data(df, candidate) if data is None else data

    if chart == "scatter" and candidate.get("group"):
        body = _grouped_scatter_code(candidate, df)
        plotly = "import plotly.graph_objects as go"  # px is not used
        title = (
            f"{candidate['x']} vs {candidate['y']} by {candidate['group']} "
            "(Simpson's paradox view)"
        )
    elif chart == "scatter":
        body = _scatter_code(candidate, df, data)
    elif chart == "line":
        body = _line_code(candidate, df, data)
    elif chart == "histogram":
        body = _histogram_code(candidate, df, data)
    elif chart == "box":
        body = _box_code(candidate, df, data)
    elif chart == "bar":
        body = _bar_code(candidate, df)
    elif chart == "heatmap":
        body = _heatmap_code(candidate, df)
    else:
        raise ValueError(f"Unsupported chart type: {chart!r}")

    header = _header(title, source_name, plotly)
    rows = f"# Rows: {data.usage.text()}"

    return "\n".join([*header[:1], rows, *header[1:], *body, "fig.show()"]) + "\n"


# --------------------------------------------------
# HTML report
# --------------------------------------------------

_STYLE = """
body { font-family: -apple-system, Segoe UI, Roboto, sans-serif; margin: 2rem auto;
       max-width: 1000px; padding: 0 1rem; color: #111; }
h1 { margin-bottom: 0.2rem; } .stats { color: #555; margin-top: 0; }
.card { border: 1px solid #ddd; border-radius: 10px; padding: 1rem 1.2rem;
        margin: 1.2rem 0; }
.grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 0 1rem; }
.grid .card { margin: 0.6rem 0; padding: 0.6rem 0.8rem; }
@media (max-width: 640px) { .grid { grid-template-columns: minmax(0, 1fr); } }
.badge { display: inline-block; border-radius: 6px; padding: 0 0.45rem;
         font-size: 0.85rem; background: #eef; margin-right: 0.3rem; }
.badge.paradox { background: #fde7c8; } .score { float: right; font-weight: 700; }
.insight { background: #f3f8f3; border-radius: 6px; padding: 0.6rem 0.8rem; }
.formula { color: #555; font-size: 0.9rem; }
footer { color: #777; font-size: 0.85rem; margin-top: 2rem; }
"""


def _figure_html(fig: Any, first: bool) -> str:
    # plotly.js is embedded once (with the first figure) so the file works
    # offline without repeating the ~3.5 MB library. The camera button
    # downloads a PNG named after the chart, with its title in it (see
    # visift.visualization.png_export; the page embeds PNG_TITLE_SCRIPT).
    config = {"toImageButtonOptions": png_options(png_filename(chart_title(fig)))}
    return str(
        fig.to_html(full_html=False, include_plotlyjs=bool(first), config=config)
    )


def html_report(
    df: pd.DataFrame,
    *,
    source_name: str,
    stats_line: str,
    target: str | None,
    paradoxes: Sequence[Mapping[str, Any]],
    recommendations: Sequence[Mapping[str, Any]],
    notes: Sequence[Mapping[str, Any]],
    insight: Callable[[pd.DataFrame, Mapping[str, Any]], str] | None = None,
    findings: Sequence[str] = (),
    now: datetime | None = None,
    distributions: Sequence[Mapping[str, Any]] = (),
    notices: Sequence[str] = (),
) -> str:
    """
    One self-contained HTML page: dataset stats (and the loader's notices,
    such as a sampled upload), the selected outcome,
    "Worth a closer look", the given recommendations (in order, as shown),
    the given column distributions (unscored, in column order, as a compact
    grid) and the dataset notes. Works offline.
    """

    esc = html.escape
    parts: list[str] = []
    first = True

    def add_figure(fig: Any) -> None:
        nonlocal first
        parts.append(_figure_html(fig, first))
        first = False

    parts.append(f"<h1>Visift report: {esc(source_name)}</h1>")
    parts.append(f"<p class='stats'>{esc(stats_line)}</p>")
    parts.extend(f"<p class='stats'>Note: {esc(notice)}</p>" for notice in notices)
    parts.append(
        f"<p>Outcome in focus: <b>{esc(target)}</b></p>"
        if target
        else "<p>No outcome selected (general ranking).</p>"
    )

    if findings:
        parts.append("<h2>Key findings</h2><ul>")
        parts.extend(f"<li>{esc(finding)}</li>" for finding in findings)
        parts.append("</ul>")

    if paradoxes:
        parts.append("<h2>Worth a closer look</h2>")
        for paradox in paradoxes:
            grouped_chart = {
                "chart": "scatter",
                "x": paradox["x"],
                "y": paradox["y"],
                "group": paradox["group"],
            }
            parts.append("<div class='card'>")
            parts.append(
                f"<h3>{esc(str(paradox['x']))} vs {esc(str(paradox['y']))} by "
                f"{esc(str(paradox['group']))}</h3>"
                "<span class='badge paradox'>Simpson's paradox</span>"
            )
            parts.append(f"<p class='insight'>{esc(paradox['sentence'])}</p>")
            fig = render_candidate(df, grouped_chart)
            set_header(fig, title=False, wrap=CARD_WRAP_CHARACTERS)
            add_figure(fig)
            parts.append("</div>")

    parts.append("<h2>Recommended visualizations</h2>")

    for rank, candidate in enumerate(recommendations, start=1):
        score = float(candidate["score"])
        badges = [
            recommendation_strength(score),
            chart_display_name(candidate["chart"]),
        ]
        parts.append("<div class='card'>")
        parts.append(
            f"<span class='score'>{score:.1f}</span>"
            f"<h3>#{rank}: {esc(visualization_title(candidate, df))}</h3>"
            + "".join(f"<span class='badge'>{esc(b)}</span>" for b in badges)
            + (
                "<span class='badge paradox'>Simpson's paradox</span>"
                if candidate.get("paradox")
                else ""
            )
        )
        if insight is not None:
            parts.append(f"<p class='insight'>{esc(insight(df, candidate))}</p>")
        parts.append(
            f"<p class='formula'>{esc(score_breakdown(candidate)['formula'])}</p>"
        )
        reasons = summary_reasons(candidate)
        if reasons:
            parts.append(
                "<ul>" + "".join(f"<li>{esc(r)}</li>" for r in reasons) + "</ul>"
            )
        fig = render_candidate(df, candidate)
        # The card's heading names the chart and wraps on a narrow screen.
        set_header(fig, title=False, wrap=CARD_WRAP_CHARACTERS)
        add_figure(fig)
        parts.append("</div>")

    if distributions:
        parts.append("<h2>Distributions</h2>")
        parts.append(
            "<p class='stats'>One chart per column, in the order of the file. "
            "Not scored or ranked.</p><div class='grid'>"
        )
        for chart in distributions:
            parts.append("<div class='card'>")
            parts.append(
                f"<h3>{esc(visualization_title(chart, df))}</h3>"
                f"<span class='badge'>{esc(chart_display_name(chart['chart']))}</span>"
            )
            parts.append(
                f"<p class='insight'>{esc(distribution_takeaway(df, chart))}</p>"
            )
            fig = render_candidate(df, chart)
            fig.update_layout(height=300)
            set_header(fig, title=False, wrap=CARD_WRAP_CHARACTERS)
            add_figure(fig)
            parts.append("</div>")
        parts.append("</div>")

    if notes:
        parts.append("<h2>Dataset notes</h2><ul>")
        for note in notes:
            value = float(note["value"])
            stat = (
                f" ({esc(str(note['statistic']))} = {value:.3f})"
                if math.isfinite(value)
                else ""
            )
            parts.append(f"<li>{esc(str(note['reason']))}{stat}</li>")
        parts.append("</ul>")

    stamp = (now or datetime.now(timezone.utc)).strftime("%Y-%m-%d %H:%M UTC")
    parts.append(
        f"<footer>Generated by Visift {esc(visift.__version__)} on {stamp} · "
        f"<a href='{REPO_URL}'>{REPO_URL}</a></footer>"
    )

    return (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        f"<title>Visift report: {esc(source_name)}</title><style>{_STYLE}</style>"
        "</head><body>"
        + "\n".join(parts)
        + f"<script>{PNG_TITLE_SCRIPT}</script></body></html>"
    )
