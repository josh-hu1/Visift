"""
Row usage: every chart states rows available, rows used and rows excluded
(with their reason), apart from display trimming, sampling and aggregation.

The expected counts here are computed independently of visift.row_usage
(row by row, in plain Python) and checked against the figure's traces, the
API, the CLI JSON, the exported code and the HTML report.
"""

import json
import math
import re

import numpy as np
import pandas as pd
import pytest

from visift.api import recommend, write_report
from visift.cli import main as cli_main
from visift.datasets import load_sample
from visift.export import chart_code, html_report
from visift.row_usage import RowUsage
from visift.visualization.renderer import (
    CARD_WRAP_CHARACTERS,
    chart_data,
    chart_title,
    humanize_column_name,
    render_candidate,
    row_usage,
    set_header,
)

# --------------------------------------------------
# An independent reference
# --------------------------------------------------


def _state(value, kind, float_column=False):
    """'empty', 'unreadable', 'infinite' or 'ok' for one cell, in plain Python."""

    if value is None or value is pd.NaT:
        return "empty"
    if isinstance(value, float) and math.isnan(value):
        return "empty"
    if kind == "any":
        # A number column used as categories has no +/-inf category; text
        # such as "inf" stays a label.
        return "infinite" if float_column and math.isinf(value) else "ok"
    if kind == "datetime":
        try:
            pd.Timestamp(value)
        except (ValueError, TypeError):
            return "unreadable"
        return "ok"
    if kind == "numeric_or_boolean" and str(value).strip().lower() in {"yes", "no"}:
        return "ok"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "unreadable"
    return "infinite" if math.isinf(number) else "ok"


def _expected(df, kinds):
    """(kept row positions, {reason: rows}) with the first failing check."""

    reasons: dict[str, int] = {}
    kept = []
    for position in range(len(df)):
        for column, kind in kinds.items():
            state = _state(
                df[column].iloc[position], kind, pd.api.types.is_float_dtype(df[column])
            )
            if state != "ok":
                name = humanize_column_name(column)
                reason = {
                    "empty": f"no {name} value",
                    "unreadable": f"{name} not a "
                    + ("date" if kind == "datetime" else "number"),
                    "infinite": f"{name} infinite",
                }[state]
                reasons[reason] = reasons.get(reason, 0) + 1
                break
        else:
            kept.append(position)
    return kept, reasons


def _faults(n=300, seed=0):
    """Numbers, text, dates and categories with known faults, some overlapping."""

    rng = np.random.default_rng(seed)
    a = rng.normal(10, 2, n).astype(object)
    b = rng.normal(size=n)
    cat = rng.choice(["red", "green", "blue"], n).astype(object)
    grp = rng.choice(["p", "q"], n).astype(object)
    days = pd.date_range("2021-01-01", periods=n, freq="D").strftime("%Y-%m-%d")
    dates = np.array(days, dtype=object)
    flag = rng.integers(0, 2, n).astype(float)
    yn = rng.choice(["yes", "no"], n).astype(object)

    a[0:10] = np.nan
    a[10:15] = "oops"
    a[15:18] = np.inf
    a[18] = -np.inf
    b[5:8] = np.nan  # overlaps a's empty rows: counted under a
    b[20:25] = np.nan
    b[25] = np.inf
    cat[30:34] = None
    cat[0] = None  # overlaps a
    grp[40:42] = None
    dates[50:53] = None
    dates[53:55] = "not a date"
    flag[60:62] = np.nan
    flag[80] = np.inf
    yn[70] = None
    level = rng.integers(1, 5, n).astype(float)  # numbers used as categories
    level[90:92] = np.inf
    level[92] = -np.inf
    level[93] = np.nan
    label = rng.choice(["inf", "Infinity", "-inf", "low"], n).astype(object)
    label[95] = None

    return pd.DataFrame(
        {
            "a": a,
            "b": b,
            "cat": cat,
            "grp": grp,
            "when": dates,
            "year": rng.integers(2000, 2010, n),
            "flag": flag,
            "yn": yn,
            "level": level,
            "label": label,
        }
    )


CHARTS = {
    "scatter": (
        {"chart": "scatter", "x": "a", "y": "b"},
        {"a": "numeric", "b": "numeric"},
    ),
    "grouped": (
        {"chart": "scatter", "x": "a", "y": "b", "group": "grp"},
        {"a": "numeric", "b": "numeric", "grp": "any"},
    ),
    "line-date": (
        {"chart": "line", "x": "when", "y": "a"},
        {"when": "datetime", "a": "numeric"},
    ),
    "line-year": (
        {"chart": "line", "x": "year", "y": "b"},
        {"year": "numeric", "b": "numeric"},
    ),
    "histogram": ({"chart": "histogram", "x": "a"}, {"a": "numeric"}),
    "box": ({"chart": "box", "x": "cat", "y": "a"}, {"cat": "any", "a": "numeric"}),
    "count-bar": ({"chart": "bar", "x": "cat", "aggregation": "count"}, {"cat": "any"}),
    "mean-bar": (
        {"chart": "bar", "x": "cat", "y": "yn", "aggregation": "mean"},
        {"cat": "any", "yn": "numeric_or_boolean"},
    ),
    "binned-rate": (
        {"chart": "bar", "x": "a", "y": "flag", "aggregation": "binned_rate"},
        {"a": "numeric", "flag": "numeric_or_boolean"},
    ),
    "heatmap": (
        {"chart": "heatmap", "x": "cat", "y": "grp"},
        {"cat": "any", "grp": "any"},
    ),
    "count-bar-numbers": (
        {"chart": "bar", "x": "level", "aggregation": "count"},
        {"level": "any"},
    ),
    "box-number-groups": (
        {"chart": "box", "x": "level", "y": "b"},
        {"level": "any", "b": "numeric"},
    ),
    "mean-bar-number-groups": (
        {"chart": "bar", "x": "level", "y": "b", "aggregation": "mean"},
        {"level": "any", "b": "numeric_or_boolean"},
    ),
    "heatmap-numbers-by-text": (
        {"chart": "heatmap", "x": "level", "y": "label"},
        {"level": "any", "label": "any"},
    ),
    "count-bar-text-labels": (
        {"chart": "bar", "x": "label", "aggregation": "count"},
        {"label": "any"},
    ),
}


def _invariants(usage: RowUsage, df):
    assert usage.available == len(df)
    assert usage.used + usage.excluded_total + usage.not_drawn_total == len(df)
    for _, count in (*usage.excluded, *usage.not_drawn):
        assert isinstance(count, int) and count > 0
    reasons = [reason for reason, _ in (*usage.excluded, *usage.not_drawn)]
    assert len(reasons) == len(set(reasons))


def _plotted_rows(fig, chart):
    """Rows behind the drawn marks, read back from the traces."""

    kind = chart["chart"]
    if kind == "scatter":
        return sum(len(t.x) for t in fig.data if t.mode == "markers")
    if kind == "histogram":
        return len(fig.data[0].x)
    if kind == "box":
        return sum(len(t.y) for t in fig.data)
    if kind == "heatmap":
        cells = [cell for row in fig.data[0].customdata for cell in row]
        return sum(
            int(re.search(r"Rows</b>: ([\d,]+)", c)[1].replace(",", "")) for c in cells
        )
    if kind == "bar" and chart.get("aggregation") == "count":
        return int(sum(fig.data[0].y))
    if kind == "bar" and chart.get("aggregation") == "binned_rate":
        return int(sum(row[0] for row in fig.data[0].customdata))
    return None  # line and mean bar: checked against the reference below


# --------------------------------------------------
# Accounting against the reference and the traces
# --------------------------------------------------


@pytest.mark.parametrize("name", list(CHARTS))
def test_counts_match_reference_and_traces(name):
    df = _faults()
    chart, kinds = CHARTS[name]
    kept, reasons = _expected(df, kinds)

    fig = render_candidate(df, chart)
    usage = row_usage(df, chart)

    _invariants(usage, df)
    assert dict(usage.excluded) == reasons
    assert usage.excluded_total == len(df) - len(kept)
    assert fig.layout.meta["row_usage"] == usage.to_dict()

    plotted = _plotted_rows(fig, chart)
    if plotted is not None:
        assert plotted == usage.used == len(kept) - usage.not_drawn_total


def test_overlapping_faults_are_counted_once_under_the_first():
    df = _faults()
    usage = row_usage(df, CHARTS["scatter"][0])
    # Rows 5-7 have no a and no b; they count under "no A value" only.
    assert dict(usage.excluded) == {
        "no A value": 10,
        "A not a number": 5,
        "A infinite": 4,
        "no B value": 5,
        "B infinite": 1,
    }
    assert usage.used == 300 - 25


def test_mean_bar_and_line_match_independent_aggregates():
    df = _faults()
    chart, kinds = CHARTS["mean-bar"]
    kept, _ = _expected(df, kinds)
    rows = df.iloc[kept]
    means = (
        rows.assign(v=(rows["yn"] == "yes").astype(float)).groupby("cat")["v"].mean()
    )
    fig = render_candidate(df, chart)
    drawn = dict(zip(fig.data[0].x, fig.data[0].y, strict=True))
    assert drawn == pytest.approx(means.to_dict())
    usage = row_usage(df, chart)
    assert usage.marks == len(means) == len(fig.data[0].x)
    assert usage.used == len(kept) == int(rows.groupby("cat").size().sum())

    chart, kinds = CHARTS["line-year"]
    kept, _ = _expected(df, kinds)
    rows = df.iloc[kept]
    fig = render_candidate(df, chart)
    usage = row_usage(df, chart)
    assert len(fig.data[0].x) == rows["year"].nunique() == usage.marks
    assert usage.used == len(kept)
    assert "one per Year" in usage.text()


def test_infinite_values_are_excluded_from_every_numeric_input():
    df = _faults()
    for name in ("scatter", "line-date", "histogram", "box", "binned-rate"):
        fig = render_candidate(df, CHARTS[name][0])
        for trace in fig.data:
            for field in ("x", "y"):
                values = getattr(trace, field, None)
                if values is not None and len(values):
                    numbers = pd.to_numeric(pd.Series(list(values)), errors="coerce")
                    assert not np.isinf(numbers.to_numpy(dtype=float)).any(), name
    # The binned-rate labels no longer run to "inf".
    bins = render_candidate(df, CHARTS["binned-rate"][0]).data[0].x
    assert not any("inf" in str(label) for label in bins)


def test_scatter_trend_uses_finite_rows_only():
    df = _faults()
    chart, kinds = CHARTS["scatter"]
    kept, _ = _expected(df, kinds)
    rows = df.iloc[kept]
    x = rows["a"].astype(float).to_numpy()
    y = rows["b"].astype(float).to_numpy()
    slope, intercept = np.polyfit(x, y, 1)
    trend = render_candidate(df, chart).data[1]
    assert list(trend.x) == pytest.approx([x.min(), x.max()])
    assert list(trend.y) == pytest.approx(
        [slope * x.min() + intercept, slope * x.max() + intercept]
    )


# --------------------------------------------------
# Display trimming, sampling and aggregation stay apart
# --------------------------------------------------


def test_histogram_trimming_is_separate_from_exclusions():
    rng = np.random.default_rng(3)
    values = np.concatenate([rng.normal(0, 1, 1000), [900.0, 950.0, 1000.0]])
    values = np.concatenate([values, [np.nan] * 5])
    df = pd.DataFrame({"amount": values})
    chart = {"chart": "histogram", "x": "amount"}

    usage = row_usage(df, chart)
    finite = values[~np.isnan(values)]
    bound = np.quantile(finite, 0.99)
    above = int((finite > bound).sum())

    _invariants(usage, df)
    assert usage.excluded == (("no Amount value", 5),)
    assert len(usage.not_drawn) == 1
    assert usage.not_drawn[0][1] == above
    assert usage.not_drawn[0][0].startswith("above the displayed range (up to $")
    assert (
        usage.used == len(finite) - above == len(render_candidate(df, chart).data[0].x)
    )
    text = usage.text()
    assert "5 excluded: no Amount value" in text
    assert f"{above} not drawn: above the displayed range" in text
    assert "Scoring uses" not in text


def test_sampled_scatter_states_drawn_points_and_trend_rows():
    rng = np.random.default_rng(5)
    n = 6000
    df = pd.DataFrame({"x": rng.normal(size=n), "y": rng.normal(size=n)})
    df.loc[:49, "x"] = np.nan
    df.loc[50:51, "y"] = np.inf
    chart = {"chart": "scatter", "x": "x", "y": "y"}

    fig = render_candidate(df, chart)
    usage = row_usage(df, chart)

    assert usage.used == n - 52
    assert usage.drawn == 5000 == len(fig.data[0].x)
    assert usage.trend_rows == usage.used
    rows = df.dropna()
    rows = rows[np.isfinite(rows["y"])]
    slope, intercept = np.polyfit(rows["x"], rows["y"], 1)
    assert fig.data[1].y[1] == pytest.approx(slope * rows["x"].max() + intercept)
    assert usage.text() == (
        "5,948 of 6,000 rows used · 52 excluded: 50 no X value, 2 Y infinite · "
        "5,000 drawn (fixed-seed random sample); trend line uses all 5,948"
    )


def test_sampled_scatter_without_a_trend_line_does_not_mention_one():
    df = pd.DataFrame({"x": np.arange(6000.0), "y": np.ones(6000)})
    chart = {"chart": "scatter", "x": "x", "y": "y"}
    usage = row_usage(df, chart)
    assert len(render_candidate(df, chart).data) == 1  # no trend trace
    assert usage.drawn == 5000 and usage.trend_rows is None
    assert "trend" not in usage.text()


def test_unsampled_scatter_states_no_sampling():
    usage = row_usage(
        load_sample("titanic"), {"chart": "scatter", "x": "age", "y": "fare"}
    )
    assert usage.text() == (
        "1,045 of 1,309 rows used · 264 excluded: 263 no Age value, 1 no Fare value"
    )


def test_grouped_scatter_counts_every_group():
    df = _faults()
    chart, kinds = CHARTS["grouped"]
    kept, _ = _expected(df, kinds)
    fig = render_candidate(df, chart)
    per_group = df.iloc[kept].groupby("grp").size().to_dict()
    drawn = {t.name: len(t.x) for t in fig.data if t.mode == "markers"}
    assert drawn == per_group
    assert row_usage(df, chart).drawn is None


def test_empty_weeks_or_months_are_counted():
    days = pd.concat(
        [
            pd.Series(pd.date_range("2020-01-01", "2020-03-31", freq="D")),
            pd.Series(pd.date_range("2021-07-01", "2021-12-31", freq="D")),
        ]
    )
    df = pd.DataFrame({"day": days.astype(str), "v": np.arange(len(days), dtype=float)})
    chart = {"chart": "line", "x": "day", "y": "v"}
    usage = row_usage(df, chart)
    fig = render_candidate(df, chart)

    months = pd.period_range("2020-01", "2021-12", freq="M")
    filled = set(days.dt.to_period("M"))
    assert usage.empty_periods == sum(month not in filled for month in months) == 15
    assert usage.marks == len(filled) == len(fig.data[0].x)
    assert usage.text() == (
        f"All {len(df):,} rows used · averaged into 9 monthly points · "
        "15 months with no rows skipped"
    )


def test_real_sample_wording():
    titanic, penguins, bike = (load_sample(n) for n in ("titanic", "penguins", "bike"))
    mean = {"chart": "bar", "x": "sex", "y": "survived", "aggregation": "mean"}
    assert row_usage(titanic, mean).text() == (
        "All 1,309 rows used · averaged into 2 bars, one per Sex"
    )
    heat = {"chart": "heatmap", "x": "species", "y": "sex"}
    assert row_usage(penguins, heat).text() == (
        "333 of 344 rows used · 11 excluded: no Sex value · counted into 6 cells, "
        "each a share of its Species column"
    )
    line = {"chart": "line", "x": "dteday", "y": "cnt"}
    assert row_usage(bike, line).text() == (
        "All 731 rows used · averaged into 24 monthly points"
    )


# --------------------------------------------------
# Empty, constant and insufficient data
# --------------------------------------------------


def test_no_usable_rows():
    df = pd.DataFrame({"a": [np.nan] * 4, "b": [1.0, 2.0, 3.0, 4.0]})
    for chart in (
        {"chart": "scatter", "x": "a", "y": "b"},
        {"chart": "histogram", "x": "a"},
        {"chart": "bar", "x": "a", "aggregation": "count"},
    ):
        render_candidate(df, chart)  # draws an empty chart, no error
        usage = row_usage(df, chart)
        _invariants(usage, df)
        assert usage.text().startswith("0 of 4 rows used · 4 excluded: no A value")
        assert "averaged" not in usage.text() and "counted" not in usage.text()


def test_empty_table_and_single_row():
    empty = pd.DataFrame(
        {"a": pd.Series([], dtype=float), "b": pd.Series([], dtype=float)}
    )
    assert row_usage(empty, {"chart": "scatter", "x": "a", "y": "b"}).text() == (
        "No rows available"
    )
    one = pd.DataFrame({"a": [1.0], "b": [2.0]})
    assert row_usage(one, {"chart": "scatter", "x": "a", "y": "b"}).text() == (
        "1 of 1 row used"
    )


def test_constant_values_and_single_group():
    df = pd.DataFrame({"g": ["only"] * 5, "v": [3.0] * 5})
    usage = row_usage(df, {"chart": "box", "x": "g", "y": "v"})
    assert usage.text() == "All 5 rows used · summarized into 1 box, one per G"
    usage = row_usage(df, {"chart": "bar", "x": "g", "aggregation": "count"})
    assert usage.text() == "All 5 rows used · counted into 1 bar, one per G"


def test_binned_rate_without_bins_says_nothing_was_drawn():
    df = pd.DataFrame({"x": [1.0, 2.0] * 10 + [np.nan], "y": [0, 1] * 10 + [1]})
    chart = {"chart": "bar", "x": "x", "y": "y", "aggregation": "binned_rate"}
    render_candidate(df, chart)
    usage = row_usage(df, chart)
    _invariants(usage, df)
    assert usage.used == 0
    assert usage.text() == (
        "0 of 21 rows used · 1 excluded: no X value · "
        "20 not drawn: too few distinct X values for bins"
    )


# --------------------------------------------------
# Every surface reports the same numbers
# --------------------------------------------------


@pytest.mark.slow
@pytest.mark.parametrize(
    ("sample", "target"),
    [("penguins", "species"), ("titanic", "survived"), ("bike", "cnt"), ("bank", None)],
)
def test_surfaces_agree(tmp_path, sample, target):
    df = load_sample(sample)
    recs = recommend(df, target=target, top=8, source_name="data.csv")
    items = [*recs, *recs.distributions]
    assert items

    for item in items:
        usage = item.row_usage
        assert item.to_dict()["row_usage"] == usage.to_dict()
        assert item.figure().layout.meta["row_usage"] == usage.to_dict()
        assert f"# Rows: {usage.text()}" in item.code()

    # CLI JSON
    out = tmp_path / "recs.json"
    assert (
        cli_main(["analyze", "--sample", sample, "--top", "8", "--json", str(out)]) == 0
    )
    payload = json.loads(out.read_text())
    by_chart = {
        (r["chart"], r["x"], r["y"], r["aggregation"]): r["row_usage"]
        for r in payload["recommendations"]
    }
    for rec in recs:
        key = (rec.chart, rec.x, rec.y, rec.raw.get("aggregation"))
        if key in by_chart:
            assert by_chart[key] == rec.row_usage.to_dict()
    assert [d["row_usage"] for d in payload["distributions"]] == [
        d.row_usage.to_dict() for d in recs.distributions
    ]

    # HTML report: every chart's line is in the page
    page = write_report(recs, tmp_path / "report.html").read_text(encoding="utf-8")
    for item in items:
        text = item.row_usage.text()
        assert text in page or json.dumps(text)[1:-1] in page


def _same_values(a, b):
    """Equal trace values: numbers within float tolerance, dates or labels."""

    if a is None or b is None:
        return a is None and b is None
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return False
    if np.issubdtype(a.dtype, np.datetime64) or np.issubdtype(b.dtype, np.datetime64):
        return bool((pd.to_datetime(a.ravel()) == pd.to_datetime(b.ravel())).all())
    try:
        return bool(np.allclose(a.astype(float), b.astype(float), equal_nan=True))
    except (TypeError, ValueError):
        return bool((a.astype(str) == b.astype(str)).all())


@pytest.mark.slow
def test_snippets_reproduce_cleaned_rows(tmp_path):
    """The exported code keeps exactly the chart's rows, faults included."""

    csv = tmp_path / "data.csv"
    _faults().to_csv(csv, index=False)
    df = pd.read_csv(csv)

    for name, (chart, _) in CHARTS.items():
        data = chart_data(df, chart)
        code = chart_code(chart, str(csv), df)
        assert f"# Rows: {data.usage.text()}" in code
        namespace: dict = {}
        exec(compile(code, "<snippet>", "exec"), namespace)  # noqa: S102
        expected = render_candidate(df, chart)
        got = namespace["fig"]
        assert len(expected.data) == len(got.data), name
        for want, have in zip(expected.data, got.data, strict=True):
            for field in ("x", "y", "z"):
                assert _same_values(
                    getattr(want, field, None), getattr(have, field, None)
                ), (name, field)
        if name in ("scatter", "grouped", "box", "mean-bar", "binned-rate"):
            assert len(namespace["data"]) == data.usage.used, name
        if name == "histogram":
            assert len(namespace["values"]) == data.usage.used, name
        if name == "count-bar":
            assert int(namespace["counts"]["count"].sum()) == data.usage.used, name


# --------------------------------------------------
# Wording and layout
# --------------------------------------------------

# Words the row line must never contain outside column names: it states
# counts, not why values are absent or what that does to a result.
JUDGEMENT = re.compile(
    r"\b(bias\w*|because|due to|likely|may|might|suggest\w*|skew\w*|representative|"
    r"cause\w*|significant\w*|mcar|mnar|missing at random|selection)\b",
    re.IGNORECASE,
)


def _template_words(df, chart, text):
    """The row line with the chart's column names taken out."""

    for column in [chart.get(k) for k in ("x", "y", "group")]:
        if column is not None:
            text = text.replace(humanize_column_name(column), "{column}")
    return text


def test_wording_is_counts_and_templates_only():
    df = _faults()
    # Column names that would trip the check themselves are left out of it.
    renamed = df.rename(columns={"a": "bias_likely", "cat": "selection_cause"})
    charts = [
        {
            k: {"a": "bias_likely", "cat": "selection_cause"}.get(v, v)
            for k, v in c.items()
        }
        for c, _ in CHARTS.values()
    ]
    texts = []
    for chart in charts:
        text = row_usage(renamed, chart).text()
        if {"bias_likely", "selection_cause"} & set(chart.values()):
            assert JUDGEMENT.search(text)  # the column names are in the line
        template = _template_words(renamed, chart, text)
        assert not JUDGEMENT.search(template), template
        texts.append(template)
    sampled = row_usage(
        pd.DataFrame({"x": np.arange(6000.0), "y": np.arange(6000.0) % 7}),
        {"chart": "scatter", "x": "x", "y": "y"},
    ).text()
    assert not JUDGEMENT.search(sampled)
    assert sampled.count("random") == 1 and "fixed-seed random sample" in sampled


@pytest.mark.parametrize("name", list(CHARTS))
def test_row_line_is_written_under_the_title(name):
    df = _faults()
    chart = CHARTS[name][0]
    fig = render_candidate(df, chart)
    lines = row_usage(df, chart).wrapped()
    assert "<br>".join(lines) in fig.layout.title.text
    assert fig.layout.title.text.startswith(chart_title(fig).split("<br>")[0][:10])
    assert all(len(line) <= 70 for line in lines)
    assert not fig.layout.annotations or all(
        "rows" not in str(a.text) for a in fig.layout.annotations
    )
    assert "Showing" not in fig.layout.title.text
    # Plotly grows the top margin to fit the header (title and row line)
    # and the bottom margin to fit the legend, wherever they wrap.
    assert fig.layout.title.automargin is True
    assert fig.layout.title.xref == "container"
    assert fig.layout.legend.yref == "container" and fig.layout.legend.y == 0


@pytest.mark.parametrize("name", list(CHARTS))
def test_card_header_is_the_row_line_alone_and_can_be_rebuilt(name):
    df = _faults()
    chart = CHARTS[name][0]
    fig = render_candidate(df, chart)
    own = chart_title(fig)
    set_header(fig, title=False, wrap=CARD_WRAP_CHARACTERS)
    lines = row_usage(df, chart).wrapped(CARD_WRAP_CHARACTERS)
    assert fig.layout.title.text == "<br>".join(lines)
    # Building it again, with or without the title, starts from the chart's
    # own title, never from the header already written.
    set_header(fig)
    assert chart_title(fig) == own
    assert fig.layout.title.text.count("rows used") == 1


def test_histogram_meta_keeps_its_existing_key():
    df = pd.DataFrame({"v": np.r_[np.random.default_rng(1).normal(size=500), 1e6]})
    meta = render_candidate(df, {"chart": "histogram", "x": "v"}).layout.meta
    assert meta["histogram_trimmed"] is True
    assert "row_usage" in meta


# --------------------------------------------------
# Load notices reach the report and the JSON
# --------------------------------------------------


def test_load_notices_reach_report_and_json(tmp_path, monkeypatch):
    import visift.io

    monkeypatch.setattr(visift.io, "MAX_ROWS", 200)
    rng = np.random.default_rng(9)
    csv = tmp_path / "big.csv"
    pd.DataFrame({"u": rng.normal(size=300), "v": rng.normal(size=300)}).to_csv(
        csv, index=False
    )
    out, page = tmp_path / "out.json", tmp_path / "out.html"
    assert cli_main(["analyze", str(csv), "--json", str(out), "--html", str(page)]) == 0

    notice = "The file has 300 rows; Visift analyzes a random sample of 200"
    assert any(notice in n for n in json.loads(out.read_text())["notices"])
    assert notice in page.read_text(encoding="utf-8")

    plain = html_report(
        pd.DataFrame({"u": [1.0]}),
        source_name="x.csv",
        stats_line="x.csv · 1 rows",
        target=None,
        paradoxes=[],
        recommendations=[],
        notes=[],
    )
    assert "Note:" not in plain


@pytest.mark.slow
def test_sampled_scatter_snippet_draws_the_same_points(tmp_path):
    rng = np.random.default_rng(11)
    n = 6000
    frame = pd.DataFrame({"x": rng.normal(size=n), "y": rng.normal(size=n)})
    frame.loc[:29, "x"] = np.nan
    frame.loc[30:31, "y"] = np.inf
    csv = tmp_path / "big.csv"
    frame.to_csv(csv, index=False)
    df = pd.read_csv(csv)
    chart = {"chart": "scatter", "x": "x", "y": "y"}

    namespace: dict = {}
    exec(compile(chart_code(chart, str(csv), df), "<snippet>", "exec"), namespace)  # noqa: S102
    expected = render_candidate(df, chart)
    got = namespace["fig"]
    for want, have in zip(expected.data, got.data, strict=True):
        for field in ("x", "y"):
            assert _same_values(getattr(want, field), getattr(have, field)), field
    assert len(namespace["shown"]) == 5000
    assert len(namespace["data"]) == row_usage(df, chart).trend_rows == n - 32


# --------------------------------------------------
# Header layout: nothing runs past a narrow chart
# --------------------------------------------------


def _long_exclusions():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "Monthly Recurring Revenue (USD)": rng.normal(100, 20, 300),
            "Customer Lifetime Value (USD, estimated)": rng.normal(1000, 200, 300),
            "Customer Acquisition Channel": rng.choice(["Organic", "Paid", "Ref"], 300),
        }
    )
    df.iloc[:20, 0] = np.nan
    df.iloc[20:35, 1] = np.nan
    df.iloc[35:40, 0] = np.inf
    return df, {
        "chart": "scatter",
        "x": df.columns[0],
        "y": df.columns[1],
        "group": df.columns[2],
    }


@pytest.mark.parametrize("width", [CARD_WRAP_CHARACTERS, 62])
def test_long_reasons_wrap_between_words(width):
    df, chart = _long_exclusions()
    usage = row_usage(df, chart)
    lines = usage.wrapped(width)
    assert max(len(line) for line in lines) <= width
    # Nothing is lost or reordered: the lines put back together are the text.
    assert " ".join(lines).replace(" · ", " ") == usage.text().replace(" · ", " ")


def test_long_titles_and_axis_titles_wrap():
    df, chart = _long_exclusions()
    fig = render_candidate(df, chart)
    title = fig.layout.title.text.split("<span")[0]
    assert all(len(line) <= 34 for line in title.split("<br>") if line)
    for axis in (fig.layout.xaxis, fig.layout.yaxis):
        assert all(len(line) <= 28 for line in axis.title.text.split("<br>"))
        assert axis.title.text.replace("<br>", " ") in {
            humanize_column_name(chart["x"]),
            humanize_column_name(chart["y"]),
        }
    assert fig.layout.legend.title.side == "top"


def test_report_cards_show_titles_as_headings_and_stack_on_phones(tmp_path):
    recs = recommend(load_sample("penguins"), target="species")
    page = write_report(recs, tmp_path / "report.html").read_text(encoding="utf-8")
    assert "@media (max-width: 640px)" in page
    # Each figure's header is its row line; the title is the card's heading,
    # which wraps, rather than a second, unwrapped copy inside the figure.
    headers = [
        text
        for text in re.findall(r'"title":\{"text":"((?:[^"\\]|\\.)*)"', page)
        if "rows used" in text
    ]
    assert len(headers) == len(recs) + len(recs.distributions) + len(recs.paradoxes)
    # No figure repeats its title over the row line (as "<span" would show).
    assert not any("u003cspan" in header for header in headers)
