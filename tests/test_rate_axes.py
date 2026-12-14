"""
A bar of a yes/no outcome's average is a rate: percent ticks and a
"{Outcome} rate" axis, the same in the app, the report, a notebook and the
exported code. Other averages, including numbers between 0 and 1, are not.
"""

import numpy as np
import pandas as pd
import pytest

from visift import recommend
from visift.api import write_report
from visift.export import chart_code
from visift.insight import plain_english_insight
from visift.value_normalization import means_are_rates
from visift.visualization.renderer import (
    chart_data,
    chart_title,
    render_candidate,
    visualization_title,
)

RNG = np.random.default_rng(7)
N = 240
REGION = RNG.choice(["North", "South", "East", "West"], N)
CHURNED = RNG.random(N) < np.where(REGION == "North", 0.4, 0.15)


def _frame(outcome):
    return pd.DataFrame(
        {
            "Region": REGION,
            "Spend": RNG.normal(50, 12, N),
            "Churned": outcome,
            "Probability": RNG.uniform(0, 1, N),
        }
    )


YES_NO = {
    "yes/no text": np.where(CHURNED, "Yes", "No"),
    "0/1 integers": CHURNED.astype(int),
    "booleans": CHURNED,
    "true/false text with blanks": np.where(
        np.arange(N) % 9 == 0, None, np.where(CHURNED, "true", "false")
    ),
}


def _mean_bar(y="Churned"):
    return {"chart": "bar", "x": "Region", "y": y, "aggregation": "mean"}


BINNED = {"chart": "bar", "x": "Spend", "y": "Churned", "aggregation": "binned_rate"}


@pytest.mark.parametrize("outcome", list(YES_NO))
@pytest.mark.parametrize("chart", [_mean_bar(), BINNED], ids=["mean", "binned"])
def test_yes_no_outcome_bars_are_rates(outcome, chart):
    df = _frame(YES_NO[outcome])
    fig = render_candidate(df, chart)
    assert fig.layout.yaxis.title.text == "Churned rate"
    assert fig.layout.yaxis.tickformat == ".0%"
    assert fig.layout.yaxis.tickprefix in (None, "")
    assert "<b>Churned rate</b>: %{y:.1%}" in fig.data[0].hovertemplate


def test_rate_values_are_unchanged_shares():
    df = _frame(YES_NO["yes/no text"])
    fig = render_candidate(df, _mean_bar())
    shares = pd.Series(CHURNED.astype(float)).groupby(REGION).mean()
    drawn = dict(zip(fig.data[0].x, fig.data[0].y, strict=True))
    assert drawn == pytest.approx(shares.to_dict())
    assert all(0 <= value <= 1 for value in fig.data[0].y)


@pytest.mark.parametrize("y", ["Probability", "Spend"])
def test_other_averages_are_not_rates(y):
    # Probability lies between 0 and 1 but isn't a yes/no outcome.
    df = _frame(YES_NO["yes/no text"])
    fig = render_candidate(df, _mean_bar(y))
    assert fig.layout.yaxis.title.text == f"Average {y}"
    assert fig.layout.yaxis.tickformat != ".0%"
    assert "rate" not in fig.data[0].hovertemplate


def test_means_are_rates_needs_values_of_0_and_1_only():
    assert means_are_rates(pd.Series([0.0, 1.0, np.nan, 1.0]))
    assert means_are_rates(pd.Series([1.0, 1.0]))
    assert not means_are_rates(pd.Series([0.0, 0.5, 1.0]))
    assert not means_are_rates(pd.Series([0.2, 0.9]))
    assert not means_are_rates(pd.Series([np.nan, np.nan]))
    assert not means_are_rates(pd.Series([0.0, 2.0]))


def _run_snippet(code, df):
    # One namespace, as a script has: a function the snippet defines must be
    # visible inside its comprehensions on every Python version.
    namespace = {"df": df.copy()}
    code = code.replace("pd.read_csv('data.csv')", "df").replace("fig.show()", "")
    exec(code, namespace)  # noqa: S102
    return namespace["fig"]


@pytest.mark.parametrize("outcome", list(YES_NO))
@pytest.mark.parametrize(
    "chart",
    [_mean_bar(), BINNED, _mean_bar("Probability"), _mean_bar("Spend")],
    ids=["mean", "binned", "probability", "spend"],
)
def test_exported_code_draws_the_same_axis(outcome, chart):
    df = _frame(YES_NO[outcome])
    fig = render_candidate(df, chart)
    snippet = _run_snippet(chart_code(chart, "data.csv", df), df)
    rate = fig.layout.yaxis.tickformat == ".0%"
    assert (snippet.layout.yaxis.tickformat == ".0%") == rate
    if rate:
        assert snippet.layout.yaxis.title.text == fig.layout.yaxis.title.text
    # Same bar heights as the chart.
    assert list(snippet.data[0].y) == pytest.approx(list(fig.data[0].y))


def test_notebook_report_and_takeaway_agree(tmp_path):
    df = _frame(YES_NO["yes/no text"])
    recs = recommend(df, target="Churned", top=None)
    rate_bars = [r for r in recs if r.chart == "bar" and r.y == "Churned"]
    assert rate_bars
    for rec in rate_bars:
        fig = rec.figure()
        assert fig.layout.yaxis.title.text == "Churned rate"
        assert fig.layout.yaxis.tickformat == ".0%"
    takeaway = plain_english_insight(df, rate_bars[0].raw)
    assert "%" in takeaway
    page = write_report(recs, tmp_path / "report.html").read_text(encoding="utf-8")
    assert '"text":"Churned rate"' in page
    assert '"tickformat":".0%"' in page


def test_chart_data_is_unchanged_by_the_axis():
    df = _frame(YES_NO["0/1 integers"])
    data = chart_data(df, _mean_bar())
    fig = render_candidate(df, _mean_bar())
    assert list(fig.data[0].y) == pytest.approx(list(data.plot["Churned"]))


# --------------------------------------------------
# Titles: "{Outcome} rate by {Group}" for the same charts
# --------------------------------------------------


@pytest.mark.parametrize("outcome", list(YES_NO))
def test_rate_bars_are_titled_as_rates(outcome):
    df = _frame(YES_NO[outcome])
    assert visualization_title(_mean_bar(), df) == "Churned rate by Region"
    assert visualization_title(BINNED, df) == "Churned rate by Spend (binned)"
    assert visualization_title(BINNED) == "Churned rate by Spend (binned)"
    fig = render_candidate(df, _mean_bar())
    assert chart_title(fig) == "Churned rate by Region"


@pytest.mark.parametrize("y", ["Probability", "Spend"])
def test_other_averages_keep_their_titles(y):
    df = _frame(YES_NO["yes/no text"])
    assert visualization_title(_mean_bar(y), df) == f"Average {y} by Region"
    assert chart_title(render_candidate(df, _mean_bar(y))) == f"Average {y} by Region"


def test_rate_titles_agree_everywhere(tmp_path):
    df = _frame(YES_NO["yes/no text"])
    recs = recommend(df, target="Churned", top=None)
    rate_bars = [r for r in recs if r.chart == "bar" and r.y == "Churned"]
    assert rate_bars
    page = write_report(recs, tmp_path / "report.html").read_text(encoding="utf-8")
    for rec in rate_bars:
        expected = visualization_title(rec.raw, df)
        assert "rate by" in expected
        assert rec.title == expected  # notebook
        assert chart_title(rec.figure()) == expected  # figures (app, notebook)
        assert f"<h3>#{rec.rank}: {expected}</h3>" in page  # report heading
        code = chart_code(rec.raw, "data.csv", df)
        assert code.splitlines()[0] == f"# {expected}"  # exported code
    for rec in recs:
        if rec.chart == "bar" and rec.y not in (None, "Churned"):
            assert rec.title.startswith("Average ")
