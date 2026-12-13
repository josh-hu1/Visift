"""Whole-number month, quarter, day and week columns (cyclical calendar fields):
types, line eligibility, overrides, calendar ordering and readability."""

import numpy as np
import pandas as pd
import pytest

import visift
from visift.candidate_generator import is_line_eligible_time_axis
from visift.pipeline import analyze
from visift.semantic_types import calendar_levels, classify_column
from visift.visualization.renderer import render_candidate

N = 600
_rng = np.random.default_rng(7)


def _ints(low, high, name, n=N):
    """Integers low..high inclusive, every value present, in shuffled order."""
    values = np.resize(np.arange(low, high + 1), n)
    return pd.Series(_rng.permutation(values), name=name)


@pytest.mark.parametrize(
    ("series", "expected"),
    [
        (_ints(1, 12, "mnth"), "ordinal"),
        (_ints(1, 12, "month"), "ordinal"),
        (_ints(0, 11, "month"), "ordinal"),
        (_ints(3, 9, "month"), "ordinal"),
        (_ints(1, 12, "Month Number"), "ordinal"),
        (_ints(1, 4, "quarter"), "ordinal"),
        (_ints(0, 3, "qtr"), "ordinal"),
        (_ints(1, 31, "day"), "ordinal"),
        (_ints(1, 31, "day_num"), "ordinal"),
        (_ints(1, 53, "week"), "numeric_discrete"),
        (_ints(1, 53, "week_number"), "numeric_discrete"),
    ],
    ids=lambda value: value if isinstance(value, str) else value.name,
)
def test_calendar_fields_in_range_are_grouped(series, expected):
    assert classify_column(series) == expected


@pytest.mark.parametrize(
    ("series", "expected"),
    [
        # Both 0 and 12: neither 1-12 nor 0-11, so it stays a time field.
        (_ints(0, 12, "month"), "temporal"),
        # A day counter (elapsed days) is a time axis, not a day of month.
        (_ints(1, 400, "day"), "temporal"),
        (_ints(0, 31, "day"), "temporal"),
        (_ints(0, 53, "week"), "temporal"),
        (_ints(0, 4, "quarter"), "temporal"),
        # Years are genuine time axes.
        (_ints(2010, 2024, "year"), "temporal"),
        (_ints(0, 1, "yr"), "temporal"),
    ],
    ids=lambda value: value if isinstance(value, str) else str(value.name),
)
def test_fields_outside_a_calendar_range_stay_temporal(series, expected):
    assert classify_column(series) == expected


def test_other_columns_are_unchanged():
    # A month column with a stray 13 was never a time field.
    stray = _ints(1, 13, "month")
    assert classify_column(stray) not in {"temporal", "ordinal"}
    # Fractions are not calendar positions.
    halves = pd.Series(_rng.uniform(1, 31, N).round(1), name="day")
    assert classify_column(halves) not in {"temporal", "ordinal"}
    # Text months and coded weekdays are already categories.
    text = pd.Series(_rng.choice(["Jan", "Feb", "Mar", "Apr"], N), name="month")
    assert classify_column(text) == "categorical"
    assert classify_column(_ints(0, 6, "weekday")) == "categorical"


def test_missing_values_keep_a_day_field_ordinal():
    day = _ints(1, 31, "day").astype(float)
    day[::17] = np.nan
    assert classify_column(day) == "ordinal"
    assert calendar_levels(day) == list(range(1, 32))


# --------------------------------------------------
# Line eligibility
# --------------------------------------------------


@pytest.mark.parametrize(
    ("name", "values", "eligible"),
    [
        ("day", _ints(1, 400, "day"), True),
        ("day", _ints(1, 31, "day"), False),
        ("day", None, False),
        ("month", _ints(0, 12, "month"), False),
        ("week", _ints(0, 53, "week"), False),
        ("week", _ints(1, 120, "week"), True),
        ("day_of_month", _ints(1, 31, "day_of_month"), False),
        ("hr", _ints(0, 400, "hr"), False),
        ("Day of Week", _ints(0, 400, "Day of Week"), False),
        ("year", _ints(2010, 2024, "year"), True),
    ],
)
def test_line_eligibility_uses_the_range(name, values, eligible):
    assert is_line_eligible_time_axis(name, "temporal", values) is eligible


def _counter_frame():
    n = 400
    return pd.DataFrame(
        {
            "day": np.arange(1, n + 1),
            "sales": np.arange(n) * 2.0 + _rng.normal(0, 5, n),
            "store": _rng.choice(["A", "B", "C"], n),
        }
    )


def test_a_day_counter_gets_a_line_chart():
    analysis = analyze(_counter_frame())
    lines = [c for c in analysis["candidates"] if c["chart"] == "line"]
    assert any(c["x"] == "day" and c["y"] == "sales" for c in lines)


# --------------------------------------------------
# Overrides
# --------------------------------------------------


def _bike_like_frame():
    mnth = _ints(1, 12, "mnth")
    season = ((mnth % 12) // 3 + 1).rename("season")
    temp = (
        20 + 10 * np.cos((mnth - 7) / 12 * 2 * np.pi) + _rng.normal(0, 2, N)
    ).rename("temp")
    rentals = (temp * 150 + _rng.normal(0, 300, N)).rename("rentals")
    return pd.concat([mnth, season, temp, rentals], axis=1)


def _involves(candidate, column):
    return column in (candidate.get("x"), candidate.get("y"), candidate.get("group"))


def test_month_field_gets_charts_and_a_distribution():
    analysis = analyze(_bike_like_frame())
    assert any(_involves(c, "mnth") for c in analysis["scored"])
    assert [d["x"] for d in analysis["distributions"]].count("mnth") == 1


def test_a_temporal_override_restores_todays_type_and_charts():
    # "temporal" is what a month field was typed before this rule: no
    # line (a position in a cycle) and no grouping charts.
    analysis = analyze(_bike_like_frame(), types={"mnth": "temporal"})
    (mnth,) = [c for c in analysis["profile"]["column_profiles"] if c["name"] == "mnth"]
    assert mnth["semantic_type"] == "temporal"
    assert mnth["inferred_type"] == "ordinal"
    assert not any(_involves(c, "mnth") for c in analysis["candidates"])
    assert "mnth" not in [d["x"] for d in analysis["distributions"]]


def test_a_temporal_override_keeps_a_day_counter_line():
    analysis = analyze(_counter_frame(), types={"day": "temporal"})
    lines = [c for c in analysis["candidates"] if c["chart"] == "line"]
    assert any(c["x"] == "day" and c["y"] == "sales" for c in lines)


@pytest.mark.parametrize(
    "series",
    [
        pd.Series(_rng.normal(0, 1, N), name="day"),
        pd.Series(_rng.choice(["a", "b"], N), name="day"),
        pd.Series(_rng.choice([True, False], N), name="day"),
    ],
    ids=["fractions", "text", "booleans"],
)
def test_a_temporal_override_needs_whole_numbers(series):
    with pytest.raises(ValueError, match="not whole numbers"):
        analyze(
            pd.DataFrame({"day": series, "v": np.arange(N)}), types={"day": "temporal"}
        )


def test_a_categorical_override_still_wins():
    analysis = analyze(_bike_like_frame(), types={"mnth": "categorical"})
    (mnth,) = [c for c in analysis["profile"]["column_profiles"] if c["name"] == "mnth"]
    assert mnth["semantic_type"] == "categorical"


# --------------------------------------------------
# Calendar ordering and readability
# --------------------------------------------------


def _day_frame():
    day = _ints(1, 31, "day", n=31 * 40)
    # Highest on day 31, so ordering by value would reverse the days.
    value = (day * 3.0 + _rng.normal(0, 1, len(day))).rename("value")
    group = pd.Series(_rng.choice(["x", "y"], len(day)), name="group")
    return pd.concat([day, value, group], axis=1)


def _x_values(fig):
    return [int(float(v)) for v in fig.data[0].x]


def test_mean_bar_lists_months_in_calendar_order():
    df = _bike_like_frame()
    fig = render_candidate(
        df, {"chart": "bar", "x": "mnth", "y": "temp", "aggregation": "mean"}
    )
    assert _x_values(fig) == list(range(1, 13))
    assert list(fig.layout.xaxis.categoryarray) == list(range(1, 13))


def test_count_bar_lists_days_in_calendar_order():
    df = _day_frame()
    fig = render_candidate(df, {"chart": "bar", "x": "day", "aggregation": "count"})
    assert _x_values(fig) == list(range(1, 32))


def test_box_lists_days_in_calendar_order():
    df = _day_frame()
    fig = render_candidate(df, {"chart": "box", "x": "day", "y": "value"})
    assert list(fig.layout.xaxis.categoryarray) == list(range(1, 32))


def test_heatmap_lists_days_in_numeric_order():
    df = _day_frame()
    fig = render_candidate(df, {"chart": "heatmap", "x": "group", "y": "day"})
    assert list(fig.data[0].y) == [str(d) for d in range(1, 32)]


@pytest.mark.parametrize(
    "candidate",
    [
        {"chart": "bar", "x": "day", "y": "value", "aggregation": "mean"},
        {"chart": "bar", "x": "day", "aggregation": "count"},
        {"chart": "box", "x": "day", "y": "value"},
    ],
    ids=["mean bar", "count bar", "box"],
)
def test_all_31_days_are_labelled(candidate):
    df = _day_frame()
    df["day"] = df["day"].astype(float)  # as read with missing values
    fig = render_candidate(df, candidate)
    axis = fig.layout.xaxis
    assert axis.type == "category"
    assert axis.tickmode == "array"
    assert list(axis.tickvals) == [float(d) for d in range(1, 32)]
    assert list(axis.ticktext) == [str(d) for d in range(1, 32)]
    assert axis.tickangle == 0


def test_other_numeric_groups_keep_their_axis():
    df = pd.DataFrame({"rating": _ints(1, 5, "rating"), "score": _rng.normal(0, 1, N)})
    fig = render_candidate(
        df, {"chart": "bar", "x": "rating", "y": "score", "aggregation": "mean"}
    )
    assert fig.layout.xaxis.type is None
    assert fig.layout.xaxis.tickvals is None


def test_takeaways_name_the_month():
    recs = visift.recommend(_bike_like_frame(), top=None)
    (bar,) = [r for r in recs if r.chart == "bar" and r.x == "mnth" and r.y == "temp"]
    # Temperature peaks in month 7 and bottoms out in month 1 by construction.
    assert "highest for Mnth 7 " in bar.takeaway
    assert "lowest for Mnth 1 " in bar.takeaway
