"""Times of day with no date ("12:30", "1:30 PM") are labels, never today's date."""

import datetime
import json

import numpy as np
import pandas as pd
import pytest

import visift
from tests.test_export import _assert_same_data
from visift.export import chart_code
from visift.semantic_types import check_type_override, classify_column
from visift.value_normalization import clock_only_mask, to_datetimes
from visift.visualization.renderer import render_candidate

N = 300
_rng = np.random.default_rng(11)

CLOCK_FORMATS = {
    "hh:mm": ["12:30", "08:15", "17:45", "09:00"],
    "hh:mm:ss": ["12:30:45", "08:15:00", "17:45:10"],
    "fractional seconds": ["12:30:45.123", "08:15:00.5"],
    "12-hour": ["1:30 PM", "9:15 AM", "11:00 pm", "7:05 a.m."],
    "hour and meridiem": ["1 PM", "9 AM", "11pm"],
}


def _column(values, name="t", missing_every=0):
    series = pd.Series(_rng.choice(values, N), name=name, dtype=object)
    if missing_every:
        series[::missing_every] = None
    return series


def _timestamps(start="2019-03-01", freq="D"):
    return pd.Series(
        pd.date_range(start, periods=N, freq=freq).strftime("%Y-%m-%d %H:%M"),
        dtype=object,
    )


@pytest.mark.parametrize("missing_every", [0, 7])
@pytest.mark.parametrize("values", CLOCK_FORMATS.values(), ids=CLOCK_FORMATS.keys())
def test_clock_only_text_is_categorical(values, missing_every):
    assert classify_column(_column(values, missing_every=missing_every)) == (
        "categorical"
    )


def test_python_time_values_are_clock_only():
    times = pd.Series([datetime.time(9, 30), datetime.time(17, 0), None] * 50)
    assert classify_column(times) == "categorical"


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        (["2019-03-04 12:30", "2019-03-05 08:15"], "datetime"),
        (["2019-03-04T12:30:00", "2019-03-05T08:15:00"], "datetime"),
        (["2019-03-04", "2019-04-01"], "datetime"),
        (["Jan 2020", "Feb 2020"], "datetime"),
        # Mostly real timestamps: still dates; the clock-only rows are left out.
        (["2019-03-04 12:30", "2019-05-04 08:30"] * 5 + ["12:30"], "datetime"),
        # Half and half: not dates.
        (["2019-03-04 12:30", "12:30"], "categorical"),
    ],
)
def test_genuine_dates_and_mixed_columns(values, expected):
    assert classify_column(_column(values)) == expected


def test_clock_only_mask():
    values = pd.Series(
        ["12:30", " 8:15 ", "12:30:45.5", "1:30PM", "1 p.m.", datetime.time(1, 2)]
        + ["2019-03-04 12:30", "12", "1230", "PM", "12:3", "123:45", None, np.nan]
        + [3.5],
        dtype=object,
    )
    assert clock_only_mask(values).tolist() == [True] * 6 + [False] * 9
    assert not clock_only_mask(pd.Series([12.5, 13.0])).any()


def test_to_datetimes_leaves_clock_only_values_unparsed():
    parsed = to_datetimes(pd.Series(["2019-03-04 12:30", "12:30", None]))
    assert parsed.iloc[0] == pd.Timestamp("2019-03-04 12:30")
    assert parsed.iloc[1:].isna().all()


@pytest.mark.parametrize("values", CLOCK_FORMATS.values(), ids=CLOCK_FORMATS.keys())
def test_a_datetime_override_on_clock_only_text_is_refused(values):
    problem = check_type_override(_column(values), "datetime")
    assert problem is not None and "times of day with no date" in problem
    df = pd.DataFrame({"t": _column(values), "v": _rng.normal(size=N)})
    with pytest.raises(ValueError, match="times of day with no date"):
        visift.recommend(df, types={"t": "datetime"})


def test_a_datetime_override_with_a_few_clock_only_values_drops_them():
    when = _timestamps()
    when[::20] = "12:30"
    df = pd.DataFrame({"when": when, "v": np.arange(N) * 0.5})
    assert check_type_override(df["when"], "datetime") is None
    recs = visift.recommend(df, types={"when": "datetime"})
    line = next(r for r in recs if r.chart == "line")
    assert line.row_usage.excluded == (("When not a date", 15),)


def _mixed_table():
    rng = np.random.default_rng(5)
    when = _timestamps()
    when[::20] = "12:30"
    when[::31] = None
    sales = np.arange(N) * 0.5 + rng.normal(0, 5, N)
    return pd.DataFrame({"when": when, "sales": sales})


def test_clock_only_rows_in_a_date_column_are_excluded_not_dated(tmp_path):
    df = _mixed_table()
    recs = visift.recommend(df)
    line = next(r for r in recs if r.chart == "line" and r.x == "when")
    assert "14 When not a date" in line.row_usage.text()
    xs = pd.to_datetime(pd.Series(line.figure().data[0].x))
    assert xs.dt.year.eq(2019).all()

    # The exported code leaves the same rows out.
    csv = tmp_path / "data.csv"
    df.to_csv(csv, index=False)
    reloaded = pd.read_csv(csv)
    namespace: dict = {}
    exec(
        compile(chart_code(line.raw, str(csv), reloaded), "<snippet>", "exec"),
        namespace,
    )  # noqa: S102
    _assert_same_data(render_candidate(reloaded, line.raw), namespace["fig"], "line")


def _everything(recs):
    items = list(recs) + list(recs.distributions)
    return json.dumps(
        [item.to_dict() for item in items] + [item.code() for item in items],
        default=str,
    )


def test_outputs_never_mention_the_day_of_the_analysis():
    today = datetime.date.today()
    tables = [
        pd.DataFrame({"t": _column(values), "v": _rng.normal(size=N)})
        for values in CLOCK_FORMATS.values()
    ]
    tables.append(_mixed_table())
    for df in tables:
        text = _everything(visift.recommend(df))
        for stamp in (today.isoformat(), today.strftime("%b %d, %Y")):
            assert stamp not in text
        if today.year != 2019:
            assert str(today.year) not in text
