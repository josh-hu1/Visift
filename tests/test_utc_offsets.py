"""Dates whose UTC offsets differ (issue 106) are the instants they name, in UTC. A
column where only some dates have an offset is never read as dates by guessing."""

import datetime as dt
import re
from email.utils import format_datetime

import numpy as np
import pandas as pd
import pytest

import visift
from tests.test_export import _assert_same_data
from visift.cli import main
from visift.export import chart_code
from visift.profiler import profile_dataset
from visift.semantic_types import check_type_override, classify_column
from visift.value_normalization import to_datetimes
from visift.visualization.renderer import render_candidate

ROWS = 60


def _moment(row, *hours):
    """Every 145 hours from half past midnight, with each offset (in hours) in turn."""

    offset = dt.timezone(dt.timedelta(hours=hours[row % len(hours)]))
    return dt.datetime(2024, 1, 1, 0, 30, tzinfo=offset) + dt.timedelta(hours=145 * row)


def _zone(moment):
    return {1: "CET", 0: "UTC", -5: "EST"}[moment.utcoffset() / dt.timedelta(hours=1)]


FORMS = {
    "+01:00": dt.datetime.isoformat,
    "Z": lambda moment: moment.isoformat().replace("+00:00", "Z"),
    "+0100": "%Y-%m-%d %H:%M%z",
    " +0100": "%Y-%m-%d %H:%M:%S %z",
    "+01": lambda moment: f"{moment:%Y-%m-%dT%H:%M%z}"[:-2],
    "compact": "%Y%m%dT%H%M%S%z",
    "am and pm": "%m/%d/%Y %I:%M %p %z",
    "email": format_datetime,
    "email, GMT": lambda moment: format_datetime(moment).replace("+0000", "GMT"),
    "email, names": lambda moment: f"{format_datetime(moment)} ({_zone(moment)})",
    "UTC": lambda moment: f"{moment:%Y-%m-%d %H:%M %z}".replace("+0000", "UTC"),
    "git": "%a %b %d %H:%M:%S %Y %z",
    "objects": lambda moment: moment,
}
FORMS["category"] = FORMS["email, GMT"]


def _dates(form, *hours, rows=ROWS):
    write = FORMS[form]
    if isinstance(write, str):
        return [_moment(row, *hours).strftime(write) for row in range(rows)]
    return [write(_moment(row, *hours)) for row in range(rows)]


def _table(when):
    noise = np.random.default_rng(4).normal(0, 3, len(when))
    return pd.DataFrame({"when": when, "sales": np.arange(len(when)) + noise})


def _line(recs):
    return next(rec for rec in recs if rec.chart == "line")


def _profile(df, types=None):
    return profile_dataset(df, types)["column_profiles"][0]


# The file of the issue: noon each month in a place with summer time.
ISSUE_FILE = "\n".join(
    ["when,team,sales"]
    + [
        f"2024-{month:02d}-01T12:00:00{'+02:00' if 3 < month < 11 else '+01:00'},"
        f"{'ab'[row % 2]},{row * 7 % 13}"
        for row in range(ROWS)
        for month in [1 + row % 12]
    ]
)


@pytest.mark.parametrize("types", [None, {"when": "datetime"}], ids=["", "type set"])
def test_the_reported_file_gets_a_time_axis_in_utc(tmp_path, capsys, types):
    path = tmp_path / "offsets.csv"
    path.write_text(ISSUE_FILE)
    df = pd.read_csv(path)
    before = df.copy()

    recs = visift.recommend(df, types=types)
    line = _line(recs)
    figure = line.figure()
    assert line.row_usage.used == ROWS
    assert figure.layout.xaxis.title.text == "When (UTC)"
    assert "<b>When (UTC)</b>" in figure.data[0].hovertemplate
    drawn = [str(x)[:16].replace("T", " ") for x in figure.data[0].x]
    assert drawn[2:5] == ["2024-03-01 11:00", "2024-04-01 10:00", "2024-05-01 10:00"]
    assert "(2024-01-01 11:00 UTC) to about" in line.takeaway
    assert _profile(df, types)["type_note"] == "shown in UTC"
    pd.testing.assert_frame_equal(df, before)

    options = ["--type", "when=datetime"] if types else []
    assert main(["analyze", str(path), *options]) == 0
    assert "sales over when" in capsys.readouterr().out.lower()
    report = visift.report(df, tmp_path / "report.html", types=types)
    assert "When (UTC)" in report.read_text()


@pytest.mark.parametrize("first", [0, 1, 2])
@pytest.mark.parametrize("form", list(FORMS))
def test_every_date_keeps_its_instant_whichever_comes_first(form, first):
    hours = [[1, 0, -5], [0, -5, 1], [-5, 1, 0]][first]
    when = pd.Series(_dates(form, *hours))
    if form == "category":
        when = when.astype(form)
    assert classify_column(when) == "datetime"
    assert check_type_override(when, "datetime") is None

    instants = [_moment(row, *hours).astimezone(dt.timezone.utc) for row in range(ROWS)]
    for options in ({}, {"format": "mixed"}):
        read = to_datetimes(when, **options)
        assert str(read.dt.tz) == "UTC"
        assert read.tolist() == instants


@pytest.mark.parametrize("dtype", [object, "category"])
def test_one_offset_in_two_formats_is_not_put_in_utc(dtype):
    when = [_moment(row, 1).isoformat() for row in range(ROWS)]
    when[5] = when[5].replace("+", ".5+")
    read = to_datetimes(pd.Series(when, dtype=dtype))
    assert str(read.dt.tz) == "UTC+01:00"
    assert read.isna().tolist() == [row == 5 for row in range(ROWS)]


def _run(chart, csv, df):
    """The figure that the exported code of the chart draws."""

    namespace: dict = {}
    exec(compile(chart_code(chart, str(csv), df), "<snippet>", "exec"), namespace)  # noqa: S102
    return namespace["fig"]


@pytest.mark.parametrize("form", ["+01:00", "Z", "email, GMT"])
def test_exported_code_reads_the_same_instants(tmp_path, form):
    csv = tmp_path / "data.csv"
    _table(_dates(form, 0, 1, -5)).to_csv(csv, index=False)
    df = pd.read_csv(csv)
    chart = _line(visift.recommend(df)).raw
    figure = _run(chart, csv, df)
    _assert_same_data(render_candidate(df, chart), figure, form)
    assert figure.layout.xaxis.title.text == "when (UTC)"


def test_values_that_are_no_dates_are_left_out_and_counted():
    when = _dates("+01:00", 1, 2)
    when[5], when[20], when[41] = "unknown", "12:30", "error at 10:00+03:00"
    line = _line(visift.recommend(_table(when)))
    assert line.row_usage.excluded == (("When not a date", 3),)

    # Text that ends like a date changes nothing for the dates around it.
    for form, hours, zone in [("+01:00", 1, "UTC+01:00"), ("Z", 0, "UTC")]:
        when = pd.Series(_dates(form, hours))
        when[7] = "error at 10:00+03:00"
        assert str(to_datetimes(when).dt.tz) == zone
    when = pd.Series([f"2024-01-{day:02d} 10:00" for day in range(1, 31)])
    when[7] = "error at 10:00+03:00"
    assert classify_column(when) == "datetime"
    assert to_datetimes(when).dt.tz is None


@pytest.mark.parametrize("form", ["+01:00", "Z", "objects", "none", "none, objects"])
def test_dates_with_one_offset_or_none_are_read_as_before(form):
    if form.startswith("none"):
        moments = [_moment(row, 0).replace(tzinfo=None) for row in range(ROWS)]
        when = moments if "objects" in form else [m.isoformat() for m in moments]
    else:
        when = _dates(form, 0 if form == "Z" else 2)
    df = _table(when)
    line = _line(visift.recommend(df))
    assert line.row_usage.used == ROWS
    assert line.figure().layout.xaxis.title.text == "When"
    drawn = line.figure().data[0].x
    assert str(drawn[0])[:16].replace("T", " ") == "2024-01-01 00:30"
    assert "(2024-01-01 00:30) to about" in line.takeaway
    assert "utc=True" not in line.code()
    assert "type_note" not in _profile(df)


def _without(offsets, rows, form="+01:00"):
    """Dates where some rows have no UTC offset."""

    dates = [_moment(row, *offsets) for row in range(ROWS)]
    for row in rows:
        dates[row] = dates[row].replace(tzinfo=None)
    return dates if form == "objects" else [date.isoformat() for date in dates]


DAYS = [f"2024-01-{day:02d}" for day in range(1, 31)]
UNCLEAR = {
    "every other date": _without([1], range(1, ROWS, 2)),
    "every other date, from the first": _without([1], range(0, ROWS, 2)),
    "one date": _without([1], [30]),
    "one of dates with two offsets": _without([1, 2], [30]),
    "one offset": _without([1], range(1, ROWS)),
    "objects": _without([1], range(1, ROWS, 2), "objects"),
    "objects, one date": _without([1, 2], [30], "objects"),
    "days": _dates("Z", 0, rows=30) + DAYS,
}


@pytest.mark.parametrize("values", UNCLEAR.values(), ids=list(UNCLEAR))
def test_a_mix_of_dates_with_and_without_an_offset_is_refused(tmp_path, capsys, values):
    df = _table(values)
    offsets = re.compile(r"Z$|\+0[12]:00$")
    with_offset = next(str(value) for value in values if offsets.search(str(value)))
    without = next(str(value) for value in values if not offsets.search(str(value)))

    # Left out of the time axis, with the reason next to its type and in the findings.
    profile = _profile(df)
    assert profile["semantic_type"] in ("text", "categorical")
    assert profile["type_note"] == "unclear UTC offsets"
    recs = visift.recommend(df)
    assert all(rec.chart != "line" for rec in recs)
    assert recs.summary[-2] == (
        "Not read as dates, because of unclear UTC offsets: when. Write an offset such "
        "as +01:00 after every date, or remove the time zone from all of them."
    )

    problem = check_type_override(df["when"], "datetime")
    assert "not every date has a UTC offset such as +01:00" in problem
    assert f"how far apart {with_offset} and {without} are" in problem
    assert "add the offset to every date, or remove the time zone from all" in problem
    with pytest.raises(ValueError) as refused:
        visift.recommend(df, types={"when": "datetime"})
    assert str(refused.value) == f"'when' can't be datetime: {problem}"

    path = tmp_path / "data.csv"
    df.to_csv(path, index=False)
    assert main(["analyze", str(path)]) == 0
    assert "- Not read as dates, because of unclear" in capsys.readouterr().out
    assert main(["analyze", str(path), "--type", "when=datetime"]) == 2
    assert problem in capsys.readouterr().err

    # Another type for the column needs no such note.
    recs = visift.recommend(pd.read_csv(path), types={"when": "categorical"})
    assert "type_note" not in recs.analysis["profile"]["column_profiles"][0]
    assert "Not read as dates" not in " ".join(recs.summary)


def test_objects_with_and_without_an_offset_are_no_groups_either():
    # Python can't compare them, so a chart can't put them in order.
    moments = [_moment(row % 4, 1) for row in range(ROWS)]
    df = _table([m.replace(tzinfo=None) if m.day == 1 else m for m in moments])
    recs = visift.recommend(df)
    assert recs == [] and recs.summary[0].startswith("Not read as dates")
    with pytest.raises(ValueError, match="have none, so they can't be put in order"):
        visift.recommend(df, types={"when": "categorical"})

    # As text, or with an offset each, the same dates can be groups.
    moments[8] = pd.NaT
    for values in (df["when"].astype(str), moments):
        recs = visift.recommend(_table(values), types={"when": "categorical"})
        assert [rec.chart for rec in recs] == ["bar"]


def test_a_few_dates_in_other_text_are_no_mix():
    texts = [f"note {i}" for i in range(20)]
    texts += ["2024-01-01T12:00:00+01:00", "2024-01-01 12:00"]
    assert "type_note" not in _profile(_table(texts))
    assert "fewer than 90%" in check_type_override(pd.Series(texts), "datetime")


def _in_turn(*texts):
    return pd.Series([texts[row % len(texts)] for row in range(ROWS)])


@pytest.mark.parametrize(
    "endings",
    [("EST", "EDT"), ("EST", ""), ("EST", "+01:00"), ("GMT+1", "+01:00")],
    ids=" and ".join,
)
def test_time_zones_that_name_no_certain_offset_are_not_dropped(endings):
    when = _in_turn(*(f"2024-01-05 10:30 {ending}".strip() for ending in endings))
    assert classify_column(when) != "datetime"
    assert check_type_override(when, "datetime") is not None


def test_an_offset_that_programs_read_either_way_is_not_guessed():
    # As in the timestamps of Google Forms. pandas takes this for an hour behind UTC.
    when = _in_turn("2024/03/05 9:41:12 AM GMT+1", "2024/07/05 6:20:01 PM GMT+2")
    recs = visift.recommend(_table(when))
    assert recs.analysis["profile"]["column_profiles"][0]["type_note"]
    assert "Not read as dates, because of unclear UTC offsets" in recs.summary[-2]
    assert check_type_override(when, "datetime") == (
        "a UTC offset written as in 2024/03/05 9:41:12 AM GMT+1 is ahead of UTC to some "
        "programs and behind it to others; write it like +01:00"
    )
    assert classify_column(when.str.replace("GMT+", "+0", regex=False)) == "datetime"


@pytest.mark.parametrize(
    "texts",
    [
        ("10:30-12:00", "09:00-10:30", "13:00-14:15"),
        ("10:30-12:00", "09:00-12:00"),
        ("10:30-12", "9:00-10"),
        ("9:00 AM-10:30 AM", "10:30 AM-12:00 PM"),
        ("10:30+01:00", "09:00+02:00", "13:00Z"),
        ("10:30Z", "09:00Z"),
        ("3:10-05", "2:15-10", "1:20-03"),
        ("2024-01-05 10:30-12:00", "2024-02-07 09:00-10:30", "2024-03-09"),
        ("2024-01-05 22:00-06:00", "2024-02-07 21:30-05:30"),
        ("2024-01-05 13:00-14:15", "2024-02-07 09:00-17:00"),
    ],
    ids=" and ".join,
)
def test_times_with_no_date_and_ranges_of_times_are_no_dates(texts):
    when = _in_turn(*texts)
    recs = visift.recommend(_table(when))
    profile = recs.analysis["profile"]["column_profiles"][0]
    assert profile["semantic_type"] == "categorical"
    assert "type_note" not in profile
    problem = check_type_override(when, "datetime")
    if not any(text.startswith("2024") or text.endswith("M") for text in texts):
        assert "all of its values are times of day with no date" in problem
    assert problem is not None


def test_an_offset_that_may_be_the_end_of_a_range_can_be_made_clear():
    texts = ["2024-01-01 00:00-05:00", "2024-07-01 00:00-04:00"]
    assert check_type_override(_in_turn(*texts), "datetime") == (
        "2024-01-01 00:00-05:00 could end in a UTC offset or be a range of times; if "
        "these are offsets, write the times with seconds, as in 10:30:00-05:00"
    )
    for clear in (
        [text.replace("00:00-", "00:00:00-") for text in texts],
        [text.replace(" ", "T") for text in texts],
        [text.replace("-0", " -0").replace("- 0", "-0") for text in texts],
        [*texts, "2024-07-01 00:00+01:00"],
    ):
        dates = to_datetimes(_in_turn(*clear), format="mixed")
        assert classify_column(_in_turn(*clear)) == "datetime", clear
        assert str(dates[0]) == "2024-01-01 05:00:00+00:00"


@pytest.mark.parametrize("hours", [(), (1,), (1, 2)], ids=["none", "one", "two"])
def test_times_with_no_date_among_dates_are_left_out(tmp_path, hours):
    when = [_moment(row, *(hours or [0])).isoformat() for row in range(ROWS)]
    when = when if hours else [text[:19] for text in when]
    when[0], when[7], when[30] = "10:30-12:00", "9:15+05:00", "09:00Z"
    csv = tmp_path / "data.csv"
    _table(when).to_csv(csv, index=False)
    df = pd.read_csv(csv)
    line = _line(visift.recommend(df))
    assert line.row_usage.excluded == (("When not a date", 3),)
    in_utc = line.figure().layout.xaxis.title.text == "When (UTC)"
    assert in_utc == (len(hours) > 1)
    _assert_same_data(line.figure(), _run(line.raw, csv, df), str(hours))
