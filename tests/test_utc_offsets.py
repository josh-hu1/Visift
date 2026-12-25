"""Dates whose UTC offsets differ (issue 106) are the instants they name, in UTC. How a
date is written decides that, not what else is in the column: a range of times is one
only if it is written as one. A column where only some dates have an offset is never read
as dates by guessing."""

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
    "no seconds": lambda moment: moment.isoformat(" ", "minutes"),
    "+0100": "%Y-%m-%d %H:%M%z",
    " +0100": "%Y-%m-%d %H:%M:%S %z",
    "+01": lambda moment: f"{moment:%Y-%m-%dT%H:%M%z}"[:-2],
    "compact": "%Y%m%dT%H%M%S%z",
    "compact, no T": "%Y%m%d%H%M%S%z",
    "compact, no seconds": "%Y%m%d%H%M %z",
    "no colons": "%Y-%m-%d %H%M%z",
    "no colons, month first": "%m/%d/%Y %H%M %z",
    "am and pm": "%m/%d/%Y %I:%M %p %z",
    "email": format_datetime,
    "email, GMT": lambda moment: format_datetime(moment).replace("+0000", "GMT"),
    "email, names": lambda moment: f"{format_datetime(moment)} ({_zone(moment)})",
    "UTC": lambda moment: f"{moment:%Y-%m-%d %H:%M %z}".replace("+0000", "UTC"),
    "git": "%a %b %d %H:%M:%S %Y %z",
    "Twitter": "%a %b %d %H:%M:%S %z %Y",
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


def _new_york(moment):
    """A time in New York in 2024, written without seconds."""

    summer = dt.datetime(2024, 3, 10, 2) <= moment < dt.datetime(2024, 11, 3, 2)
    return f"{moment:%Y-%m-%d %H:%M}-0{4 if summer else 5}:00"


def _year(hour, step=0, rows=ROWS):
    """Dates throughout 2024, each step hours later in the day than the one before."""

    first = dt.datetime(2024, 1, 1, hour)
    days = [first + dt.timedelta(days=row * 366 // rows) for row in range(rows)]
    return [day + dt.timedelta(hours=row * step % 24) for row, day in enumerate(days)]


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
    "no seconds": [
        _new_york(moment)[: 16 if row % 2 else None]
        for row, moment in enumerate(_year(8, step=5))
    ],
    "no seconds, one date": [*map(_new_york, _year(0)[1:]), "2024-12-30 00:00"],
    # Refused for the day without an offset, not as the hours of a schedule.
    "no seconds, one day": [
        *(f"{day} 09:00-10:{row:02d}" for row, day in enumerate(DAYS)),
        "2024-02-01",
    ],
}


@pytest.mark.parametrize("values", UNCLEAR.values(), ids=list(UNCLEAR))
def test_a_mix_of_dates_with_and_without_an_offset_is_refused(tmp_path, capsys, values):
    df = _table(values)
    offsets = re.compile(r"Z$|[+-]\d\d:\d\d$")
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
        ("10:30:00 -5:00", "9:00 PM -5:00"),
        ("10:30+5:30", "9:00-5"),
        ("3:10-05", "2:15-10", "1:20-03"),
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


def _quarter_hours(sign, last):
    """2024-01-05 09:00, with each offset from 00:00 to the last hour."""

    offsets = [divmod(minutes, 60) for minutes in range(0, last * 60 + 1, 15)]
    return [f"2024-01-05 09:00{sign}{hour:02d}:{rest:02d}" for hour, rest in offsets]


# Some of these could be hours of a schedule, too, but they are written like offsets.
NO_SECONDS = {
    "one row": ["2024-01-01 14:30-05:00"],
    "two rows": ["2024-01-01 14:30-05:00", "2024-01-02 09:00-08:00"],
    "nine o'clock": ["2024-01-05 09:00-05:00", "2024-01-06 09:00-08:00"] * 30,
    "ten in the evening": ["2024-01-05 22:00-06:00", "2024-01-06 22:00-05:00"] * 30,
    "midnight": ["2024-01-05 00:00-05:00", "2024-01-06 00:00-06:00"] * 30,
    "one after the other": [
        "2024-01-05 08:00-09:00",
        "2024-01-05 09:00-10:00",
        "2024-01-05 10:00-12:00",
    ]
    * 20,
    "to midnight": ["2024-01-05 14:00-00:00", "2024-01-06 18:00-00:00"] * 30,
    "any minute": ["2024-01-05 13:45-07:20", "2024-01-06 09:10-04:56"] * 30,
    "every quarter hour behind UTC": _quarter_hours("-", 12),
    "every quarter hour ahead of UTC": _quarter_hours("+", 14),
    # A sample of the rows doesn't show the third offset.
    "a long column": [
        "2024-01-05 14:30-05:00",
        "2024-01-06 22:00-05:00",
        "2024-01-07 09:30-07:00",
    ]
    * 700,
    "New York, round the clock": [*map(_new_york, _year(0, step=5))],
    "New York, ten in the evening": [*map(_new_york, _year(22, rows=366))],
    # At 2:00 on November 3, it is 1:00 again.
    "New York, the hour that comes twice": [
        f"2024-11-0{day} 01:{minute}-0{offset}:00"
        for day, offset in [(1, 4), (2, 4), (3, 4), (3, 5), (4, 5), (5, 5)]
        for minute in ("00", "30")
    ],
    "an hour more in summer": [
        f"{day:%Y-%m-%d %H:%M}-0{4 if 4 <= day.month <= 10 else 3}:00"
        for day in _year(18)
    ],
    "an hour more every other day": [
        f"{day} 22:00-0{5 + row % 2}:00" for row, day in enumerate(DAYS)
    ],
}


@pytest.mark.parametrize("texts", NO_SECONDS.values(), ids=list(NO_SECONDS))
def test_times_without_seconds_keep_their_instants(texts):
    instants = [dt.datetime.fromisoformat(text) for text in texts]
    hours_only = [re.sub(r"([+-]\d\d):00$", r"\1", text) for text in texts]
    month_first = [f"{text[5:7]}/{text[8:10]}/{text[:4]}{text[10:]}" for text in texts]

    for written, dtype in (
        (texts, None),
        (texts, "category"),
        (hours_only, None),
        (month_first, None),
    ):
        when = pd.Series(written, dtype=dtype)
        assert classify_column(when) == "datetime"
        assert check_type_override(when, "datetime") is None
        read = to_datetimes(when, format="mixed")
        assert read.tolist() == instants
        assert (str(read.dt.tz) == "UTC") == (len(texts) > 1)


@pytest.mark.parametrize(
    "texts",
    [
        ["January 2024", "February 2024", "March 2024"],
        ["2024-01-05 14:30-05:00", "2024-01-06 14:30-05:00", "2024-01-07 14:30-05:00"],
        ["2024-01-05 14:30-05:00", "2024-01-06 14:30-05:00", "2024-01-07 14:30-08:00"],
    ],
    ids=["no offset", "one offset", "two offsets"],
)
def test_a_category_column_is_read_as_text_is(texts):
    # Repeated in order, pandas returns the dates as categories too.
    df = _table([text for text in texts for _ in range(ROWS // 3)])
    text = _line(visift.recommend(df))
    category = _line(visift.recommend(df.astype({"when": "category"})))
    assert category.takeaway == text.takeaway
    assert category.row_usage.used == ROWS
    _assert_same_data(category.figure(), text.figure(), texts[0])


@pytest.mark.parametrize(
    "name", ["an hour more in summer", "New York, ten in the evening"]
)
def test_a_chart_is_the_same_with_and_without_seconds(tmp_path, capsys, name):
    csv = tmp_path / "data.csv"
    _table(NO_SECONDS[name]).to_csv(csv, index=False)
    df = pd.read_csv(csv)
    recs = visift.recommend(df)
    line = _line(recs)
    assert _profile(df)["type_note"] == "shown in UTC"
    assert line.row_usage.used == len(df)
    assert line.figure().layout.xaxis.title.text == "When (UTC)"
    assert " UTC) to about" in line.takeaway
    if name == "New York, ten in the evening":
        # The averages are for months in UTC, where the last evening is in January.
        assert str(line.figure().data[0].x[-1])[:10] == "2025-01-01"

    df["when"] = df["when"].str.replace(r"(:\d\d)-", r"\1:00-", regex=True)
    with_seconds = _line(visift.recommend(df))
    assert (line.score, line.takeaway) == (with_seconds.score, with_seconds.takeaway)
    _assert_same_data(with_seconds.figure(), line.figure(), name)

    # The exported code, and setting the type by hand.
    df = pd.read_csv(csv)
    _assert_same_data(line.figure(), _run(line.raw, csv, df), name)
    by_hand = visift.recommend(df, types={"when": "datetime"})
    assert [rec.takeaway for rec in by_hand] == [rec.takeaway for rec in recs]
    assert main(["analyze", str(csv), "--type", "when=datetime"]) == 0
    assert line.takeaway[:40] in capsys.readouterr().out


def test_an_hour_with_am_or_pm_can_have_an_offset():
    when = _in_turn("1/5/2024 2 PM -05:00", "1/6/2024 9am+01:00")
    assert check_type_override(when, "datetime") is None
    assert to_datetimes(when, format="mixed")[:2].astype(str).tolist() == [
        "2024-01-05 19:00:00+00:00",
        "2024-01-06 08:00:00+00:00",
    ]


@pytest.mark.parametrize(
    "text",
    ["2024-01-05 14:30:00-5:00", "2024-01-05 14:30 -5:00", "1/5/2024 2:30 PM -5:00"],
)
def test_an_offset_with_one_digit_is_no_end_of_a_range(text):
    when = _in_turn(text)
    assert classify_column(when) == "datetime"
    assert check_type_override(when, "datetime") is None
    assert to_datetimes(when)[0] == pd.Timestamp("2024-01-05 19:30", tz="UTC")


@pytest.mark.parametrize(
    "endings", [("-05:75", "-04:60"), ("+14:15", "+14:30")], ids=" and ".join
)
def test_offsets_that_do_not_exist_are_not_read(endings):
    when = _in_turn(*(f"2024-01-05 09:00{ending}" for ending in endings))
    assert classify_column(when) != "datetime"
    assert check_type_override(when, "datetime") is not None


def test_a_schedule_that_is_written_like_offsets_can_be_set_to_categorical():
    df = _table(NO_SECONDS["one after the other"])
    recs = visift.recommend(df, types={"when": "categorical"})
    bars = next(rec for rec in recs if rec.chart == "bar").figure().data[0]
    assert sorted(bars.x) == NO_SECONDS["one after the other"][:3]


# After the time, none of these goes on like an offset.
RANGES = [
    "2024-01-05 09:00-17:00",
    "2024-01-05 11:00-12:30",
    "2024-01-05 13:00-22:00",
    "2024-01-05\n09:00-17:00",
    "2024-01-05 9:00-5:00",
    "2024-01-05 9:00 AM-5:00 PM",
    "2024-01-05 9:00\u202fAM-10:00\u202fAM",  # as browsers write it
    "2024-01-05 09:00-10:00 am",
    "2024-01-05 9am-5pm",
    "2024-01-05 0900-1700",
    "1/5/2024 0900-1230",
    "2024-01-05 09:00-10:00 +01:00",
    "2024-01-05 09:00-10:00-05:00",
    "2024-01-05 09:00-05:00/10:00-05:00",
    "2024-01-05 09:00 - 10:00",
    "2024-01-05 09:00\u201310:00",
    "2024-01-05 09:00 to 10:00",
    "2024-01-05 09:00..10:00",
    "2024-01-05 09:00-2024-01-05 17:00",
    "2024-01-05T09:00-05T17:00",
    "2024-01-05T09:00/2024-01-05T10:00",
    "2024-01-05T09:00/10:00",
    "2024-01-05T09:00/PT1H",
    "2024-01-05 9 AM / 5 PM",
]


@pytest.mark.parametrize("rows", [1, 2, ROWS])
@pytest.mark.parametrize("text", RANGES)
def test_a_range_that_is_written_as_one_is_no_date(text, rows):
    for when in (pd.Series([text] * rows), pd.Series([text, RANGES[0]] * rows)):
        assert classify_column(when) in ("categorical", "text")
        problem = check_type_override(when, "datetime")
        assert problem == "fewer than 90% of its values parse as dates"
        assert check_type_override(when, "categorical") is None


def test_no_other_value_changes_how_a_value_is_read():
    # One text for each offset, the ranges, and other text.
    dates = {text[16:]: text for texts in NO_SECONDS.values() for text in texts}
    texts = [*dates.values(), *RANGES, "closed 10:00-17:00", "unknown"]
    together = to_datetimes(pd.Series(texts), format="mixed")
    assert together.notna().tolist() == [text in dates.values() for text in texts]
    for text, instant in zip(texts, together, strict=True):
        alone = pd.Series([text])
        assert (classify_column(alone) == "datetime") == (text in dates.values())
        read = to_datetimes(alone, format="mixed")[0]
        assert read == instant or (read is pd.NaT and instant is pd.NaT), text


@pytest.mark.parametrize("number", [12, 101])
def test_ranges_after_a_number_are_no_dates(number):
    # pandas 3 takes the number for a day or a year.
    texts = _in_turn(f"{number} 22:00-06:00", f"{number} 21:00-05:00")
    for when in (texts, texts[:1]):
        assert classify_column(when) != "datetime"
        assert check_type_override(when, "datetime") is not None


@pytest.mark.parametrize("hours", [(), (1,), (1, 2)], ids=["none", "one", "two"])
@pytest.mark.parametrize(
    "others",
    [
        ["10:30-12:00", "9:15+05:00", "09:00Z"],
        ["2024-01-05 09:00-17:00", "2024-01-05 9:00 AM-5:00 PM"],
        ["2024-01-05T09:00/10:00", "2024-01-05 9:00-5:00", "12:30", "5 09:00-10:00"],
    ],
    ids=["no date", "ranges", "both"],
)
def test_times_with_no_date_and_ranges_among_dates_are_left_out(
    tmp_path, hours, others
):
    when = [_moment(row, *(hours or [0])).isoformat() for row in range(ROWS)]
    when = when if hours else [text[:19] for text in when]
    for row, text in zip((0, 7, 30, 31), others, strict=False):
        when[row] = text
    csv = tmp_path / "data.csv"
    _table(when).to_csv(csv, index=False)
    df = pd.read_csv(csv)
    line = _line(visift.recommend(df))
    assert line.row_usage.excluded == (("When not a date", len(others)),)
    in_utc = line.figure().layout.xaxis.title.text == "When (UTC)"
    assert in_utc == (len(hours) > 1)
    _assert_same_data(line.figure(), _run(line.raw, csv, df), str(hours))
