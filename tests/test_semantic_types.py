import tracemalloc

import numpy as np
import pandas as pd
import pytest

from tests.conftest import FIXTURES
from visift import semantic_types, value_normalization
from visift.semantic_types import check_type_override, classify_column

N = 200
_rng = np.random.default_rng(0)


def _ints(low, high, name):
    return pd.Series(_rng.integers(low, high, N), name=name)


def _choice(values, name):
    return pd.Series(_rng.choice(values, N), name=name)


CASES = [
    # (case id, series, expected semantic type)
    ("empty", pd.Series([np.nan] * N, name="blank"), "empty"),
    ("bool dtype", _choice([True, False], "active"), "boolean"),
    ("yes/no text", _choice(["yes", "no"], "subscribed"), "boolean"),
    ("Y/N text", _choice(["Y", "N"], "flag"), "boolean"),
    ("0/1 indicator", _ints(0, 2, "holiday"), "boolean"),
    ("parsed datetime", pd.Series(pd.date_range("2024-01-01", periods=N)), "datetime"),
    (
        "ISO date strings",
        pd.Series(pd.date_range("2024-01-01", periods=N).astype(str), name="date"),
        "datetime",
    ),
    (
        "sequential integer id",
        pd.Series(np.arange(1000, 1000 + N), name="customer_id"),
        "identifier",
    ),
    (
        "uuid-named strings",
        pd.Series([f"{i:08x}-aaaa" for i in range(N)], name="uuid"),
        "identifier",
    ),
    ("year", _ints(2010, 2024, "year"), "temporal"),
    ("numeric month", _ints(1, 13, "mnth"), "ordinal"),
    (
        "month abbreviations",
        _choice(["Jan", "Feb", "Mar", "Apr", "May", "Jun"], "month"),
        "categorical",
    ),
    ("numeric-coded season", _ints(1, 5, "season"), "categorical"),
    ("numeric-coded weekday", _ints(0, 7, "weekday"), "categorical"),
    ("zip code", _ints(90000, 96000, "zip_code"), "geographic"),
    ("1-5 rating", _ints(1, 6, "rating"), "ordinal"),
    ("small count", _ints(0, 8, "children"), "numeric_discrete"),
    (
        "continuous",
        pd.Series(_rng.normal(50, 10, N), name="price"),
        "numeric_continuous",
    ),
    ("string category", _choice(list("ABCD"), "segment"), "categorical"),
    (
        "free text",
        pd.Series([f"free text {i} words" for i in range(N)], name="comment"),
        "text",
    ),
]


@pytest.mark.parametrize(
    ("series", "expected"), [(s, e) for _, s, e in CASES], ids=[c[0] for c in CASES]
)
def test_classify_column(series, expected):
    assert classify_column(series) == expected


FIXTURE_EXPECTATIONS = {
    "sample_data.csv": {
        "customer_id": "identifier",
        "date": "datetime",
        "region": "categorical",
        "revenue": "numeric_continuous",
        "units": "numeric_discrete",
        "subscribed": "boolean",
        "notes": "text",
    },
    "tricky_data.csv": {
        "employee_id": "identifier",
        "year": "temporal",
        "zip_code": "geographic",
        "rating": "ordinal",
        "price": "numeric_continuous",
        "department": "categorical",
        "signup_date": "datetime",
        "description": "text",
        "is_active": "boolean",
    },
}


@pytest.mark.parametrize("filename", sorted(FIXTURE_EXPECTATIONS))
def test_fixture_tables(filename):
    df = pd.read_csv(FIXTURES / filename)
    inferred = {column: classify_column(df[column]) for column in df.columns}
    assert inferred == FIXTURE_EXPECTATIONS[filename]


# Text without a year parses to year 1 ("Jan" -> 0001-01-01). Such columns are
# calendar labels, whatever the column is called; text with a year stays a date.
_YEARLESS = np.random.default_rng(7)


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        (["Jan", "Feb", "Mar", "Apr"], "categorical"),
        (["January", "March", "May"], "categorical"),
        (["JAN", "FEB", "MAR"], "categorical"),
        (["Jan 5", "Feb 7", "Mar 9"], "categorical"),
        (["Jan 2020", "Feb 2020", "Mar 2020"], "datetime"),
        (["2020-01", "2020-02", "2020-03"], "datetime"),
    ],
)
def test_text_without_a_year_is_not_a_date(values, expected):
    series = pd.Series(_YEARLESS.choice(values, N), name="period")
    assert classify_column(series) == expected


def test_month_names_never_reach_a_chart_as_year_one():
    import visift

    rng = np.random.default_rng(3)
    month = rng.choice(["Jan", "Feb", "Mar", "Apr"], 300)
    df = pd.DataFrame({"m": month, "v": rng.normal(size=300) + (month == "Apr")})
    recs = visift.recommend(df)
    types = {
        c["name"]: c["semantic_type"]
        for c in recs.analysis["profile"]["column_profiles"]
    }
    assert types["m"] == "categorical"
    assert recs.analysis["recommendations"]
    for rec in recs:
        assert rec.chart != "line"
        assert "0001" not in str(rec.takeaway)


# --------------------------------------------------
# Long text is checked in parts
# --------------------------------------------------

_DAYS = [str(day.date()) for day in pd.date_range("2024-01-01", periods=100)]
_TEXTS = [f"note {i} 😀" for i in range(100)]
_ZONES = ["2024-01-01T00:00:00+01:00", "2024-07-01T00:00:00+02:00"]
_ANSWERS = ["yes", "No ", " YES"] * 30

IN_PARTS = {
    "text": ("notes", _TEXTS, "text"),
    "a few texts": ("group", ["Zürich 😀", "Bern", "Genf"] * 30, "categorical"),
    "dates": ("when", _DAYS, "datetime"),
    "9 in 10 are dates": ("when", _DAYS[:90] + _TEXTS[:10], "datetime"),
    "9 in 10 are dates, from the 11th": ("when", _TEXTS[:10] + _DAYS[:90], "datetime"),
    "fewer are dates": ("when", _DAYS[:89] + _TEXTS[:11], "text"),
    "fewer are dates, from the 12th": ("when", _TEXTS[:11] + _DAYS[:89], "text"),
    # Not the same in every version of pandas. All of a column is read with the
    # precision that any of its values needs, for example, and the year 3000 is out
    # of range in nanoseconds.
    "precisions": (
        "when",
        ["3000-01-01"] * 12 + _DAYS[:87] + ["2024-01-01 00:00:00.123456789"],
        None,
    ),
    "time zones": ("when", _ZONES[:1] * 50 + _ZONES[1:] * 50, "datetime"),
    "a time zone or none": ("when", _ZONES[:1] * 50 + _DAYS[:50], "text"),
    # Midnight in New York, and nights that end at 5:00 or 6:00.
    "summer time": (
        "when",
        [f"{day} 00:00-0{5 if day < '2024-03-10' else 4}:00" for day in _DAYS],
        "datetime",
    ),
    "ranges of times": (
        "when",
        [f"{day} 22:00-0{5 + row % 2}:00" for row, day in enumerate(_DAYS)],
        "text",
    ),
    "one time with seconds": (
        "when",
        [f"{day} 22:00-0{5 + row % 2}:00" for row, day in enumerate(_DAYS[1:])]
        + [f"{_DAYS[0]} 22:00:00-05:00"],
        "datetime",
    ),
    "dates and gaps": ("when", [None] * 20 + _DAYS[:40] + [None] * 40, "datetime"),
    "yes and no": ("done", _ANSWERS, "boolean"),
    "yes, no and more": ("done", [*_ANSWERS, "maybe"], "categorical"),
    "only yes": ("done", ["yes"] * 90, "categorical"),
    "months": ("month", ["Jan", "MARCH ", "dec"] * 30, "categorical"),
    "weekdays": ("weekday", ["Mon", "tue", " Sunday"] * 30, "categorical"),
    # 1 and True are one distinct value: the first of them.
    "mixed values": ("done", [1, 0, True, "0"] * 25, "boolean"),
    "identifiers": ("user_id", _TEXTS, "identifier"),
    "identifiers and gaps": ("user_id", _TEXTS[:60] + [None] * 40, "identifier"),
    "nothing": ("notes", [None] * 90, "empty"),
}


@pytest.mark.parametrize("part", [1, 100, 1_000])
@pytest.mark.parametrize(
    ("name", "values", "expected"), IN_PARTS.values(), ids=list(IN_PARTS)
)
def test_types_do_not_depend_on_the_size_of_a_part(
    name, values, expected, part, monkeypatch
):
    series = pd.Series(values, name=name)
    whole = classify_column(series)
    assert expected in (whole, None)
    monkeypatch.setattr(value_normalization, "PART_BYTES", part)
    assert classify_column(series) == whole


def test_the_type_of_long_text_takes_little_memory_and_few_date_checks(monkeypatch):
    texts = pd.Series([f"{i} " + "Lovely flat 😀 " * 150 for i in range(4_000)])
    texts.name = "month"  # or its values aren't compared with the names of months
    copied = 4 * sum(map(len, texts))  # in Python, where an emoji is in every text
    read = []
    to_datetimes = semantic_types.to_datetimes

    def count(series, **options):
        read.append(len(series))
        return to_datetimes(series, **options)

    monkeypatch.setattr(semantic_types, "to_datetimes", count)
    tracemalloc.start()
    try:
        assert classify_column(texts) == "text"
        assert "fewer than 90%" in check_type_override(texts, "datetime")
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    assert peak < copied / 3
    # A tenth of the values, and the rest of the part that they end in, settle it.
    assert sum(read) < 2 * (0.1 * len(texts) + 600)
