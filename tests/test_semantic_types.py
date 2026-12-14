import numpy as np
import pandas as pd
import pytest

from tests.conftest import FIXTURES
from visift.semantic_types import classify_column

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
