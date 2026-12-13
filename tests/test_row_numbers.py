"""Row-number columns (evaluation/row_number_preregistration.md)."""

import numpy as np
import pandas as pd
import pytest

from visift.pipeline import analyze
from visift.profiler import profile_dataset
from visift.semantic_types import classify_column, is_row_number

N = 60
RNG = np.random.default_rng(7)


def _series(name, values):
    return pd.Series(values, name=name)


def _positions(start=1):
    return np.arange(start, N + start)


@pytest.mark.parametrize(
    ("name", "values"),
    [
        ("rownames", _positions()),
        ("rownames", RNG.permutation(_positions())),  # rows sorted since
        ("rownames", np.sort(RNG.choice(np.arange(1, 500), N, replace=False))),
        ("Unnamed: 0", _positions(0)),
        ("Unnamed: 0", RNG.permutation(_positions(0))),
        ("...1", _positions()),
        ("row.names", _positions()),
        ("", _positions()),
        ("index", _positions(0)),
        ("index", _positions(1)),
        ("X", _positions()),
        ("rownames", _positions().astype(float)),  # 1.0, 2.0, ...
    ],
)
def test_row_numbers_are_flagged(name, values):
    series = _series(name, values)
    assert is_row_number(series)
    assert classify_column(series) == "identifier"


@pytest.mark.parametrize(
    ("name", "values"),
    [
        # Ambiguous names need the exact row positions.
        ("index", RNG.permutation(_positions())),
        ("index", np.sort(RNG.choice(np.arange(1, 500), N, replace=False))),
        ("index", np.linspace(95.0, 130.0, N)),  # a price index
        ("index", np.repeat(_positions()[: N // 2], 2)),
        ("x", RNG.normal(size=N)),
        ("X", np.arange(1, 11)),  # too few rows to tell
        # Strong names still need distinct whole numbers with nothing missing.
        ("rownames", np.append(_positions()[:-1], np.nan)),
        ("rownames", np.append(_positions()[:-1], 1)),
        ("rownames", _positions() + 0.5),
        ("rownames", [f"car {i}" for i in range(N)]),
        # Sequential measurements and time axes are never row numbers.
        ("trial", _positions()),
        ("day", _positions()),
        ("t", _positions()),
        ("time", _positions()),
        ("step", _positions()),
        ("year", np.arange(1960, 1960 + N)),
        ("Index_value", _positions()),
    ],
)
def test_other_columns_are_not_row_numbers(name, values):
    series = _series(name, values)
    assert not is_row_number(series)


def test_dates_and_booleans_are_not_row_numbers():
    assert not is_row_number(
        _series("rownames", pd.date_range("2020-01-01", periods=N))
    )
    assert not is_row_number(_series("index", [True, False] * (N // 2)))


def test_identifiers_keep_the_name_rule():
    # Existing identifier detection is unchanged; "id" 1..n stays an ID by
    # its name, not because it equals the row positions.
    assert classify_column(_series("customer_id", _positions())) == "identifier"
    assert classify_column(_series("id", _positions())) == "identifier"
    assert not is_row_number(_series("id", _positions()))


def _frame():
    x = RNG.normal(size=N)
    return pd.DataFrame(
        {
            "rownames": _positions(),
            "size": np.sort(x),  # sorted like the row numbers
            "value": np.sort(x) * 2 + RNG.normal(scale=0.5, size=N),
        }
    )


def test_profile_explains_and_charts_leave_it_out():
    df = _frame()
    profile = profile_dataset(df)
    column = profile["column_profiles"][0]
    assert column["semantic_type"] == "identifier"
    assert column["type_note"] == "row number"

    analysis = analyze(df)
    used = {
        c.get(k)
        for c in analysis["scored"] + analysis["distributions"]
        for k in ("x", "y")
    }
    assert "rownames" not in used
    # Nothing is folded under it any more.
    assert "rownames" not in set(analysis["aliases"].values())


def test_overrides_still_win():
    df = _frame()
    restored = analyze(df, types={"rownames": "numeric_continuous"})
    used = {c.get(k) for c in restored["scored"] for k in ("x", "y")}
    assert "rownames" in used
    profile = profile_dataset(df, {"rownames": "numeric_continuous"})
    assert profile["column_profiles"][0]["inferred_type"] == "identifier"
    assert "type_note" not in profile["column_profiles"][0]

    marked = profile_dataset(df, {"size": "identifier"})
    size = marked["column_profiles"][1]
    assert size["semantic_type"] == "identifier"
    assert "type_note" not in size
