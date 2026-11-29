"""Exact pandas shortcuts used by the scorers (visift.frames)."""

import numpy as np
import pandas as pd
import pytest

from visift.frames import complete_rows, finite_number_rows


def _old_clean_numeric_pairs(df, x, y):
    clean = df[[x, y]].copy()
    clean[x] = pd.to_numeric(clean[x], errors="coerce")
    clean[y] = pd.to_numeric(clean[y], errors="coerce")
    clean = clean.replace([np.inf, -np.inf], np.nan)
    return clean.dropna()


MIXED = pd.DataFrame(
    {
        "number": [1.0, None, 3.0, np.inf, 5.0],
        "count": [1, 2, 3, 4, 5],
        "label": ["a", "b", None, "d", "e"],
        "nullable": pd.array([1, 2, 3, None, 5], dtype="Int64"),
        "category": pd.Categorical(["u", "v", "u", None, "v"]),
        "when": pd.to_datetime(
            ["2020-01-01", None, "2020-01-03", "2020-01-04", "2020-01-05"]
        ),
        "flag": [True, False, True, True, False],
        "small": np.array([1.5, 2.5, np.nan, 4.5, 5.5], dtype=np.float32),
    },
    index=[10, 11, 12, 13, 14],
)


def _same(left, right):
    pd.testing.assert_frame_equal(
        left, right, check_exact=True, check_index_type=True, check_column_type=True
    )


@pytest.mark.parametrize("x", list(MIXED.columns))
@pytest.mark.parametrize("y", list(MIXED.columns))
def test_complete_rows_is_select_then_dropna(x, y):
    columns = [x] if x == y else [x, y]
    _same(complete_rows(MIXED, columns), MIXED[columns].dropna())


@pytest.mark.parametrize(
    "df",
    [
        # A repeated row index, integer column names and an empty table all
        # take pandas' own path or must match it.
        pd.DataFrame({"a": [1.0, None, 3.0], "b": [1, 2, 3]}, index=[0, 0, 1]),
        pd.DataFrame({0: [1.0, None, 3.0], 1: ["x", "y", None]}),
        pd.DataFrame({"a": pd.Series([], dtype=float), "b": pd.Series([], dtype=str)}),
    ],
)
def test_complete_rows_edge_tables(df):
    columns = list(df.columns)
    _same(complete_rows(df, columns), df[columns].dropna())


def test_complete_rows_does_not_share_data_with_the_table():
    df = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
    rows = complete_rows(df, ["a", "b"])
    rows.loc[0, "a"] = 99.0
    assert df.loc[0, "a"] == 1.0


@pytest.mark.parametrize(
    ("x", "y"),
    [("number", "count"), ("count", "number"), ("small", "number"), ("count", "count")],
)
def test_finite_number_rows_matches_the_scatter_cleaning(x, y):
    if x == y:
        assert finite_number_rows(MIXED, x, y) is None
        return
    rows = finite_number_rows(MIXED, x, y)
    _same(rows, _old_clean_numeric_pairs(MIXED, x, y))
    assert np.isfinite(rows.to_numpy(dtype=float)).all()


@pytest.mark.parametrize("other", ["label", "nullable", "category", "when", "flag"])
def test_finite_number_rows_leaves_other_types_to_pandas(other):
    assert finite_number_rows(MIXED, "number", other) is None
