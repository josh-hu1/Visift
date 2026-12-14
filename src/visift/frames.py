"""
Exact shortcuts for pandas operations the scorers repeat for nearly every
chart.

On pandas 3, selecting a list of labels from a wide table is slow (about
0.4 ms for two columns out of fifty, and dropna costs as much again).
Building the result from the columns themselves gives the same index,
columns, dtypes and values in less than half the time. Tables where that
could differ (repeated labels, a repeated row index, MultiIndex or
RangeIndex columns) take pandas' own path.
"""

from collections.abc import Hashable, Sequence

import numpy as np
import pandas as pd


def _plain(df: pd.DataFrame, labels: list[Hashable]) -> bool:
    return (
        len(set(labels)) == len(labels)
        and df.columns.is_unique
        and df.index.is_unique
        and not isinstance(df.columns, (pd.MultiIndex, pd.RangeIndex))
    )


def _frame(
    labels: list[Hashable], columns: list[pd.Series], keep: np.ndarray
) -> pd.DataFrame:
    if not keep.all():
        columns = [column[keep] for column in columns]
    return pd.DataFrame(dict(zip(labels, columns, strict=True)))


def complete_rows(df: pd.DataFrame, columns: Sequence[Hashable]) -> pd.DataFrame:
    """df[columns].dropna(): the rows where every one of columns is present."""

    labels = list(columns)
    if not labels or not _plain(df, labels):
        return df[labels].dropna()

    series = [df[label] for label in labels]
    keep = series[0].notna().to_numpy()
    for column in series[1:]:
        keep = keep & column.notna().to_numpy()
    return _frame(labels, series, keep)


def finite_number_rows(
    df: pd.DataFrame, x: Hashable, y: Hashable
) -> pd.DataFrame | None:
    """
    The rows where x and y are both finite, for two columns that are already
    NumPy numbers (so pd.to_numeric would change nothing); None otherwise.
    """

    labels = [x, y]
    if not _plain(df, labels):
        return None

    series = [df[x], df[y]]
    if not all(
        isinstance(column.dtype, np.dtype) and column.dtype.kind in "iuf"
        for column in series
    ):
        return None

    finite = [np.isfinite(column.to_numpy()) for column in series]
    keep = np.asarray(finite[0] & finite[1], dtype=bool)
    return _frame(labels, series, keep)


def with_string_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    df with every column label as text (0 -> "0"), as profiles, candidates
    and charts name columns; the same object when they already are. Raises
    ValueError when two columns would share a name, since a chart could not
    tell them apart.
    """

    names = [str(column) for column in df.columns]
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        listed = ", ".join(repr(name) for name in repeated)
        raise ValueError(
            f"column names must be unique; repeated: {listed}. Rename them first."
        )
    if all(isinstance(column, str) for column in df.columns) and not isinstance(
        df.columns, pd.MultiIndex
    ):
        return df
    return df.set_axis(names, axis=1)
