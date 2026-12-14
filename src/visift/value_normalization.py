from collections.abc import Hashable, Iterable

import numpy as np
import pandas as pd

BOOLEAN_TEXT_TO_NUMBER = {
    "yes": 1.0,
    "true": 1.0,
    "y": 1.0,
    "on": 1.0,
    "1": 1.0,
    "no": 0.0,
    "false": 0.0,
    "n": 0.0,
    "off": 0.0,
    "0": 0.0,
}


def is_boolean_like_series(series: pd.Series) -> bool:
    non_null = series.dropna()

    if non_null.empty:
        return False

    if pd.api.types.is_bool_dtype(series):
        return True

    if pd.api.types.is_numeric_dtype(series):
        numeric = pd.to_numeric(non_null, errors="coerce").dropna()

        if len(numeric) != len(non_null):
            return False

        return set(numeric.astype(float).unique()) == {0.0, 1.0}

    normalized = non_null.astype("string").str.strip().str.lower()

    observed = set(normalized.dropna().unique())

    recognized_pairs = (
        {"yes", "no"},
        {"true", "false"},
        {"y", "n"},
        {"on", "off"},
        {"1", "0"},
    )

    return any(observed == pair for pair in recognized_pairs)


def coerce_numeric_or_boolean(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.astype(float)

    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")

    normalized = series.astype("string").str.strip().str.lower()

    observed = set(normalized.dropna().unique())

    recognized_pairs = (
        {"yes", "no"},
        {"true", "false"},
        {"y", "n"},
        {"on", "off"},
        {"1", "0"},
    )

    if any(observed == pair for pair in recognized_pairs):
        return normalized.map(BOOLEAN_TEXT_TO_NUMBER).astype(float)

    return pd.to_numeric(series, errors="coerce")


# --------------------------------------------------
# Finite values (issue #70)
#
# In a numeric column, +/-inf is never a usable observation: everything that
# infers, scores, bins or summarizes reads it exactly as a missing value. Only
# float columns can hold it, and only columns that already hold numbers are
# checked: text such as "inf" in a category or text column stays a label.
# Disclosures keep the distinction (row usage says "{Column} infinite").
# --------------------------------------------------


def infinite_mask(series: pd.Series) -> np.ndarray:
    """True where a float column holds +/-inf; all False for other columns."""

    if not pd.api.types.is_float_dtype(series):
        return np.zeros(len(series), dtype=bool)
    return np.isinf(series.to_numpy(dtype=float, na_value=np.nan))


def finite_series(series: pd.Series) -> pd.Series:
    """series with +/-inf as missing values (the same object when it has none)."""

    mask = infinite_mask(series)
    return series.mask(mask) if mask.any() else series


def finite_frame(
    df: pd.DataFrame, columns: Iterable[Hashable] | None = None
) -> pd.DataFrame:
    """
    df with +/-inf as missing values in its float columns (only those in
    columns, when given). The same object when there is nothing to replace,
    so finite data takes no copy and gives identical results.
    """

    labels = df.columns if columns is None else columns
    replaced: dict[Hashable, pd.Series] = {}
    for label in dict.fromkeys(labels):
        if label not in df.columns:
            continue
        series = df[label]
        if not isinstance(series, pd.Series):  # repeated column label
            continue
        clean = finite_series(series)
        if clean is not series:
            replaced[label] = clean
    if not replaced:
        return df
    out = df.copy()
    for label, clean in replaced.items():
        out[label] = clean
    return out
