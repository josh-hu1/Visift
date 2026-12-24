from collections.abc import Hashable, Iterable, Iterator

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


# As Python strings, texts take up to 4 bytes per character. What needs them reads a
# long text column in parts of about this many bytes, so that they are never all in
# memory a second time, and can stop at the first part that settles its answer.
PART_BYTES = 1 << 20


def text_parts(series: pd.Series) -> Iterator[pd.Series]:
    """
    A column of texts in consecutive parts of about PART_BYTES. Any other column
    comes whole, because what pandas makes of a mix of values depends on all of
    them: 1 and True are one distinct value, for example, and the first one counts.
    """

    sample = series

    if series.dtype == object:
        # Every text is an object of its own here: a thousand of them give the size.
        sample = series.iloc[:: len(series) // 1_000 + 1]
        is_text = pd.api.types.infer_dtype(series, skipna=True) == "string"
    else:
        is_text = isinstance(series.dtype, pd.StringDtype)

    rows = max(len(series), 1)

    if is_text:
        size = sample.memory_usage(index=False, deep=True)
        rows = max(PART_BYTES * len(sample) // max(size, 1), 1)

    for start in range(0, len(series), rows):
        yield series.iloc[start : start + rows]


def distinct_count(series: pd.Series) -> int:
    """
    series.nunique(), which copies every distinct text. In a column with many long
    texts, only those whose hash comes up again are compared, a sixteenth at a time.
    """

    parts = list(text_parts(series))

    if len(parts) < 16 or len(parts[0]) > 4_096:
        return int(series.nunique())

    hashes = np.concatenate(
        [
            np.fromiter(map(hash, part.dropna().to_numpy(object)), np.int64)
            for part in parts
        ]
    )
    _, positions, counts = np.unique(hashes, return_inverse=True, return_counts=True)

    # The same text has the same hash, so all of its rows are in one group.
    group = np.full(len(series), -1)
    group[series.notna().to_numpy()] = np.where(
        counts[positions] > 1, positions % 16, -1
    )

    return int((counts == 1).sum()) + sum(
        len(set(series[group == number].to_numpy(object))) for number in range(16)
    )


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


def means_are_rates(values: pd.Series) -> bool:
    """
    True when values (as coerce_numeric_or_boolean reads a column) are a
    yes/no outcome: every non-missing value is 0 or 1, so an average of them
    is the share of yes, a rate. A column of other numbers between 0 and 1
    (probabilities, shares) is not.
    """

    present = pd.unique(values.dropna())
    return len(present) > 0 and set(present) <= {0, 1}


# --------------------------------------------------
# Finite values (issue #70)
#
# In a numeric column, +/-inf is never a usable observation: everything that
# infers, scores, bins or summarizes reads it exactly as a missing value. Only
# float columns can hold it, and only columns that already hold numbers are
# checked: text such as "inf" in a category or text column stays a label.
# Disclosures keep the distinction (row usage says "{Column} infinite").
# --------------------------------------------------


# A time of day with no date: "12:30", "12:30:45", "12:30:45.5", "1:30 PM",
# "1 pm". pandas would parse these onto today's date, which the data never said.
_MERIDIEM = r"[ap]\.?\s?m\.?"
CLOCK_ONLY_PATTERN = (
    rf"\s*(?:\d{{1,2}}:\d{{2}}(?::\d{{2}}(?:\.\d+)?)?\s*(?:{_MERIDIEM})?"
    rf"|\d{{1,2}}\s*{_MERIDIEM})\s*"
)


def clock_only_mask(series: pd.Series) -> np.ndarray:
    """True where a value is a time of day with no date ("12:30", "1:30 PM",
    or a datetime.time)."""

    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_datetime64_any_dtype(
        series
    ):
        return np.zeros(len(series), dtype=bool)
    masks = [np.zeros(0, dtype=bool)]
    for part in text_parts(series):
        text = part.astype(str)
        mask = text.str.fullmatch(CLOCK_ONLY_PATTERN, case=False)
        # pandas 2 keeps the accessor on the Series. That cycle would keep a copy of
        # each text column in memory until Python's garbage collector runs.
        vars(text).pop("str", None)
        masks.append(
            mask.to_numpy(dtype=bool, na_value=False) & part.notna().to_numpy()
        )
    return np.concatenate(masks)


def to_datetimes(series: pd.Series, format: str | None = None) -> pd.Series:
    """pd.to_datetime(errors="coerce"), but a time of day with no date stays
    unparsed (NaT) instead of landing on today's date."""

    mask = clock_only_mask(series)
    if mask.any():
        # Before parsing, so the format is inferred from a real date.
        series = series.mask(mask)
    return pd.to_datetime(series, errors="coerce", format=format)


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
