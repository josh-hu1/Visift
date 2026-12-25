import re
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
# The same, or with a UTC offset ("12:30+01:00"), or a range of times ("10:30-12:00"),
# whose end pandas would take for an offset.
NO_DATE_PATTERN = (
    rf"{CLOCK_ONLY_PATTERN}(?:(?:z|utc|gmt|[+-]\d{{2}}(?::?\d{{2}})?)\s*)?"
)


def clock_only_mask(series: pd.Series, pattern: str = CLOCK_ONLY_PATTERN) -> np.ndarray:
    """True where a value is a time of day with no date ("12:30", "1:30 PM",
    or a datetime.time)."""

    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_datetime64_any_dtype(
        series
    ):
        return np.zeros(len(series), dtype=bool)
    masks = [np.zeros(0, dtype=bool)]
    for part in text_parts(series):
        text = part.astype(str)
        mask = text.str.fullmatch(pattern, case=False)
        # pandas 2 keeps the accessor on the Series. That cycle would keep a copy of
        # each text column in memory until Python's garbage collector runs.
        vars(text).pop("str", None)
        masks.append(
            mask.to_numpy(dtype=bool, na_value=False) & part.notna().to_numpy()
        )
    return np.concatenate(masks)


# The UTC offset a date ends in: "+01:00", "+0100" or "+01", or "Z", "UTC" or "GMT"
# for none. It comes after a date and a time ("2024-01-05 12:00:00+01:00") or, last,
# after the year ("Jan 5 12:00:00 2024 +0100"). An email's date can have the name of the
# time zone after it, in parentheses. Three endings are left out because they don't
# settle an offset: "GMT+1" (see AMBIGUOUS_OFFSET), a name such as "CST", which is in
# use in America, in China and in Cuba, and, without a date, "10:30-12:00", which is a
# range of times.
_UTC_OFFSET = (
    r"\d(?:[^\d:]+\d{1,2}:\d{2}(?::\d{2})?|[Tt]\d{2}(?:\d{2}){0,2})(?:[.,]\d+)?\s*"
    r"(?:[AaPp]\.?[Mm]\.?\s*)?(?:\d{4}\s+)?"
    r"([Zz]|UTC|GMT|[+-]\d{2}(?::?\d{2}){0,2})\s*(?:\([A-Za-z ]+\)\s*)?$"
)
# Ahead of UTC to most programs, but behind it to some, pandas among them.
AMBIGUOUS_OFFSET = r"\d\s*(?:[AaPp][Mm]\s*)?(?:UTC|GMT)[+-]\d{1,2}(?::?\d{2})?\s*$"
# With a date and no seconds, it can be either: "2024-01-05 10:30-12:00".
_OFFSET_OR_RANGE = (
    r"(?s)^(?P<day>.*)[^\d:Tt](?P<hour>\d{1,2}):(?P<minute>\d{2})"
    r"-(?P<end>\d{2})(?::(?P<end_minute>\d{2}))?\s*$"
)
# The offsets behind UTC that are in use, in hours.
_HOURS_BEHIND_UTC = [*range(1, 13), 2.5, 3.5, 4.5, 9.5]
# As a word, the offset would become a fixed part of the format that pandas takes from
# the first date. As a number, it fits the dates with other offsets too.
ZERO_OFFSET_WORD = r"(?:UTC|GMT|z)\s*$"


def utc_offsets(series: pd.Series) -> pd.Series:
    """The UTC offset that each date ends in, in seconds; NaN where there is none, or
    none that is in use somewhere (-12:00 to +14:00)."""

    text = series.astype(str)
    offsets = text.str.extract(_UTC_OFFSET, expand=False)
    vars(text).pop("str", None)  # see clock_only_mask
    seconds = {}
    for offset in offsets.dropna().unique():
        digits = re.sub(r"\D", "", offset).ljust(6, "0")
        ahead = int(digits[:2]) * 3600 + int(digits[2:4]) * 60 + int(digits[4:])
        ahead = -ahead if offset.startswith("-") else ahead
        seconds[offset] = ahead if -12 <= ahead / 3600 <= 14 else np.nan
    return offsets.map(seconds)


def _range_parts(values: pd.Series) -> pd.DataFrame | None:
    """The dates as if they were ranges of times: the day, the hour and minute of the
    start, and the end in hours. None if a UTC offset can't be the end of a range."""

    text = values.astype(str).str.extract(_OFFSET_OR_RANGE)
    if text["day"][utc_offsets(values).notna()].isna().any():
        return None
    parts = text.drop(columns="day").astype(float)
    parts["end"] += parts.pop("end_minute").fillna(0) / 60
    parts["day"] = pd.to_datetime(
        text["day"], errors="coerce", format="mixed", utc=True
    )
    return parts.dropna()


def may_be_time_ranges(series: pd.Series) -> bool:
    """
    Whether the dates end in different UTC offsets that could be ends of ranges of times
    instead: "2024-01-05 09:00-10:00". They are offsets if fewer than 90% of them make
    sense as ranges ("14:30-05:00" doesn't), or if they change between winter and summer
    as the clocks of one place do.
    """

    found = []

    # A sample settles most cases.
    for values in (series.iloc[:: len(series) // 1_000 + 1], *text_parts(series)):
        parts = _range_parts(values)
        if parts is None:
            return False
        found.append(parts)

    parts = pd.concat(found[1:], ignore_index=True)
    hour, end = parts["hour"], parts["end"]
    start = hour + parts["minute"] / 60

    if end.nunique() < 2:
        return False
    if not end.isin(_HOURS_BEHIND_UTC).all():
        return True

    # A range can end later that day. From a mark of five minutes, it can also last until
    # the next day, or be written without am and pm, as in "09:00-05:00".
    next_day = (
        (hour >= 15)  # a night shift
        | (hour >= 12) & (end >= 9)  # a night at a hotel
        | (hour >= 10) & (end <= 4)  # a bar
        | (end <= 2)  # a subway
    )
    on_a_mark = parts["minute"] % 5 == 0
    makes_sense = [
        (start <= end) | on_a_mark & next_day,
        on_a_mark & hour.between(1, 12),
    ]
    if max(values.mean() for values in makes_sense) < 0.90:
        return False

    return not _change_with_summer_time(parts["day"], start, end)


def _change_with_summer_time(day: pd.Series, start: pd.Series, end: pd.Series) -> bool:
    """
    Whether the hours behind UTC (end) are those of one place in the north: one less from
    March or April to October or November, at the same times of day (start). In a schedule
    that is an hour earlier in summer, the start changes too. In the south, the hours
    change the other way, but so do those of a bar that closes later in summer.
    """

    if end.nunique() != 2 or end.max() - end.min() != 1:
        return False

    summer = end == end.min()
    if start.isin(set(start[summer]) & set(start[~summer])).mean() <= 0.5:
        return False

    month = day.dt.month
    if month[summer].isin([12, 1, 2]).any() or month[~summer].between(5, 9).any():
        return False

    # In the months between, one change in spring and one in fall.
    season = 2 * day.dt.year + np.where(summer, 0, np.where(month > 9, 1, -1))
    moment = day + pd.to_timedelta(start + end, unit="h")
    return season.iloc[moment.argsort(kind="stable")].is_monotonic_increasing


def _dates_differ_in_offset(series: pd.Series) -> bool:
    offsets = utc_offsets(series)
    if offsets.nunique() < 2:
        return False
    # Other text can end like a date ("error at 10:00+01:00").
    stated = offsets.notna()
    dates = pd.to_datetime(series[stated], errors="coerce", format="mixed", utc=True)
    return offsets[stated][dates.notna()].nunique() > 1


def _read_with_one_offset(series: pd.Series, format: str | None) -> pd.Series | None:
    """What pd.to_datetime makes of the dates, or None if their UTC offsets differ or
    only some have one. pandas can't hold such dates in one column."""

    if not pd.api.types.is_datetime64_any_dtype(series):
        # A sample settles most cases. pandas takes much longer to notice, and pandas 2
        # prints a warning.
        if _dates_differ_in_offset(series.iloc[:: len(series) // 1_000 + 1]):
            return None

    try:
        dates = pd.to_datetime(series, errors="coerce", format=format)
    except (TypeError, ValueError):  # pandas 3
        return None
    if dates.dtype == object:  # pandas 2
        return None

    # pandas gives no error if the first date has no offset and texts after it do, or if
    # they are datetime objects. It leaves out the dates that differ from the first.
    missed = series[(dates.isna() & series.notna()).to_numpy()]
    if missed.empty or dates.isna().all():
        return dates
    missed = missed[utc_offsets(missed).notna()]
    if pd.to_datetime(missed, errors="coerce", format="mixed", utc=True).isna().all():
        return dates
    # A text can also have the same offset, but in another format than the first date.
    is_text = all(isinstance(value, str) for value in missed)
    one_offset = dates.dt.tz is not None and not _dates_differ_in_offset(series)
    return dates if is_text and one_offset else None


def to_datetimes(series: pd.Series, format: str | None = None) -> pd.Series:
    """
    pd.to_datetime(errors="coerce"), except for two kinds of values.

    A time of day with no date stays unparsed (NaT) instead of landing on today's date,
    also with a UTC offset or as a range of times.

    Dates whose UTC offsets differ are the instants they name, in UTC. Among them, a
    date with no offset stays unparsed: nothing says which instant it is.
    """

    mask = clock_only_mask(series, NO_DATE_PATTERN)
    if mask.any():
        # Before parsing, so the format is inferred from a real date.
        series = series.mask(mask)

    dates = _read_with_one_offset(series, format)
    if dates is not None:
        return dates

    text = series.astype(str)
    # As objects, because a categorical column takes no new values.
    series = series.astype(object).where(utc_offsets(series).notna())
    series = series.mask(
        text.str.contains(ZERO_OFFSET_WORD),
        text.str.replace(ZERO_OFFSET_WORD, "+00:00", regex=True),
    )
    return pd.to_datetime(series, errors="coerce", format=format, utc=True)


def offsets_differ(series: pd.Series, dates: pd.Series) -> bool:
    """Whether to_datetimes put the dates of series in UTC because their UTC offsets
    differ, and not because each of them is written in UTC."""

    if pd.api.types.is_datetime64_any_dtype(series) or str(dates.dt.tz) != "UTC":
        return False
    text = series.astype(str)
    return bool(utc_offsets(text[~text.str.endswith("Z")]).fillna(0).any())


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
