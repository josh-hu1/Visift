import re
from collections.abc import Iterator
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from visift.value_normalization import (
    AMBIGUOUS_OFFSET,
    NO_DATE_PATTERN,
    as_time_ranges,
    clock_only_mask,
    coerce_numeric_or_boolean,
    distinct_count,
    finite_series,
    may_be_time_ranges,
    offsets_differ,
    text_parts,
    to_datetimes,
)

# ==================================================
# NAME / VALUE HELPERS
# ==================================================


def normalize_column_name(series: pd.Series) -> str:
    """
    Normalize a column name for semantic-name heuristics.
    """

    name = str(series.name).strip().lower()
    name = re.sub(r"[^a-z0-9]+", "_", name)

    return name.strip("_")


def column_name_tokens(series: pd.Series) -> set[str]:
    """
    Split a normalized column name into tokens.
    """

    name = normalize_column_name(series)

    if not name:
        return set()

    return {token for token in name.split("_") if token}


def values_are_integer_like(series: pd.Series) -> bool:
    """
    Return True when all non-null numeric values are whole-number-like,
    even if pandas stores them as floats because of missing values.
    """

    numeric = pd.to_numeric(series.dropna(), errors="coerce").dropna()

    if numeric.empty:
        return False

    fractional = (numeric - numeric.round()).abs()

    return bool((fractional <= 1e-9).all())


def _normalized_values(series: pd.Series) -> Iterator[str]:
    """The values in lowercase, without spaces around them. Missing values and most
    repeats are left out."""

    for part in text_parts(series):
        for value in part.dropna().unique():
            yield str(value).strip().lower()


# ==================================================
# DATETIME
# ==================================================


class UnclearDates(ValueError):
    """Dates that can't be a time axis without guessing. The message says why, as the
    reasons of check_type_override do."""


class UnclearOffsets(UnclearDates):
    """Dates whose UTC offsets would have to be guessed."""

    NOTE = "unclear UTC offsets"  # next to the type of such a column


def _time_zones(dates: pd.Series) -> dict[str, Any]:
    """An example of each time zone name (EST, EDT) at the end of dates without a UTC
    offset, or of "" for no name. Only pandas 2 reads a date with such a name, and it
    drops the name; to pandas 3 it isn't a date."""

    text = dates.astype(str)
    named = text.str.endswith("T")

    if not named.any():
        return dict.fromkeys([""], dates.iloc[0]) if len(dates) else {}

    names = text.where(named).str.extract(r"\d:\d{2}.*\s([A-Z]{1,4}T)$", expand=False)
    names = names.mask(names.isin(["GMT", "OCT", "SAT", "SEPT"])).fillna("")
    first = ~names.duplicated()

    return dict(zip(names[first], dates[first], strict=True))


def _has_aware_and_naive(series: pd.Series) -> bool:
    """Whether datetime objects with and without a time zone are in the column. Python
    can't compare them."""

    if series.dtype != object or pd.api.types.infer_dtype(series) == "string":
        return False
    dates = (value for value in series.dropna() if isinstance(value, datetime))
    return len({date.tzinfo is None for date in dates}) > 1


def _dates(series: pd.Series) -> pd.Series | None:
    """The values read as dates, without the missing ones, or None if fewer than 90% of
    them are dates. Clock-only values ("12:30") are not dates: they stay unparsed."""

    total = series.count()
    read: list[pd.Series] = []
    failed = 0
    zones: dict[str, Any] = {}  # a date for each way the column gives a time zone
    ranges: list[pd.DataFrame | None] = []  # the UTC offsets as ends of ranges of times

    for part in text_parts(series):
        values = part.dropna()

        if values.empty:
            continue

        dates = to_datetimes(values, format="mixed")
        read.append(dates)
        found, missed = values[dates.notna()], values[dates.isna()]

        if dates.dt.tz is not None and not found.empty:
            zones.setdefault("UTC offset", found.iloc[0])
            ranges.append(as_time_ranges(found, dates.dropna()))
            # Next to dates with an offset, those without one are left out.
            others = to_datetimes(missed, format="mixed")
            without = others.notna() & (others.dt.tz is None)
            found, missed = missed[without], missed[~without]

        for name, date in _time_zones(found).items():
            zones.setdefault(name, date)

        failed += len(missed)

        if (total - failed) / total < 0.90:  # whatever the rest holds
            sample = missed.iloc[:100].astype(str)
            if sample.str.contains(AMBIGUOUS_OFFSET).all():
                raise UnclearOffsets(
                    f"a UTC offset written as in {sample.iloc[0]} is ahead of UTC to "
                    "some programs and behind it to others; write it like +01:00"
                )
            return None

    if may_be_time_ranges(ranges):
        raise UnclearDates(
            f"{zones['UTC offset']} could end in a UTC offset or be a range of times; "
            "if these are offsets, write the times with seconds, as in 10:30:00-05:00"
        )

    if len(zones) > 1:
        one, other = list(zones.values())[:2]
        raise UnclearOffsets(
            "not every date has a UTC offset such as +01:00, so Visift can't tell how "
            f"far apart {one} and {other} are; add the offset to every date, or remove "
            "the time zone from all of them"
        )

    if len(read) <= 1:
        return read[0] if read else None

    if len({str(part.dtype) for part in read}) == 1:
        return pd.concat(read)

    # pandas picks the precision and the time zone for all of the values together.
    del read
    converted = to_datetimes(series.dropna(), format="mixed")

    return None if converted.notna().mean() < 0.90 else converted


def detect_datetime(series: pd.Series, notes: list[str]) -> bool:
    """
    Determine whether a non-numeric column is probably datetime data. notes: see
    classify_column.
    """

    try:
        converted = _dates(series)

    except UnclearOffsets as problem:
        notes.append(problem.NOTE)
        return False

    except Exception:
        return False

    if converted is None:
        return False

    # Text with no year in it ("Jan", "March", "Jan 5") parses to year 1.
    # Those are calendar labels, not points in time: plotting them as dates
    # would show the year 0001 on the axis and in takeaways.
    if (converted.dropna().dt.year == 1).all():
        return False

    if offsets_differ(series, converted):
        notes.append("shown in UTC")

    return True


# ==================================================
# CALENDAR LABEL FIELDS
# ==================================================


def is_clock_only_text(series: pd.Series) -> bool:
    """Every value is a time of day with no date: "12:30", "12:30:45",
    "1:30 PM"."""

    return not series.isna().all() and all(
        clock_only_mask(part.dropna()).all() for part in text_parts(series)
    )


def is_calendar_label_text(series: pd.Series) -> bool:
    if series.isna().all():
        return False

    column_name = normalize_column_name(series)

    month_names = {
        "jan",
        "january",
        "feb",
        "february",
        "mar",
        "march",
        "apr",
        "april",
        "may",
        "jun",
        "june",
        "jul",
        "july",
        "aug",
        "august",
        "sep",
        "sept",
        "september",
        "oct",
        "october",
        "nov",
        "november",
        "dec",
        "december",
    }

    weekday_names = {
        "mon",
        "monday",
        "tue",
        "tues",
        "tuesday",
        "wed",
        "wednesday",
        "thu",
        "thur",
        "thurs",
        "thursday",
        "fri",
        "friday",
        "sat",
        "saturday",
        "sun",
        "sunday",
    }

    if column_name in {"month", "mnth", "month_name"}:
        return all(value in month_names for value in _normalized_values(series))

    if column_name in {"weekday", "dayofweek", "day_of_week", "dow"}:
        return all(value in weekday_names for value in _normalized_values(series))

    return False


# ==================================================
# IDENTIFIERS
# ==================================================


def is_identifier(series: pd.Series) -> bool:
    """
    Determine whether a column probably represents an identifier.

    Examples:
        customer_id
        user_id
        transaction_id
        UUID
    """

    if series.isna().all():
        return False

    column_name = normalize_column_name(series)

    name_suggests_id = (
        column_name == "id"
        or column_name.endswith("_id")
        or "uuid" in column_name
        or "guid" in column_name
        or "identifier" in column_name
    )

    # IDs are usually almost completely unique.
    return name_suggests_id and bool(distinct_count(series) / series.count() >= 0.95)


# ==================================================
# ROW NUMBERS
# ==================================================

# Names that only arise from writing a table's row labels to a file:
# pandas ("Unnamed: 0"), readr ("...1"), R and Rdatasets ("rownames").
_ROW_NUMBER_NAME = re.compile(
    r"^(|rownames|row\.names|row_names|rowname|unnamed:? ?_?\d+|\.\.\.\d+)$"
)

# Ordinary column names that also hold row numbers (R's read.csv names an
# unnamed first column "X"); these need values equal to the row positions.
_AMBIGUOUS_ROW_NUMBER_NAMES = {"index", "x"}

# The position test for ambiguous names needs enough rows to mean anything.
MIN_ROWS_FOR_POSITION = 20


def is_row_number(series: pd.Series) -> bool:
    """
    A row number written out as a column (pre-registered in
    evaluation/row_number_preregistration.md): distinct whole numbers with
    nothing missing, and either a name that only row labels get
    ("rownames", "Unnamed: 0", "...1"; any order, gaps allowed, since rows
    may have been sorted or filtered since), or the ambiguous name "index"
    or "x" with values exactly 0..n-1 or 1..n in row order. Any other name,
    such as trial, day, t or year holding 1..n, is never a row number.
    """

    if pd.api.types.is_bool_dtype(series) or pd.api.types.is_datetime64_any_dtype(
        series
    ):
        return False

    name = str(series.name).strip().lower()
    strong = bool(_ROW_NUMBER_NAME.match(name))

    if not strong and name not in _AMBIGUOUS_ROW_NUMBER_NAMES:
        return False

    if series.empty or series.isna().any():
        return False

    numeric = pd.to_numeric(series, errors="coerce")

    if numeric.isna().any() or not values_are_integer_like(numeric):
        return False

    if not numeric.is_unique:
        return False

    if strong:
        return True

    values = numeric.to_numpy()
    positions = np.arange(len(values))

    return len(values) >= MIN_ROWS_FOR_POSITION and bool(
        (values == positions).all() or (values == positions + 1).all()
    )


# ==================================================
# TEMPORAL NUMERIC FIELDS
# ==================================================


def is_temporal_numeric(series: pd.Series) -> bool:
    """
    Detect numeric columns that represent time.

    Supports literal calendar values such as year=2024 as well as
    compact encodings often found in public/production datasets,
    such as yr={0,1} and mnth={1,...,12}.
    """

    non_null = series.dropna()

    if non_null.empty or not values_are_integer_like(series):
        return False

    column_name = normalize_column_name(series)

    numeric = pd.to_numeric(non_null, errors="coerce").dropna()

    if numeric.empty:
        return False

    year_names = {"year", "yr", "calendar_year", "fiscal_year"}

    month_names = {"month", "mnth", "month_num", "month_number"}

    quarter_names = {"quarter", "qtr", "quarter_num", "quarter_number"}

    week_names = {"week", "wk", "week_num", "week_number"}

    day_names = {"day", "day_num", "day_number"}

    if column_name in year_names:
        # A strong name hint lets us support both literal years
        # and compact 0/1-style year encodings.
        return numeric.nunique() <= 300

    if column_name in month_names:
        return bool(numeric.between(0, 12).all() and numeric.nunique() <= 13)

    if column_name in quarter_names:
        return bool(numeric.between(0, 4).all() and numeric.nunique() <= 5)

    if column_name in week_names:
        return bool(numeric.between(0, 53).all() and numeric.nunique() <= 54)

    if column_name in day_names:
        return True

    return False


# ==================================================
# CYCLICAL CALENDAR FIELDS
# ==================================================

# Whole-number positions within a year, quarter or month. These name a
# position in a repeating cycle (month 7 of every year), not a point on a
# time axis, so in range they are grouped rather than drawn as a line.
CALENDAR_FIELD_NAMES: dict[str, frozenset[str]] = {
    "month": frozenset({"month", "mnth", "month_num", "month_number"}),
    "quarter": frozenset({"quarter", "qtr", "quarter_num", "quarter_number"}),
    "day": frozenset({"day", "day_num", "day_number"}),
    "week": frozenset({"week", "wk", "week_num", "week_number"}),
}

# The ranges a field must fall inside (its minimum and maximum both within
# one of them) to be read as a calendar position, and the type it gets.
CALENDAR_FIELD_RANGES: dict[str, tuple[tuple[int, int], ...]] = {
    "month": ((1, 12), (0, 11)),
    "quarter": ((1, 4), (0, 3)),
    "day": ((1, 31),),
    "week": ((1, 53),),
}

CALENDAR_FIELD_TYPES: dict[str, str] = {
    "month": "ordinal",
    "quarter": "ordinal",
    "day": "ordinal",
    # 53 bars is too many to read: a count (histogram, scatters), no line.
    "week": "numeric_discrete",
}

# The wider ranges within which a temporal field with one of these names is
# still a calendar position and so not a line axis. A field outside them
# (a "day" counter running 1..400) is elapsed time and can be a line axis.
CALENDAR_AXIS_NAMES: dict[str, frozenset[str]] = {
    "month": CALENDAR_FIELD_NAMES["month"] | {"month_of_year"},
    "quarter": CALENDAR_FIELD_NAMES["quarter"] | {"quarter_of_year"},
    "day": CALENDAR_FIELD_NAMES["day"] | {"day_of_month", "dom"},
    "week": CALENDAR_FIELD_NAMES["week"] | {"week_of_year"},
}

CALENDAR_AXIS_RANGES: dict[str, tuple[int, int]] = {
    "month": (0, 12),
    "quarter": (0, 4),
    "day": (0, 31),
    "week": (0, 53),
}


def _axis_name(name: object) -> str:
    """A column name as the line-axis check has always read it."""

    return str(name).strip().lower().replace("-", "_").replace(" ", "_")


def _whole_number_bounds(series: pd.Series) -> tuple[float, float] | None:
    """Minimum and maximum of a column of whole numbers, or None."""

    if series.dropna().empty or not values_are_integer_like(series):
        return None

    numeric = pd.to_numeric(series.dropna(), errors="coerce").dropna()

    if numeric.empty:
        return None

    return float(numeric.min()), float(numeric.max())


def calendar_field(series: pd.Series) -> str | None:
    """
    The calendar family ("month", "quarter", "day" or "week") of a column of
    whole numbers whose name is that family's and whose values lie in one of
    its ranges (month 1-12 or 0-11, quarter 1-4 or 0-3, day 1-31, week 1-53),
    or None.
    """

    name = normalize_column_name(series)
    family = next(
        (key for key, names in CALENDAR_FIELD_NAMES.items() if name in names), None
    )

    if family is None:
        return None

    bounds = _whole_number_bounds(series)

    if bounds is None:
        return None

    low, high = bounds

    if any(
        start <= low and high <= end for start, end in CALENDAR_FIELD_RANGES[family]
    ):
        return family

    return None


def calendar_field_type(series: pd.Series) -> str | None:
    """The type a calendar field gets (see calendar_field), or None."""

    family = calendar_field(series)

    return CALENDAR_FIELD_TYPES[family] if family else None


def calendar_levels(series: pd.Series) -> list[Any] | None:
    """
    The levels of a month, quarter or day field in calendar order (for a
    chart's category axis), or None for any other column.
    """

    if CALENDAR_FIELD_TYPES.get(calendar_field(series) or "") != "ordinal":
        return None

    return sorted(series.dropna().unique())


def is_calendar_position_axis(column_name: object, series: pd.Series | None) -> bool:
    """
    True when a temporal column named like a month, quarter, day or week
    holds values in that calendar range, so it is a position in a cycle and
    not a line axis. Without values, the name alone decides.
    """

    name = _axis_name(column_name)
    family = next(
        (key for key, names in CALENDAR_AXIS_NAMES.items() if name in names), None
    )

    if family is None:
        return False

    if series is None:
        return True

    bounds = _whole_number_bounds(series)

    if bounds is None:
        return True

    start, end = CALENDAR_AXIS_RANGES[family]

    return start <= bounds[0] and bounds[1] <= end


# ==================================================
# GEOGRAPHIC FIELDS
# ==================================================


def is_geographic(series: pd.Series) -> bool:
    """
    Detect columns that likely represent geographic identifiers.

    Token-based matching avoids accidental substring matches such as
    treating a column like platelet_count as latitude.
    """

    column_name = normalize_column_name(series)
    tokens = column_name_tokens(series)

    geographic_names = {
        "zip",
        "zipcode",
        "zip_code",
        "postal",
        "postal_code",
        "postalcode",
        "latitude",
        "longitude",
        "lat",
        "lon",
        "lng",
    }

    geographic_tokens = {
        "zip",
        "zipcode",
        "postal",
        "postalcode",
        "latitude",
        "longitude",
        "lat",
        "lon",
        "lng",
    }

    return column_name in geographic_names or bool(tokens & geographic_tokens)


# ==================================================
# ORDINAL FIELDS
# ==================================================


def is_ordinal(series: pd.Series) -> bool:
    """
    Detect low-cardinality ordered categories such as ratings,
    ranks, severity levels, priorities, and tiers.
    """

    non_null = series.dropna()

    if non_null.empty:
        return False

    tokens = column_name_tokens(series)

    ordinal_terms = {
        "rating",
        "rank",
        "level",
        "grade",
        "severity",
        "priority",
        "tier",
        "stage",
        "likert",
    }

    name_suggests_ordinal = bool(tokens & ordinal_terms)

    # Keep the useful existing score heuristic, but only when the
    # score has relatively few distinct levels.
    if "score" in tokens and non_null.nunique() <= 20:
        name_suggests_ordinal = True

    if not name_suggests_ordinal:
        return False

    return non_null.nunique() <= 20


# ==================================================
# BOOLEAN-LIKE FIELDS
# ==================================================


def is_boolean_text(series: pd.Series) -> bool:
    """
    Detect common text encodings of binary values.

    Examples:
        yes / no
        true / false
        y / n
        on / off
        "1" / "0"
    """

    recognized_pairs = (
        {"yes", "no"},
        {"true", "false"},
        {"y", "n"},
        {"on", "off"},
        {"1", "0"},
    )

    found: set[str] = set()

    for value in _normalized_values(series):
        found.add(value)

        if not any(found <= pair for pair in recognized_pairs):
            return False

    return found in recognized_pairs


def is_boolean_numeric(series: pd.Series) -> bool:
    """
    Detect numeric 0/1 indicators.

    Exact {0,1} data are treated as boolean unless a stronger
    temporal/category-code semantic rule matched first.

    Constant 0-only or 1-only fields are considered boolean only
    when their column name strongly suggests an indicator.
    """

    non_null = series.dropna()

    if non_null.empty or not values_are_integer_like(series):
        return False

    numeric = pd.to_numeric(non_null, errors="coerce").dropna()

    unique_values = {int(value) for value in numeric.unique()}

    if unique_values == {0, 1}:
        return True

    column_name = normalize_column_name(series)
    tokens = column_name_tokens(series)

    boolean_terms = {
        "flag",
        "indicator",
        "active",
        "enabled",
        "disabled",
        "holiday",
        "workingday",
        "weekend",
        "member",
        "subscribed",
        "selected",
        "verified",
    }

    name_suggests_boolean = (
        column_name.startswith("is_")
        or column_name.startswith("has_")
        or bool(tokens & boolean_terms)
    )

    return bool(
        name_suggests_boolean and unique_values and unique_values.issubset({0, 1})
    )


# ==================================================
# NUMERIC CATEGORY CODES
# ==================================================


def is_numeric_categorical_code(series: pd.Series) -> bool:
    """
    Detect low-cardinality numeric codes that represent categories
    rather than quantities.

    The rule requires BOTH:
        1. a small number of integer-like levels, and
        2. category-like evidence in the column name.

    This prevents genuine counts such as units_sold or attempts from
    being converted to categories merely because they have few values.
    """

    non_null = series.dropna()

    if non_null.empty:
        return False

    unique_count = non_null.nunique()

    if unique_count < 2 or unique_count > 30 or not values_are_integer_like(series):
        return False

    column_name = normalize_column_name(series)
    tokens = column_name_tokens(series)

    category_terms = {
        "category",
        "class",
        "group",
        "segment",
        "status",
        "type",
        "kind",
        "mode",
        "code",
        "cluster",
        "bucket",
        "band",
        "sex",
        "gender",
        "region",
        "zone",
        "season",
        "weekday",
        "dow",
        "weather",
        "weathersit",
        "condition",
    }

    exact_category_names = {
        "season",
        "weekday",
        "dayofweek",
        "day_of_week",
        "dow",
        "weathersit",
        "weather_situation",
    }

    return (
        column_name in exact_category_names
        or bool(tokens & category_terms)
        or column_name.endswith("_code")
        or column_name.endswith("_type")
        or column_name.endswith("_class")
        or column_name.endswith("class")
        or column_name.endswith("_category")
        or column_name.endswith("_status")
    )


# ==================================================
# MAIN CLASSIFIER
# ==================================================


def classify_column(series: pd.Series, notes: list[str] | None = None) -> str:
    """
    Infer the semantic type of a pandas Series.

    Possible outputs:
        empty
        boolean
        datetime
        identifier
        temporal
        geographic
        ordinal
        numeric_discrete
        numeric_continuous
        categorical
        text
        unknown

    +/-inf in a numeric column counts as a missing value. What the user should know
    about the UTC offsets of dates is added to notes.
    """

    notes = [] if notes is None else notes
    series = finite_series(series)
    row_count = int(series.count())

    if row_count == 0:
        return "empty"

    # --------------------
    # Boolean
    # --------------------
    if pd.api.types.is_bool_dtype(series):
        return "boolean"

    # --------------------
    # Already parsed datetime
    # --------------------
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"

    # --------------------
    # Identifier
    # --------------------
    if is_row_number(series) or is_identifier(series):
        return "identifier"

    # --------------------
    # Numeric
    # --------------------
    if pd.api.types.is_numeric_dtype(series):
        unique_count = series.nunique()

        # Geographic values should not be treated as quantities.
        if is_geographic(series):
            return "geographic"

        # Numeric representations of time.
        #
        # This intentionally runs before binary detection because
        # compact time encodings such as yr={0,1} are temporal.
        if is_temporal_numeric(series):
            # Whole-number positions in a year, quarter or month (mnth 1-12,
            # day 1-31) are groups in calendar order, not a time axis.
            return calendar_field_type(series) or "temporal"

        # Ordered categories such as 1-5 ratings.
        if is_ordinal(series):
            return "ordinal"

        # Named category codes such as season=1..4 or weekday=0..6.
        #
        # This runs before generic binary detection so a coded binary
        # class can remain categorical when its name clearly says so.
        if is_numeric_categorical_code(series):
            return "categorical"

        # Numeric yes/no indicators such as holiday or workingday.
        if is_boolean_numeric(series):
            return "boolean"

        # Preserve genuine low-cardinality counts when there is no
        # stronger semantic evidence of a category.
        if pd.api.types.is_integer_dtype(series) or values_are_integer_like(series):
            if unique_count <= 20:
                return "numeric_discrete"

        return "numeric_continuous"

    # --------------------
    # Strings / object columns
    # --------------------
    if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
        if is_boolean_text(series):
            return "boolean"

        if is_calendar_label_text(series):
            return "categorical"

        # Times of day with no date ("12:30", "1:30 PM") are labels for now:
        # read as dates they would all land on the day of the analysis.
        if is_clock_only_text(series):
            return "categorical"

        if detect_datetime(series, notes):
            return "datetime"

        # Charts can't put them in order as groups. (The same dates as text can be.)
        if _has_aware_and_naive(series):
            return "text"

        unique_count = distinct_count(series)
        unique_ratio = unique_count / row_count

        # Highly unique strings are more likely to be
        # free-form text than categorical data.
        if unique_ratio >= 0.80:
            return "text"

        # Few distinct repeated values -> categorical.
        if unique_count <= 20:
            return "categorical"

        # Larger sets can still be categorical if
        # values repeat frequently.
        if unique_count <= 100 and unique_ratio < 0.50:
            return "categorical"

        return "text"

    return "unknown"


# --------------------------------------------------
# User overrides
# --------------------------------------------------

# Types a user may assign to fix a misclassified column, with what each
# means for the charts. "identifier" keeps a column out of every chart.
OVERRIDE_TYPES: dict[str, str] = {
    "categorical": "groups (bars, box plots, colors)",
    "ordinal": "ordered groups (e.g. ratings 1-5)",
    "numeric_continuous": "a measurement (histograms, scatterplots)",
    "numeric_discrete": "a count (histograms, scatterplots)",
    "boolean": "yes/no (rates)",
    "datetime": "dates (line charts over time)",
    "temporal": (
        "whole numbers that mark time (years, month numbers): a line axis, "
        "except a month, quarter, week or day within its calendar range"
    ),
    "identifier": "an ID: leave it out of the charts",
}


def check_type_override(series: pd.Series, semantic_type: str) -> str | None:
    """
    None if series can be treated as semantic_type, else a short reason.
    Only conversions the scorers can rely on are allowed.
    """

    if semantic_type not in OVERRIDE_TYPES:
        return (
            f"unknown type {semantic_type!r}; choose from {', '.join(OVERRIDE_TYPES)}"
        )

    non_null = series.dropna()

    if semantic_type in {"categorical", "ordinal"}:
        if _has_aware_and_naive(series):
            return (
                "some of its dates have a UTC offset and others have none, so they "
                "can't be put in order; make them text first"
            )

    if semantic_type in {"numeric_continuous", "numeric_discrete"}:
        if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(
            series
        ):
            return "its values are not numbers"

    if semantic_type == "boolean":
        if non_null.nunique() > 2:
            return f"it has {non_null.nunique()} distinct values, not 2"
        coerced = coerce_numeric_or_boolean(non_null)
        if coerced.isna().any() or not set(coerced.unique()) <= {0, 1}:
            return "its values don't read as yes/no, true/false or 1/0"

    if semantic_type == "temporal" and not (
        pd.api.types.is_numeric_dtype(series)
        and not pd.api.types.is_bool_dtype(series)
        and values_are_integer_like(series)
    ):
        return "its values are not whole numbers"

    if semantic_type == "datetime" and not pd.api.types.is_datetime64_any_dtype(series):
        if len(non_null) == 0:
            return "fewer than 90% of its values parse as dates"
        clock_only = float(clock_only_mask(non_null, NO_DATE_PATTERN).mean())
        try:
            dates = _dates(non_null.astype(str))
        except UnclearDates as problem:
            return str(problem)
        if dates is None:
            if clock_only > 0.1:
                share = "all" if clock_only == 1 else f"{clock_only:.0%}"
                return (
                    f"{share} of its values are times of day with no date (such "
                    "as 12:30), and Visift won't attach a made-up date to them; "
                    "treat it as categorical instead"
                )
            return "fewer than 90% of its values parse as dates"

    return None
