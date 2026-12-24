from collections.abc import Mapping

import pandas as pd

from visift.semantic_types import check_type_override, classify_column, is_row_number
from visift.types import CategorySummary, ColumnProfile, DatasetProfile, NumericSummary
from visift.value_normalization import distinct_count, finite_series


def profile_numeric_column(series: pd.Series) -> NumericSummary:
    """
    Generate additional statistics for numeric columns.
    """

    clean = series.dropna()

    if clean.empty:
        return {}

    return {
        "min": float(clean.min()),
        "max": float(clean.max()),
        "mean": float(clean.mean()),
        "median": float(clean.median()),
        "std": float(clean.std()) if len(clean) > 1 else 0.0,
    }


def profile_categorical_column(series: pd.Series) -> CategorySummary:
    """
    Generate additional statistics for category-like columns.
    """

    clean = series.dropna()

    if clean.empty:
        return {}

    counts = clean.value_counts()

    return {"top_values": counts.head(5).to_dict()}


def profile_column(
    series: pd.Series, semantic_type: str | None = None
) -> ColumnProfile:
    """
    Profile one DataFrame column. Pass semantic_type to override the
    inferred type (see check_type_override); the inferred one is kept in
    "inferred_type".

    Inference reads +/-inf in a numeric column as a missing value, so it
    can't change the type, distinct count or summary; missing_count still
    counts only empty cells.
    """

    row_count = len(series)
    missing_count = int(series.isna().sum())

    series = finite_series(series)
    notes: list[str] = []
    inferred = classify_column(series, notes)
    semantic_type = semantic_type or inferred

    unique_count = distinct_count(series)

    profile: ColumnProfile = {
        "name": str(series.name),
        "semantic_type": semantic_type,
        "pandas_dtype": str(series.dtype),
        "row_count": row_count,
        "missing_count": missing_count,
        "missing_percent": (
            round(missing_count / row_count * 100, 2) if row_count > 0 else 0
        ),
        "unique_count": unique_count,
    }

    if semantic_type != inferred:
        profile["inferred_type"] = inferred

    if semantic_type == "identifier" and is_row_number(series):
        # Why it was left out: the file's row numbers, not data.
        profile["type_note"] = "row number"
    elif notes and semantic_type == inferred:
        profile["type_note"] = notes[0]

    if semantic_type in {"numeric_discrete", "numeric_continuous"}:
        profile.update(profile_numeric_column(series))

    if semantic_type in {"categorical", "ordinal", "boolean", "geographic"}:
        profile.update(profile_categorical_column(series))

    return profile


def profile_dataset(
    df: pd.DataFrame, types: Mapping[str, str] | None = None
) -> DatasetProfile:
    """
    Profile an entire DataFrame. types maps column -> semantic type for
    columns whose inferred type should be overridden; every override is
    checked first (ValueError naming the column and the reason).
    """

    types = dict(types or {})

    for column, semantic_type in types.items():
        if column not in df.columns:
            raise ValueError(f"no column named {column!r}")
        problem = check_type_override(finite_series(df[column]), semantic_type)
        if problem is not None:
            raise ValueError(f"{column!r} can't be {semantic_type}: {problem}")
        series = df[column]
        if (
            semantic_type == "datetime"
            and pd.api.types.is_numeric_dtype(series)
            and not pd.api.types.is_bool_dtype(series)
        ):
            # Numbers such as years are a numeric time axis ("temporal"),
            # which the line scorer reads as numbers; as dates, pandas would
            # read 2019 as 2019 nanoseconds after 1970.
            types[column] = "temporal"

    return {
        "rows": len(df),
        "columns": len(df.columns),
        "column_profiles": [
            profile_column(df[column], types.get(column)) for column in df.columns
        ],
    }
