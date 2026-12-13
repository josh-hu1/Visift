from itertools import combinations

import pandas as pd

from visift.binning import MIN_DISTINCT_VALUES
from visift.semantic_types import is_calendar_position_axis
from visift.types import Candidate, DatasetProfile

NUMERIC_TYPES = {"numeric_continuous", "numeric_discrete"}

CATEGORY_TYPES = {"categorical", "ordinal", "boolean", "geographic"}

# Category-like fields that can sensibly define groups for
# a binary-rate comparison.
#
# Boolean is intentionally excluded here. When both variables
# are boolean, there is no obvious predictor/outcome direction
# to infer automatically from semantics alone.
RATE_PREDICTOR_TYPES = {"categorical", "ordinal", "geographic"}

TIME_TYPES = {"datetime", "temporal"}


def get_semantic_type(profile: DatasetProfile, column_name: str | None) -> str | None:
    """
    Get semantic type for a column from the dataset profile.
    """

    for column in profile["column_profiles"]:
        if column["name"] == column_name:
            return column["semantic_type"]

    return None


def generate_candidates(
    df: pd.DataFrame, profile: DatasetProfile, target: str | None = None
) -> list[Candidate]:
    """
    Generate valid visualization candidates based on
    semantic column types.

    Candidate generation is intentionally permissive:
    it decides whether a visualization can make semantic
    sense. The scoring layer decides whether the resulting
    visualization is actually informative.

    With a target (the outcome column the user wants to explain), the
    candidate set is the same plus the target-oriented charts that have no
    direction without one: see target_candidates().
    """

    candidates: list[Candidate] = []

    columns = list(df.columns)

    # ---------------------------------
    # Single-column visualizations
    # ---------------------------------

    for column in columns:
        semantic_type = get_semantic_type(profile, column)

        # Numeric distribution
        if semantic_type in NUMERIC_TYPES:
            candidates.append({"chart": "histogram", "x": column})

        # Category counts
        if semantic_type in CATEGORY_TYPES:
            candidates.append({"chart": "bar", "x": column, "aggregation": "count"})

    # ---------------------------------
    # Two-column visualizations
    # ---------------------------------

    for col1, col2 in combinations(columns, 2):
        type1 = get_semantic_type(profile, col1)

        type2 = get_semantic_type(profile, col2)

        # -----------------------------
        # Numeric + Numeric
        # -----------------------------

        if type1 in NUMERIC_TYPES and type2 in NUMERIC_TYPES:
            candidates.append({"chart": "scatter", "x": col1, "y": col2})

        # -----------------------------
        # Time + Numeric
        # -----------------------------

        if type1 in TIME_TYPES and type2 in NUMERIC_TYPES:
            candidates.append({"chart": "line", "x": col1, "y": col2})

        elif type2 in TIME_TYPES and type1 in NUMERIC_TYPES:
            candidates.append({"chart": "line", "x": col2, "y": col1})

        # -----------------------------
        # Category + Numeric
        # -----------------------------

        if type1 in CATEGORY_TYPES and type2 in NUMERIC_TYPES:
            candidates.append(
                {"chart": "bar", "x": col1, "y": col2, "aggregation": "mean"}
            )

            candidates.append({"chart": "box", "x": col1, "y": col2})

        elif type2 in CATEGORY_TYPES and type1 in NUMERIC_TYPES:
            candidates.append(
                {"chart": "bar", "x": col2, "y": col1, "aggregation": "mean"}
            )

            candidates.append({"chart": "box", "x": col2, "y": col1})

        # -----------------------------
        # Category + Boolean Outcome
        # -----------------------------
        #
        # The mean of a boolean outcome is the positive rate:
        #
        #     mean(converted) = conversion rate
        #     mean(churned)   = churn rate
        #     mean(survived)  = survival rate
        #
        # This reuses the existing mean-bar scoring path rather
        # than introducing a separate chart/scorer family.

        if type1 in RATE_PREDICTOR_TYPES and type2 == "boolean":
            candidates.append(
                {"chart": "bar", "x": col1, "y": col2, "aggregation": "mean"}
            )

        elif type2 in RATE_PREDICTOR_TYPES and type1 == "boolean":
            candidates.append(
                {"chart": "bar", "x": col2, "y": col1, "aggregation": "mean"}
            )

        # -----------------------------
        # Category + Category
        # -----------------------------
        #
        # A heatmap of how often each pair of categories occurs, for the
        # pairs that the rate bars above don't already cover. Pre-registered
        # in evaluation/heatmap_preregistration.md.

        elif type1 in CATEGORY_TYPES and type2 in CATEGORY_TYPES:
            candidates.append({"chart": "heatmap", "x": col1, "y": col2})

        # -----------------------------
        # Numeric + Boolean Outcome, binned
        # -----------------------------
        #
        # Outcome rate by quintile of a numeric column: catches effects
        # that are not monotonic (higher at both ends), which box plots and
        # correlations read as "no difference". Pre-registered in
        # evaluation/binned_rate_preregistration.md.

        for numeric, outcome, numeric_type, outcome_type in (
            (col1, col2, type1, type2),
            (col2, col1, type2, type1),
        ):
            if (
                numeric_type in NUMERIC_TYPES
                and outcome_type == "boolean"
                and df[numeric].nunique() >= MIN_DISTINCT_VALUES
            ):
                candidates.append(
                    {
                        "chart": "bar",
                        "x": numeric,
                        "y": outcome,
                        "aggregation": "binned_rate",
                    }
                )

    eligible = [
        candidate
        for candidate in candidates
        if (
            candidate.get("chart") != "line"
            or is_line_eligible_time_axis(
                candidate.get("x"),
                get_semantic_type(profile, candidate.get("x")),
                df[candidate["x"]] if candidate.get("x") in df.columns else None,
            )
        )
    ]

    if target is None:
        return eligible

    existing = {_candidate_key(candidate) for candidate in eligible}

    return eligible + [
        candidate
        for candidate in target_candidates(df, profile, target)
        if _candidate_key(candidate) not in existing
    ]


def _candidate_key(candidate: Candidate) -> tuple[str, str, str | None, str | None]:
    return (
        candidate["chart"],
        candidate["x"],
        candidate.get("y"),
        candidate.get("aggregation"),
    )


def target_candidates(
    df: pd.DataFrame, profile: DatasetProfile, target: str
) -> list[Candidate]:
    """
    Target-oriented charts that the semantic rules above skip because they
    have no predictor/outcome direction on their own.

    The base rules already cover a target against most columns (rate bars of
    a boolean target by categories, box plots of numerics by a boolean or
    categorical target, scatter/box/line for a numeric target). The one gap
    is boolean predictor vs boolean target: without a target there is no way
    to tell which side is the outcome, so that rate bar is only generated
    once the user names the target.
    """

    if target not in df.columns:
        raise ValueError(f"Unknown target column: {target!r}")

    if get_semantic_type(profile, target) != "boolean":
        return []

    return [
        {"chart": "bar", "x": column, "y": target, "aggregation": "mean"}
        for column in df.columns
        if column != target and get_semantic_type(profile, column) == "boolean"
    ]


def is_line_eligible_time_axis(
    column_name: str | None, semantic_type: str | None, values: pd.Series | None = None
) -> bool:
    """
    Datetimes and non-cyclical temporal fields can be a line axis; positions
    in a cycle cannot. A temporal month, quarter, week or day field is a
    position only while its values lie in that calendar range (given values;
    without them the name decides), so a day counter running 1..400 is
    elapsed time and stays eligible.
    """

    if semantic_type == "datetime":
        return True

    if semantic_type != "temporal":
        return False

    normalized = str(column_name).strip().lower().replace("-", "_").replace(" ", "_")

    if normalized in CYCLICAL_NAMES:
        return False

    return not is_calendar_position_axis(column_name, values)


# Cycles whose position is never a time axis, whatever the values: the day
# of the week and the hour of the day. Month, quarter, week and day of month
# are decided by their range (is_calendar_position_axis).
CYCLICAL_NAMES = {
    "weekday",
    "dayofweek",
    "day_of_week",
    "dow",
    "hour",
    "hr",
    "hour_of_day",
}
