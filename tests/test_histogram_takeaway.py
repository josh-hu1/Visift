"""Histogram takeaways: two groups by their centers, tails and skew in plain words."""

import numpy as np
import pandas as pd

from visift.datasets import load_sample
from visift.insight import plain_english_insight


def _histogram(statistics, signal=60.0, x="value"):
    candidate = {
        "chart": "histogram",
        "x": x,
        "statistics": statistics,
        "components": {"signal": signal},
    }
    return plain_english_insight(pd.DataFrame({x: []}), candidate)


def test_two_groups_are_described_by_their_centers():
    statistics = {
        "multimodality_score": 70.0,
        "multimodality_component_separation": 3.2,
        "multimodality_smaller_component_weight": 0.38,
        "multimodality_lower_center": 0.3412,
        "multimodality_upper_center": 0.6534,
        "multimodality_lower_weight": 0.62,
    }
    assert _histogram(statistics, x="temp") == (
        "Temp looks like a mix of two groups, centered around 0.34 and 0.65 "
        "(moderate evidence); about 62% of values are in the lower group."
    )


def test_two_groups_without_centers_keep_the_old_wording():
    # Statistics saved before the centers were recorded.
    statistics = {
        "multimodality_score": 70.0,
        "multimodality_component_separation": 3.2,
        "multimodality_smaller_component_weight": 0.38,
    }
    assert _histogram(statistics) == (
        "The distribution of Value shows moderate evidence of multiple modes, "
        "with the fitted components separated by about 3.2 standard deviations."
    )


def test_outlier_takeaway_in_plain_words():
    statistics = {"outlier_score": 50.0, "shape_score": 10.0, "outlier_rate": 0.131}
    assert _histogram(statistics, x="fare") == (
        "The distribution of Fare has unusually many values far out in its "
        "tails: about 13.1% are potential outliers."
    )


def test_skew_without_outliers():
    statistics = {"shape_score": 50.0, "tail_asymmetry": 0.9, "outlier_rate": 0.0}
    assert _histogram(statistics, x="pdays") == (
        "The distribution of Pdays is noticeably right-skewed with no potential "
        "outliers."
    )


def _scored_histogram(df, column):
    # The histogram scorer is no longer part of the pipeline (distributions
    # are listed unscored); it is kept, and tested, as research history.
    from visift.profiler import profile_dataset
    from visift.scoring.histogram import score_histogram

    candidate = {"chart": "histogram", "x": column}
    return {**candidate, **score_histogram(df, candidate, profile_dataset(df))}


def test_centers_come_from_the_scorer_in_the_column_units():
    df = load_sample("penguins")
    flipper = _scored_histogram(df, "flipper_length_mm")
    statistics = flipper["statistics"]
    assert 185 < statistics["multimodality_lower_center"] < 195
    assert 210 < statistics["multimodality_upper_center"] < 220
    assert plain_english_insight(df, flipper).startswith(
        "Flipper Length (mm) looks like a mix of two groups, centered around 191.0 "
        "and 216.1"
    )


def test_columns_without_a_mixture_fit_record_no_centers():
    df = pd.DataFrame({"value": np.arange(50, dtype=float)})
    candidate = _scored_histogram(df, "value")
    assert candidate["statistics"]["multimodality_lower_center"] is None
