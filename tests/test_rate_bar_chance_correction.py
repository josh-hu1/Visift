"""Chance-corrected outcome-rate bars
(evaluation/rate_bar_chance_correction_preregistration.md)."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2_contingency

from tests.conftest import REPO_ROOT
from visift.scoring.binary_rate import (
    binary_rate_signal_score,
    significance_reliability,
)


def _frame(groups, outcomes):
    return pd.DataFrame({"segment": groups, "outcome": np.where(outcomes, "yes", "no")})


def test_correction_is_the_bias_corrected_v_factor():
    rng = np.random.default_rng(0)
    segment = rng.choice(list("abc"), 600)
    outcome = rng.random(600) < np.where(segment == "a", 0.45, 0.30)
    df = _frame(segment, outcome)

    result = binary_rate_signal_score(df, "segment", "outcome")
    chi_square = chi2_contingency(
        pd.crosstab(df["segment"], df["outcome"]), correction=False
    ).statistic

    assert result["chance_correction"] == pytest.approx(np.sqrt(1 - 2 / chi_square))


def test_a_chance_sized_gap_counts_for_nothing():
    # Four groups of 25 with 12, 13, 12 and 13 positives: chi-square is far
    # below its expected value of 3 under independence.
    segment = np.repeat(list("abcd"), 25)
    outcome = np.concatenate([np.arange(25) < k for k in (12, 13, 12, 13)])

    result = binary_rate_signal_score(_frame(segment, outcome), "segment", "outcome")

    assert result["chance_correction"] == 0
    assert result["effect_signal"] == 0
    assert result["signal"] == 0
    # The observed gap is still reported as observed.
    assert result["rate_range_pp"] == pytest.approx(4.0)


def test_clear_effects_are_barely_touched():
    df = pd.read_csv(REPO_ROOT / "src/visift/samples/titanic.csv")

    result = binary_rate_signal_score(df, "sex", "survived")

    assert result["chance_correction"] > 0.99
    assert result["p_value"] < 1e-10


def test_significance_ramp_is_applied_directly():
    # 60 of 150 against 42 of 150: chi-square 4.8, p about 0.03.
    segment = np.repeat(list("ab"), 150)
    outcome = np.concatenate([np.arange(150) < 60, np.arange(150) < 42])

    result = binary_rate_signal_score(_frame(segment, outcome), "segment", "outcome")

    assert 0.001 < result["p_value"] < 0.10
    assert result["statistical_reliability"] == pytest.approx(
        significance_reliability(result["p_value"])
    )
