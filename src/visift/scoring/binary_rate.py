from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2

from visift.value_normalization import coerce_numeric_or_boolean

ABSOLUTE_SCALE_PP = 60.0
RELATIVE_SCALE = 2.5
MINORITY_EVENTS_PER_GROUP_FULL = 15.0


def clamp(value: float, minimum: float = 0.0, maximum: float = 100.0) -> float:
    return max(minimum, min(float(value), maximum))


def significance_reliability(p_value: float) -> float:
    """
    Convert a chi-square p-value into a smooth 0-1 reliability.

    p >= 0.10  -> 0
    p <= 0.001 -> 1
    """

    if not np.isfinite(p_value):
        return 0.0

    if p_value >= 0.10:
        return 0.0

    if p_value <= 0.001:
        return 1.0

    value = (np.log10(0.10) - np.log10(p_value)) / (np.log10(0.10) - np.log10(0.001))

    return float(np.clip(value, 0.0, 1.0))


def binary_rate_signal_score(df: pd.DataFrame, x: str, y: str) -> dict[str, Any]:
    """
    Score a categorical predictor against a Boolean outcome.

    The signal combines:
    - absolute positive-rate separation and relative lift, both measured
      after a chance correction of each group's deviation from the overall
      rate,
    - minority-class event evidence,
    - Pearson chi-square statistical reliability (the significance ramp).

    Returns a dictionary so the scorer can expose diagnostics
    without recomputing the relationship.
    """

    clean = df[[x, y]].copy()

    clean[y] = coerce_numeric_or_boolean(clean[y])

    clean = clean.dropna(subset=[x, y])

    default = {
        "signal": 0.0,
        "effect_signal": 0.0,
        "absolute_signal": 0.0,
        "relative_signal": 0.0,
        "reliability": 0.0,
        "event_reliability": 0.0,
        "statistical_reliability": 0.0,
        "rate_range_pp": 0.0,
        "max_lift": 1.0,
        "p_value": 1.0,
        "chance_correction": 0.0,
        "positive_count": 0,
        "negative_count": 0,
    }

    if clean.empty:
        return default

    unique_outcomes = set(clean[y].unique())

    if not unique_outcomes.issubset({0, 1}):
        return default

    grouped = clean.groupby(x)[y].agg(["count", "sum", "mean"])

    group_count = len(grouped)

    if group_count <= 1:
        result = dict(default)

        result["positive_count"] = int(clean[y].sum())

        result["negative_count"] = int(len(clean) - clean[y].sum())

        return result

    overall_rate = float(clean[y].mean())

    minimum_rate = float(grouped["mean"].min())

    maximum_rate = float(grouped["mean"].max())

    rate_range_pp = (maximum_rate - minimum_rate) * 100.0

    if overall_rate > 0:
        max_lift = maximum_rate / overall_rate
    else:
        max_lift = 1.0

    observations = len(clean)

    observed = np.column_stack(
        [
            grouped["sum"].to_numpy(dtype=float),
            (grouped["count"] - grouped["sum"]).to_numpy(dtype=float),
        ]
    )

    row_totals = observed.sum(axis=1, keepdims=True)

    column_totals = observed.sum(axis=0, keepdims=True)

    expected = row_totals @ column_totals / observations

    valid = expected > 0

    chi_square = ((observed - expected) ** 2 / np.where(valid, expected, 1))[
        valid
    ].sum()

    degrees_of_freedom = group_count - 1

    p_value = float(chi2.sf(chi_square, degrees_of_freedom))

    # Chance correction (pre-registered in
    # evaluation/rate_bar_chance_correction_preregistration.md): each group's
    # deviation from the overall rate shrinks by the factor behind the
    # bias-corrected Cramér's V, so a gap no bigger than chance predicts
    # (chi-square near its expected G - 1) counts for about nothing.
    chance_correction = (
        float(np.sqrt(max(0.0, 1.0 - degrees_of_freedom / chi_square)))
        if chi_square > 0
        else 0.0
    )

    corrected_range_pp = rate_range_pp * chance_correction

    absolute_signal = 100.0 * (1.0 - np.exp(-corrected_range_pp / ABSOLUTE_SCALE_PP))

    corrected_maximum = overall_rate + (maximum_rate - overall_rate) * chance_correction

    if overall_rate > 0 and corrected_maximum > overall_rate:
        log2_lift: float = np.log2(corrected_maximum / overall_rate)
    else:
        log2_lift = 0.0

    relative_signal = 100.0 * (1.0 - np.exp(-log2_lift / RELATIVE_SCALE))

    effect_signal = max(absolute_signal, relative_signal)

    positive_count = float(clean[y].sum())

    negative_count = observations - positive_count

    minority_events = min(positive_count, negative_count)

    minority_events_per_group = minority_events / group_count

    event_reliability = np.sqrt(
        min(1.0, minority_events_per_group / MINORITY_EVENTS_PER_GROUP_FULL)
    )

    statistical_reliability = significance_reliability(p_value)

    reliability = event_reliability * statistical_reliability

    signal = effect_signal * reliability

    return {
        "signal": clamp(signal),
        "effect_signal": clamp(effect_signal),
        "absolute_signal": clamp(absolute_signal),
        "relative_signal": clamp(relative_signal),
        "reliability": float(reliability),
        "event_reliability": float(event_reliability),
        "statistical_reliability": float(statistical_reliability),
        "rate_range_pp": float(rate_range_pp),
        "max_lift": float(max_lift),
        "p_value": float(p_value),
        "chance_correction": chance_correction,
        "positive_count": int(round(positive_count)),
        "negative_count": int(round(negative_count)),
    }
