"""
Chance-corrected outcome-rate bars: criteria 1 and 2 of
evaluation/rate_bar_chance_correction_preregistration.md.

    python -m evaluation.rate_bar_chance_correction

1. Pure noise on the #36 grid with fresh seeds (tag 2030): at most 1% of
   rate bars score >= 50 in every cell, none >= 65.
2. Four groups, one group's rate raised by 20 points over 10% or 30%,
   n = 1,000 and 5,000, 200 seeds per cell (tag 2031): the share scoring
   >= 50 falls by at most 5 points against the previous scorer on the same
   data. 10-point gaps and n = 300 are reported, not gated.

Outputs evaluation/results/rate_bar_chance_calibration_v1/.
"""

import itertools
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2

import visift.scoring.bar as bar
from evaluation.rate_bar_noise_calibration import GROUPS, RATES, SIZES, score
from visift.scoring import binary_rate
from visift.value_normalization import coerce_numeric_or_boolean

OUT = Path(__file__).resolve().parent / "results" / "rate_bar_chance_calibration_v1"

NULL_SEEDS = range(500)
DETECTION_SEEDS = range(200)
GAPS = (0.1, 0.2)
BASE_RATES = (0.1, 0.3)
DETECTION_SIZES = (300, 1000, 5000)


# The scorer before this change, verbatim, for criterion 2's comparison.
def previous_binary_rate_signal_score(
    df: pd.DataFrame, x: str, y: str
) -> dict[str, Any]:
    """
    Score a categorical predictor against a Boolean outcome.

    The calibrated conservative signal combines:
    - absolute positive-rate separation,
    - relative lift,
    - minority-class event evidence,
    - Pearson chi-square statistical reliability.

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

    absolute_signal = 100.0 * (
        1.0 - np.exp(-rate_range_pp / binary_rate.ABSOLUTE_SCALE_PP)
    )

    if overall_rate > 0:
        max_lift = maximum_rate / overall_rate
    else:
        max_lift = 1.0

    if max_lift > 1.0:
        log2_lift = np.log2(max_lift)
    else:
        log2_lift = 0.0

    relative_signal = 100.0 * (1.0 - np.exp(-log2_lift / binary_rate.RELATIVE_SCALE))

    effect_signal = max(absolute_signal, relative_signal)

    observations = len(clean)

    positive_count = float(clean[y].sum())

    negative_count = observations - positive_count

    minority_events = min(positive_count, negative_count)

    minority_events_per_group = minority_events / group_count

    event_reliability = np.sqrt(
        min(1.0, minority_events_per_group / binary_rate.MINORITY_EVENTS_PER_GROUP_FULL)
    )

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

    p_reliability = binary_rate.significance_reliability(p_value)

    statistical_reliability = np.sqrt(p_reliability)

    reliability = event_reliability * statistical_reliability

    signal = effect_signal * reliability

    return {
        "signal": binary_rate.clamp(signal),
        "effect_signal": binary_rate.clamp(effect_signal),
        "absolute_signal": binary_rate.clamp(absolute_signal),
        "relative_signal": binary_rate.clamp(relative_signal),
        "reliability": float(reliability),
        "event_reliability": float(event_reliability),
        "statistical_reliability": float(statistical_reliability),
        "rate_range_pp": float(rate_range_pp),
        "max_lift": float(max_lift),
        "p_value": float(p_value),
        "positive_count": int(round(positive_count)),
        "negative_count": int(round(negative_count)),
    }


@contextmanager
def previous_scorer() -> Iterator[None]:
    current = bar.binary_rate_signal_score
    bar.binary_rate_signal_score = previous_binary_rate_signal_score
    try:
        yield
    finally:
        bar.binary_rate_signal_score = current


def null_grid() -> pd.DataFrame:
    rows = []
    for groups, rate, n in itertools.product(GROUPS, RATES, SIZES):
        scores = []
        for seed in NULL_SEEDS:
            rng = np.random.default_rng([seed, groups, int(rate * 100), n, 2030])
            scores.append(score(rng.integers(0, groups, n), rng.random(n) < rate))
        s = np.array(scores)
        rows.append(
            {
                "groups": groups,
                "outcome_rate": rate,
                "n": n,
                "seeds": len(s),
                "share_ge_50": float((s >= 50).mean()),
                "share_ge_65": float((s >= 65).mean()),
                "max": float(s.max()),
            }
        )
    return pd.DataFrame(rows)


def detection_grid() -> pd.DataFrame:
    rows = []
    for gap, base, n in itertools.product(GAPS, BASE_RATES, DETECTION_SIZES):
        data = []
        for seed in DETECTION_SEEDS:
            rng = np.random.default_rng(
                [seed, int(gap * 100), int(base * 100), n, 2031]
            )
            segment = rng.integers(0, 4, n)
            outcome = rng.random(n) < np.where(segment == 0, base + gap, base)
            data.append((segment, outcome))
        after = np.array([score(*pair) for pair in data])
        with previous_scorer():
            before = np.array([score(*pair) for pair in data])
        rows.append(
            {
                "gap": gap,
                "base_rate": base,
                "n": n,
                "seeds": len(data),
                "before_share_ge_50": float((before >= 50).mean()),
                "after_share_ge_50": float((after >= 50).mean()),
                "before_median": float(np.median(before)),
                "after_median": float(np.median(after)),
            }
        )
    return pd.DataFrame(rows)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    passed = True

    null = null_grid()
    null.to_csv(OUT / "null.csv", index=False)
    table = null.pivot_table(
        index=["groups", "outcome_rate"], columns="n", values="share_ge_50"
    )
    print("1. Pure noise (need <= 1% scoring >= 50 per cell, none >= 65)")
    print((table * 100).round(1).to_string())
    print(f"   highest score {null['max'].max():.2f}")
    ok = bool((null["share_ge_50"] <= 0.01).all() and (null["share_ge_65"] == 0).all())
    passed &= ok
    print(f"   {'PASS' if ok else 'FAIL'}\n")

    detection = detection_grid()
    detection.to_csv(OUT / "detection.csv", index=False)
    print("2. Planted gaps (20 points, n >= 1,000: share >= 50 falls <= 5 points)")
    print(detection.to_string(index=False))
    gated = detection[(detection["gap"] == 0.2) & (detection["n"] >= 1000)]
    drop = gated["before_share_ge_50"] - gated["after_share_ge_50"]
    ok = bool((drop <= 0.05 + 1e-12).all())
    passed &= ok
    print(f"   {'PASS' if ok else 'FAIL'}")

    print("ALL PASS" if passed else "FAILED")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
