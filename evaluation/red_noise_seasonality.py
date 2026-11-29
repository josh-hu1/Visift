"""
Seasonality on red noise: pre-registered evaluation.

This file was written and committed before the change it evaluates was
implemented in the scorer. Run it with
``python -m evaluation.red_noise_seasonality``.

Problem
-------
The line scorer's seasonality detector takes the strongest FFT frequency
(periods from 3 points to half the series) and confirms it with the
autocorrelation at that period. Both checks are calibrated against white
noise. Series that wander, such as a random walk or a strongly
autocorrelated AR(1) process, put most of their power at low frequencies,
so the strongest "cycle" is usually the longest one allowed (two cycles in
the series). On 400 evenly spaced Gaussian random walks per size, 35% to
41% got a nonzero seasonality signal (median about 30 among those), at
every size from 50 to 500 points. About 60% of these had a negative
autocorrelation at the detected period, which the detector accepts because
it uses the absolute value.

Change
------
1. The autocorrelation at the detected period must be positive: a pattern
   that repeats matches itself one period later. The existing 0.30 to 0.80
   ramp is applied to the signed value instead of its absolute value.
2. The detected peak is tested against a red-noise (AR(1)) background
   instead of only against white noise. The candidate cycle (its Fourier
   component) is removed, an AR(1) coefficient is estimated from the lag-1
   autocorrelation of what is left (negative values count as 0), and the
   peak's power is compared with that background's expected power at the
   peak frequency, scaled to the average power of the remaining
   frequencies. Under the background, power over expected power is
   exponentially distributed, so the chance that the largest of the m
   candidate frequencies reaches the observed ratio is
   p = 1 - (1 - exp(-ratio))^m. The signal is multiplied by the scorer's
   existing significance reliability (p <= 0.001 gives 1, p >= 0.10 gives 0,
   log-linear in between), the same mapping the level-shift and volatility
   detectors use. No new constant is introduced.

How it was chosen (disclosed)
-----------------------------
Variants were compared on development seeds, all different from the seeds
below (``[seed, n, 1234, family]``, 150 seeds per cell):

- Signed autocorrelation alone cut random-walk false positives from about
  37% to about 13%.
- A red-noise test with the AR(1) background fitted to the whole series cut
  them to under 1%, but the seasonal cycle itself inflates the fitted
  coefficient: detection of a strong cycle (amplitude 1.5) at 50 points
  fell from 89% to 10%. Rejected.
- Fitting the background after removing the candidate cycle (the change
  above) cut random-walk false positives to 1% to 7% and kept detection
  within a few points everywhere. Chosen.
- Also removing the cycle's harmonics was no better overall. Rejected.

Acceptance criteria (all must hold)
-----------------------------------
Fresh seeds (``[seed, n, 2027, family]``), evenly spaced grids, sizes
n = 50, 100, 200 and 500. "Share" means the share of series with a
nonzero raw seasonality signal. "Before" is a verbatim copy of the current
detector, kept in this file.

1. Random walks. Gaussian random walks, 1,000 seeds per size: the share is
   at most 10% at every size.
2. Red noise. AR(1) series with coefficient 0.5 and 0.9, 1,000 seeds per
   size: the share is at most 15% at every size and never above before.
3. White noise. Gaussian noise, 1,000 seeds per size: the share is never
   more than 1 percentage point above before.
4. Detection is kept. Four seasonal families, 500 seeds per size: a period
   25 sine with amplitude 1.0, and with amplitude 1.5, plus unit Gaussian
   noise; a period 7 sine with amplitude 1.0 plus unit noise; and a period
   25 sine with amplitude 1.5 on a slow random walk (step sd 0.3) plus
   unit noise. In every cell the share falls by at most 10 percentage
   points and the median signal by at most 5 points, and across all cells
   together at least 95% of the detections before remain.
5. Calibration suite. On the temporal calibration strength suite (25 seeds,
   five levels, 500 points), for the seasonality family the median raw
   seasonality signal per level moves by at most 1 point, and the share of
   series where seasonality is the dominant pattern by at most 4 points
   (one series).
6. Real-world benchmark. Visift's Recall@3, @5, @10 and MRR, with and
   without targets, do not fall on the datasets available in this
   environment (Penguins, Titanic, Bike Sharing; Bank Marketing cannot be
   downloaded here), and the one expected line chart (Bike Sharing,
   dteday vs cnt) keeps or improves its rank. Checked with
   ``python -m evaluation.real_world.benchmark`` before and after.
7. Nothing else moves. On the bundled samples and the wide synthetic
   tables, every non-line chart's score, components and statistics are
   byte-identical, and the trend, level-shift and volatility signals of
   every line chart are unchanged. Line charts whose seasonality changes
   are listed in the PR.

Criteria 1 to 5 are checked by this script; 6 and 7 are checked separately
and reported in the PR. If a criterion fails, the change is reported as
failed and is not tuned to pass.
"""

import argparse
import sys
from contextlib import contextmanager
from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from evaluation.temporal_calibration import build_strength_suite, score_dataframe
from visift.scoring import line as line_module
from visift.scoring.line import (
    autocorrelation_at_lag,
    clamp,
    detrend_values,
    prepare_temporal_data,
    seasonality_signal_score,
    temporal_sampling_regularity,
)

SIZES = (50, 100, 200, 500)
NULL_SEEDS = range(1000)
SEASONAL_SEEDS = range(500)
SEED_TAG = 2027

NULL_FAMILIES = ("random_walk", "ar_0.5", "ar_0.9", "white_noise")
SEASONAL_FAMILIES = (
    "sine_p25_a1.0",
    "sine_p25_a1.5",
    "sine_p7_a1.0",
    "sine_p25_a1.5_on_walk",
)
FAMILIES = NULL_FAMILIES + SEASONAL_FAMILIES


# ==================================================
# The detector before the change (verbatim copy)
# ==================================================


def previous_seasonality_signal_score(
    trend_data: pd.DataFrame, residuals: np.ndarray
) -> dict[str, Any]:
    n = len(residuals)

    default_result = {
        "signal": 0,
        "peak_power_ratio": 0,
        "autocorrelation": 0,
        "period_observations": 0,
        "period_temporal_units": 0,
        "regular_sampling": False,
    }

    if n < 40:
        return default_result

    if len(trend_data) != n:
        return default_result

    if np.std(residuals) <= 1e-12:
        return default_result

    regularity = temporal_sampling_regularity(trend_data)

    if not regularity["is_regular"]:
        return default_result

    centered = residuals - np.mean(residuals)

    spectrum = np.fft.rfft(centered)

    power = np.abs(spectrum) ** 2

    frequencies = np.fft.rfftfreq(n, d=1.0)

    frequencies = frequencies[1:]

    power = power[1:]

    if len(power) == 0:
        return default_result

    valid = frequencies > 0

    periods = np.zeros_like(frequencies)

    periods[valid] = 1 / frequencies[valid]

    valid = valid & (periods >= 3) & (periods <= n / 2)

    if not np.any(valid):
        return default_result

    valid_power = power[valid]

    valid_periods = periods[valid]

    total_power = float(np.sum(power))

    if total_power <= 0:
        return default_result

    best_index = int(np.argmax(valid_power))

    peak_power = float(valid_power[best_index])

    period_observations = float(valid_periods[best_index])

    peak_power_ratio = peak_power / total_power

    lag = int(round(period_observations))

    lag = max(2, min(lag, n - 2))

    autocorrelation = autocorrelation_at_lag(centered, lag)

    absolute_autocorrelation = abs(autocorrelation)

    spectral_score = clamp((peak_power_ratio - 0.08) / (0.35 - 0.08) * 100)

    autocorrelation_score = clamp(
        (absolute_autocorrelation - 0.30) / (0.80 - 0.30) * 100
    )

    if spectral_score <= 0 or autocorrelation_score <= 0:
        signal = 0

    else:
        signal = np.sqrt(spectral_score * autocorrelation_score)

    sample_reliability = min(1.0, np.sqrt(max(0.0, (n - 30) / 70)))

    signal = signal * sample_reliability

    period_temporal_units = period_observations * regularity["median_interval"]

    return {
        "signal": float(clamp(signal)),
        "peak_power_ratio": float(peak_power_ratio),
        "autocorrelation": float(autocorrelation),
        "period_observations": float(period_observations),
        "period_temporal_units": float(period_temporal_units),
        "regular_sampling": True,
    }


@contextmanager
def previous_detector():
    """Run the scorer with the detector as it was before the change."""

    current = line_module.seasonality_signal_score
    line_module.seasonality_signal_score = previous_seasonality_signal_score
    try:
        yield
    finally:
        line_module.seasonality_signal_score = current


# ==================================================
# Series
# ==================================================


def series_values(family: str, seed: int, n: int) -> np.ndarray:
    rng = np.random.default_rng([seed, n, SEED_TAG, FAMILIES.index(family)])
    time_values = np.arange(n, dtype=float)

    if family == "white_noise":
        return rng.normal(0, 1, n)

    if family == "random_walk":
        return np.cumsum(rng.normal(0, 1, n))

    if family.startswith("ar_"):
        coefficient = float(family[3:])
        return lfilter([1.0], [1.0, -coefficient], rng.normal(0, 1, n))

    if family == "sine_p25_a1.0":
        return 1.0 * np.sin(2 * np.pi * time_values / 25) + rng.normal(0, 1, n)

    if family == "sine_p25_a1.5":
        return 1.5 * np.sin(2 * np.pi * time_values / 25) + rng.normal(0, 1, n)

    if family == "sine_p7_a1.0":
        return 1.0 * np.sin(2 * np.pi * time_values / 7) + rng.normal(0, 1, n)

    if family == "sine_p25_a1.5_on_walk":
        return (
            1.5 * np.sin(2 * np.pi * time_values / 25)
            + np.cumsum(rng.normal(0, 0.3, n))
            + rng.normal(0, 1, n)
        )

    raise ValueError(family)


def both_signals(values: np.ndarray) -> tuple[float, float]:
    n = len(values)
    frame = pd.DataFrame({"time": np.arange(n, dtype=float), "value": values})
    _, trend_data = prepare_temporal_data(frame, "time", "value", "temporal")
    residuals = detrend_values(trend_data, "value")
    before = previous_seasonality_signal_score(trend_data, residuals)["signal"]
    after = seasonality_signal_score(trend_data, residuals)["signal"]
    return float(before), float(after)


def synthetic_results() -> pd.DataFrame:
    rows = []
    for family in FAMILIES:
        seeds = NULL_SEEDS if family in NULL_FAMILIES else SEASONAL_SEEDS
        for n in SIZES:
            for seed in seeds:
                before, after = both_signals(series_values(family, seed, n))
                rows.append(
                    {
                        "family": family,
                        "n": n,
                        "seed": seed,
                        "before": before,
                        "after": after,
                    }
                )
    return pd.DataFrame(rows)


def calibration_results() -> pd.DataFrame:
    rows = []
    for scenario in build_strength_suite():
        if scenario.family != "seasonality":
            continue
        after = score_dataframe(scenario.dataframe, scenario.x, scenario.y)
        with previous_detector():
            before = score_dataframe(scenario.dataframe, scenario.x, scenario.y)
        rows.append(
            {
                "level": scenario.level,
                "strength_index": scenario.strength_index,
                "seed": scenario.seed,
                "before": before["raw_seasonality_signal"],
                "after": after["raw_seasonality_signal"],
                "dominant_before": before["dominant_pattern"] == "seasonality",
                "dominant_after": after["dominant_pattern"] == "seasonality",
            }
        )
    return pd.DataFrame(rows)


# ==================================================
# Verdict
# ==================================================


def share(values: pd.Series) -> float:
    return float((values > 0).mean())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--out", help="optional directory for the per-series results (CSV)"
    )
    args = parser.parse_args(argv)

    passed = True
    results = synthetic_results()

    def cell(family: str, n: int) -> pd.DataFrame:
        return results[(results["family"] == family) & (results["n"] == n)]

    print("1. Random walks: share with a nonzero seasonality signal (need <= 10%)")
    for n in SIZES:
        group = cell("random_walk", n)
        after, before = share(group["after"]), share(group["before"])
        ok = after <= 0.10
        passed &= ok
        print(
            f"   n={n:<4d} before {before:6.1%}  after {after:6.1%}  {'PASS' if ok else 'FAIL'}"
        )

    print("2. Red noise: share (need <= 15% and never above before)")
    for family in ("ar_0.5", "ar_0.9"):
        for n in SIZES:
            group = cell(family, n)
            after, before = share(group["after"]), share(group["before"])
            ok = after <= 0.15 and after <= before
            passed &= ok
            print(
                f"   {family:6s} n={n:<4d} before {before:6.1%}  after {after:6.1%}"
                f"  {'PASS' if ok else 'FAIL'}"
            )

    print("3. White noise: share (need <= before + 1 point)")
    for n in SIZES:
        group = cell("white_noise", n)
        after, before = share(group["after"]), share(group["before"])
        ok = after <= before + 0.01
        passed &= ok
        print(
            f"   n={n:<4d} before {before:6.1%}  after {after:6.1%}  {'PASS' if ok else 'FAIL'}"
        )

    print(
        "4. Seasonal series: share may fall <= 10 points and the median signal "
        "<= 5 points per cell"
    )
    kept_before = kept_after = 0
    for family in SEASONAL_FAMILIES:
        for n in SIZES:
            group = cell(family, n)
            share_before, share_after = share(group["before"]), share(group["after"])
            median_before = float(group["before"].median())
            median_after = float(group["after"].median())
            kept_before += int((group["before"] > 0).sum())
            kept_after += int(((group["before"] > 0) & (group["after"] > 0)).sum())
            ok = (
                share_after >= share_before - 0.10 and median_after >= median_before - 5
            )
            passed &= ok
            print(
                f"   {family:22s} n={n:<4d} share {share_before:6.1%} -> "
                f"{share_after:6.1%}  median {median_before:5.1f} -> "
                f"{median_after:5.1f}  {'PASS' if ok else 'FAIL'}"
            )
    retained = kept_after / kept_before if kept_before else 1.0
    ok = retained >= 0.95
    passed &= ok
    print(
        f"   detections kept overall: {kept_after} of {kept_before} "
        f"({retained:.1%}, need >= 95%)  {'PASS' if ok else 'FAIL'}"
    )

    calibration = calibration_results()
    print(
        "5. Calibration suite, seasonality family: median raw signal within "
        "1 point, dominant share within 4 points"
    )
    for _, group in calibration.groupby("strength_index"):
        median_before = float(group["before"].median())
        median_after = float(group["after"].median())
        dominant_before = float(group["dominant_before"].mean())
        dominant_after = float(group["dominant_after"].mean())
        ok = (
            abs(median_after - median_before) <= 1
            and abs(dominant_after - dominant_before) <= 0.04 + 1e-9
        )
        passed &= ok
        print(
            f"   {group['level'].iloc[0]:9s} median {median_before:5.1f} -> "
            f"{median_after:5.1f}  dominant {dominant_before:5.0%} -> "
            f"{dominant_after:5.0%}  {'PASS' if ok else 'FAIL'}"
        )

    if args.out:
        from pathlib import Path

        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        results.to_csv(out / "synthetic.csv", index=False)
        calibration.to_csv(out / "calibration.csv", index=False)

    print("6-7. Checked separately: real-world benchmark and score dump (see the PR).")
    print("ALL PASS" if passed else "FAILED")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
