"""Seasonality must stand out from red noise, so wandering series aren't called seasonal."""

import numpy as np
import pandas as pd

from visift.scoring.line import (
    detrend_values,
    prepare_temporal_data,
    red_noise_peak_p_value,
    seasonality_signal_score,
)


def _seasonality(values: np.ndarray) -> dict:
    n = len(values)
    frame = pd.DataFrame({"time": np.arange(n, dtype=float), "value": values})
    _, trend_data = prepare_temporal_data(frame, "time", "value", "temporal")
    return seasonality_signal_score(trend_data, detrend_values(trend_data, "value"))


def test_random_walks_are_rarely_called_seasonal():
    walks = [
        np.cumsum(np.random.default_rng([seed, 41]).normal(0, 1, 200))
        for seed in range(100)
    ]
    seasonal = sum(_seasonality(walk)["signal"] > 0 for walk in walks)
    # Before the red-noise check, about 4 in 10 random walks were seasonal.
    assert seasonal <= 12


def test_a_clear_cycle_is_still_detected_with_full_credit():
    rng = np.random.default_rng(7)
    time = np.arange(300)
    values = 1.5 * np.sin(2 * np.pi * time / 25) + rng.normal(0, 1, 300)
    result = _seasonality(values)
    assert result["signal"] > 50
    assert round(result["period_observations"]) == 25
    assert result["red_noise_p_value"] < 0.001


def test_a_cycle_on_top_of_a_drifting_level_is_still_detected():
    rng = np.random.default_rng(11)
    time = np.arange(500)
    values = (
        1.5 * np.sin(2 * np.pi * time / 25)
        + np.cumsum(rng.normal(0, 0.3, 500))
        + rng.normal(0, 1, 500)
    )
    result = _seasonality(values)
    assert result["signal"] > 0
    assert round(result["period_observations"]) == 25


def test_negative_autocorrelation_at_the_period_is_not_a_repeating_pattern():
    # The strongest single frequency has period 20, but the two other tones
    # flip sign over 20 steps, so the series is anti-correlated with itself
    # one "period" later (about -0.32). The old detector used the absolute
    # value and scored this about 20; the peak itself passes the red-noise test.
    time = np.arange(400)
    values = (
        np.sin(2 * np.pi * time / 20)
        + 0.99 * np.sin(2 * np.pi * time / 40)
        + 0.99 * np.sin(2 * np.pi * time / (40 / 3))
    )
    result = _seasonality(values)
    assert round(result["period_observations"]) == 20
    assert result["autocorrelation"] < -0.30
    assert result["signal"] == 0


def test_red_noise_p_value_separates_a_cycle_from_a_random_walk():
    def p_value(values):
        centered = values - values.mean()
        spectrum = np.fft.rfft(centered)
        frequencies = np.fft.rfftfreq(len(values))[1:]
        power = np.abs(spectrum[1:]) ** 2
        periods = 1 / frequencies
        valid = (periods >= 3) & (periods <= len(values) / 2)
        peak = int(np.flatnonzero(valid)[np.argmax(power[valid])])
        return red_noise_peak_p_value(
            centered, spectrum, frequencies, peak, int(valid.sum())
        )

    rng = np.random.default_rng(3)
    time = np.arange(400)
    cycle = np.sin(2 * np.pi * time / 20) + rng.normal(0, 1, 400)
    walk = np.cumsum(rng.normal(0, 1, 400))
    walk = walk - np.polyval(np.polyfit(time, walk, 1), time)

    assert p_value(cycle) < 0.001
    assert p_value(walk) > 0.10
