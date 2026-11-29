"""Line takeaways for level and variability shifts: when, which way, how much."""

import numpy as np
import pandas as pd

from visift.datasets import load_sample
from visift.insight import plain_english_insight
from visift.pipeline import analyze


def _line_takeaway(df, y):
    for candidate in analyze(df)["scored"]:
        if candidate["chart"] == "line" and candidate["y"] == y:
            return plain_english_insight(df, candidate)
    raise AssertionError(f"no line chart for {y}")


def _step(freq):
    rng = np.random.default_rng(5)
    load = np.r_[rng.normal(10, 1, 200), rng.normal(14, 1, 200)]
    times = pd.date_range("2020-01-01", periods=400, freq=freq)
    return pd.DataFrame({"time": times, "load": load})


def test_a_step_says_when_and_gives_the_averages():
    assert _line_takeaway(_step("D"), "load") == (
        "Load shows a strong step up over Time around 2020-07-19, once its "
        "overall trend is allowed for (average 9.9 before, 14.0 after)."
    )


def test_a_step_in_hourly_data_gives_the_hour():
    assert "around 2020-01-09 08:00," in _line_takeaway(_step("h"), "load")


def test_a_step_against_the_trend_shows_the_plain_averages():
    # Bike humidity rises within each year and drops at the new year, so the
    # step beyond the trend (-0.14) is much larger than the change in the
    # plain average (0.64 to 0.61). The takeaway gives both directions of
    # evidence rather than a "0.14 lower" a reader would take at face value.
    df = load_sample("bike")
    assert _line_takeaway(df, "hum") == (
        "Hum shows a noticeable step down over Dteday around 2012-01-02, once "
        "its overall trend is allowed for (average 0.64 before, 0.61 after)."
    )


def _volatility(direction):
    return {
        "chart": "line",
        "x": "date",
        "y": "sales",
        "components": {"signal": 85},
        "statistics": {
            "dominant_pattern": "volatility_shift",
            "volatility_dispersion_ratio": 3.52,
            "volatility_split_fraction": 0.5,
            "volatility_from": "2020-07-19",
            "volatility_direction": direction,
        },
    }


def test_variability_that_grows():
    assert plain_english_insight(pd.DataFrame(), _volatility("up")) == (
        "Sales shows a strong change in variability over Date: from around "
        "2020-07-19 it swings about 3.5× as widely as before."
    )


def test_variability_that_shrinks():
    assert plain_english_insight(pd.DataFrame(), _volatility("down")) == (
        "Sales shows a strong change in variability over Date: it swings about "
        "3.5× as widely before around 2020-07-19 as after."
    )


def test_older_statistics_keep_the_old_wording():
    candidate = {
        "chart": "line",
        "x": "date",
        "y": "sales",
        "components": {"signal": 50},
        "statistics": {
            "dominant_pattern": "level_shift",
            "level_shift_effect_size": 1.04,
            "level_shift_split_fraction": 0.5,
        },
    }
    assert plain_english_insight(pd.DataFrame(), candidate) == (
        "Sales shows a noticeable persistent change in level over Date, with the "
        "strongest shift occurring near 50% of the way through the series "
        "(standardized effect 1.04)."
    )
