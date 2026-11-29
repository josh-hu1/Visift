"""Seasonal line takeaways in calendar terms when time is measured in days."""

import numpy as np
import pandas as pd
import pytest

import visift
from visift.insight import _cycle, line_insight


def _seasonal(period_days, time_unit="days", observations=None):
    return {
        "x": "dteday",
        "y": "temp",
        "components": {"signal": 90},
        "statistics": {
            "dominant_pattern": "seasonality",
            "seasonal_period_observations": observations or period_days,
            "seasonal_period_temporal_units": period_days,
            "seasonal_autocorrelation": 0.8412,
            "time_unit": time_unit,
        },
    }


@pytest.mark.parametrize(
    ("days", "expected"),
    [
        (0.5, (None, "12 hours")),
        (1.0, ("daily", "24 hours")),
        (7.0, ("weekly", "7 days")),
        (30.4, ("monthly", "30 days")),
        (91.0, ("quarterly", "91 days")),
        (365.5, ("yearly", "366 days")),
        (45.0, (None, "45 days")),
    ],
)
def test_cycle_names(days, expected):
    assert _cycle(days) == expected


def test_a_yearly_cycle_in_days():
    assert line_insight(_seasonal(365.5)) == (
        "Temp shows a strong repeating pattern over Dteday, recurring roughly "
        "yearly (every 366 days, autocorrelation 0.84)."
    )


def test_an_unnamed_cycle_in_days():
    assert line_insight(_seasonal(45.0)) == (
        "Temp shows a strong repeating pattern over Dteday, recurring about "
        "every 45 days (autocorrelation 0.84)."
    )


def test_other_time_columns_keep_observations():
    # A year column is not measured in days, so the period stays in steps.
    assert line_insight(_seasonal(10.0, time_unit=None)) == (
        "Temp shows a strong repeating pattern over Dteday, recurring "
        "approximately every 10 observations (autocorrelation 0.84)."
    )


def test_hourly_data_end_to_end():
    hours = 24 * 60
    df = pd.DataFrame({"when": pd.date_range("2024-01-01", periods=hours, freq="h")})
    rng = np.random.default_rng(0)
    df["load"] = np.sin(np.arange(hours) * 2 * np.pi / 24) + rng.normal(0, 0.2, hours)
    line = next(r for r in visift.recommend(df) if r.raw["chart"] == "line")
    assert "recurring roughly daily (every 24 hours" in line.takeaway
