"""Line trend takeaways give the straight-line fit's start and end values."""

import numpy as np
import pandas as pd

from visift.datasets import load_sample
from visift.insight import plain_english_insight
from visift.pipeline import analyze


def _line(df, y):
    for candidate in analyze(df)["scored"]:
        if candidate["chart"] == "line" and candidate["y"] == y:
            return candidate
    raise AssertionError(f"no line chart for {y}")


def test_a_trend_over_dates_gives_where_it_starts_and_ends():
    rng = np.random.default_rng(1)
    df = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=300, freq="D"),
            "revenue": 1000 + 3 * np.arange(300) + rng.normal(0, 60, 300),
        }
    )
    assert plain_english_insight(df, _line(df, "revenue")) == (
        "Revenue shows a strong upward trend over Date, from about $998 "
        "(2020-01-01) to about $1,887 (2020-10-26) on a straight-line fit "
        "(correlation 0.98)."
    )


def test_a_trend_over_a_year_column_names_the_years():
    df = load_sample("penguins")
    candidate = _line(df, "flipper_length_mm")
    statistics = candidate["statistics"]
    assert statistics["trend_start"] == 2007.0
    assert statistics["trend_end"] == 2009.0
    assert plain_english_insight(df, candidate) == (
        "Flipper Length (mm) shows a strong upward trend over Year, from about "
        "197.9 (Year 2007) to about 203.8 (Year 2009) on a straight-line fit "
        "(correlation 1.00)."
    )


def test_a_fit_against_the_rank_trend_keeps_the_old_wording():
    # Direction comes from the stronger of Pearson and Spearman; if the
    # straight line runs the other way, its ends are not quoted.
    candidate = {
        "chart": "line",
        "x": "date",
        "y": "sales",
        "components": {"signal": 50},
        "statistics": {
            "dominant_pattern": "trend",
            "direction": "upward",
            "pearson": -0.2,
            "spearman": 0.4,
            "trend_start": "2020-01-01",
            "trend_end": "2020-12-31",
            "trend_start_value": 12.0,
            "trend_end_value": 11.0,
        },
    }
    assert plain_english_insight(pd.DataFrame(), candidate) == (
        "Sales shows a noticeable upward trend over Date, with a temporal "
        "correlation of approximately 0.40."
    )
