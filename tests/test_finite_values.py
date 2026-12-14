"""
+/-inf in a numeric column is read as a missing value everywhere (issue #70).

The reference is the same table with every +/-inf in a float column set to
missing: semantic types, candidates, scores, rankings, eligibility and
takeaways must equal it exactly. Disclosures may differ, because they name
the cause: profile missing counts stay empty cells only, and row usage says
"{Column} infinite". Text such as "inf" in a category or text column stays
a label.
"""

import math

import numpy as np
import pandas as pd
import pytest

from visift.binning import binned_frame, binned_rate_table
from visift.distributions import distribution_takeaway
from visift.export import chart_code
from visift.insight import plain_english_insight
from visift.pipeline import analyze
from visift.profiler import profile_dataset
from visift.scoring.engine import score_candidate
from visift.value_normalization import finite_frame
from visift.visualization.renderer import render_candidate, row_usage


def _reference(df):
    """The table with +/-inf in float columns set to missing."""

    out = df.copy()
    for column in out.columns:
        if pd.api.types.is_float_dtype(out[column]):
            out[column] = out[column].replace([np.inf, -np.inf], np.nan)
    return out


def _table(n=300, seed=7):
    """Numbers with real structure, a numeric category code and text labels."""

    rng = np.random.default_rng(seed)
    group = np.array(list("abc"))[rng.integers(0, 3, n)]
    v = rng.normal(50, 10, n) + (group == "a") * 6
    return pd.DataFrame(
        {
            "group": group,
            "v": v,
            "w": rng.normal(0, 1, n) + v * 0.05,
            "year": np.repeat(np.arange(2000, 2030), n // 30).astype(float),
            "season": rng.integers(1, 5, n).astype(float),  # numbers as categories
            "label": rng.choice(["inf", "Infinity", "-inf", "low"], n),  # text
            "outcome": (rng.random(n) < (v - 30) / 60).astype(int),
        }
    )


ROWS = [3, 50, 120, 200]


def _contaminate(df, column, values):
    df = df.copy()
    df.loc[ROWS[: len(values)], column] = values
    return df


VARIANTS = {
    "+inf": [np.inf],
    "-inf": [-np.inf],
    "both signs": [np.inf, -np.inf],
    "mixed with missing": [np.inf, np.nan, -np.inf, np.nan],
}


def _comparable(analysis):
    """Everything analysis infers, scores and ranks, profile missing counts aside."""

    profile = {
        **analysis["profile"],
        "column_profiles": [
            {
                k: v
                for k, v in c.items()
                if k not in ("missing_count", "missing_percent")
            }
            for c in analysis["profile"]["column_profiles"]
        ],
    }
    return repr({**analysis, "profile": profile})


# --------------------------------------------------
# The two crashes (17 in binned-rate binning, 1 in a mean-bar takeaway)
# --------------------------------------------------


@pytest.mark.parametrize("values", [[-np.inf], [np.inf], [np.inf, -np.inf]])
def test_binning_leaves_infinity_out(values):
    df = pd.DataFrame(
        {"x": [*range(20), *values], "y": ([0, 1] * 12)[: 20 + len(values)]}
    )
    finite = df.iloc[:20]

    binned = binned_frame(df, "x", "y")
    assert binned is not None
    pd.testing.assert_frame_equal(binned, binned_frame(finite, "x", "y"))
    pd.testing.assert_frame_equal(
        binned_rate_table(df, "x", "y"), binned_rate_table(finite, "x", "y")
    )


def test_mean_bar_takeaway_with_both_signs_in_one_group():
    df = _table()
    df.loc[df.index[df["group"] == "a"][:2], "v"] = [np.inf, -np.inf]
    chart = {"chart": "bar", "x": "group", "y": "v", "aggregation": "mean"}
    text = plain_english_insight(df, chart)
    assert "nan" not in text.lower() and "inf" not in text.lower()
    assert text == plain_english_insight(_reference(df), chart)


# --------------------------------------------------
# Analysis equals the reference
# --------------------------------------------------


@pytest.mark.parametrize("column", ["v", "year", "season"])
@pytest.mark.parametrize("variant", list(VARIANTS))
def test_analysis_equals_missing_value_reference(column, variant):
    df = _contaminate(_table(), column, VARIANTS[variant])
    for target in (None, "outcome"):
        got = analyze(df, target=target)
        want = analyze(_reference(df), target=target)
        assert _comparable(got) == _comparable(want)
        for r in got["recommendations"][:10]:
            assert plain_english_insight(df, r) == plain_english_insight(
                _reference(df), r
            )


def test_infinity_cannot_change_a_semantic_type():
    df = _table()
    types = {
        c["name"]: c["semantic_type"] for c in profile_dataset(df)["column_profiles"]
    }
    for column in ("year", "season"):
        dirty = _contaminate(df, column, [np.inf, -np.inf])
        dirty.loc[ROWS[2], column] = np.nan
        profile = {c["name"]: c for c in profile_dataset(dirty)["column_profiles"]}
        assert profile[column]["semantic_type"] == types[column]
        # The profile's missing count stays empty cells only.
        assert profile[column]["missing_count"] == 1


def test_all_infinite_column_is_empty():
    df = _table()
    df["v"] = np.where(np.arange(len(df)) % 2, np.inf, -np.inf)
    profile = {c["name"]: c for c in profile_dataset(df)["column_profiles"]}
    assert profile["v"]["semantic_type"] == "empty"
    assert _comparable(analyze(df)) == _comparable(analyze(_reference(df)))


def test_constant_column_with_infinity_is_constant():
    df = _table()
    df["v"] = 5.0
    df.loc[ROWS[:2], "v"] = [np.inf, -np.inf]
    assert _comparable(analyze(df, target="outcome")) == _comparable(
        analyze(_reference(df), target="outcome")
    )
    histogram = {"chart": "histogram", "x": "v"}
    profile = profile_dataset(_reference(df))
    assert score_candidate(df, histogram, profile) == score_candidate(
        _reference(df), histogram, profile
    )


# --------------------------------------------------
# Scorers: finite, bounded, and the same as the reference
# --------------------------------------------------

CHARTS = [
    {"chart": "histogram", "x": "v"},
    {"chart": "scatter", "x": "v", "y": "w"},
    {"chart": "line", "x": "year", "y": "v"},
    {"chart": "box", "x": "group", "y": "v"},
    {"chart": "box", "x": "season", "y": "v"},
    {"chart": "bar", "x": "group", "y": "v", "aggregation": "mean"},
    {"chart": "bar", "x": "season", "y": "outcome", "aggregation": "mean"},
    {"chart": "bar", "x": "season", "aggregation": "count"},
    {"chart": "bar", "x": "v", "y": "outcome", "aggregation": "binned_rate"},
    {"chart": "heatmap", "x": "season", "y": "group"},
]


def _numbers(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from _numbers(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _numbers(item)
    elif isinstance(value, (float, np.floating)):
        yield float(value)


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_scores_are_finite_bounded_and_match_the_reference(variant):
    base = _table()
    profile = profile_dataset(base)
    for chart in CHARTS:
        column = chart["x"] if chart["x"] in ("v", "season") else chart.get("y", "v")
        df = _contaminate(base, column, VARIANTS[variant])
        got = score_candidate(df, chart, profile)
        assert got == score_candidate(_reference(df), chart, profile), chart
        assert 0 <= got["score"] <= 100, chart
        assert all(0 <= v <= 100 for v in got["components"].values()), chart
        assert all(math.isfinite(v) for v in _numbers(got.get("statistics", {}))), chart


def test_scored_rows_equal_chart_rows():
    df = _contaminate(_table(), "v", [np.inf, np.nan, -np.inf])
    df.loc[[7, 8], "season"] = [np.inf, np.nan]
    profile = profile_dataset(df)
    box = {"chart": "box", "x": "season", "y": "v"}
    assert score_candidate(df, box, profile)["statistics"]["observations"] == (
        row_usage(df, box).used
    )


# --------------------------------------------------
# Disclosures keep the cause; text labels stay labels
# --------------------------------------------------


def test_numeric_categories_report_infinity_apart_from_missing_values():
    df = _table()
    df.loc[[1, 2], "season"] = [np.inf, -np.inf]
    df.loc[3, "season"] = np.nan
    chart = {"chart": "bar", "x": "season", "aggregation": "count"}

    usage = row_usage(df, chart)
    assert dict(usage.excluded) == {"no Season value": 1, "Season infinite": 2}
    assert "inf" not in [str(v) for v in render_candidate(df, chart).data[0].x]

    text = distribution_takeaway(df, {"chart": "bar", "x": "season"})
    assert text.endswith(
        " 1 of 300 rows has no value; 2 of 300 rows hold an infinite value."
    )


def test_text_labels_named_inf_stay_categories():
    df = _table()
    profile = {c["name"]: c for c in profile_dataset(df)["column_profiles"]}
    assert profile["label"]["semantic_type"] == "categorical"
    assert finite_frame(df) is df

    chart = {"chart": "bar", "x": "label", "aggregation": "count"}
    assert row_usage(df, chart).excluded == ()
    drawn = {str(v) for v in render_candidate(df, chart).data[0].x}
    assert {"inf", "Infinity", "-inf"} <= drawn
    assert "hold an infinite value" not in distribution_takeaway(
        df, {"chart": "bar", "x": "label"}
    )


def test_exported_code_drops_infinity_in_numeric_categories(tmp_path):
    df = _table()
    df.loc[[1, 2], "season"] = [np.inf, -np.inf]
    df.loc[[4, 5], "v"] = [np.inf, np.nan]
    csv = tmp_path / "data.csv"
    df.to_csv(csv, index=False)
    reloaded = pd.read_csv(csv)

    for chart in (c for c in CHARTS if "season" in (c["x"], c.get("y"))):
        code = chart_code(chart, str(csv), reloaded)
        assert "infinite values are left out" in code, chart
        namespace: dict = {}
        exec(compile(code, "<snippet>", "exec"), namespace)  # noqa: S102
        want = render_candidate(reloaded, chart)
        got = namespace["fig"]
        for a, b in zip(want.data, got.data, strict=True):
            assert [str(v) for v in a.x] == [str(v) for v in b.x], chart
