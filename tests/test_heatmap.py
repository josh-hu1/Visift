"""Heatmaps of two category columns (evaluation/heatmap_preregistration.md)."""

import numpy as np
import pandas as pd
import pytest

from tests.conftest import REPO_ROOT
from visift.candidate_generator import generate_candidates
from visift.export import chart_code
from visift.insight import _percent, plain_english_insight
from visift.pipeline import analyze
from visift.profiler import profile_dataset
from visift.scoring.heatmap import (
    association_statistics,
    contingency_table,
    score_heatmap,
)
from visift.visualization.renderer import render_candidate

PENGUINS = REPO_ROOT / "src/visift/samples/penguins.csv"


def _profile(types):
    return {
        "rows": 0,
        "columns": len(types),
        "column_profiles": [
            {"name": name, "semantic_type": semantic_type}
            for name, semantic_type in types.items()
        ],
    }


def _heatmaps(candidates):
    return {(c["x"], c["y"]) for c in candidates if c["chart"] == "heatmap"}


def test_generated_for_category_pairs_without_a_rate_bar():
    types = {
        "region": "categorical",
        "plan": "ordinal",
        "country": "geographic",
        "promo": "boolean",
        "churned": "boolean",
        "revenue": "numeric_continuous",
    }
    df = pd.DataFrame({name: ["a", "b"] for name in types})

    pairs = _heatmaps(generate_candidates(df, _profile(types)))

    # Every category-like pair except boolean against categorical, ordinal
    # or geographic, which already gets a rate bar; nothing with a number.
    assert pairs == {
        ("region", "plan"),
        ("region", "country"),
        ("plan", "country"),
        ("promo", "churned"),
    }


def test_generated_with_a_target_too():
    types = {"region": "categorical", "plan": "categorical", "churned": "boolean"}
    df = pd.DataFrame({name: ["a", "b"] for name in types})

    with_target = generate_candidates(df, _profile(types), target="churned")

    assert _heatmaps(with_target) == {("region", "plan")}


def test_contingency_table_rows_are_y_and_columns_are_x():
    df = pd.DataFrame(
        {"x": ["b", "a", "a", None, "b"], "y": ["u", "u", "v", "u", np.nan]}
    )

    table = contingency_table(df, "x", "y")

    assert list(table.columns) == ["a", "b"]
    assert list(table.index) == ["u", "v"]
    assert table.to_numpy().tolist() == [[1, 1], [1, 0]]


def test_mixed_types_are_compared_as_text():
    df = pd.DataFrame({"x": [1, "a", 1, "a"], "y": ["u", "v", "u", "v"]})

    assert contingency_table(df, "x", "y").to_numpy().sum() == 4


def test_two_by_two_v_is_the_absolute_correlation():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 2, 20_000)
    b = np.where(rng.random(20_000) < 0.4, a, rng.integers(0, 2, 20_000))
    table = pd.crosstab(b, a).to_numpy()

    v = association_statistics(table)["cramers_v"]

    assert v == pytest.approx(abs(np.corrcoef(a, b)[0, 1]), abs=0.01)
    assert v == pytest.approx(0.4, abs=0.02)


def test_one_category_gives_no_signal():
    stats = association_statistics(np.array([[5, 7]]))

    assert stats["cramers_v"] == 0
    assert stats["p_value"] == 1


def test_penguin_species_and_island():
    df = pd.read_csv(PENGUINS)
    profile = profile_dataset(df)
    result = score_heatmap(
        df, {"chart": "heatmap", "x": "species", "y": "island"}, profile
    )

    assert result["statistics"]["cramers_v"] > 0.6
    assert result["statistics"]["p_value"] < 1e-10
    assert result["statistics"]["x_categories"] == 3
    assert result["statistics"]["y_categories"] == 3
    assert result["score"] >= 65


def test_independent_columns_score_low():
    rng = np.random.default_rng(1)
    n = 1_000
    df = pd.DataFrame(
        {"a": rng.choice(list("pqr"), n), "b": rng.choice(list("uvwx"), n)}
    )
    profile = _profile({"a": "categorical", "b": "categorical"})

    result = score_heatmap(df, {"chart": "heatmap", "x": "a", "y": "b"}, profile)

    assert result["score"] < 50


@pytest.fixture(scope="module")
def penguin_heatmap():
    df = pd.read_csv(PENGUINS)
    analysis = analyze(df)
    (chart,) = [
        c
        for c in analysis["recommendations"]
        if c["chart"] == "heatmap" and {c["x"], c["y"]} == {"species", "island"}
    ]
    return df, chart


def test_takeaway_names_the_strongest_cell(penguin_heatmap):
    df, chart = penguin_heatmap

    text = plain_english_insight(df, chart)

    # Chinstrap penguins were only measured on Dream.
    assert text.startswith("100% of rows with Species Chinstrap have Island Dream")
    assert "Cramér's V" in text


def test_takeaway_does_not_round_a_near_total_share_up_to_all():
    # 199 of 200 "a" rows are "u": the takeaway must not say 100%.
    df = pd.DataFrame(
        {
            "x": ["a"] * 200 + ["b"] * 200,
            "y": ["u"] * 199 + ["v"] + ["v"] * 100 + ["w"] * 100,
        }
    )
    chart = {
        "chart": "heatmap",
        "x": "x",
        "y": "y",
        "components": {"signal": 50},
        "statistics": {"cramers_v": 0.99},
    }

    text = plain_english_insight(df, chart)

    assert text.startswith("99.5% of rows with X a have Y u, against 50% of all rows")


@pytest.mark.parametrize(
    ("share", "text"),
    [
        (0, "0%"),
        (0.0004, "<0.1%"),
        (0.003, "0.3%"),
        (0.42, "42%"),
        (0.995, "99.5%"),
        (0.9996, ">99.9%"),
        (1, "100%"),
    ],
)
def test_shares_near_none_or_all_never_read_as_none_or_all(share, text):
    assert _percent(share) == text


def test_takeaway_without_signal():
    df = pd.DataFrame({"a": list("pqpq"), "b": list("uuvv")})
    chart = {
        "chart": "heatmap",
        "x": "a",
        "y": "b",
        "components": {"signal": 0},
        "statistics": {"cramers_v": 0},
    }

    assert "about the same way" in plain_english_insight(df, chart)


def test_figure_columns_sum_to_one(penguin_heatmap):
    df, chart = penguin_heatmap

    fig = render_candidate(df, chart)
    (trace,) = fig.data
    z = np.asarray(trace.z, dtype=float)

    assert trace.type == "heatmap"
    assert np.allclose(z.sum(axis=0), 1)
    assert list(trace.x) == sorted(df[chart["x"]].dropna().unique())


def test_exported_code_reproduces_the_shares(penguin_heatmap, tmp_path):
    df, chart = penguin_heatmap
    csv = tmp_path / "penguins.csv"
    df.to_csv(csv, index=False)
    namespace: dict = {}

    exec(compile(chart_code(chart, str(csv), df), "<snippet>", "exec"), namespace)  # noqa: S102

    exported = namespace["fig"].data[0]
    drawn = render_candidate(df, chart).data[0]
    assert list(exported.x) == list(drawn.x)
    assert list(exported.y) == list(drawn.y)
    assert np.allclose(
        np.asarray(exported.z, dtype=float), np.asarray(drawn.z, dtype=float)
    )
