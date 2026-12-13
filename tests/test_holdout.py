"""
Checks on the held-out real-world suite that need no downloaded data.
"""

import hashlib

import pytest

from evaluation.real_world import download_holdout
from evaluation.real_world.benchmark import HOLDOUT_RESULTS_DIRS, RESULTS_DIRS, SUITES
from evaluation.real_world.download_holdout import (
    HOLDOUT_FILES,
    HoldoutFile,
    download_holdout_file,
)
from evaluation.real_world.expectations import REAL_WORLD_DATASETS
from evaluation.real_world.holdout_expectations import (
    HOLDOUT_DATASETS,
    build_holdout_suite,
)

CHART_TYPES = {"bar", "box", "heatmap", "histogram", "line", "scatter"}

FILES = {spec.filename: spec for spec in HOLDOUT_FILES}


def test_suite_size():
    assert len(build_holdout_suite()) == 4
    assert sum(len(d.expected_insights) for d in HOLDOUT_DATASETS) == 20


def test_holdout_is_separate_from_original():
    original = {d.name for d in REAL_WORLD_DATASETS}
    assert not original & {d.name for d in HOLDOUT_DATASETS}
    assert not set(RESULTS_DIRS.values()) & set(HOLDOUT_RESULTS_DIRS.values())
    assert set(SUITES) == {"original", "holdout", "confirmation"}


@pytest.mark.parametrize("dataset", HOLDOUT_DATASETS, ids=lambda d: d.name)
def test_expectations_name_real_columns(dataset):
    spec = FILES[dataset.filename]
    columns = set(spec.columns)

    assert dataset.target in columns

    names = [insight.name for insight in dataset.expected_insights]
    assert len(names) == len(set(names))

    for insight in dataset.expected_insights:
        assert set(insight.variables) <= columns
        assert 1 <= len(insight.variables) <= 2
        assert set(insight.acceptable_charts) <= CHART_TYPES
        for required in (insight.required_x, insight.required_y):
            assert required is None or required in insight.variables

    assert {s.column for s in dataset.expected_semantics} <= columns


def test_download_rejects_changed_file(monkeypatch, tmp_path):
    monkeypatch.setattr(download_holdout, "DATASET_DIR", tmp_path)
    monkeypatch.setattr(download_holdout, "download_bytes", lambda url: b"a,b\n1,2\n")

    with pytest.raises(ValueError, match="SHA-256"):
        download_holdout_file(HOLDOUT_FILES[0])

    assert not list(tmp_path.iterdir())


def test_download_checks_shape_and_saves(monkeypatch, tmp_path):
    content = b"a,b\n1,2\n3,4\n"
    digest = hashlib.sha256(content).hexdigest()
    monkeypatch.setattr(download_holdout, "DATASET_DIR", tmp_path)
    monkeypatch.setattr(download_holdout, "download_bytes", lambda url: content)

    good = HoldoutFile("t.csv", "https://example.invalid/t.csv", digest, 2, ("a", "b"))
    frame = download_holdout_file(good)
    assert frame.shape == (2, 2)
    assert (tmp_path / "t.csv").read_bytes() == content

    wrong_rows = HoldoutFile("u.csv", good.url, digest, 3, ("a", "b"))
    with pytest.raises(ValueError, match="expected 3 rows"):
        download_holdout_file(wrong_rows)
    assert not (tmp_path / "u.csv").exists()


def test_folded_twin_counts_through_its_alternative_view():
    from evaluation.real_world.benchmark import recommendation_matches_expectation
    from evaluation.real_world.expectations import ExpectedInsight

    price = ExpectedInsight(
        name="price_distribution",
        variables=("Price",),
        acceptable_charts=("histogram",),
        rationale="",
    )
    folded = {
        "chart": "histogram",
        "x": "Min.Price",
        "alternative_charts": [{"chart": "histogram", "x": "Price"}],
    }
    assert recommendation_matches_expectation(folded, price)
    assert not recommendation_matches_expectation(
        {**folded, "alternative_charts": []}, price
    )


def test_report_separates_listed_and_two_column_views(tmp_path, monkeypatch):
    # Two systems over one relationship and one distribution insight: the
    # older one listed a histogram above the relationship (rank 2, pair rank 1).
    import pandas as pd

    from evaluation.real_world import report

    columns = ["dataset", "expected_insight", "variables", "rank", "pair_rank"]
    rows = {
        "old": [["d", "rel", "a | b", 2, 1], ["d", "dist", "a", 1, None]],
        "new": [["d", "rel", "a | b", 1, 1], ["d", "dist", "a", None, None]],
    }
    dirs = {}
    for name, data in rows.items():
        (tmp_path / name).mkdir()
        pd.DataFrame(data, columns=columns).to_csv(
            tmp_path / name / "expected_insight_ranks.csv", index=False
        )
    for _, ranker, target_mode in report.SYSTEMS:
        dirs[(ranker, target_mode)] = tmp_path / (
            "new" if ranker == "visift" else "old"
        )
    monkeypatch.setitem(report.SUITES, "original", (None, dirs))

    table = report.load("original").set_index(["view", "mode", "system", "dataset"])
    mrr = table["mean_reciprocal_expected_rank"]
    assert mrr["listed", "no-target", "Baseline", "all"] == 0.5
    assert mrr["two-column", "no-target", "Baseline", "all"] == 1.0
    assert mrr["listed", "no-target", "Visift now", "all"] == 1.0
    # Distribution insights are not part of either view.
    assert (
        table.loc[("listed", "no-target", "Visift now", "all"), "expected_insights"]
        == 1
    )


def test_capacity_recall_divides_by_what_fits_in_the_top_k():
    # Dataset "a" has 4 insights, so at most 3 fit in a top 3; dataset "b"
    # has 1. Hits at 3: a has ranks 1, 2 and 3 (one more at 7), b misses.
    import pandas as pd

    from evaluation.real_world.report import _capacity_recall

    ranks = pd.DataFrame(
        {"dataset": ["a", "a", "a", "a", "b"], "rank": [1, 2, 3, 7, None]}
    )
    result = _capacity_recall(ranks, "rank")
    assert result["capacity_recall_at_3"] == 3 / (3 + 1)
    assert result["capacity_recall_at_10"] == 4 / (4 + 1)
