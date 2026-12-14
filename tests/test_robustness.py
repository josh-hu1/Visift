"""Odd tables that used to crash the pipeline (found by throwing random tables at it)."""

import warnings

import numpy as np
import pandas as pd
import pytest

import visift
from visift.export import chart_code
from visift.pipeline import analyze
from visift.profiler import profile_dataset
from visift.scoring.box import score_box_chart
from visift.visualization.renderer import render_candidate


def test_histogram_with_infinite_values_renders_and_exports(tmp_path):
    rng = np.random.default_rng(0)
    values = rng.normal(0, 1, 200)
    values[[3, 50]] = [np.inf, -np.inf]
    df = pd.DataFrame({"ratio": values})
    candidate = {"chart": "histogram", "x": "ratio"}

    fig = render_candidate(df, candidate)
    drawn = np.asarray(fig.data[0].x, dtype=float)
    assert len(drawn) == 198
    assert np.isfinite(drawn).all()

    csv = tmp_path / "data.csv"
    df.to_csv(csv, index=False)
    code = chart_code(candidate, str(csv), pd.read_csv(csv))
    namespace: dict = {}
    exec(compile(code, "<snippet>", "exec"), namespace)  # noqa: S102
    exported = np.asarray(namespace["fig"].data[0].x, dtype=float)
    assert np.allclose(np.sort(exported), np.sort(drawn))


def test_mixed_type_group_column():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "group": np.array([1, "a", 2.5] * 100, dtype=object),
            "x": rng.normal(0, 1, 300),
            "y": rng.normal(0, 1, 300),
        }
    )

    analysis = analyze(df)

    assert analysis["recommendations"]


def test_box_plot_without_complete_rows():
    # Every row is missing one of the two values.
    df = pd.DataFrame(
        {"segment": ["a", "b", None, None] * 5, "value": [None, None, 1.0, 2.0] * 5}
    )
    profile = profile_dataset(df)

    result = score_box_chart(
        df, {"chart": "box", "x": "segment", "y": "value"}, profile
    )

    assert result["statistics"]["observations"] == 0
    assert result["statistics"]["minimum_group_size"] == 0
    assert result["components"]["signal"] == 0


def _numbered_columns(n=200):
    rng = np.random.default_rng(3)
    v = rng.normal(50, 10, n)
    return pd.DataFrame(
        {
            0: rng.choice(["a", "b", "c"], n),
            1: v,
            2: v * 0.5 + rng.normal(0, 3, n),
            3: (rng.random(n) < (v - 30) / 40).astype(int),
        }
    )


def test_numbered_column_names_are_read_as_text(tmp_path):
    # pd.read_csv(header=None) and DataFrame(array) name columns 0, 1, ...
    df = _numbered_columns()
    recs = visift.recommend(df, target=3, top=None)

    assert len(recs) > 0
    assert recs.target == "3"
    assert any(r.driver for r in recs)
    for r in recs:
        assert isinstance(r.x, str)
        assert r.figure().data
        compile(r.code(), "<snippet>", "exec")
        assert r.row_usage.used > 0
    for d in recs.distributions:
        assert d.figure().data
    assert visift.api.write_report(recs, tmp_path / "report.html").exists()

    # The same result as with the names already written as text.
    named = df.set_axis([str(c) for c in df.columns], axis=1)
    want = visift.recommend(named, target="3", top=None)
    assert [r.to_dict() for r in recs] == [r.to_dict() for r in want]


@pytest.mark.parametrize("columns", [["a", "a", "b"], [1, "1", "b"]])
def test_repeated_column_names_are_refused_clearly(columns):
    rng = np.random.default_rng(4)
    df = pd.DataFrame(rng.normal(size=(50, 3)), columns=columns)
    for run in (visift.recommend, visift.analyze):
        with pytest.raises(ValueError, match="repeated: '"):
            run(df)


def test_text_column_names_are_passed_through_unchanged():
    from visift.frames import with_string_columns

    df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    assert with_string_columns(df) is df


def test_constant_columns_raise_no_runtime_warnings():
    # A constant column leaves the rank tests nothing to test (all values
    # tied); the scorers read that as "no evidence" without printing
    # scipy's divide-by-zero warnings to a notebook or the CLI.
    df = visift.load_sample("penguins").assign(tank=3.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        recs = visift.recommend(df, top=None)
    assert any("tank" in (c["x"], c.get("y")) for c in recs.analysis["scored"])
