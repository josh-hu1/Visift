"""Odd tables that used to crash the pipeline (found by throwing random tables at it)."""

import numpy as np
import pandas as pd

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
