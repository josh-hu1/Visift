import tracemalloc

import numpy as np
import pandas as pd
import plotly.graph_objects as go

import visift
from visift.datasets import load_sample
from visift.overview import MAX_COLUMNS, correlation_overview
from visift.profiler import profile_dataset
from visift.visualization.renderer import render_correlation_overview


def _overview(df):
    return correlation_overview(df, profile_dataset(df))


def test_needs_three_numeric_columns(rng):
    df = pd.DataFrame(
        {"a": rng.normal(size=100), "b": rng.normal(size=100), "c": ["x", "y"] * 50}
    )
    assert _overview(df) is None


def test_penguins_matrix_is_spearman_with_a_blank_diagonal():
    df = load_sample("penguins")
    overview = _overview(df)

    assert sorted(overview["columns"]) == sorted(
        ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
    )
    rho = overview["rho"]
    assert np.isnan(np.diag(rho.to_numpy())).all()
    np.testing.assert_allclose(rho.to_numpy(), rho.to_numpy().T, equal_nan=True)

    pair = df[["flipper_length_mm", "body_mass_g"]].dropna()
    expected = pair["flipper_length_mm"].corr(pair["body_mass_g"], method="spearman")
    assert rho.loc["flipper_length_mm", "body_mass_g"] == np.float64(expected)
    assert overview["rows"].loc["flipper_length_mm", "body_mass_g"] == len(pair)


def test_columns_that_move_together_sit_together(rng):
    n = 300
    a, c = rng.normal(size=n), rng.normal(size=n)
    df = pd.DataFrame(
        {
            "a": a,
            "c": c,
            "noise": rng.normal(size=n),
            "a_twin": a + rng.normal(0, 0.3, n),
            "c_twin": -c + rng.normal(0, 0.3, n),
        }
    )
    order = _overview(df)["columns"]

    assert abs(order.index("a") - order.index("a_twin")) == 1
    assert abs(order.index("c") - order.index("c_twin")) == 1


def test_thin_pairs_are_blank(rng):
    n = 200
    df = pd.DataFrame(
        {
            "a": rng.normal(size=n),
            "b": rng.normal(size=n),
            "sparse": np.where(np.arange(n) < 8, rng.normal(size=n), np.nan),
        }
    )
    overview = _overview(df)
    assert np.isnan(overview["rho"].loc["a", "sparse"])
    assert overview["rows"].loc["a", "sparse"] == 8

    fig = render_correlation_overview(overview)
    hover = np.array(fig.data[0].customdata)
    assert any("too few shared rows" in cell for cell in hover.ravel())


def test_wide_tables_keep_the_most_correlated_columns(rng):
    n = 200
    base = rng.normal(size=n)
    data = {f"x{i:02d}": rng.normal(size=n) for i in range(MAX_COLUMNS + 5)}
    data["x03"] = base
    data["x29"] = base + rng.normal(0, 0.1, n)
    overview = _overview(pd.DataFrame(data))

    assert len(overview["columns"]) == MAX_COLUMNS
    assert overview["numeric_columns"] == MAX_COLUMNS + 5
    assert {"x03", "x29"} <= set(overview["columns"])


def test_correlations_and_row_counts_are_those_of_pandas(rng):
    values = rng.normal(size=(3_000, 12)).round(1)
    values[:, 1] = values[:, 0]
    values[:, 2] = -values[:, 0]
    values[:, 3] = 7
    values[rng.random(values.shape) < 0.05] = np.nan
    values[:, 4:6] = np.where(rng.random((3_000, 1)) < 0.5, values[:, 4:6], np.nan)
    values[9:, 6] = np.nan
    values[:20, 7] = np.inf
    df = pd.DataFrame(values, columns=[f"x{i:02d}" for i in range(12)])
    profile = profile_dataset(df)
    for column in profile["column_profiles"]:
        column["semantic_type"] = (
            "numeric_continuous"  # also the constant and thin ones
        )
    overview = correlation_overview(df, profile)
    columns = overview["columns"]
    assert sorted(columns) == list(df.columns)

    finite = df[columns].replace(np.inf, np.nan)
    expected = finite.corr(method="spearman", min_periods=10).to_numpy(copy=True)
    np.fill_diagonal(expected, np.nan)
    np.testing.assert_allclose(overview["rho"], expected, rtol=0, atol=1e-12)
    assert np.isnan(overview["rho"]["x03"]).all()  # constant
    assert np.isnan(overview["rho"]["x06"]).all()  # 9 values
    present = finite.notna().astype(int)
    np.testing.assert_array_equal(overview["rows"], present.T @ present)


def test_correlating_a_large_table_does_not_copy_it(rng):
    # DataFrame.corr took 2.3 times its size on pandas 3, and 3.4 on pandas 2.3.
    df = pd.DataFrame(rng.normal(size=(20_000, 30)), columns=[*map(str, range(30))])
    profile = profile_dataset(df)

    correlation_overview(df.head(100), profile)  # imports and caches
    tracemalloc.start()
    try:
        correlation_overview(df, profile)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak < 1.5 * df.memory_usage(index=False).sum()


def test_figure_labels_values_and_colors():
    fig = render_correlation_overview(_overview(load_sample("penguins")))
    (heatmap,) = fig.data

    assert isinstance(heatmap, go.Heatmap)
    assert "Body Mass (g)" in heatmap.x
    assert (heatmap.zmin, heatmap.zmax) == (-1, 1)
    # Diverging: negative and positive poles, neutral midpoint.
    assert [stop[0] for stop in heatmap.colorscale] == [0.0, 0.5, 1.0]
    # Small matrices show their values; the diagonal stays empty.
    assert heatmap.text[0][0] == ""
    assert heatmap.text[0][1] != ""


def test_large_matrices_have_no_cell_text(rng):
    df = pd.DataFrame({f"x{i}": rng.normal(size=100) for i in range(15)})
    fig = render_correlation_overview(_overview(df))
    assert all(cell == "" for row in fig.data[0].text for cell in row)


def test_notebook_api():
    recs = visift.recommend(load_sample("penguins"), top=3)
    assert isinstance(recs.correlation_overview(), go.Figure)

    titanic = load_sample("titanic")[["survived", "sex", "age", "fare"]]
    assert visift.recommend(titanic, top=1).correlation_overview() is None
