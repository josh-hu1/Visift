"""Distributions: every eligible column's own chart, unscored, in column order."""

import json
import re

import numpy as np
import pandas as pd
import pytest

import visift
from visift.cli import main
from visift.datasets import SAMPLES, load_sample
from visift.distributions import distribution_takeaway
from visift.pipeline import analyze

JUDGEMENT = re.compile(
    r"evidence|strong|moderate|noticeabl|weak|mix of|groups|ordinary|skew",
    re.IGNORECASE,
)


@pytest.fixture(scope="module")
def frame():
    rng = np.random.default_rng(0)
    n = 300
    return pd.DataFrame(
        {
            "id": [f"row-{i}" for i in range(n)],
            "zeros": np.where(rng.random(n) < 0.9, 0.0, rng.exponential(size=n)),
            "kind": rng.choice(["a", "b", "c"], n, p=[0.6, 0.3, 0.1]),
            "size": rng.gamma(2.0, 1.0, n) + 0.1,
            "twin": np.arange(n, dtype=float),
            "twin_copy": np.arange(n, dtype=float) * 2 + 1,
        }
    )


def test_one_chart_per_eligible_column_in_column_order(frame):
    analysis = analyze(frame)
    charts = analysis["distributions"]
    assert [(c["chart"], c["x"]) for c in charts] == [
        ("histogram", "zeros"),
        ("bar", "kind"),
        ("histogram", "size"),
        ("histogram", "twin"),
        ("histogram", "twin_copy"),  # a folded near-duplicate keeps its chart
    ]
    assert all("score" not in c and "components" not in c for c in charts)
    assert analysis["aliases"]  # twin and twin_copy are near-duplicates


def test_ranked_charts_are_two_column_only(frame):
    analysis = analyze(frame, target="size")
    for key in ("recommendations", "drivers", "others"):
        assert all(r.get("y") is not None for r in analysis[key])
    assert all(c.get("y") is not None for c in analysis["candidates"])
    assert all(c.get("y") is not None for c in analysis["scored"])


def test_takeaways_state_facts_without_judgement(frame):
    for chart in analyze(frame)["distributions"]:
        text = distribution_takeaway(frame, chart)
        assert not JUDGEMENT.search(text), text
    zeros = distribution_takeaway(frame, {"chart": "histogram", "x": "zeros"})
    share = f"{(frame['zeros'] == 0).mean():.0%}"
    assert f"0.0 is the most common value ({share} of rows)" in zeros
    kind = distribution_takeaway(frame, {"chart": "bar", "x": "kind"})
    assert kind.startswith("Kind has 3 categories: Kind a is the most common")


def test_takeaway_numbers_match_the_data():
    df = pd.DataFrame({"v": [1.0, 2.0, 2.0, 3.0, 10.0, np.nan]})
    text = distribution_takeaway(df, {"chart": "histogram", "x": "v"})
    assert text.startswith("V ranges from 1 to 10, with a median of 2 (mean 3.6)")
    assert "2 is the most common value (33% of rows)" in text
    assert "17% of rows have no value" in text
    uniform = pd.DataFrame({"hour": np.tile(np.arange(24), 50)})
    assert not JUDGEMENT.search(
        distribution_takeaway(uniform, {"chart": "histogram", "x": "hour"})
    )


def test_each_figure_is_rounded_on_its_own():
    # Mostly zeros: the median reads 0.0 even though the mean needs more digits.
    df = pd.DataFrame({"rain": [0.0] * 95 + [0.09] * 5})
    text = distribution_takeaway(df, {"chart": "histogram", "x": "rain"})
    assert "with a median of 0.0 (mean 0.0045)" in text
    assert "0.0 is the most common value (95% of rows)" in text


@pytest.mark.parametrize("name", sorted(SAMPLES))
def test_api_lists_distributions_regardless_of_top(name):
    df = load_sample(name)
    recs = visift.recommend(df, top=2)
    assert len(recs) == 2 and all(r.y is not None for r in recs)
    expected = analyze(df)["distributions"]
    assert [(d.chart, d.x) for d in recs.distributions] == [
        (c["chart"], c["x"]) for c in expected
    ]
    for position, d in enumerate(recs.distributions, start=1):
        assert isinstance(d, visift.Distribution) and d.position == position
        assert d.figure() is not None and "plotly" in d.code()
        payload = d.to_dict()
        assert "score" not in payload and payload["takeaway"] == d.takeaway
        assert not JUDGEMENT.search(d.takeaway), d.takeaway


def test_report_and_cli_list_distributions(tmp_path, capsys):
    df = load_sample("penguins")
    page = visift.report(df, tmp_path / "r.html", top=3).read_text()
    assert page.index("<h2>Recommended visualizations</h2>") < page.index(
        "<h2>Distributions</h2>"
    )
    assert page.count("class='grid'") == 1

    data = tmp_path / "p.csv"
    df.to_csv(data, index=False)
    assert main(["analyze", str(data), "--top", "2", "--json", "-"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert [d["x"] for d in payload["distributions"]] == [
        c["x"] for c in analyze(df)["distributions"]
    ]
    assert all("score" not in d for d in payload["distributions"])
    assert main(["analyze", str(data), "--top", "2"]) == 0
    assert "Distributions (one chart per column, in file order; not scored)" in (
        capsys.readouterr().out
    )


# --------------------------------------------------
# Values the takeaway leaves out: missing, non-numeric, infinite
# --------------------------------------------------


def _numeric(values):
    return distribution_takeaway(
        pd.DataFrame({"v": pd.Series(values, dtype=object)}),
        {"chart": "histogram", "x": "v"},
    )


def _base(n=200):
    return list(np.linspace(1.0, 100.0, n))


def test_missing_values_only():
    values = _base()
    values[:20] = [np.nan] * 20
    text = _numeric(values)
    assert text.endswith(" 10% of rows have no value.")
    assert "non-numeric" not in text and "infinite" not in text


def test_non_numeric_values_only():
    values = _base()
    values[:6] = ["n/a", "oops", "?", "-", "x", "unknown"]
    text = _numeric(values)
    assert text.endswith(" 3% of rows hold a non-numeric value.")
    assert "no value" not in text and "infinite" not in text


def test_infinite_values_only():
    values = _base(300)
    values[0] = np.inf
    values[1] = -np.inf
    text = _numeric(values)
    assert text.endswith(" 2 of 300 rows hold an infinite value.")
    assert "no value" not in text and "non-numeric" not in text


def test_single_rows_read_in_the_singular():
    values = _base(300)
    values[0], values[1], values[2] = None, "oops", np.inf
    assert _numeric(values).endswith(
        " 1 of 300 rows has no value; 1 of 300 rows holds a non-numeric value; "
        "1 of 300 rows holds an infinite value."
    )


def test_mixed_faults_are_counted_once_each():
    values = _base(300)
    values[:30] = [np.nan] * 30  # 10%
    values[30:39] = ["oops"] * 9  # 3%
    values[39:41] = [np.inf, -np.inf]  # under 1%: "2 of 300"
    text = _numeric(values)
    assert text.endswith(
        " 10% of rows have no value; 3% of rows hold a non-numeric value; "
        "2 of 300 rows hold an infinite value."
    )
    # The statistics come from the 259 usable values alone.
    usable_only = _numeric(values[41:])
    assert text.split(". ")[0] == usable_only.split(". ")[0].rstrip(".")


def test_complete_data_names_no_faults():
    assert _numeric(_base()) == (
        "V ranges from 1.0 to 100.0, with a median of 50.5 (mean 50.5); "
        "the middle half of values lies between 25.8 and 75.2."
    )


def test_no_usable_values_still_says_why():
    text = _numeric([np.nan] * 5 + ["oops"] * 5)
    assert text == (
        "No usable V values were available. 50% of rows have no value; "
        "50% of rows hold a non-numeric value."
    )


def test_takeaway_counts_match_the_chart_row_accounting():
    """Same rows, same checks: the histogram's exclusions, by kind."""

    from visift.visualization.renderer import row_usage

    values = _base(300)
    values[:12] = [np.nan] * 12
    values[12:15] = ["oops"] * 3
    values[15:18] = [np.inf] * 3
    df = pd.DataFrame({"v": pd.Series(values, dtype=object)})
    usage = row_usage(df, {"chart": "histogram", "x": "v"})
    assert dict(usage.excluded) == {
        "no V value": 12,
        "V not a number": 3,
        "V infinite": 3,
    }
    text = distribution_takeaway(df, {"chart": "histogram", "x": "v"})
    assert text.endswith(
        " 4% of rows have no value; 1% of rows hold a non-numeric value; "
        "1% of rows hold an infinite value."
    )


def test_display_trimming_is_not_a_fault():
    values = list(np.random.default_rng(2).normal(size=500)) + [1e6]
    text = _numeric(values)
    assert "1,000,000" in text  # the range keeps the far value the chart trims
    for word in ("no value", "non-numeric", "infinite", "displayed"):
        assert word not in text


def test_surfaces_show_the_same_takeaway(tmp_path, capsys):
    rng = np.random.default_rng(4)
    n = 300
    v = rng.normal(50, 10, n)
    v[:30] = np.nan
    v[30:32] = np.inf
    df = pd.DataFrame({"v": v, "w": rng.normal(size=n)})
    expected = distribution_takeaway(df, {"chart": "histogram", "x": "v"})
    assert expected.endswith(
        " 10% of rows have no value; 2 of 300 rows hold an infinite value."
    )

    recs = visift.recommend(df)
    (dist,) = [d for d in recs.distributions if d.x == "v"]
    assert dist.takeaway == expected == dist.to_dict()["takeaway"]

    page = visift.report(df, tmp_path / "r.html").read_text(encoding="utf-8")
    assert expected in page

    csv = tmp_path / "v.csv"
    df.to_csv(csv, index=False)
    out = tmp_path / "v.json"
    assert main(["analyze", str(csv), "--json", str(out)]) == 0
    (from_json,) = [
        d for d in json.loads(out.read_text())["distributions"] if d["x"] == "v"
    ]
    assert from_json["takeaway"] == expected
    terminal = " ".join(capsys.readouterr().out.split())
    assert expected in terminal
