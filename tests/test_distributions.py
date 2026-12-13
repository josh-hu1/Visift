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
