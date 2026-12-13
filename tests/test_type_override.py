"""Overriding inferred column types (profiler, pipeline, API, CLI)."""

import pandas as pd
import pytest

import visift
from visift.cli import main
from visift.datasets import load_sample
from visift.pipeline import analyze
from visift.profiler import profile_dataset
from visift.scoring.line import prepare_temporal_data
from visift.semantic_types import OVERRIDE_TYPES, check_type_override


@pytest.fixture(scope="module")
def titanic():
    return visift.load_sample("titanic")


def _types(profile):
    return {c["name"]: c["semantic_type"] for c in profile["column_profiles"]}


def test_override_sets_type_and_keeps_the_inferred_one(titanic):
    profile = profile_dataset(titanic, {"sibsp": "categorical"})
    (sibsp,) = [c for c in profile["column_profiles"] if c["name"] == "sibsp"]
    assert sibsp["semantic_type"] == "categorical"
    assert sibsp["inferred_type"] == "numeric_discrete"
    assert "top_values" in sibsp or "unique_count" in sibsp
    # Untouched columns carry no inferred_type.
    assert all("inferred_type" not in c for c in profile["column_profiles"][:3])


@pytest.mark.parametrize(
    ("column", "semantic_type", "reason"),
    [
        ("sex", "numeric_continuous", "not numbers"),
        ("embarked", "boolean", "distinct values"),
        ("fare", "datetime", "parse as dates"),
        ("fare", "text", "unknown type"),
    ],
)
def test_impossible_overrides_are_refused(titanic, column, semantic_type, reason):
    assert reason in check_type_override(titanic[column], semantic_type)
    with pytest.raises(ValueError, match=reason):
        profile_dataset(titanic, {column: semantic_type})


def test_unknown_column_is_refused(titanic):
    with pytest.raises(ValueError, match="no column named"):
        profile_dataset(titanic, {"nope": "categorical"})


def test_identifier_takes_a_column_out_of_every_chart(titanic):
    charts = analyze(titanic, types={"fare": "identifier"})["candidates"]
    assert all("fare" not in (c["x"], c.get("y")) for c in charts)


def test_categorical_override_changes_the_charts(titanic):
    before = analyze(titanic)["distributions"]
    after = analyze(titanic, types={"sibsp": "categorical"})["distributions"]
    assert not any(c["chart"] == "histogram" and c["x"] == "sibsp" for c in after)
    assert any(c["chart"] == "bar" and c["x"] == "sibsp" for c in after)
    assert any(c["chart"] == "histogram" and c["x"] == "sibsp" for c in before)


def test_every_listed_type_is_documented():
    assert set(OVERRIDE_TYPES) >= {"categorical", "identifier", "datetime"}


def test_recommend_and_report_accept_types(titanic, tmp_path):
    recs = visift.recommend(titanic, target="survived", types={"sibsp": "categorical"})
    assert _types(recs.analysis["profile"])["sibsp"] == "categorical"
    path = visift.report(
        titanic, tmp_path / "r.html", target="survived", types={"fare": "identifier"}
    )
    assert path.exists()


def test_cli_type_flag(tmp_path, capsys):
    data = tmp_path / "t.csv"
    visift.load_sample("titanic").to_csv(data, index=False)
    assert main(["analyze", str(data), "--type", "fare=identifier", "--top", "20"]) == 0
    table = capsys.readouterr().out.split("Worth a closer look")[0]
    assert " fare " not in table

    assert main(["analyze", str(data), "--type", "sex=numeric_continuous"]) == 2
    assert "can't be numeric_continuous" in capsys.readouterr().err

    assert main(["analyze", str(data), "--type", "fare"]) == 2
    assert "COL=TYPE" in capsys.readouterr().err


def test_numeric_text_is_not_numeric(tmp_path):
    df = pd.DataFrame({"code": ["001", "002", "003"], "v": [1, 2, 3]})
    assert (
        check_type_override(df["code"], "numeric_discrete")
        == "its values are not numbers"
    )


def test_numeric_years_set_as_dates_become_a_numeric_time_axis():
    df = load_sample("penguins")
    profile = profile_dataset(df, {"year": "datetime"})
    year = next(c for c in profile["column_profiles"] if c["name"] == "year")
    assert year["semantic_type"] == "temporal"
    _, trend = prepare_temporal_data(df, "year", "body_mass_g", "temporal")
    assert list(trend["_time_numeric"]) == [2007.0, 2008.0, 2009.0]
