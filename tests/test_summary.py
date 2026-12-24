"""Key findings: deterministic sentences built from the analysis."""

import numpy as np
import pandas as pd
import pytest

import visift
from visift.pipeline import analyze
from visift.summary import key_findings


@pytest.fixture(scope="module")
def penguins():
    df = visift.load_sample("penguins")
    return df, analyze(df, target="species")


def test_penguins_with_outcome(penguins):
    df, analysis = penguins
    findings = key_findings(analysis, df, "species")
    assert findings[0].startswith(
        "The strongest drivers of Species: Flipper Length (mm)"
    )
    assert findings[1] == (
        "Average Flipper Length (mm) is highest for Gentoo (217.2) "
        "and lowest for Adelie (190.0)."
    )
    assert findings[2].startswith("3 relationships reverse within groups")
    assert findings[-1].endswith("candidates).")
    assert len(findings) <= 5


def test_same_input_same_summary(penguins):
    df, analysis = penguins
    assert key_findings(analysis, df, "species") == key_findings(
        analysis, df, "species"
    )


def test_drivers_are_derived_when_absent(penguins):
    df, analysis = penguins
    needed = ("profile", "recommendations", "paradoxes", "notes", "candidates")
    partial = {k: analysis[k] for k in needed}
    assert key_findings(partial, df, "species") == key_findings(analysis, df, "species")


def test_without_outcome_leads_with_the_top_chart():
    df = visift.load_sample("bike")
    findings = key_findings(analyze(df), df)
    assert findings[0].startswith("The strongest pattern: ")
    assert any(
        f.startswith("Kept out of the ranking") and "temp / atemp" in f
        for f in findings
    )


def test_weak_outcome_is_said_plainly():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "a": rng.normal(size=300),
            "b": rng.normal(size=300),
            "noise_flag": rng.integers(0, 2, 300).astype(bool),
        }
    )
    findings = key_findings(analyze(df, target="noise_flag"), df, "noise_flag")
    assert findings[0].startswith("No chart involving Noise Flag reaches Moderate")


def test_api_cli_and_report_carry_the_summary(tmp_path, capsys):
    from visift.cli import main

    df = visift.load_sample("titanic")
    recs = visift.recommend(df, target="survived")
    assert recs.summary[0].startswith("The strongest drivers of Survived")
    page = visift.report(df, tmp_path / "r.html", target="survived").read_text()
    assert "<h2>Key findings</h2>" in page

    assert main(["analyze", "--sample", "titanic", "--top", "3"]) == 0
    assert (
        "Key findings:\n  - The strongest drivers of Survived"
        in capsys.readouterr().out
    )


def test_a_column_is_named_once_among_the_drivers():
    rng = np.random.default_rng(1)
    df = pd.DataFrame(
        {
            "region": rng.choice(["north", "south"], 200),
            "price": rng.normal(size=200),
            "sales": rng.normal(size=200),
        }
    )
    drivers = [
        {"chart": "box", "x": "region", "y": "sales", "score": 72.0},
        {"chart": "bar", "x": "region", "y": "sales", "score": 70.0},
        {"chart": "scatter", "x": "price", "y": "sales", "score": 60.0},
    ]
    analysis = {
        "profile": {"column_profiles": []},
        "recommendations": drivers,
        "drivers": drivers,
        "paradoxes": [],
        "notes": [],
        "candidates": drivers,
    }
    findings = key_findings(analysis, df, "sales")
    assert findings[0] == (
        "The strongest drivers of Sales: Region (strong) and Price (moderate)."
    )
