"""The visift command line (visift.cli.main called in-process)."""

import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import visift
from visift.cli import main


def _csv() -> str:
    # Real but imperfect relationships (nothing near-duplicate or determined,
    # which Visift would rightly move to the dataset notes).
    rng = np.random.default_rng(7)
    n = 200
    region = rng.choice(["North", "South", "East"], n)
    units = rng.integers(1, 100, n)
    revenue = units * 9.5 + rng.normal(0, 150, n)
    churned = (rng.random(n) < np.where(region == "North", 0.6, 0.15)).astype(int)
    frame = pd.DataFrame(
        {
            "region": region,
            "units": units,
            "revenue": revenue.round(2),
            "churned": churned,
        }
    )
    return frame.to_csv(index=False)


@pytest.fixture
def table(tmp_path):
    path = tmp_path / "sales.csv"
    path.write_text(_csv())
    return path


def test_version(capsys):
    assert main(["--version"]) == 0
    assert capsys.readouterr().out.strip() == f"visift {visift.__version__}"


def test_analyze_prints_a_ranked_table(table, capsys):
    assert main(["analyze", str(table), "--top", "3"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("sales.csv: 200 rows, 4 columns")
    assert "  1 " in out and "  3 " in out and "  4 " not in out
    assert "Excellent" in out or "Strong" in out


def test_target_marks_drivers_first(table, capsys):
    assert main(["analyze", str(table), "--target", "churned", "--top", "10"]) == 0
    out = capsys.readouterr().out
    assert "Outcome: churned" in out
    assert "  1*" in out
    assert "\\$" not in out


def test_takeaways_are_plain_text_currency(table):
    # The app escapes "$" for Markdown itself; takeaways stay plain text.
    import pandas as pd

    from visift.insight import plain_english_insight
    from visift.pipeline import analyze

    df = pd.read_csv(table)
    box = next(
        c
        for c in analyze(df, target="churned")["scored"]
        if c["chart"] == "box" and c.get("y") == "revenue"
    )
    takeaway = plain_english_insight(df, box)
    assert "$" in takeaway and "\\$" not in takeaway


def test_unknown_target_is_a_usage_error(table, capsys):
    assert main(["analyze", str(table), "--target", "nope"]) == 2
    assert "no column named 'nope'" in capsys.readouterr().err


def test_html_and_json_outputs(table, tmp_path, capsys):
    html = tmp_path / "report.html"
    data = tmp_path / "recs.json"
    code = main(
        ["analyze", str(table), "--top", "3", "--html", str(html), "--json", str(data)]
    )
    assert code == 0
    page = html.read_text()
    assert page.startswith("<!DOCTYPE html>") or page.lower().startswith(
        "<!doctype html"
    )
    assert "sales.csv" in page
    payload = json.loads(data.read_text())
    assert payload["source"] == "sales.csv" and payload["target"] is None
    (first, *_rest) = payload["recommendations"]
    assert len(payload["recommendations"]) == 3
    assert {"rank", "score", "band", "takeaway", "evidence", "breakdown"} <= set(first)
    assert first["breakdown"]["score"] == pytest.approx(first["score"], abs=0.01)


def test_json_to_stdout_is_pure_json(table, capsys):
    assert main(["analyze", str(table), "--top", "2", "--json", "-"]) == 0
    assert len(json.loads(capsys.readouterr().out)["recommendations"]) == 2


def test_unreadable_file_exits_1_without_traceback(tmp_path, capsys):
    bad = tmp_path / "picture.png"
    bad.write_bytes(b"\x89PNG not a table")
    assert main(["analyze", str(bad)]) == 1
    err = capsys.readouterr().err
    assert "Unsupported file type" in err and "hint:" in err
    assert "Traceback" not in err


def test_nested_parquet_columns_exit_1_without_traceback(tmp_path, capsys):
    pytest.importorskip("pyarrow")
    path = tmp_path / "nested.parquet"
    pd.DataFrame({"a": [1, 2], "b": [3, 4], "tags": [["x"], ["y", "z"]]}).to_parquet(
        path
    )
    assert main(["analyze", str(path)]) == 1
    err = capsys.readouterr().err
    assert "“tags” (list)" in err and "hint: " in err
    assert "Traceback" not in err


@pytest.mark.parametrize("name", ["half.json", "half.jsonl"])
def test_half_of_an_emoji_in_json_exits_1_without_traceback(name, tmp_path, capsys):
    rows = [  # as in issue 107
        {"n": i, "note": "\ud83d" if i % 2 else "x", "team": "yz"[i % 2]}
        for i in range(60)
    ]
    text = (
        "\n".join(map(json.dumps, rows)) if name == "half.jsonl" else json.dumps(rows)
    )
    data, page, results = (tmp_path / file for file in (name, "r.html", "r.json"))
    data.write_text(text)
    page.write_text("an earlier report")

    options = ["--html", str(page), "--json", str(results)]
    assert main(["analyze", str(data), *options]) == 1
    out, err = capsys.readouterr()
    assert "“note” in record 2 has half of a character" in err and "hint: " in err
    assert "Traceback" not in err and out == ""
    assert page.read_text() == "an earlier report" and not results.exists()

    data.write_text(text.replace(r"\ud83d", r"\ud83d\ude00"))
    assert main(["analyze", str(data), *options]) == 0
    assert "😀" in page.read_text(encoding="utf-8")


def test_missing_file_exits_1(tmp_path, capsys):
    assert main(["analyze", str(tmp_path / "nope.csv")]) == 1
    assert "Could not read" in capsys.readouterr().err


def test_usage_errors_exit_2(capsys):
    assert main([]) == 2
    assert main(["analyze"]) == 2
    assert main(["analyze", "x.csv", "--top", "0"]) == 2


@pytest.mark.slow
def test_bundled_sample_uses_its_outcome(capsys):
    assert main(["analyze", "--sample", "penguins", "--top", "3"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("penguins.csv: 344 rows")
    assert "Outcome: species" in out
    assert "Simpson's paradox" in out


def test_samples_lists_the_bundled_datasets(capsys):
    assert main(["samples"]) == 0
    out = capsys.readouterr().out
    assert out.splitlines()[0].startswith("penguins   species")
    assert {"titanic", "bike", "bank"} <= {line.split()[0] for line in out.splitlines()}


def test_table_on_stdin(monkeypatch, capsys):
    import io

    monkeypatch.setattr("sys.stdin", io.TextIOWrapper(io.BytesIO(_csv().encode())))
    assert main(["analyze", "-", "--top", "2"]) == 0
    assert capsys.readouterr().out.startswith("stdin.csv: 200 rows, 4 columns")


def test_empty_stdin_exits_1(monkeypatch, capsys):
    import io

    monkeypatch.setattr("sys.stdin", io.TextIOWrapper(io.BytesIO(b"")))
    assert main(["analyze", "-"]) == 1
    assert "empty" in capsys.readouterr().err


@pytest.mark.parametrize("option", ["--json", "--html"])
def test_unwritable_output_is_refused_before_the_analysis(
    table, tmp_path, capsys, monkeypatch, option
):
    def no_analysis(*args, **kwargs):
        raise AssertionError("analysis ran before the output path was checked")

    monkeypatch.setattr("visift.cli.analyze", no_analysis)
    for path, reason in (
        (tmp_path / "missing" / "out.file", "does not exist"),
        (tmp_path, "is a folder"),
    ):
        assert main(["analyze", str(table), option, str(path)]) == 2
        err = capsys.readouterr().err
        assert f"can't write {option}" in err and reason in err
        assert "Traceback" not in err


def test_a_failed_write_is_reported_without_a_traceback(
    table, tmp_path, capsys, monkeypatch
):
    def full_disk(*args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr("visift.cli.write_report", full_disk)
    assert main(["analyze", str(table), "--html", str(tmp_path / "r.html")]) == 2
    err = capsys.readouterr().err
    assert "could not write" in err and "No space left on device" in err


class _ClosedPipe:
    """A stdout whose reader has gone away, as with `visift ... | head`."""

    def write(self, text):
        raise BrokenPipeError(32, "Broken pipe")

    def flush(self):
        pass


@pytest.mark.parametrize("json_option", ["file", "-"])
def test_a_closed_stdout_still_writes_the_files(
    table, tmp_path, monkeypatch, capsys, json_option
):
    html = tmp_path / "r.html"
    json_path = tmp_path / "r.json"
    json_arg = str(json_path) if json_option == "file" else "-"
    monkeypatch.setattr(sys, "stdout", _ClosedPipe())
    code = main(["analyze", str(table), "--html", str(html), "--json", json_arg])
    assert code == 0
    assert html.stat().st_size > 0
    if json_option == "file":
        assert json.loads(json_path.read_text())["recommendations"]
    assert "Traceback" not in capsys.readouterr().err


def test_piping_into_a_reader_that_stops_early_prints_no_traceback(table, tmp_path):
    html = tmp_path / "r.html"
    process = subprocess.Popen(
        [sys.executable, "-m", "visift", "analyze", str(table), "--html", str(html)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert process.stdout is not None and process.stderr is not None
    process.stdout.close()  # the reader leaves before Visift prints anything
    err = process.stderr.read().decode()
    assert process.wait(timeout=300) == 0, err
    assert "Traceback" not in err and "Exception ignored" not in err
    assert html.stat().st_size > 0
