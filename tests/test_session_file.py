"""Saved analyses (.visift): exact round trips, strict validation, clear errors."""

import copy
import datetime as dt
import decimal
import gzip
import io
import json
import random
import time
import tracemalloc

import numpy as np
import pandas as pd
import pytest

from visift import session_file
from visift.datasets import load_sample
from visift.io import MAX_COLUMNS, MAX_ROWS, UploadError, load_table
from visift.pipeline import analyze
from visift.session_file import (
    CannotSave,
    check_saveable,
    dumps_session,
    loads_session,
    pin_key,
)

SETTINGS = {
    "target": "churned",
    "type_overrides": {"zip": "categorical"},
    "filters": {
        "chart_types": ["bar", "box"],
        "minimum_score": 20,
        "max_recommendations": 7,
        "show_all_distributions": True,
    },
}
PINS = [
    {
        "kind": "recommendation",
        "chart": "bar",
        "x": "region",
        "y": "churned",
        "aggregation": "mean",
        "group": None,
        "title": "Churned rate by Region",
    },
    {
        "kind": "distribution",
        "chart": "histogram",
        "x": "spend",
        "y": None,
        "aggregation": None,
        "group": None,
        "title": "Spend Distribution",
    },
]


def _save(df, **overrides):
    arguments = {
        "source_name": "data.csv",
        "source_kind": "upload",
        "rows_in_file": len(df),
        "columns_in_file": df.shape[1],
        "notices": ["Read “spend” as numbers (written like $1,200.50)."],
        "target": SETTINGS["target"],
        "type_overrides": SETTINGS["type_overrides"],
        "filters": SETTINGS["filters"],
        "pins": PINS,
        "saved_at": "2026-12-15T07:00:00Z",
    }
    arguments.update(overrides)
    return dumps_session(df, **arguments)


def _assert_same_frame(before, after):
    pd.testing.assert_frame_equal(before, after, check_exact=True)
    assert [str(t) for t in before.dtypes] == [str(t) for t in after.dtypes]

    for column in before.columns:
        if before[column].dtype == object:
            # assert_frame_equal treats 1 == 1.0 == True; the file must not.
            assert [type(v) for v in before[column]] == [
                type(v) for v in after[column]
            ], column


def _round_trip(df):
    saved = loads_session(_save(df))
    _assert_same_frame(df, saved["df"])
    return saved


# --------------------------------------------------
# Round trips
# --------------------------------------------------


def _excel_bytes():
    pytest.importorskip("openpyxl")
    buffer = io.BytesIO()
    pd.DataFrame(
        {
            "mixed": [1, "a", 2.5, None],
            "when": pd.to_datetime(["2024-01-01", None, "2024-01-03", "2024-01-04"]),
            "flag": [True, False, None, True],
        }
    ).to_excel(buffer, index=False)
    return buffer.getvalue()


def _parquet_bytes():
    pyarrow = pytest.importorskip("pyarrow")
    buffer = io.BytesIO()
    frame = pd.DataFrame(
        {
            "tz": pd.date_range("2024-01-01", periods=4, tz="Europe/Paris"),
            "cat": pd.Categorical(["a", "b", "a", None]),
            "nullable_int": pd.array([1, None, 3, 4], dtype="Int64"),
            "float": [1.0, np.inf, -np.inf, np.nan],
            "duration": pd.to_timedelta([1, 2, 3, None], unit="h"),
            "nullable_bool": pd.array([True, None, False, True], dtype="boolean"),
        }
    )
    if pyarrow.__version__.startswith("7."):
        # The oldest PyArrow that Streamlit accepts can't write durations to a
        # Parquet file. test_numpy_and_nullable_dtypes_round_trip has them too.
        frame = frame.drop(columns="duration")
    frame.to_parquet(buffer)
    return buffer.getvalue()


UPLOADS = {
    "ids_and_missing.csv": lambda: (
        b"id,count,ratio,answer,when,note\n"
        b"001,1,1.5,yes,2024-01-02,x\n"
        b"002,2,,no,2024-02-03,\n"
        b"003,3,inf,N/A,,z\n"
    ),
    "currency.csv": lambda: (
        b'amount,name\n"$1,200.50",a\n"$300.00",b\n,c\n"-$45.10",d\n'
    ),
    "decimal_comma.csv": lambda: b"betrag;name\n1.234,50;a\n-12,00;b\n;c\n7,25;d\n",
    "mixed.json": lambda: json.dumps(
        [
            {"a": 1, "b": "x", "nested": {"k": 1}, "tags": ["p", 2]},
            {"a": "two", "b": None, "nested": {"k": None}, "tags": []},
            {"a": 3.5, "b": True},
        ]
    ).encode(),
    "mixed.xlsx": _excel_bytes,
    "typed.parquet": _parquet_bytes,
}


@pytest.mark.parametrize("name", list(UPLOADS))
def test_every_loader_output_round_trips_exactly(name):
    table = load_table(UPLOADS[name](), name)
    _round_trip(table["df"])


def test_numpy_and_nullable_dtypes_round_trip():
    df = pd.DataFrame(
        {
            "int8": np.array(range(5), dtype="int8"),
            "uint64": np.array([0, 1, 2**64 - 1, 3, 4], dtype="uint64"),
            "float32": np.array([1.1, np.nan, np.inf, -0.0, 3], dtype="float32"),
            "Float64": pd.array([1.5, None, 3.0, 2, 1], dtype="Float64"),
            "boolean": pd.array([True, None, False, True, False], dtype="boolean"),
            "string": pd.array(["a", None, "c", "d", "e"], dtype="string"),
            "ns": pd.to_datetime(
                [
                    "2024-01-01 00:00:00.000000001",
                    None,
                    "1970-01-01",
                    "2262-01-01",
                    "1677-09-22",
                ],
                format="ISO8601",
            ).as_unit("ns"),
            "timedelta": pd.to_timedelta([1, None, 3, 4, 5], unit="D"),
            "ordered": pd.Categorical(
                ["lo", "hi", None, "lo", "mid"],
                categories=["lo", "mid", "hi"],
                ordered=True,
            ),
            "int_categories": pd.Categorical([1, 2, None, 1, 2]),
            "fixed_offset": pd.Series(
                pd.date_range(
                    "2024-01-01", periods=5, tz=dt.timezone(dt.timedelta(hours=-5))
                )
            ),
            "bool": [True, False, True, True, False],
        }
    )
    _round_trip(df)


def test_mixed_values_and_every_kind_of_missing_stay_distinct():
    df = pd.DataFrame(
        {
            "mixed": pd.Series(
                [
                    1,
                    1.0,
                    "1",
                    True,
                    None,
                    np.nan,
                    pd.NA,
                    pd.NaT,
                    pd.Timestamp("2024-01-01 10:00", tz="UTC"),
                    dt.date(2024, 1, 2),
                    dt.time(3, 4, 5),
                    dt.timedelta(hours=2),
                    decimal.Decimal("1.10"),
                    [1, "a", [2]],
                    {"k": 1, 2: "b"},
                    np.int64(7),
                    np.float32(1.5),
                    float("-inf"),
                    pd.Timedelta("1h"),
                    dt.datetime(2024, 1, 1, tzinfo=dt.timezone(dt.timedelta(hours=2))),
                ],
                dtype=object,
            )
        }
    )
    after = _round_trip(df)["df"]["mixed"].tolist()
    assert after[4] is None and after[6] is pd.NA and after[7] is pd.NaT
    assert isinstance(after[5], float) and np.isnan(after[5])


def test_settings_pins_source_and_notices_come_back():
    df = pd.DataFrame({"region": ["N", "S"], "churned": [0, 1]})
    saved = loads_session(_save(df, rows_in_file=250_000, columns_in_file=60))

    assert saved["settings"] == SETTINGS
    assert saved["pins"] == PINS
    assert saved["source"] == {
        "name": "data.csv",
        "kind": "upload",
        "rows_in_file": 250_000,
        "columns_in_file": 60,
    }
    assert saved["notices"] == ["Read “spend” as numbers (written like $1,200.50)."]
    assert saved["saved_at"] == "2026-12-15T07:00:00Z"


def test_files_are_deterministic_and_hold_no_scores():
    df = pd.DataFrame({"region": ["N", "S"], "churned": [0, 1]})
    assert _save(df) == _save(df)

    document = json.loads(gzip.decompress(_save(df)))
    assert "score" not in json.dumps(document["pins"])
    assert set(document) == {
        "format",
        "format_version",
        "saved_with",
        "saved_at",
        "source",
        "load_notices",
        "data",
        "settings",
        "pins",
    }


def test_sampled_upload_keeps_the_size_of_the_original_file():
    rows = session_file.MAX_ROWS + 50
    csv = "x,y\n" + "".join(f"{i},{i % 7}\n" for i in range(rows))
    table = load_table(csv.encode(), "big.csv")

    assert len(table["df"]) == session_file.MAX_ROWS
    assert table["rows_in_file"] == rows

    saved = loads_session(_save(table["df"], rows_in_file=table["rows_in_file"]))
    assert saved["source"]["rows_in_file"] == rows
    _assert_same_frame(table["df"], saved["df"])


@pytest.mark.parametrize(
    ("sample", "target"), [("titanic", "survived"), ("penguins", "species")]
)
def test_reopened_data_gives_the_same_analysis(sample, target):
    df = load_sample(sample)
    restored = loads_session(_save(df))["df"]

    def summary(result):
        return (
            [(pin_key(r), r["score"]) for r in result["recommendations"]],
            [(p["x"], p["y"], p["group"]) for p in result["paradoxes"]],
            [pin_key(d) for d in result["distributions"]],
        )

    assert summary(analyze(restored, target)) == summary(analyze(df, target))


def test_currency_upload_gives_the_same_analysis_after_reopening():
    rows = "\n".join(
        f'"${100 + 7 * i:,}.{i % 100:02d}",{"NSEW"[i % 4]},{int(i % 5 == 0)}'
        for i in range(200)
    )
    table = load_table(f"spend,region,churned\n{rows}\n".encode(), "money.csv")
    assert table["df"]["spend"].dtype == "float64"

    restored = loads_session(_save(table["df"]))["df"]
    before = analyze(table["df"], "churned")["recommendations"]
    after = analyze(restored, "churned")["recommendations"]
    assert [(pin_key(r), r["score"]) for r in after] == [
        (pin_key(r), r["score"]) for r in before
    ]


def test_pin_key_matches_the_chart_identity_fields():
    pin = {"chart": "bar", "x": "a", "y": "b", "aggregation": "mean", "group": None}
    assert pin_key(pin) == "bar|a|b|mean|"


# --------------------------------------------------
# What can't be saved
# --------------------------------------------------


def test_unsupported_columns_are_refused_by_name():
    df = pd.DataFrame(
        {"ok": [1, 2], "period": pd.period_range("2024-01", periods=2, freq="M")}
    )

    with pytest.raises(CannotSave, match="period"):
        check_saveable(df)
    with pytest.raises(CannotSave, match="period"):
        _save(df)


def test_unsupported_object_values_are_refused_by_name():
    df = pd.DataFrame({"blob": pd.Series([b"raw", b"bytes"], dtype=object)})

    with pytest.raises(CannotSave, match="blob"):
        check_saveable(df)


def test_only_default_row_index():
    with pytest.raises(ValueError, match="index"):
        _save(pd.DataFrame({"x": [1, 2]}, index=[5, 9]))


def test_a_file_too_large_to_reopen_is_not_written(monkeypatch):
    monkeypatch.setattr(session_file, "MAX_FILE_BYTES", 100)
    df = pd.DataFrame({"x": np.arange(5_000)})

    with pytest.raises(CannotSave, match="larger than"):
        _save(df)


def test_text_that_looks_like_the_file_format_comes_back():
    # The columns are written into the rest of the document, which can hold any text.
    text = 'a "columns": [] b'
    df = pd.DataFrame({text: ["x", text], "n": [1, 2]})
    data = _save(df, source_name=text, notices=[text])

    written = gzip.decompress(data).decode()
    assert written == json.dumps(json.loads(written), ensure_ascii=False)
    saved = loads_session(data)
    assert (saved["source"]["name"], saved["notices"]) == (text, [text])
    _assert_same_frame(df, saved["df"])


@pytest.mark.parametrize("kind", ["numbers", "long text"])
def test_a_large_table_is_not_held_in_memory_as_text(kind):
    if kind == "numbers":
        values = np.random.default_rng(0).normal(size=(20_000, 30)).round(4)
        df = pd.DataFrame(values).add_prefix("c")
    else:
        df = pd.DataFrame({"c": [f"{i:05d}" * 40 for i in range(100_000)]})
    size = len(gzip.decompress(_save(df)))

    tracemalloc.start()
    try:
        _save(df)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    # As Python objects and as text, the whole table takes several times this.
    assert peak < size


@pytest.mark.parametrize("rows", [1, 4, 5, 6])
def test_writing_in_pieces_gives_the_same_file(rows, monkeypatch):
    df = pd.DataFrame(
        {
            "number": [1.5, None, float("inf"), 0.1, -2.0],
            "whole": pd.array([1, None, 3, 4, 5], dtype="Int64"),
            "text": ["a", None, "é, [", "", "a"],
            "category": pd.Categorical(["x", "y", None, "x", "y"], ["y", "x", "z"]),
            "date": pd.date_range("2024-01-01", periods=5, tz="Europe/Paris"),
            "mixed": pd.Series([1, "1", None, pd.NaT, True], dtype=object),
            "flag": [True, False, True, True, False],
        }
    )
    assert len(df) < session_file.ROWS_PER_PIECE
    whole = _save(df)
    monkeypatch.setattr(session_file, "ROWS_PER_PIECE", rows)
    assert _save(df) == whole
    _assert_same_frame(df, loads_session(whole)["df"])


# --------------------------------------------------
# What can't be reopened
# --------------------------------------------------


def _document():
    df = pd.DataFrame(
        {
            "region": ["N", "S", "E"],
            "level": pd.Categorical(["lo", "hi", "lo"]),
            "mixed": pd.Series([1, "a", None], dtype=object),
        }
    )
    return json.loads(gzip.decompress(_save(df)))


def _pack(document):
    return gzip.compress(json.dumps(document).encode())


def _edit(change):
    document = _document()
    change(document)
    return _pack(document)


def _set(path, value):
    def change(document):
        node = document
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value

    return change


INVALID = {
    "a CSV file": (b"a,b\n1,2\n", "isn't a Visift saved analysis"),
    "gzip of text": (gzip.compress(b"hello"), "damaged or incomplete"),
    "JSON with NaN": (gzip.compress(b'{"format": NaN}'), "damaged or incomplete"),
    "another JSON format": (
        _pack({"format": "other"}),
        "isn't a Visift saved analysis",
    ),
    "cut short": (_pack(_document())[:-40], "damaged or incomplete"),
    "trailing bytes": (_pack(_document()) + b"junk", "damaged or incomplete"),
    "newer version": (_edit(_set(["format_version"], 2)), "newer version of Visift"),
    "older version": (_edit(_set(["format_version"], 0)), "format 0 isn't supported"),
    "no data": (_edit(lambda d: d.pop("data")), "damaged or incomplete"),
    "row count": (_edit(_set(["data", "rows"], 4)), "damaged or incomplete"),
    "duplicate column": (
        _edit(lambda d: d["data"]["columns"].append(d["data"]["columns"][0])),
        "damaged or incomplete",
    ),
    "unknown column kind": (
        _edit(_set(["data", "columns", 0, "type", "kind"], "pickle")),
        "damaged or incomplete",
    ),
    "category code out of range": (
        _edit(_set(["data", "columns", 1, "values"], [0, 1, 9])),
        "damaged or incomplete",
    ),
    "unknown value tag": (
        _edit(_set(["data", "columns", 2, "values"], [1, {"$": "exec"}, None])),
        "damaged or incomplete",
    ),
    "text in a number column": (
        _edit(
            lambda d: d["data"]["columns"].append(
                {
                    "name": "n",
                    "type": {"kind": "int", "dtype": "int64"},
                    "values": [1, "2", 3],
                }
            )
        ),
        "damaged or incomplete",
    ),
    "unknown pin kind": (
        _edit(_set(["pins", 0, "kind"], "macro")),
        "damaged or incomplete",
    ),
    "filters not a dict": (
        _edit(_set(["settings", "filters"], ["bar"])),
        "damaged or incomplete",
    ),
    "rows_in_file below rows": (
        _edit(_set(["source", "rows_in_file"], 1)),
        "damaged or incomplete",
    ),
    # Values that aren't hashable where a name is expected.
    "time unit not text": (
        _edit(_set(["data", "columns", 0, "type"], {"kind": "datetime", "unit": {}})),
        "damaged or incomplete",
    ),
    "dtype not text": (
        _edit(_set(["data", "columns", 0, "type"], {"kind": "int", "dtype": ["x"]})),
        "damaged or incomplete",
    ),
    "unknown time zone in a value": (
        _edit(
            _set(
                ["data", "columns", 2, "values"],
                [1, {"$": "timestamp", "ns": 0, "unit": "ns", "tz": "Mars/Base"}, None],
            )
        ),
        "damaged or incomplete",
    ),
    "numpy value without a dtype": (
        _edit(_set(["data", "columns", 2, "values"], [1, {"$": "np", "v": 1}, None])),
        "damaged or incomplete",
    ),
    "numpy value of another dtype": (
        _edit(
            _set(
                ["data", "columns", 2, "values"],
                [1, {"$": "np", "dtype": "object", "v": 1}, None],
            )
        ),
        "damaged or incomplete",
    ),
    "a 5,000-digit number": (
        gzip.compress(json.dumps(_document()).replace('"a"', "9" * 5_000).encode()),
        "damaged or incomplete",
    ),
}


def _read(data):
    """What is read from a file, or why it is refused."""

    try:
        return loads_session(data)
    except UploadError as error:
        return error.message, error.hint, error.detail


def _assert_read_as_if_parsed_whole(data):
    """Decoding columns early changes neither what is read nor why it is refused."""

    result = _read(data)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(session_file, "_parse_by_column", lambda data: None)
        expected = _read(data)

    if isinstance(result, dict) and isinstance(expected, dict):
        _assert_same_frame(expected.pop("df"), result.pop("df"))
    assert result == expected


@pytest.mark.parametrize("case", list(INVALID))
def test_bad_files_are_refused_with_a_reason_and_a_next_step(case):
    data, message = INVALID[case]

    with pytest.raises(UploadError) as caught:
        loads_session(data)

    assert message in caught.value.message
    assert caught.value.hint
    _assert_read_as_if_parsed_whole(data)


TEXTS = [
    ["data", "columns", 0, "name"],
    ["data", "columns", 0, "values", 1],
    ["data", "columns", 1, "type", "categories", "values", 0],
    ["data", "columns", 2, "values", 1],
    ["load_notices", 0],
    ["pins", 0, "title"],
    ["pins", 0, "x"],
    ["saved_at"],
    ["saved_with", "visift"],
    ["settings", "filters", "chart_types"],
    ["settings", "target"],
    ["settings", "type_overrides"],
    ["source", "name"],
]


@pytest.mark.parametrize("path", TEXTS, ids=lambda path: ".".join(map(str, path)))
@pytest.mark.parametrize("storage", ["python", "pyarrow"])
def test_half_of_an_emoji_in_any_text_is_refused(path, storage):
    def file(text):
        value = {"chart_types": [text], "type_overrides": {text: text}}
        document = _document()
        document["data"]["columns"][0]["type"]["storage"] = storage
        _set(path, value.get(path[-1], text))(document)
        return _pack(document)

    message, _, detail = _read(file("cut off \ud83d"))
    assert "damaged or incomplete" in message
    assert detail.isascii()  # so it can be shown
    _assert_read_as_if_parsed_whole(file("cut off \ud83d"))
    assert isinstance(_read(file("whole 😀")), dict)


def test_half_of_an_emoji_in_the_name_of_an_unknown_setting_is_refused():
    # Such names are listed when the file is opened.
    file = _edit(_set(["settings", "filters", "\ud83d"], 1))
    assert "damaged or incomplete" in _read(file)[0]


def test_newer_version_says_to_update():
    with pytest.raises(UploadError) as caught:
        loads_session(_edit(_set(["format_version"], 2)))

    assert caught.value.hint == "Update Visift, then reopen the file."


def test_damaged_files_say_where(monkeypatch):
    with pytest.raises(UploadError) as caught:
        loads_session(_edit(_set(["data", "columns", 1, "values"], [0, 1, 9])))

    assert "data.columns[1]" in caught.value.detail


def test_oversized_files_are_refused_before_unpacking(monkeypatch):
    data = _pack(_document())
    monkeypatch.setattr(session_file, "MAX_FILE_BYTES", 100)

    with pytest.raises(UploadError, match="larger than"):
        loads_session(data)


def test_a_small_file_that_unpacks_huge_is_stopped(monkeypatch):
    monkeypatch.setattr(session_file, "MAX_JSON_BYTES", 10_000)
    bomb = gzip.compress(
        b'{"format": "visift-session", "pad": "' + b" " * 10_000_000 + b'"}'
    )
    assert len(bomb) < 20_000

    with pytest.raises(UploadError, match="too large to reopen"):
        loads_session(bomb)


def test_too_many_rows_are_refused(monkeypatch):
    data = _save(pd.DataFrame({"x": range(10)}))
    monkeypatch.setattr(session_file, "MAX_ROWS", 5)

    with pytest.raises(UploadError) as caught:
        loads_session(data)

    assert "data.rows" in caught.value.detail


def _bomb(unit, count, tail=b"0"):
    """A tiny gzip file whose JSON holds count copies of unit in a list."""

    return gzip.compress(
        b'{"format": "visift-session", "pad": [' + unit * count + tail + b"]}"
    )


@pytest.mark.parametrize(
    ("unit", "tail"),
    [(b"1.5,", b"0"), (b"{},", b"{}"), (b"[],", b"[]")],
    ids=["numbers", "dicts", "lists"],
)
def test_files_that_would_need_too_much_memory_are_refused_while_unpacking(unit, tail):
    # Real limits: each of these is under 100 KB packed and under the byte
    # limit unpacked, but parsing it would take over 300 MB.
    count = session_file.MAX_PARSE_BYTES // 40
    data = _bomb(unit, count, tail)
    assert len(data) < 100_000
    assert len(unit) * count < session_file.MAX_JSON_BYTES

    with pytest.raises(UploadError, match="too large to reopen") as caught:
        loads_session(data)

    # Stopped part way through the first pass, before anything was kept.
    read = int(
        caught.value.detail.split("after ")[1].split(" bytes")[0].replace(",", "")
    )
    assert "estimated" in caught.value.detail
    assert read < len(unit) * count
    assert "Save analysis only writes files Visift can reopen" in caught.value.hint


def test_the_estimate_follows_the_documented_costs():
    text = b'{"a": [1.5, {}, []]}'
    # 20 bytes; separators ":" "," ","; brackets "{" "[" "{" "[" (closing
    # brackets aren't counted).
    assert session_file._parse_estimate(text) == 2 * 20 + 40 * 3 + 72 * 4


def test_save_refuses_what_reopening_would_refuse(monkeypatch):
    df = pd.DataFrame({"x": range(10), "y": range(10)})
    estimate = session_file._parse_estimate(gzip.decompress(_save(df)))
    monkeypatch.setattr(session_file, "MAX_PARSE_BYTES", estimate - 1)

    with pytest.raises(CannotSave, match="too large to save: reopening it would"):
        _save(df)


@pytest.mark.parametrize(
    "limit", ["MAX_FILE_BYTES", "MAX_JSON_BYTES", "MAX_PARSE_BYTES"]
)
def test_saving_and_reopening_agree_on_exactly_where_a_limit_is(limit, monkeypatch):
    # Save adds the file up piece by piece, reopening while unpacking it.
    df = pd.DataFrame({"n": range(500), "text": ["é, [x]: {y}", "z"] * 250})
    data = _save(df)
    text = gzip.decompress(data)
    size = {
        "MAX_FILE_BYTES": len(data),
        "MAX_JSON_BYTES": len(text),
        "MAX_PARSE_BYTES": session_file._parse_estimate(text),
    }[limit]

    monkeypatch.setattr(session_file, limit, size)
    assert _save(df) == data
    _assert_same_frame(df, loads_session(data)["df"])

    monkeypatch.setattr(session_file, limit, size - 1)
    with pytest.raises(CannotSave, match="would be larger than|too large to save"):
        _save(df)
    with pytest.raises(UploadError, match="is larger than|too large to reopen"):
        loads_session(data)


@pytest.mark.slow
def test_the_largest_table_of_rounded_numbers_fits_and_full_precision_does_not():
    # The documented tradeoff (docs/saved_analysis_memory.md), at real limits:
    # 100,000 x 50 numbers with 4 decimals save and reopen; the same table at
    # full float precision needs more memory to read and isn't written.
    rng = np.random.default_rng(0)
    values = rng.normal(100, 15, size=(MAX_ROWS, MAX_COLUMNS))
    columns = [f"m{i}" for i in range(MAX_COLUMNS)]

    rounded = pd.DataFrame(np.round(values, 4), columns=columns)
    assert loads_session(_save(rounded))["df"].shape == rounded.shape

    with pytest.raises(CannotSave, match="too large to save"):
        _save(pd.DataFrame(values, columns=columns))


def test_deeply_nested_values_are_read_or_refused():
    for depth in (50, 400, 2_000):
        text = json.dumps(_document()).replace(
            '"a"', '{"$": "list", "v": [' * depth + "1" + "]}" * depth
        )
        try:
            loads_session(gzip.compress(text.encode()))
        except UploadError as error:
            assert "damaged or incomplete" in error.message


def test_values_nested_as_deep_as_possible_are_still_read():
    # Decoding while parsing needs a call that the parser alone doesn't. How deep
    # is possible depends on Python: about 490 up to 3.11, thousands from 3.12.
    text = json.dumps(_document())
    for depth in (*range(430, 500), 3_000, 20_000):
        nested = '{"$": "list", "v": [' * depth + "1" + "]}" * depth
        data = gzip.compress(text.replace('"a"', nested).encode())
        _assert_read_as_if_parsed_whole(data)


def test_randomly_damaged_files_are_refused_not_crashed():
    rng = random.Random(89)
    base = _document()
    replacements = [
        None, True, 0, -1, 2**63, 1.5, "", "x", "nan", "Mars/Base", [], [None],
        {}, {"$": "np"}, {"$": "dict", "v": [[{"$": "list", "v": []}, 1]]},
        {"$": "timedelta", "us": 10**20}, {"kind": "category"},
        {"kind": "datetime", "unit": [], "tz": {}},
    ]  # fmt: skip

    def paths(node, path=()):
        if path:
            yield path
        children = (
            node.items() if isinstance(node, dict)
            else enumerate(node) if isinstance(node, list)
            else ()
        )  # fmt: skip
        for key, child in children:
            yield from paths(child, (*path, key))

    every_path = list(paths(base))
    for _ in range(400):
        document = copy.deepcopy(base)
        path = rng.choice(every_path)
        _set(list(path), copy.deepcopy(rng.choice(replacements)))(document)
        try:
            loads_session(_pack(document))
        except UploadError:
            pass
        _assert_read_as_if_parsed_whole(_pack(document))


def test_a_file_damaged_anywhere_is_refused_for_the_same_reason():
    rng = random.Random(100)
    document = _document()
    document["data"]["columns"][0]["values"] = ["“N”", "😀 é", "\\é"]
    text = json.dumps(document, ensure_ascii=False).encode()
    ascii_text = json.dumps(document).encode()
    inserted = [*' ",:[]{}0\\', "é", "“", "😀", "\\u00e9", "\\u0041", "NaN"]

    for _ in range(250):
        for whole in (text, ascii_text):
            start, end = sorted(rng.choices(range(len(whole)), k=2))
            for damaged in (
                whole[:start],
                whole[:start] + whole[start + 1 :],
                whole[:start] + rng.choice(inserted).encode() + whole[start:],
                whole[:start] + whole[end:],
                whole[:start] + bytes([rng.randrange(256)]) + whole[start + 1 :],
            ):
                _assert_read_as_if_parsed_whole(gzip.compress(damaged, 1))


def test_settings_this_version_does_not_know_are_reported():
    document = _document()
    document["notes"] = "x"
    document["settings"]["filters"]["palette"] = "dark"
    document["pins"][0]["note"] = "keep"

    assert loads_session(_pack(document))["ignored"] == [
        "notes",
        "settings.filters.palette",
        "pins[0].note",
    ]
    assert loads_session(_pack(_document()))["ignored"] == []


# --------------------------------------------------
# Columns are decoded while the rest of the file is still being parsed
# --------------------------------------------------


def _peak_while_reading(data):
    tracemalloc.start()
    try:
        _read(data)
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize("damaged", [False, True])
@pytest.mark.parametrize(
    "kind", ["numbers", "short text", "one emoji", "long text with emoji"]
)
def test_reading_does_not_hold_every_value_as_a_python_object(kind, damaged):
    values = np.random.default_rng(0).normal(size=(20_000, 30)).round(4)
    df = pd.DataFrame(values).add_prefix("c")
    if kind != "numbers":
        df = df.astype("string").astype(pd.StringDtype("pyarrow"))
    if kind == "long text with emoji":
        df = "😀" + "Lovely flat, " * 50 + df[["c0"]]
    text = gzip.decompress(_save(df, notices=["😀"] if kind == "one emoji" else []))
    if damaged:  # after the table
        text = text[:-1] + b",}"
    data = gzip.compress(text, 1)
    assert isinstance(_read(data), tuple) == damaged  # a tuple is why it is refused

    # The file is in memory twice for a moment: as bytes and as text. With every
    # value as an object as well, it would be over 4 times its size. As text with
    # an emoji in it, it would be 4 times its size already. That is needed only to
    # say where a damaged file goes wrong.
    most = {"one emoji": 7, "long text with emoji": 9}.get(kind, 3) if damaged else 3
    assert _peak_while_reading(data) < most * len(text)


@pytest.mark.parametrize(
    ("text", "as_bytes"),
    [
        ('["“", "”€", "é“é", "ÿĀ", "\U0001f600", "\U0010ffff\uffff\u2028", "“\\"“"]', True),
        ('{"“": "“", "😀": [1, "a“", ["é“"]], "b": {"“": null, "é": "é"}}', True),
        ('{"values": ["é“", 1], "kind": "“"}', True),  # not a column's values
        ('["“\\n\\t\\u0000\\u001f\\u007f“", "\\/“"]', True),
        ('["“\\\\", "“ \\\\ “", "\\\\“", "\\\\u201c“", "\\\\\\\\u201c“"]', True),
        # Characters written as escapes, among others that aren't.
        ('["\\u201c“\\u201d", "\\ud83d😀\\ude00", "\\ud83d“"]', False),
        ('["\\u00e9“"]', False),
        ('["\\\\\\u201c“"]', False),
        # Not JSON.
        ('["\\“"]', True),
        ('["\\u12“4"]', False),
        ('["a"“]', True),
        ('["“", 1“]', True),
        ('["“\x01"]', True),
    ],
)  # fmt: skip
def test_a_file_parsed_as_its_bytes_holds_the_same(text, as_bytes):
    text = f'{{"é": {text}, "a": 1}}'
    try:
        expected = json.loads(text)
    except ValueError:
        expected = None  # it has to be read as it is, to say what is wrong with it

    # The 64 KB that are read at a time end between and inside characters.
    padding = " " * ((1 << 16) - 14)
    for spaces in (padding[i:] for i in range(8)):
        file = gzip.compress((spaces + text).encode())
        assert session_file._read_text(file)[1] is as_bytes
        assert session_file._parse_by_column(file) == expected


@pytest.mark.parametrize("word", ["ascii", "é", "你好"])
def test_text_that_is_no_smaller_as_bytes_is_parsed_as_text(word):
    text = json.dumps([word * 100], ensure_ascii=False)
    assert session_file._read_text(gzip.compress(text.encode())) == (text, False)


def test_texts_read_as_their_bytes_come_back_in_every_kind_of_column():
    texts = [
        "Zürich", None, "😀 “quoted” \"double\"", "", "a\\u201cb", "a\\nb\n\t\0",
        "\x7f\x80\xff", "ascii", "é" * 100, "\U0010ffff", "Ã©", "ï»¿“",
    ]  # fmt: skip
    df = pd.DataFrame(
        {
            "é“": pd.Series(texts, dtype=pd.StringDtype("pyarrow")),
            "python": pd.Series(texts, dtype=pd.StringDtype("python")),
            "object": pd.Series(texts, dtype=object),
            "mixed": pd.Series([1, 2.5, "“", *["é", None, True] * 3], dtype=object),
            "lists": pd.Series([["é", {"“": "“"}], ("😀",)] * 6, dtype=object),
            "category": pd.Categorical([text or "“" for text in texts]),
            "number": range(12),
        }
    )
    data = _save(df, notices=["😀" * 1_000, "é"], target="é“")
    assert session_file._read_text(data)[1]
    _assert_same_frame(df, loads_session(data)["df"])
    assert loads_session(data)["notices"] == ["😀" * 1_000, "é"]
    assert loads_session(data)["settings"]["target"] == "é“"
    _assert_read_as_if_parsed_whole(data)


def test_a_run_of_backslashes_does_not_slow_reading_down():
    text = json.dumps(["\\" * 200_000, "“"], ensure_ascii=False)
    file = gzip.compress(text.encode())
    start = time.perf_counter()
    assert session_file._read_text(file)[1]
    assert time.perf_counter() - start < 5  # a search from each of them takes minutes


def _decoded_early(data):
    """For each column, whether it was decoded while the file was parsed."""

    document = session_file._parse_by_column(data)
    return {
        column["name"]: isinstance(column["values"], pd.Series)
        for column in document["data"]["columns"]
    }


def test_columns_that_decoding_copies_wait_until_the_text_of_the_file_is_freed():
    # Together with the file's text, they would be in memory three times.
    text = pd.StringDtype("pyarrow")
    df = pd.DataFrame(
        {
            "number": [1, 2, 3],
            "short text": pd.Series(["é" * 50, None, ""], dtype=text),
            "long text": pd.Series(["é" * 200, None, ""], dtype=text),
            "category": pd.Categorical(pd.Series(["a", "b", "a"], dtype=text)),
            "long category": pd.Categorical(
                pd.Series(["a" * 200, "b"], dtype=text)[[0, 1, 0]]
            ),
            "dates": pd.Series([dt.date(2024, 1, 1), None, 1.5], dtype=object),
            "lists": pd.Series([[1, 2], None, 1.5], dtype=object),
        }
    )
    assert _decoded_early(_save(df)) == {
        "number": True,
        "short text": True,
        "long text": False,
        "category": True,
        "long category": False,
        "dates": True,
        "lists": False,
    }
    _round_trip(df)


def test_only_what_fits_in_a_table_is_decoded_while_parsing(monkeypatch):
    # A file that somebody made can hold any number of things that look like columns.
    decoded = []
    decode = session_file._decode_column

    def count(column_type, values, rows, where):
        decoded.append(rows)
        return decode(column_type, values, rows, where)

    monkeypatch.setattr(session_file, "_decode_column", count)
    monkeypatch.setattr(session_file, "MAX_ROWS", 5)
    columns = [
        {"name": "x", "type": {"kind": "bool"}, "values": [True] * rows}
        for rows in (6, 5) * MAX_COLUMNS
    ]
    session_file._parse_by_column(_pack({"data": {"columns": columns}}))
    assert set(decoded) == {5} and len(decoded) <= MAX_COLUMNS


@pytest.mark.parametrize("entry", ["0.5", "{}", "column"])
def test_refusing_far_too_many_columns_takes_no_more_memory_than_parsing(
    entry, monkeypatch
):
    column = '{"name": "x", "type": {"kind": "bool"}, "values": [true]}'
    entries = [column] + [column if entry == "column" else entry] * 100_000
    data = gzip.compress(f'{{"data": {{"columns": [{",".join(entries)}]}}}}'.encode())
    peak = _peak_while_reading(data)

    monkeypatch.setattr(session_file, "_parse_by_column", lambda data: None)
    assert peak < 1.1 * _peak_while_reading(data)


def test_a_damaged_column_is_only_the_reason_if_nothing_is_checked_before_it():
    document = _document()
    for column in document["data"]["columns"]:
        column["type"] = {"kind": "pickle"}
    text = json.dumps(document)
    newer = text.replace('"format_version": 1', '"format_version": 2')

    assert _read(gzip.compress(text.encode()))[2] == "At data.columns[0].type.kind."
    assert "newer version of Visift" in _read(gzip.compress(newer.encode()))[0]
    assert _read(gzip.compress(text[:-1].encode()))[2].startswith("JSON: Expecting")


@pytest.mark.parametrize(
    "path",
    [
        ["notes"],
        ["source", "notes"],
        ["settings", "notes"],
        ["pins", 0, "notes"],
        ["saved_with", "notes"],
        ["data", "columns", 1, "type", "categories", "name"],
        ["data", "columns", 2, "values", 0],
    ],
)
@pytest.mark.parametrize("version", [1, 2])
def test_what_only_looks_like_a_column_is_left_as_it_is(path, version):
    look_alike = {"name": "x", "type": {"kind": "bool"}, "values": [True]}
    document = _document()
    document["format_version"] = version
    _set(path, look_alike)(document)
    _assert_read_as_if_parsed_whole(_pack(document))
