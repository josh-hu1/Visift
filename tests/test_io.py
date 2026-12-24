"""Upload loading: encodings, delimiters, Excel, messy headers, limits, errors."""

import datetime
import decimal
import io
import subprocess
import sys
import tracemalloc
import uuid
import warnings

import numpy as np
import pandas as pd
import pytest

import visift.io
from visift.io import MAX_ROWS, UploadError, excel_sheet_names, load_table

ROWS = "name,city,score\nAnna,Zürich,3.5\nBjörn,Malmö,4.0\nCécile,Paris,2.5\n"


def _load(text: str, filename: str = "data.csv", encoding: str = "utf-8"):
    return load_table(text.encode(encoding), filename)


def test_utf8():
    table = _load(ROWS)
    assert list(table["df"].columns) == ["name", "city", "score"]
    assert table["df"]["city"].tolist() == ["Zürich", "Malmö", "Paris"]
    assert table["notices"] == []


def test_utf8_with_bom():
    table = load_table(b"\xef\xbb\xbf" + ROWS.encode("utf-8"), "data.csv")
    assert list(table["df"].columns) == ["name", "city", "score"]


def test_cp1252_fallback_with_notice():
    table = _load(ROWS, encoding="cp1252")
    assert table["df"]["name"].tolist() == ["Anna", "Björn", "Cécile"]
    assert any("Windows-1252" in n for n in table["notices"])


# Quoted line breaks, every kind of line end, and characters of 1 to 4 bytes.
AWKWARD = (
    'name,note,amount\r\n"Zürich, CH","two\nlines","$1,200"\n'
    'Malmö,"a\r\nb",$35\rÅre,“quoted” – ok,$7.50\n'
)


@pytest.mark.parametrize("chunk", [1, 3, 1 << 20])
@pytest.mark.parametrize(
    ("encoding", "text", "notice"),
    [
        ("utf-8", AWKWARD + "東京,😀,$1\n", None),
        ("utf-8-sig", AWKWARD + "東京,😀,$1\n", None),
        ("utf-16", AWKWARD + "東京,😀,$1\n", "UTF-16"),
        ("cp1252", AWKWARD, "Windows-1252"),
        # 0x81 has no meaning in Windows-1252.
        ("latin-1", "name,note,amount\nZürich,\x81,$1\nMalmö,b,$2\n", "Latin-1"),
    ],
)
def test_text_is_read_the_same_however_it_is_split(
    encoding, text, notice, chunk, monkeypatch
):
    monkeypatch.setattr(visift.io, "_CHUNK", chunk)
    table = load_table(text.encode(encoding), "data.csv")

    expected = pd.read_csv(io.StringIO(text))
    expected["amount"] = expected["amount"].str.strip("$").str.replace(",", "")
    expected["amount"] = expected["amount"].astype(float)
    pd.testing.assert_frame_equal(table["df"], expected, check_dtype=False)
    assert [n for n in table["notices"] if "read as" in n.lower()] == [
        n for n in table["notices"] if notice and notice in n
    ]
    assert any("Read “amount” as numbers" in n for n in table["notices"])


def test_a_bad_byte_late_in_the_file_still_changes_the_encoding(monkeypatch):
    monkeypatch.setattr(visift.io, "_CHUNK", 16)
    data = b"a,b\n" + b"1,plain\n" * 50 + b"2,caf\xe9\n"
    table = load_table(data, "data.csv")
    assert table["df"]["b"].iloc[-1] == "café"
    assert any("Windows-1252" in n for n in table["notices"])


def test_a_large_text_file_is_not_held_in_memory_as_decoded_copies():
    # Decoding the file whole takes 1 byte per character and io.StringIO
    # another 4, which is what put a 48.5 MB upload over 690 MB.
    rows = 10_000
    text = "note,group\n" + "".join(
        f"{'x' * 400}{i:05d},g{i % 5}\n" for i in range(rows)
    )
    data = text.encode()
    del text

    load_table(data[:5_000], "data.csv")  # imports and caches
    tracemalloc.start()
    try:
        table = load_table(data, "data.csv")
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert len(table["df"]) == rows
    assert peak < 3 * len(data)


def test_long_texts_are_not_all_held_as_python_strings():
    # With an emoji in it, a text takes 4 bytes per character as a Python string.
    # While pandas 3.0 read a 48.5 MB file, its texts took 350 MB.
    rows = 30_000
    text = "".join(f"{'Lovely flat! ' * 48}😀{i},7\n" for i in range(rows))
    data = ("review,flat\n" + text).encode()
    del text

    load_table(data[:5_000], "data.csv")  # imports and caches
    tracemalloc.start()
    try:
        table = load_table(data, "data.csv")
        kept, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert len(table["df"]) == rows
    assert peak - kept < 2 * len(data)


# pandas decides what a column holds in each chunk of rows. With three columns, that is
# four of these blocks. Long texts are read in parts of a block at most.
BLOCK = 16_384
BLOCKS = {
    "text": ["Zürich, 😀"] * BLOCK,
    "words": ["", "two\nlines", " x ", '"q"', "NA", "7", "TRUE", "1e5"] * (BLOCK // 8),
    "blank": [""] * BLOCK,
    "numbers": ["7", "-0"] * (BLOCK // 2),
    "too large": ["9" * 20, "NA"] * (BLOCK // 2),
    "yes or no": ["TRUE", "FALSE"] * (BLOCK // 2),
}


@pytest.fixture
def reads(monkeypatch):
    """Take every text for a long one, and note how pandas is asked to read."""

    monkeypatch.setattr(visift.io, "_HOLDS_STRINGS", True)
    monkeypatch.setattr(visift.io, "_MAX_STRING_BYTES", 0)
    monkeypatch.setattr(visift.io, "_LONG_TEXT_BYTES", 40)
    monkeypatch.setattr(visift.io, "_PART_BYTES", 100 * BLOCK)
    calls = []

    def read_csv(*args, **options):
        calls.append(set(options))
        return pandas_read_csv(*args, **options)

    pandas_read_csv = pd.read_csv
    monkeypatch.setattr(pd, "read_csv", read_csv)
    return calls


@pytest.mark.parametrize(
    "blocks",
    [
        ["text"] * 6,
        ["words", "text", "words", "words", "text"],
        ["text", "blank", "text", "text", "blank"],
        ["text", "numbers", "text", "text", "numbers"],
        ["text", "too large", "text", "text", "too large"],
        ["text", "yes or no", "text", "text", "yes or no"],
    ],
    ids=lambda blocks: blocks[1],
)
def test_long_texts_are_read_as_pandas_reads_the_whole_file(blocks, reads):
    values = [value for block in blocks for value in BLOCKS[block]]
    frame = pd.DataFrame({"a": values, "b": "b", "n": range(len(values))})
    text = frame.to_csv(index=False, header=["a", "a", ""])

    with warnings.catch_warnings(record=True) as expected_warnings:
        warnings.simplefilter("always")
        expected = pd.read_csv(io.StringIO(text, newline=""))
    reads.clear()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        df = visift.io._read_csv(text.encode(), "utf-8")

    pd.testing.assert_frame_equal(df, expected)
    assert list(map(type, df["a"])) == list(map(type, expected["a"]))
    assert [w.category for w in caught] == [w.category for w in expected_warnings]
    assert reads[:3] == [{"nrows"}, {"dtype"}, {"usecols", "chunksize"}]
    if set(blocks) <= {"text", "words"}:
        assert len(reads) == 3  # not read again as a whole


# The first row of a part is one that pandas doesn't check itself.
@pytest.mark.parametrize("row", [2, BLOCK // 2 + 1, BLOCK])
def test_a_row_that_does_not_fit_is_found_among_long_texts(row, reads):
    lines = ["a,b", *["Zürich 😀,2"] * 2 * BLOCK]
    lines[row] += ",3"
    text = "\n".join(lines)

    with pytest.raises(pd.errors.ParserError) as expected:
        pd.read_csv(io.StringIO(text))
    with pytest.raises(pd.errors.ParserError) as error:
        visift.io._read_csv(text.encode(), "utf-8")

    assert str(error.value) == str(expected.value)


def test_a_large_table_is_not_copied_while_it_is_cleaned():
    # Copying it, and regrouping the copy's columns, took 4 times its size, which
    # is what a 42 MB upload added while an analysis was on screen.
    values = np.random.default_rng(0).lognormal(size=(20_000, 20))
    expected = pd.DataFrame(values, columns=[f"c{i}" for i in range(20)])
    data = expected.to_csv(index=False).encode()

    load_table(data[:5_000], "data.csv")  # imports and caches
    tracemalloc.start()
    try:
        table = load_table(data, "data.csv")
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    pd.testing.assert_frame_equal(table["df"], expected)
    assert peak < 2.5 * expected.memory_usage(index=False).sum()


def test_empty_rows_and_columns_are_dropped_and_the_rest_renumbered():
    table = _load("a,b,,c\n1,x,,$5\n,,,\n3,,,$7\n,,,\n4,z,,$1\n")

    pd.testing.assert_frame_equal(
        table["df"],
        pd.DataFrame({"a": [1.0, 3, 4], "b": ["x", None, "z"], "c": [5.0, 7, 1]}),
        check_dtype=False,
    )
    assert table["df"].index.equals(pd.RangeIndex(3))
    assert "Dropped 1 completely empty column(s)." in table["notices"]
    assert "Dropped 2 completely empty row(s)." in table["notices"]


def test_semicolon_with_decimal_commas():
    text = "region;revenue;units\nNorth;1234,5;3\nSouth;99,25;4\nEast;10,0;5\n"
    table = _load(text)
    assert table["df"]["revenue"].tolist() == [1234.5, 99.25, 10.0]
    assert any("semicolon" in n for n in table["notices"])
    assert any("decimal comma" in n for n in table["notices"])


@pytest.mark.parametrize(
    ("separator", "filename", "word"),
    [("\t", "data.tsv", "tab"), ("|", "data.txt", "pipe")],
)
def test_tab_and_pipe(separator, filename, word):
    text = ROWS.replace(",", separator)
    table = _load(text, filename)
    assert list(table["df"].columns) == ["name", "city", "score"]
    assert table["df"]["score"].tolist() == [3.5, 4.0, 2.5]
    assert any(word in n for n in table["notices"])


def _xlsx(sheets: dict[str, pd.DataFrame]) -> bytes:
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name, index=False)
    return buffer.getvalue()


def test_xlsx_single_sheet():
    frame = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    table = load_table(_xlsx({"Data": frame}), "book.xlsx")
    assert table["df"].equals(frame)
    assert table["sheet_names"] == ["Data"] and table["sheet"] == "Data"


def test_xlsx_two_sheets_default_first_and_pick_second():
    first = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    second = pd.DataFrame({"c": [5, 6], "d": [7, 8]})
    data = _xlsx({"One": first, "Two": second})

    default = load_table(data, "book.xlsx")
    assert default["sheet_names"] == ["One", "Two"]
    assert default["sheet"] == "One" and default["df"].equals(first)

    picked = load_table(data, "book.xlsx", sheet="Two")
    assert picked["sheet"] == "Two" and picked["df"].equals(second)


def test_duplicate_and_blank_headers_are_cleaned():
    text = " a ,a,,b,\n1,2,3,4,\n5,6,7,8,\n"
    table = _load(text)
    assert list(table["df"].columns) == ["a", "a_2", "column_3", "b"]
    notices = " ".join(table["notices"])
    assert "duplicate" in notices and "empty column" in notices


def test_empty_rows_are_dropped_with_notice():
    table = _load("a,b\n1,2\n,\n3,4\n")
    assert len(table["df"]) == 2
    assert any("empty row" in n for n in table["notices"])


@pytest.mark.parametrize(
    ("data", "filename", "message"),
    [
        (b"", "data.csv", "empty"),
        (b"   \n  ", "data.csv", "empty"),
        (b"a,b,c\n", "data.csv", "no data rows"),
        (b"only\n1\n2\n", "data.csv", "one column"),
        (
            bytes(np.random.default_rng(0).integers(0, 256, 4000, dtype=np.uint8)),
            "x.csv",
            "text table",
        ),
        (
            b"PK\x03\x04 not really a workbook",
            "book.xlsx",
            "Excel file could not be opened",
        ),
        (ROWS.encode("utf-16")[:-1], "data.csv", "damaged or cut off"),
        (ROWS.encode("utf-16")[:-1], "data.json", "damaged or cut off"),
        (b"a,b\n1,2\n", "old.xls", ".xls"),
        (b"a,b\n1,2\n", "image.png", "Unsupported"),
    ],
    ids=[
        "empty",
        "blank",
        "header-only",
        "one-column",
        "random-bytes",
        "bad-xlsx",
        "cut-off-utf-16",
        "cut-off-utf-16-json",
        "xls",
        "png",
    ],
)
def test_friendly_errors(data, filename, message):
    with pytest.raises(UploadError) as raised:
        load_table(data, filename)
    assert message in raised.value.message


def test_more_than_max_rows_is_sampled():
    n = MAX_ROWS + 5_000
    text = "a,b\n" + "\n".join(f"{i},{i % 7}" for i in range(n)) + "\n"
    table = _load(text)
    assert len(table["df"]) == MAX_ROWS
    assert any("random sample" in n for n in table["notices"])
    # Fixed seed: the same rows every time.
    again = _load(text)
    assert table["df"]["a"].equals(again["df"]["a"])


def test_wide_tables_are_loaded_in_full():
    # The app offers a column picker above 50 columns; the loader keeps all.
    header = ",".join(f"c{i}" for i in range(60))
    row = ",".join(str(i) for i in range(60))
    table = _load(f"{header}\n{row}\n{row}\n")
    assert table["df"].shape == (2, 60)


# --------------------------------------------------
# Workbooks whose first sheet is not a table
# --------------------------------------------------

PENGUINS = pd.DataFrame(
    {"species": ["Adelie", "Gentoo", "Chinstrap"], "mass": [3700, 5000, 3700]}
)
COVER = pd.DataFrame({"note": ["Sales export, see next sheet"]})


def test_cover_sheet_is_skipped_with_a_notice():
    table = load_table(_xlsx({"About": COVER, "Penguins": PENGUINS}), "book.xlsx")
    assert table["sheet"] == "Penguins"
    assert table["sheet_names"] == ["About", "Penguins"]
    assert table["df"].equals(PENGUINS)
    assert (
        table["notices"][0] == "Opened sheet “Penguins”; earlier sheets have no table."
    )


def test_empty_first_sheet_is_skipped():
    table = load_table(_xlsx({"Blank": pd.DataFrame(), "Data": PENGUINS}), "book.xlsx")
    assert table["sheet"] == "Data"


def test_requesting_an_unusable_sheet_raises_with_the_sheet_list():
    data = _xlsx({"About": COVER, "Penguins": PENGUINS})
    with pytest.raises(UploadError) as raised:
        load_table(data, "book.xlsx", sheet="About")
    error = raised.value
    assert error.message == "Only one column was found."
    assert "Pick another sheet" in error.hint and "separator" not in error.hint
    assert error.sheet_names == ["About", "Penguins"]


def test_workbook_without_any_table_raises_the_first_sheets_error():
    data = _xlsx({"About": COVER, "Blank": pd.DataFrame()})
    with pytest.raises(UploadError) as raised:
        load_table(data, "book.xlsx")
    assert raised.value.message == "Only one column was found."
    assert raised.value.sheet_names == ["About", "Blank"]


def test_excel_sheet_names_helper():
    assert excel_sheet_names(_xlsx({"A": PENGUINS, "B": COVER})) == ["A", "B"]
    assert excel_sheet_names(b"not a workbook") == []


def test_trailing_empty_column_is_only_reported_as_dropped():
    table = _load("region;revenue;\nNorth;1,5;\nSouth;2,5;\n")
    assert list(table["df"].columns) == ["region", "revenue"]
    notices = " ".join(table["notices"])
    assert "Dropped 1 completely empty column" in notices
    assert "unnamed" not in notices


# --------------------------------------------------
# JSON, JSON Lines and Parquet
# --------------------------------------------------

RECORDS = [
    {"name": "Anna", "score": 3.5, "address": {"city": "Zürich"}},
    {"name": "Björn", "score": 4.0, "address": {"city": "Malmö"}},
    {"name": "Cécile", "score": 2.5, "address": {"city": "Paris"}},
]


def test_json_records_with_nested_fields():
    import json

    table = load_table(json.dumps(RECORDS).encode(), "people.json")
    assert list(table["df"].columns) == ["name", "score", "address.city"]
    assert table["df"]["address.city"].tolist() == ["Zürich", "Malmö", "Paris"]
    assert any("flattened" in n for n in table["notices"])


def test_json_object_holding_one_list():
    import json

    table = load_table(json.dumps({"data": RECORDS, "count": 3}).encode(), "x.json")
    assert len(table["df"]) == 3
    assert any("“data”" in n for n in table["notices"])


@pytest.mark.parametrize("filename", ["people.jsonl", "people.ndjson", "people.json"])
def test_json_lines(filename):
    import json

    text = "\n".join(json.dumps(r) for r in RECORDS) + "\n"
    table = load_table(text.encode(), filename)
    assert table["df"]["score"].tolist() == [3.5, 4.0, 2.5]


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b'[{"a": 1}, {"a": ', "could not be read"),
        (b"[1, 2, 3]", "isn't a list of records"),
        (b'{"a": [1], "b": [2]}', "single list of records"),
        (b'[{"only": 1}, {"only": 2}]', "one column"),
    ],
)
def test_json_errors_are_explained(data, message):
    with pytest.raises(UploadError) as raised:
        load_table(data, "bad.json")
    assert message in raised.value.message


# Issue 107: JSON can hold half of an emoji as an escape, for example where a program
# cut a text to a length. These used to end in "surrogates not allowed".
HALVES = {
    "first half": ({"note": "cut off \ud83d"}, "“note”"),
    "second half": ({"note": "\ude00 cut off"}, "“note”"),
    "halves in the wrong order": ({"note": "\ude00\ud83d"}, "“note”"),
    "half before a whole emoji": ({"note": "\ud83d😀"}, "“note”"),
    "half after a whole emoji": ({"note": "😀\ude00"}, "“note”"),
    "half after a backslash": ({"note": "\\\ud83d"}, "“note”"),
    "field that the others don't have": ({"more": "\ud83d"}, "“more”"),
    "field name": ({"note\ud83d": 1}, "the name of a field"),
    "field name and value": ({"note\ud83d": "\ud83d"}, "the name of a field"),
    "nested value": ({"note": {"text": "\ud83d"}}, "“note”"),
    "nested name": ({"note": {"\ud83d": 1}}, "“note”"),
    "text in a list": ({"note": ["é", "\ud83d"]}, "“note”"),
    "name in a list": ({"note": [{"\ud83d": 1}]}, "“note”"),
}


def _refused(data, filename):
    with pytest.raises(UploadError) as raised:
        load_table(data, filename)
    error = raised.value
    # With half of an emoji in it, the reason couldn't be shown either.
    (error.message + error.hint + error.detail).encode()
    return error


@pytest.mark.parametrize("case", list(HALVES))
def test_json_with_half_of_an_emoji_is_refused(case):
    import json

    fields, place = HALVES[case]
    records = [{"n": i, "note": "é 😀"} for i in range(8)]
    records[2] = {"n": 2, **fields}
    records[6] = {"n": 6, **fields}
    text = json.dumps(records)
    lines = "\n\n".join(json.dumps(record) for record in records)

    for data, filename in (
        (text.encode(), "x.json"),
        (text.replace(r"\ud", r"\uD").encode(), "x.json"),
        (text.encode("utf-16"), "x.json"),
        (json.dumps({"count": 8, "data": records}).encode(), "x.json"),
        (lines.encode(), "x.json"),
        (lines.encode(), "x.jsonl"),
        (lines.encode(), "x.ndjson"),
    ):
        error = _refused(data, filename)
        assert error.message == (
            f"The JSON has damaged text: {place} in record 3 has half of a character."
        )
        assert "try it again" in error.hint
        assert "record 3: " in error.detail and "record 7: " in error.detail


def test_only_the_first_five_halves_are_listed():
    import json

    records = [{"n": i, "note": "\ud83d" if i % 2 else "x"} for i in range(60)]
    detail = _refused(json.dumps(records).encode(), "half.json").detail.splitlines()
    assert detail[0] == r"“note” in record 2: '\ud83d'"
    assert len(detail) == 6 and detail[-1] == "and 25 more"


def test_half_of_an_emoji_matters_only_in_what_is_read():
    import json

    # The name of the list is shown.
    named = _refused(json.dumps({"rows \ud83d": RECORDS}).encode(), "x.json")
    assert "the name of the list of records has half" in named.message

    # What is next to the list isn't read.
    document = {"title": "\ud83d", "\ude00": 1, "data": RECORDS}
    table = load_table(json.dumps(document).encode(), "x.json")
    assert table["df"]["name"].tolist() == ["Anna", "Björn", "Cécile"]


def test_half_of_an_emoji_is_refused_in_a_row_that_is_not_sampled_too():
    rows = [f'{{"a": {i}, "b": "x"}}' for i in range(MAX_ROWS + 1)]
    sample = load_table("\n".join(rows).encode(), "x.jsonl")["df"]["a"]
    (left_out,) = set(range(len(rows))) - set(sample)
    rows[left_out] = rf'{{"a": {left_out}, "b": "\ud83d"}}'
    error = _refused("\n".join(rows).encode(), "x.jsonl")
    assert f"“b” in record {left_out + 1:,} has half" in error.message


# Texts that are close to half of a character, or look like one.
WHOLE = [
    "😀", "👩‍👩‍👧", "🇫🇷", "\U00010000", "\U0010ffff", "\ud7ff", "\ue000", "\ufffd", "\uffff",
    "e\u0301 é", r"\ud83d", r"\\ud83d", r"\\\ude00", r"\ud83d\ude00", "ud83d", "\\😀", "x",
]  # fmt: skip


@pytest.mark.parametrize("ascii_only", [True, False])
@pytest.mark.parametrize("filename", ["x.json", "x.jsonl"])
def test_whole_characters_in_json_are_read_as_they_are(filename, ascii_only):
    import json

    records = [
        {"n": i, "text 😀": text, "a": {r"\ud83d": text}, "tags": [text]}
        for i, text in enumerate(WHOLE)
    ]
    lines = [json.dumps(record, ensure_ascii=ascii_only) for record in records]
    text = "\n".join(lines) if filename == "x.jsonl" else f"[{','.join(lines)}]"
    df = load_table(text.encode(), filename)["df"]
    assert list(df.columns) == ["n", "text 😀", "tags", r"a.\ud83d"]
    assert df["text 😀"].tolist() == WHOLE
    assert df[r"a.\ud83d"].tolist() == WHOLE
    assert [json.loads(tags) for tags in df["tags"]] == [[text] for text in WHOLE]


def test_an_emoji_can_be_written_in_capitals():
    text = r'[{"a": 1, "b": "\uD83D\uDE00"}, {"a": 2, "b": "\uD83d\ude00"}]'
    assert load_table(text.encode(), "x.json")["df"]["b"].tolist() == ["😀", "😀"]


def test_json_with_the_bytes_of_half_an_emoji_is_not_read_as_another_encoding():
    import json

    text = json.dumps(
        [{"a": 1, "city": "Zürich"}, {"a": 2, "city": "\ud83d"}] * 3, ensure_ascii=False
    )
    for data in (
        text.encode("utf-8", "surrogatepass"),
        b"\xef\xbb\xbf" + text.encode("utf-8", "surrogatepass"),
        text.encode("utf-16", "surrogatepass"),
        # Both halves, but each on its own, as some databases write an emoji.
        text.replace("\ud83d", "\ud83d\ude00").encode("utf-8", "surrogatepass"),
    ):
        error = _refused(data, "x.json")
        assert "damaged or cut off" in error.message and "UTF-8" in error.hint

    # Windows-1252 still is.
    table = load_table('[{"a": 1, "city": "Zürich"}]'.encode("cp1252"), "x.json")
    assert table["df"]["city"].tolist() == ["Zürich"]
    assert "Windows-1252" in table["notices"][0]


def test_parquet_round_trip():
    pytest.importorskip("pyarrow")
    frame = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    buffer = io.BytesIO()
    frame.to_parquet(buffer, index=False)
    table = load_table(buffer.getvalue(), "t.parquet")
    assert table["df"].equals(frame)


def test_damaged_parquet_is_explained():
    with pytest.raises(UploadError) as raised:
        load_table(b"not parquet at all", "t.parquet")
    assert "Parquet" in raised.value.message


def _parquet(columns) -> bytes:
    """A Parquet file of {name: values}, without pandas' notes about the types."""

    pa = pytest.importorskip("pyarrow")
    from pyarrow import parquet

    buffer = io.BytesIO()
    parquet.write_table(pa.table(columns), buffer)
    return buffer.getvalue()


# {case: (4 values, their word, start of the full type)}
UNUSABLE = {
    "lists": (lambda pa: pa.array([[1, 2], [3], None, []]), "list", "list<"),
    "lists of texts": (
        lambda pa: pa.array([["a"], ["b", "c"], [], []]),
        "list",
        "list<",
    ),
    "empty lists": (
        lambda pa: pa.array([[], [], [], []], pa.list_(pa.int64())),
        "list",
        "list<",
    ),
    "one list": (lambda pa: pa.array([None, None, None, [1]]), "list", "list<"),
    "large lists": (
        lambda pa: pa.array([[1], [2], [3], [4]], pa.large_list(pa.int64())),
        "list",
        "large_list<",
    ),
    "pairs": (
        lambda pa: pa.array([[1, 2], [3, 4], [5, 6], [7, 8]], pa.list_(pa.int64(), 2)),
        "list",
        "fixed_size_list<",
    ),
    "structs": (
        lambda pa: pa.array([{"street": "a", "no": 1}, {"street": "b"}, None, None]),
        "struct",
        "struct<",
    ),
    "maps": (
        lambda pa: pa.array(
            [[("k", 1)], [("k", 2), ("m", 3)], [], None],
            pa.map_(pa.string(), pa.int64()),
        ),
        "map",
        "map<string, int64",
    ),
    "bytes that are text": (
        lambda pa: pa.array([b"a", b"b", b"a", None]),
        "binary",
        "binary",
    ),
    "other bytes": (
        lambda pa: pa.array([b"\xff\x00", b"\xfe", b"", None]),
        "binary",
        "binary",
    ),
    "large bytes": (
        lambda pa: pa.array([b"a", b"b", b"a", None], pa.large_binary()),
        "binary",
        "large_binary",
    ),
    "bytes of one size": (
        lambda pa: pa.array([b"ab", b"cd", b"ab", None], pa.binary(2)),
        "binary",
        "fixed_size_binary[2]",
    ),
    "categories of bytes": (
        lambda pa: pa.array([b"a", b"b", b"a", None]).dictionary_encode(),
        "binary",
        "dictionary<values=binary",
    ),
    # Types with a name of their own, which older versions of PyArrow don't have.
    "tensors": (
        lambda pa: pa.ExtensionArray.from_storage(
            pa.fixed_shape_tensor(pa.int64(), [2]),
            pa.array([[1, 2], [3, 4], None, [5, 6]], pa.list_(pa.int64(), 2)),
        ),
        "list",
        "extension<arrow.fixed_shape_tensor",
    ),
    "opaque bytes": (
        lambda pa: pa.ExtensionArray.from_storage(
            pa.opaque(pa.binary(), "geometry", "some database"),
            pa.array([b"\xff", b"\x00", None, b""]),
        ),
        "binary",
        "extension<arrow.opaque",
    ),
}


def _usable_parquet_columns():
    """Columns of every other kind, 4 rows each."""

    pa = pytest.importorskip("pyarrow")
    day = datetime.date(2024, 1, 2)
    return {
        "whole": [1, 2, 3, None],
        "decimals": [1.5, None, 2.5, -0.0],
        "text": ["a", "[1, 2]", "Zürich 😀", None],
        "yes": [True, False, None, True],
        "when": [datetime.datetime(2024, 1, 2, 3), None, None, None],
        "day": [day, day, None, day],
        "time": [datetime.time(1, 2), None, None, datetime.time(3)],
        "price": [decimal.Decimal("1.50"), None, decimal.Decimal("2.25"), None],
        "group": pa.array(["x", "y", "x", None]).dictionary_encode(),
    }


@pytest.mark.parametrize(("values", "word", "full"), UNUSABLE.values(), ids=UNUSABLE)
def test_a_parquet_file_with_nested_or_binary_values_is_refused(values, word, full):
    pa = pytest.importorskip("pyarrow")
    try:
        values = values(pa)
    except AttributeError as error:
        pytest.skip(str(error))
    data = _parquet({"team": ["a", "b", "a", "b"], "score": [1, 2, 3, 4], "x": values})

    with pytest.raises(UploadError) as raised:
        load_table(data, "t.parquet")

    error = raised.value
    assert error.message == (
        f"Visift can't use a column of this Parquet file: “x” ({word})."
    )
    assert error.detail.startswith(f"x: {full}")
    assert "Remove or convert" in error.hint


def test_a_mixed_parquet_file_names_each_column_that_cannot_be_used():
    pa = pytest.importorskip("pyarrow")
    usable = _usable_parquet_columns()
    cases = {"photo": "other bytes", "fees": "maps", "tags": "lists", "at": "structs"}
    nested = {name: UNUSABLE[case][0](pa) for name, case in cases.items()}

    with pytest.raises(UploadError) as raised:
        load_table(
            _parquet({"photo": nested["photo"], **usable, **nested}), "t.parquet"
        )

    assert raised.value.message == (
        "Visift can't use some columns of this Parquet file: “photo” (binary), "
        "“fees” (map), “tags” (list) and “at” (struct)."
    )
    lines = raised.value.detail.splitlines()
    assert [line.split(":")[0] for line in lines] == list(nested)

    # The same table without them loads as it always has.
    table = load_table(_parquet(usable), "t.parquet")
    assert table["notices"] == []
    pd.testing.assert_frame_equal(
        table["df"], pd.read_parquet(io.BytesIO(_parquet(usable)))
    )


def test_a_parquet_file_with_many_nested_columns_names_the_first_five():
    lists = [[1], [2], [3]]
    columns = {"a": [1, 2, 3], "b": [4, 5, 6], **{f"v{i}": lists for i in range(8)}}

    with pytest.raises(UploadError) as raised:
        load_table(_parquet(columns), "t.parquet")

    assert raised.value.message.endswith(
        ": “v0” (list), “v1” (list), “v2” (list), “v3” (list), “v4” (list) and 3 more."
    )
    assert len(raised.value.detail.splitlines()) == 8


def test_nested_parquet_columns_that_hold_nothing_are_still_dropped():
    pa = pytest.importorskip("pyarrow")
    rows = 25_000  # more than are looked at together
    empty = {
        "tags": pa.nulls(rows, pa.list_(pa.string())),
        "photo": pa.nulls(rows, pa.binary()),
    }
    table = load_table(
        _parquet({"a": range(rows), "b": range(rows), **empty}), "t.parquet"
    )
    assert list(table["df"].columns) == ["a", "b"]
    assert table["notices"] == ["Dropped 2 completely empty column(s)."]

    # One value in the last row is enough.
    empty["photo"] = pa.array([None] * (rows - 1) + [b"x"], pa.binary())
    with pytest.raises(UploadError, match="“photo” \\(binary\\)"):
        load_table(_parquet({"a": range(rows), "b": range(rows), **empty}), "t.parquet")


def test_intervals_load_from_the_first_parquet_file_that_a_server_reads(tmp_path):
    # They are stored as structs, and PyArrow doesn't know them by name until pandas
    # has read a file, so this needs a process of its own.
    pytest.importorskip("pyarrow")
    values = pd.Series(range(8))
    frame = pd.DataFrame({"n": values, "bin": pd.cut(values, 2)})
    frame["bin"] = frame["bin"].astype(frame["bin"].cat.categories.dtype)
    path = tmp_path / "bins.parquet"
    frame.to_parquet(path)
    # It ends without waiting for PyArrow's threads: one of them can wait forever for
    # Python if that ends right after a file was read.
    read = """if True:
        import os, pathlib, sys
        from visift.io import load_table
        data = pathlib.Path(sys.argv[1]).read_bytes()
        kinds = [load_table(data, "a.parquet")["df"]["bin"].dtype for _ in "ab"]
        print(*kinds, flush=True)
        os._exit(0)
    """
    done = subprocess.run(
        [sys.executable, "-c", read, str(path)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    kind = str(frame["bin"].dtype)
    assert done.stdout.strip() == f"{kind} {kind}", done.stderr


def test_uuids_in_a_parquet_file_become_text():
    pa = pytest.importorskip("pyarrow", minversion="21")
    ids = [uuid.UUID(int=i) for i in (7, 8, 7)]
    values = pa.ExtensionArray.from_storage(
        pa.uuid(), pa.array([*(i.bytes for i in ids), None], pa.binary(16))
    )
    table = load_table(_parquet({"shop": values, "sales": [1, 2, 3, 4]}), "t.parquet")
    assert table["df"]["shop"].tolist()[:3] == [str(i) for i in ids]
    assert table["df"]["shop"].isna().tolist() == [False, False, False, True]
    assert table["notices"] == ["Read “shop” as text: its values are UUIDs."]


def test_the_index_of_a_parquet_file_may_hold_bytes():
    pytest.importorskip("pyarrow")
    frame = pd.DataFrame({"a": [1, 2], "b": [3, 4]}, index=pd.Index([b"x", b"y"]))
    buffer = io.BytesIO()
    frame.to_parquet(buffer)
    table = load_table(buffer.getvalue(), "t.parquet")
    assert table["df"].equals(frame.reset_index(drop=True))


def test_json_lists_inside_records_are_kept_as_text_and_analyzable():
    import json

    from visift.pipeline import analyze

    records = [
        {"id": i, "score": i * 0.5, "group": "abc"[i % 3], "tags": ["x", "y"][: i % 3]}
        for i in range(60)
    ]
    loaded = load_table(json.dumps(records).encode(), "records.json")
    assert loaded["df"]["tags"].iloc[2] == '["x", "y"]'
    assert any("kept as text" in notice for notice in loaded["notices"])
    analyze(loaded["df"])  # used to raise TypeError: unhashable type: 'list'
