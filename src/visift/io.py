"""
Reading user uploads robustly: encodings, delimiters, Excel, messy headers,
size limits.

load_table() never lets a raw pandas, codec or zip error reach the user. Bad
input raises UploadError with a one-line explanation, a hint for what to
try, and the technical detail for a collapsed expander. Anything the loader
had to adapt (encoding fallback, delimiter, renamed or dropped columns, row
sampling) is returned as plain-language notices.
"""

import codecs
import csv
import io
import itertools
import json
import re
import uuid
from collections.abc import Iterator
from typing import Any, TypedDict

import pandas as pd

from visift.formatted_numbers import (
    MISSING_SPELLINGS,
    Conversion,
    read_formatted_numbers,
)
from visift.frames import half_character

MAX_ROWS = 100_000
MAX_COLUMNS = 50
SAMPLE_SEED = 42
MAX_UPLOAD_MB = 50  # keep in sync with .streamlit/config.toml server.maxUploadSize

DELIMITER_NAMES = {",": "comma", ";": "semicolon", "\t": "tab", "|": "pipe"}

EXCEL_SUFFIXES = (".xlsx", ".xlsm")
TEXT_SUFFIXES = (".csv", ".tsv", ".txt")
JSON_SUFFIXES = (".json", ".jsonl", ".ndjson")
PARQUET_SUFFIXES = (".parquet",)
SUPPORTED_TYPES = "a .csv, .tsv, .txt, .xlsx, .json, .jsonl or .parquet file"

_DECIMAL_COMMA = re.compile(r"(?:^|;)\s*-?\d+,\d+\s*(?:;|$)", re.MULTILINE)


class UploadError(ValueError):
    """A problem with an uploaded file, explained for the person uploading it."""

    def __init__(
        self,
        message: str,
        hint: str = "",
        detail: str = "",
        sheet_names: list[str] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint
        self.detail = detail
        # Excel only: every sheet, so the app can offer another one.
        self.sheet_names = sheet_names or []


class LoadedTable(TypedDict):
    df: pd.DataFrame
    notices: list[str]
    # Excel only: every sheet name and the one that was read.
    sheet_names: list[str]
    sheet: str | None
    # Rows in the file before any sampling (len(df) unless sampled).
    rows_in_file: int


# --------------------------------------------------
# Text files
# --------------------------------------------------


# Text is decoded this many bytes or characters at a time, so that a large file
# isn't held in memory a second time as text.
_CHUNK = 1 << 20


def _decodes(data: bytes, encoding: str) -> bool:
    decoder = codecs.getincrementaldecoder(encoding)()
    view = memoryview(data)
    try:
        for start in range(0, len(data), _CHUNK):
            decoder.decode(view[start : start + _CHUNK])
        decoder.decode(b"", final=True)
    except UnicodeDecodeError:
        return False
    return True


def _encoding(data: bytes) -> tuple[str, list[str]]:
    """The encoding to read data as, and what to tell the user about it."""

    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        if not _decodes(data, "utf-16"):
            raise UploadError(
                "The file's text is damaged or cut off.",
                hint="Export it again, or save it as UTF-8 text.",
                detail="It starts as UTF-16 text but can't be decoded to the end.",
            )
        return "utf-16", ["Read as UTF-16 text."]

    if _decodes(data, "utf-8-sig"):
        return "utf-8-sig", []

    if _decodes(data, "cp1252"):
        return "cp1252", [
            "The file is not UTF-8; it was read as Windows-1252 (Western European). "
            "Check accented characters."
        ]

    return "latin-1", [
        "The file is not UTF-8; it was read as Latin-1. Check accented characters."
    ]


def _decode(data: bytes) -> tuple[str, list[str]]:
    encoding, notices = _encoding(data)

    if encoding in ("cp1252", "latin-1"):
        # UTF-8 with half of a character in it isn't another encoding. Read as one, every
        # accented character in the file would come out wrong.
        try:
            data.decode("utf-8-sig", "surrogatepass")
        except UnicodeDecodeError:
            pass
        else:
            raise UploadError(
                "The file's text is damaged or cut off.",
                hint="Export it again, or save it as UTF-8 text.",
                detail="It is UTF-8, but has halves of characters (surrogates) in it.",
            )

    return data.decode(encoding), notices


def _open_text(data: bytes, encoding: str) -> io.TextIOWrapper:
    """data as a text file, decoded as it is read. An io.StringIO of the decoded
    text would take 4 bytes per character. newline="" leaves line ends as they
    are."""

    return io.TextIOWrapper(io.BytesIO(data), encoding=encoding, newline="")


def _looks_binary(data: bytes) -> bool:
    head = data[:8192]
    if head.startswith((b"\xff\xfe", b"\xfe\xff")):
        return False  # UTF-16 text legitimately contains NUL bytes
    return b"\x00" in head


def _sniff_delimiter(head: str) -> str:
    try:
        return csv.Sniffer().sniff(head, delimiters="".join(DELIMITER_NAMES)).delimiter
    except csv.Error:
        return ","


# Before version 3.1, pandas holds the texts of a whole chunk of rows as Python strings
# while it reads a file. A chunk has a power of two of rows and fewer than this many
# values (buffer_lines in pandas' parsers.pyx).
_HOLDS_STRINGS = tuple(map(int, pd.__version__.split(".")[:2])) < (3, 1)
_CHUNK_VALUES = 1 << 18
# Long texts are read in smaller parts if those of a chunk would take more than this.
_MAX_STRING_BYTES = 64 << 20
_PART_BYTES = 16 << 20
_LONG_TEXT_BYTES = 256


def _read_csv(data: bytes, encoding: str, **options: Any) -> pd.DataFrame:
    """
    pd.read_csv, with the same result and less memory for long texts. As a Python
    string, a text with a curly quote or an emoji in it takes 2 or 4 bytes for each of
    its characters.
    """

    def read(**more: Any) -> Any:
        return pd.read_csv(_open_text(data, encoding), **options, **more)

    if not _HOLDS_STRINGS or len(data) <= _MAX_STRING_BYTES // 4:
        return read()

    head = read(nrows=1_000)
    sizes = head.astype(object).memory_usage(index=False, deep=True) / max(len(head), 1)
    long = [i for i, size in enumerate(sizes) if size > _LONG_TEXT_BYTES]
    row = sizes.iloc[long].sum()
    chunk = 1
    while 2 * chunk < _CHUNK_VALUES // len(sizes):
        chunk *= 2

    if chunk * row <= _MAX_STRING_BYTES or not isinstance(head.index, pd.RangeIndex):
        return read()

    # First the other columns. This also checks that every row fits the header.
    df: pd.DataFrame = read(dtype=dict.fromkeys(long, "S1"))
    rows = chunk
    while rows > 1 and rows * row > _PART_BYTES:
        rows //= 2

    with read(usecols=long, chunksize=rows) as parts:
        texts = list(itertools.takewhile(_all_text, parts))

    if sum(map(len, texts)) != len(df):
        return read()

    for position, (_, column) in zip(long, pd.concat(texts).items(), strict=True):
        df.isetitem(position, column.array)

    return df


def _all_text(part: pd.DataFrame) -> bool:
    """
    Whether every column of a part is text. pandas decides what a column holds in each
    chunk. A part lies within one, so if all parts are text, every chunk is, too.
    """

    return all(
        pd.api.types.infer_dtype(column, skipna=True) == "string"
        # Integers that are too large, next to missing values, are kept as they are
        # written: "NA" is text then, but not if the chunk has other words.
        and not column.isin(MISSING_SPELLINGS).any()
        for _, column in part.items()
    )


def _read_text(data: bytes) -> tuple[pd.DataFrame, list[str]]:
    if _looks_binary(data):
        raise UploadError(
            "This doesn't look like a text table.",
            hint=f"Upload {SUPPORTED_TYPES}.",
            detail="NUL bytes found in the first 8 KB.",
        )

    encoding, notices = _encoding(data)

    with _open_text(data, encoding) as text:
        blank = not any(chunk.strip() for chunk in iter(lambda: text.read(_CHUNK), ""))
    if blank:
        raise UploadError("The file is empty.", hint="Check that you exported data.")

    with _open_text(data, encoding) as text:
        head = text.read(20_000)

    delimiter = _sniff_delimiter(head)
    decimal = "."

    if delimiter != ",":
        notices.append(f"Columns are separated by {DELIMITER_NAMES[delimiter]}s.")

    if delimiter == ";" and _DECIMAL_COMMA.search(head):
        decimal = ","
        notices.append("Numbers use a decimal comma (e.g. 3,5).")

    try:
        df = _read_csv(data, encoding, sep=delimiter, decimal=decimal)
    except pd.errors.EmptyDataError as error:
        raise UploadError("The file is empty.", detail=str(error)) from error
    except pd.errors.ParserError as error:
        raise UploadError(
            "The rows don't split into the same number of columns.",
            hint="Check for stray separators or quotes in the file.",
            detail=str(error),
        ) from error

    return df, notices


# --------------------------------------------------
# Excel
# --------------------------------------------------


def _open_workbook(data: bytes) -> pd.ExcelFile:
    try:
        return pd.ExcelFile(io.BytesIO(data))
    except ImportError as error:
        raise UploadError(
            "Excel support isn't installed.",
            hint="Install it with: pip install openpyxl",
            detail=str(error),
        ) from error
    except Exception as error:  # zip / XML errors from a damaged or fake workbook
        raise UploadError(
            "The Excel file could not be opened.",
            hint="Re-save it in Excel as .xlsx, or export the sheet as CSV.",
            detail=f"{type(error).__name__}: {error}",
        ) from error


def excel_sheet_names(data: bytes) -> list[str]:
    """Sheet names of an .xlsx upload ([] if it can't be opened)."""

    try:
        return [str(name) for name in _open_workbook(data).sheet_names]
    except UploadError:
        return []


# --------------------------------------------------
# JSON and Parquet
# --------------------------------------------------


def _half_characters(
    list_name: str, records: list[dict[str, Any]]
) -> Iterator[tuple[str, str]]:
    """Where a text has half of a character, and the text up to it."""

    broken = half_character(list_name)
    if broken:
        yield "the name of the list of records", broken

    for number, record in enumerate(records, start=1):
        for name, value in record.items():
            broken = half_character(name)
            if broken:
                yield f"the name of a field in record {number:,}", broken
                continue
            if isinstance(value, (dict, list)):
                value = json.dumps(value, ensure_ascii=False)
            broken = half_character(value) if isinstance(value, str) else None
            if broken:
                yield f"“{name}” in record {number:,}", broken


def _refuse_half_characters(list_name: str, records: list[dict[str, Any]]) -> None:
    """
    JSON writes some characters, such as emoji, as two escapes ("\\ud83d\\ude00"). If a
    program cuts a text between them, the file is still JSON, but the text can't be
    shown or saved.
    """

    places = _half_characters(list_name, records)
    first = list(itertools.islice(places, 5))

    if first:
        listed = [f"{place}: {broken}" for place, broken in first]
        more = sum(1 for _ in places)
        raise UploadError(
            f"The JSON has damaged text: {first[0][0]} has half of a character.",
            hint="An emoji, for example, is two codes in JSON, and a program that cuts "
            "text short can leave one of them. Correct the text where the file was "
            "made, then try it again.",
            detail="\n".join([*listed, f"and {more:,} more"] if more else listed),
        )


def _read_json(data: bytes, lines: bool) -> tuple[pd.DataFrame, list[str]]:
    """
    A list of records ([{...}, ...]), JSON Lines (one record per line), or
    an object holding one list of records ({"data": [...]}). Nested objects
    are flattened into dotted column names.
    """

    text, notices = _decode(data)

    if not text.strip():
        raise UploadError("The file is empty.", hint="Check that you exported data.")

    try:
        if lines or (
            not text.lstrip().startswith(("[", "{")) or _looks_like_lines(text)
        ):
            records: Any = [
                json.loads(line) for line in text.splitlines() if line.strip()
            ]
        else:
            records = json.loads(text)
    except json.JSONDecodeError as error:
        raise UploadError(
            "The JSON could not be read.",
            hint="Use a list of records, or one JSON object per line (JSON Lines).",
            detail=str(error),
        ) from error

    list_name = ""

    if isinstance(records, dict):
        lists = [key for key, value in records.items() if isinstance(value, list)]
        if len(lists) != 1:
            raise UploadError(
                "The JSON object doesn't hold a single list of records.",
                hint='Use a list of records, e.g. [{"a": 1, "b": 2}, ...].',
                detail=f"Top-level keys: {list(records)[:10]}",
            )
        list_name = lists[0]
        notices.append(f"Read the records under “{list_name}”.")
        records = records[list_name]

    if not isinstance(records, list) or not all(isinstance(r, dict) for r in records):
        raise UploadError(
            "The JSON isn't a list of records.",
            hint='Each record should be an object, e.g. {"a": 1, "b": 2}.',
        )

    if "\\ud" in text or "\\uD" in text:  # only such an escape makes one
        _refuse_half_characters(list_name, records)

    df = pd.json_normalize(records)

    # Lists (and objects inside lists) can't be grouped or counted, so they
    # are kept as their JSON text.
    nested = [
        column
        for column in df.columns
        if df[column].map(lambda value: isinstance(value, (list, dict))).any()
    ]
    for column in nested:
        df[column] = df[column].map(
            lambda value: (
                json.dumps(value, ensure_ascii=False)
                if isinstance(value, (list, dict))
                else value
            )
        )
    if nested:
        names = ", ".join(f"“{column}”" for column in nested[:5])
        notices.append(f"Lists inside records were kept as text ({names}).")

    if any("." in str(column) for column in df.columns):
        notices.append("Nested fields were flattened into dotted column names.")

    return df, notices


def _looks_like_lines(text: str) -> bool:
    """Several lines that each start with "{": JSON Lines, not one document."""

    lines = [line.strip() for line in text.splitlines()[:5] if line.strip()]
    return len(lines) >= 2 and all(
        line.startswith("{") and line.endswith("}") for line in lines
    )


# Parquet columns whose values aren't single numbers, dates or texts: a word for
# them, and the checks in pyarrow.types (older versions don't have them all).
_UNUSABLE = {
    "list": (
        "is_list",
        "is_large_list",
        "is_fixed_size_list",
        "is_list_view",
        "is_large_list_view",
    ),
    "struct": ("is_struct",),
    "map": ("is_map",),
    "binary": (
        "is_binary",
        "is_large_binary",
        "is_fixed_size_binary",
        "is_binary_view",
    ),
}


def _unusable_columns(data: bytes) -> list[tuple[str, str, str]]:
    """
    (name, word, full type) of a Parquet file's columns of lists, structs, maps or
    binary data. One without a single value isn't among them: it is dropped with a
    notice, as any empty column is.
    """

    try:
        from pyarrow import ArrowException, types
        from pyarrow.parquet import ParquetFile
    except ImportError:
        return []  # pandas says that it's missing, or reads the file without it

    def word_for(field: Any) -> str | None:
        kind = field.type
        if types.is_dictionary(kind):
            kind = kind.value_type
        # A type with a name of its own says how it is stored. pandas has a type for
        # intervals, which are stored as structs, and PyArrow one for UUIDs. A name
        # that PyArrow doesn't know is only a label: pandas adds its own names when
        # it reads its first Parquet file.
        label = (field.metadata or {}).get(b"ARROW:extension:name", b"").decode()
        name = getattr(kind, "extension_name", "")
        if "pandas.interval" in (name, label) or name == "arrow.uuid":
            return None
        kind = getattr(kind, "storage_type", kind)
        for word, checks in _UNUSABLE.items():
            if any(getattr(types, check, lambda _: False)(kind) for check in checks):
                return word
        return None

    file = ParquetFile(io.BytesIO(data))
    schema = file.schema_arrow
    # pandas makes these the table's index, which isn't used.
    index = (schema.pandas_metadata or {}).get("index_columns", [])
    found: dict[int, tuple[str, str, str]] = {}

    for position, field in enumerate(schema):
        word = word_for(field)
        if word is not None and field.name not in index:
            found[position] = (field.name, word, str(field.type))

    empty = set(found)
    if empty:
        try:
            # In one thread: another one could still hold the file while the command
            # line ends, which can keep it from ending.
            for batch in file.iter_batches(batch_size=10_000, use_threads=False):
                empty -= {i for i in empty if batch.column(i).null_count < len(batch)}
                if not empty:
                    break
        except ArrowException:
            # Some versions can't read all of these types. The file is refused anyway.
            empty = set()

    return [column for position, column in found.items() if position not in empty]


def _read_parquet(data: bytes) -> pd.DataFrame:
    try:
        unusable = _unusable_columns(data)
        if not unusable:
            return pd.read_parquet(io.BytesIO(data))
    except ImportError as error:
        raise UploadError(
            "Parquet support isn't installed.",
            hint="Install it with: pip install pyarrow",
            detail=str(error),
        ) from error
    except Exception as error:  # a damaged or non-Parquet file
        raise UploadError(
            "The Parquet file could not be opened.",
            hint="Check that it is a Parquet file, or export the table as CSV.",
            detail=f"{type(error).__name__}: {error}",
        ) from error

    # Their values can't be grouped, counted or compared, and turning them into
    # text would be a guess at what they mean.
    names = [f"“{name}” ({word})" for name, word, _ in unusable[:5]]
    if len(unusable) > len(names):
        names.append(f"{len(unusable) - len(names)} more")
    listed = ", ".join(names[:-1]) + " and " + names[-1] if names[1:] else names[0]
    raise UploadError(
        f"Visift can't use {'a column' if len(unusable) == 1 else 'some columns'} "
        f"of this Parquet file: {listed}.",
        hint="Each value has to be a single number, date or piece of text. Remove or "
        "convert such columns where the file was made, then try it again.",
        detail="\n".join(f"{name}: {full}" for name, _, full in unusable),
    )


def _write_out_uuids(df: pd.DataFrame, notices: list[str]) -> None:
    """
    Turn a Parquet file's UUIDs into text, in place, saying so: neither a chart nor a
    saved analysis can hold them otherwise. PyArrow gives them as objects from version
    26 on and as bytes before that. No other column holds bytes (_unusable_columns).
    """

    def text(value: Any) -> str:
        return str(uuid.UUID(bytes=value) if isinstance(value, bytes) else value)

    for column in df.columns:
        values = df[column]
        first = next(iter(values.dropna()), None) if values.dtype == object else None
        if (
            isinstance(first, uuid.UUID)
            or isinstance(first, bytes)
            and len(first) == 16
        ):
            df[column] = values.map(text, na_action="ignore")
            notices.append(f"Read “{column}” as text: its values are UUIDs.")


# --------------------------------------------------
# Cleaning and limits
# --------------------------------------------------


def _clean(df: pd.DataFrame, notices: list[str]) -> pd.DataFrame:
    # Every caller passes a table it has just read, so its values aren't copied:
    # for a large file, each copy adds the table's size to the peak memory.
    df = df.copy(deep=False)
    df.columns = [str(column).strip() for column in df.columns]

    # Drop completely empty columns first, so a trailing empty column with a
    # blank header is reported once (dropped), not also renamed.
    # (With no data rows every column is 'empty'; keep them so the error can say
    # the file has a header but no rows.)
    keep = [
        i for i in range(df.shape[1]) if len(df) == 0 or not df.iloc[:, i].isna().all()
    ]
    if len(keep) < df.shape[1]:
        notices.append(f"Dropped {df.shape[1] - len(keep)} completely empty column(s).")
        df = df.iloc[:, keep]

    headers = list(df.columns)

    blank = [
        i for i, h in enumerate(headers) if not h or h.lower().startswith("unnamed:")
    ]
    for i in blank:
        headers[i] = f"column_{i + 1}"
    if blank:
        notices.append(f"Named {len(blank)} unnamed column(s) column_N.")

    seen: dict[str, int] = {}
    renamed = []
    for i, header in enumerate(headers):
        if header in seen:
            seen[header] += 1
            new = f"{header}_{seen[header]}"
            renamed.append(f"{header} → {new}")
            headers[i] = new
        else:
            seen[header] = 1
    if renamed:
        notices.append("Renamed duplicate columns: " + ", ".join(renamed) + ".")

    df.columns = headers

    empty = df.isna().all(axis=1)
    if empty.any():
        notices.append(f"Dropped {int(empty.sum())} completely empty row(s).")
        df = df[~empty]

    df.index = pd.RangeIndex(len(df))
    _read_amounts(df, notices)
    return df


def _read_amounts(df: pd.DataFrame, notices: list[str]) -> None:
    """Read text columns of amounts ("$1,234.50", "1.234,50 €") as numbers,
    in place, saying so; say why a column that looks like amounts stays text."""

    for column in df.columns:
        series = df[column]
        result = read_formatted_numbers(series)
        if isinstance(result, Conversion):
            example = next(
                str(value).strip()
                for value, number in zip(series, result.values, strict=True)
                if pd.notna(number)
            )
            notice = f"Read “{column}” as numbers (written like {example})."
            # Blanks and "N/A" count as missing, as they do in any column;
            # say how many, since they stand out in a column of amounts.
            missing = int(result.values.isna().sum())
            if missing:
                notice += f" {missing} blank or N/A value(s) count as missing."
            notices.append(notice)
            df[column] = result.values
        elif isinstance(result, str):
            notices.append(f"Kept “{column}” as text: {result}.")


def _validate(df: pd.DataFrame, *, sheet: str | None, sheet_names: list[str]) -> None:
    """Raise UploadError unless the cleaned table has >= 2 columns and >= 1 row."""

    where = f"Sheet “{sheet}”" if sheet is not None else "The file"

    if df.shape[1] == 0:
        raise UploadError(
            f"{where} is empty.",
            hint="Pick another sheet."
            if sheet is not None
            else "Check that you exported data.",
            sheet_names=sheet_names,
        )

    if df.empty:
        raise UploadError(
            f"{where} has a header but no data rows.",
            hint="Check that the export included the data, not just column names.",
            sheet_names=sheet_names,
        )

    if df.shape[1] < 2:
        hint = (
            "Pick another sheet, or check that the data starts in the first row."
            if sheet is not None
            else "Visift compares columns, so it needs at least two. If the file has "
            "more, its separator may be unusual: use commas, semicolons, tabs or "
            "pipes."
        )
        raise UploadError(
            "Only one column was found.",
            hint=hint,
            detail=f"Columns read: {list(df.columns)}",
            sheet_names=sheet_names,
        )


def _load_excel(
    data: bytes, sheet: str | None
) -> tuple[pd.DataFrame, list[str], list[str], str]:
    """
    (clean df, notices, sheet names, chosen sheet). With no sheet requested,
    opens the first usable sheet; a requested sheet is used as-is.
    """

    workbook = _open_workbook(data)
    names = [str(name) for name in workbook.sheet_names]

    def read(name: str) -> tuple[pd.DataFrame, list[str]]:
        notices: list[str] = []
        df = _clean(pd.read_excel(workbook, sheet_name=name), notices)
        _validate(df, sheet=name, sheet_names=names)
        return df, notices

    if sheet is not None and sheet in names:
        df, notices = read(sheet)
        return df, notices, names, sheet

    first_error: UploadError | None = None

    for index, name in enumerate(names):
        try:
            df, notices = read(name)
        except UploadError as error:
            first_error = first_error or error
            continue

        if index > 0:
            notices.insert(0, f"Opened sheet “{name}”; earlier sheets have no table.")
        return df, notices, names, name

    assert first_error is not None  # a workbook always has at least one sheet
    raise first_error


def load_table(data: bytes, filename: str, sheet: str | None = None) -> LoadedTable:
    """
    Load an uploaded .csv/.tsv/.txt, .xlsx, .json/.jsonl or .parquet file
    into a clean DataFrame.

    More than MAX_ROWS rows are reduced to a fixed-seed random sample (with a
    notice). Width is not limited here: the app lets the user choose columns
    when there are more than MAX_COLUMNS.
    """

    name = filename.lower()

    if not data:
        raise UploadError("The file is empty.", hint="Check that you exported data.")

    sheet_names: list[str] = []
    chosen: str | None = None

    if name.endswith(".xls"):
        raise UploadError(
            "Old .xls workbooks aren't supported.",
            hint="Save the sheet as .xlsx or CSV and upload it again.",
        )

    if name.endswith(EXCEL_SUFFIXES):
        df, notices, sheet_names, chosen = _load_excel(data, sheet)
    elif name.endswith(JSON_SUFFIXES):
        df, notices = _read_json(data, lines=not name.endswith(".json"))
        df = _clean(df, notices)
        _validate(df, sheet=None, sheet_names=[])
    elif name.endswith(PARQUET_SUFFIXES):
        notices = []
        df = _clean(_read_parquet(data), notices)
        _validate(df, sheet=None, sheet_names=[])
    elif name.endswith(TEXT_SUFFIXES) or "." not in name:
        df, notices = _read_text(data)
        df = _clean(df, notices)
        _validate(df, sheet=None, sheet_names=[])
    else:
        raise UploadError(
            "Unsupported file type.",
            hint=f"Upload {SUPPORTED_TYPES}.",
            detail=f"File name: {filename}",
        )

    rows_in_file = len(df)

    if len(df) > MAX_ROWS:
        notices.append(
            f"The file has {len(df):,} rows; Visift analyzes a random sample of "
            f"{MAX_ROWS:,} (fixed seed, so results are repeatable)."
        )
        df = df.sample(n=MAX_ROWS, random_state=SAMPLE_SEED).sort_index()
        df = df.reset_index(drop=True)

    if name.endswith(PARQUET_SUFFIXES):
        _write_out_uuids(df, notices)

    return {
        "df": df,
        "notices": notices,
        "sheet_names": sheet_names,
        "sheet": chosen,
        "rows_in_file": rows_in_file,
    }
