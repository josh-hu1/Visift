"""
Saved analyses: a .visift file holds the analyzed data and the user's
settings, so an analysis can be downloaded and reopened later.

The file is gzip-compressed JSON (never pickle): nothing in it is executed,
and `gunzip -c file.visift` shows exactly what it holds. Every column is
written with an explicit type descriptor, so the DataFrame comes back with
the same dtypes and values, including mixed-type object columns and the
difference between NaN, None, pd.NA and NaT.

Scores are not stored. The app recomputes the analysis on reopening and
matches pinned charts by their identity (chart type, columns, aggregation,
grouping).

Reading is defensive: size limits are checked before and while unpacking,
the JSON is parsed strictly, and the schema, format version and every
column's values are validated. Problems raise UploadError with a plain
message, a hint and the technical detail, like any other upload.
"""

import codecs
import datetime as dt
import decimal
import gzip
import io
import json
import math
import re
import zlib
from collections.abc import Callable, Iterator
from typing import Any, TypedDict

import numpy as np
import pandas as pd

from visift.frames import half_character, refuse_half_characters
from visift.io import MAX_COLUMNS, MAX_ROWS, MAX_UPLOAD_MB, UploadError

FORMAT = "visift-session"
FORMAT_VERSION = 1
FILE_SUFFIX = ".visift"

MAX_FILE_BYTES = MAX_UPLOAD_MB * 1024 * 1024
# Limits on what reopening parses, checked while unpacking and before anything
# is kept, to lower the memory risk on a small host. For B bytes of JSON with S
# separators ("," and ":") and C opening brackets, parsing is estimated at 2*B
# (the text and its parsed strings) + 40*S (a float and its list slot per
# value) + 72*C (an empty dict per bracket). Text costs more again once in the
# app, so B has its own, lower cap. The estimate covers parsing only: it is not
# a memory guarantee for the whole app. docs/saved_analysis_memory.md has the
# measurements and what they don't cover. Save applies the same limits, so it
# never writes a file that these limits would refuse.
# Columns are decoded while the file is parsed, so most saved files take less
# than this.
MAX_PARSE_BYTES = 300 * 1024 * 1024
MAX_JSON_BYTES = 64 * 1024 * 1024
# Rows of a column that Save encodes, checks and writes at a time.
ROWS_PER_PIECE = 10_000
MAX_NOTICES = 100
MAX_SAVED_PINS = 100
PIN_KINDS = ("recommendation", "paradox", "distribution")
PIN_FIELDS = ("chart", "x", "y", "aggregation", "group")

NOT_A_SESSION = "This file isn't a Visift saved analysis."
NOT_A_SESSION_HINT = (
    "Choose a .visift file made with Save analysis. To analyze a data file "
    "(CSV, Excel, JSON or Parquet), choose Upload your own file instead."
)
DAMAGED = "This saved analysis is damaged or incomplete, so it can't be reopened."
DAMAGED_HINT = (
    "Save the analysis again in Visift. Files that were edited by hand or cut "
    "short can't be reopened."
)


class CannotSave(ValueError):
    """The analysis can't be saved exactly (a column type, or the size)."""


class SavedSession(TypedDict):
    df: pd.DataFrame
    source: dict[str, Any]
    notices: list[str]
    settings: dict[str, Any]
    pins: list[dict[str, Any]]
    saved_with: str
    saved_at: str
    # Settings in the file that this version doesn't know, as paths such as
    # "settings.filters.palette": reported on reopening, never applied.
    ignored: list[str]


# --------------------------------------------------
# Writing
# --------------------------------------------------


def dumps_session(
    df: pd.DataFrame,
    *,
    source_name: str,
    source_kind: str,
    rows_in_file: int,
    columns_in_file: int,
    notices: list[str],
    target: str | None,
    type_overrides: dict[str, str],
    filters: dict[str, Any],
    pins: list[dict[str, Any]],
    saved_at: str | None = None,
) -> bytes:
    """
    The .visift file for an analysis, as bytes.

    df must be the analyzed table with a default 0..n-1 index. Raises
    CannotSave (naming the column) if a column can't be written
    exactly; nothing is ever saved approximately.
    """

    from visift import __version__

    if not df.index.equals(pd.RangeIndex(len(df))):
        raise ValueError("Saved analyses need a default 0..n-1 row index.")

    document = {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "saved_with": {"visift": __version__},
        "saved_at": saved_at
        or dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": {
            "name": source_name,
            "kind": source_kind,
            "rows_in_file": int(rows_in_file),
            "columns_in_file": int(columns_in_file),
        },
        "load_notices": list(notices),
        "data": {"rows": len(df), "columns": []},
        "settings": {
            "target": target,
            "type_overrides": dict(type_overrides),
            "filters": dict(filters),
        },
        "pins": [
            {
                "kind": pin["kind"],
                **{field: pin.get(field) for field in PIN_FIELDS},
                "title": pin.get("title", ""),
            }
            for pin in pins
        ],
    }

    size = 0
    estimate = 0
    buffer = io.BytesIO()

    with gzip.GzipFile(fileobj=buffer, mode="wb", compresslevel=6, mtime=0) as file:
        for text in _document_text(document, df):
            data = text.encode("utf-8")
            size += len(data)
            estimate += _parse_estimate(data)
            file.write(data)

    packed = buffer.getvalue()

    if len(packed) > MAX_FILE_BYTES:
        raise CannotSave(
            f"The saved file would be larger than Visift can reopen "
            f"({MAX_UPLOAD_MB} MB). Choose fewer columns, then save again."
        )

    if size > MAX_JSON_BYTES or estimate > MAX_PARSE_BYTES:
        raise CannotSave(
            "This analysis is too large to save: reopening it would need more "
            "memory than Visift allows. Choose fewer columns, then save again."
        )

    return packed


def _document_text(document: dict[str, Any], df: pd.DataFrame) -> Iterator[str]:
    """The file's JSON in pieces: df isn't held whole as Python objects or as text."""

    # Quotes are escaped in values, so this finds the key and not a file's name.
    before, key, after = _to_json(document).partition('"columns": [')
    yield before + key

    for position, name in enumerate(df.columns):
        if position:
            yield ", "
        yield from _column_text(df, name)

    yield after


def _column_text(df: pd.DataFrame, name: Any) -> Iterator[str]:
    if not isinstance(name, str):
        raise CannotSave(f"Column name {name!r} is not text.")

    series = df[name]

    for start in range(0, max(len(df), 1), ROWS_PER_PIECE):
        piece = series.iloc[start : start + ROWS_PER_PIECE]
        column_type, values = _encode_column(piece, name)
        # Prove the column comes back exactly before promising it will.
        try:
            decoded = _decode_column(column_type, values, len(piece), name)
        except _Damaged:
            raise CannotSave(f"{name}: values don't round-trip exactly.") from None
        _check_round_trip(piece, decoded)

        if start == 0:
            column = {"name": name, "type": column_type, "values": []}
            yield _to_json(column).removesuffix("]}")
        else:
            yield ", "
        yield _to_json(values)[1:-1]

    yield "]}"


def _to_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def check_saveable(df: pd.DataFrame) -> None:
    """
    Quick check that dumps_session can write df: raises CannotSave naming the
    problem. Object columns are encoded to check each value's type; other
    columns are checked by dtype only (dumps_session still verifies every
    column exactly when saving).
    """

    for name in df.columns:
        if not isinstance(name, str):
            raise CannotSave(f"Column name {name!r} is not text.")

        series = df[name]
        dtype = series.dtype

        if isinstance(dtype, np.dtype) and dtype == np.object_:
            _encode_column(series, name)
        elif not (
            isinstance(dtype, (pd.CategoricalDtype, pd.StringDtype, pd.DatetimeTZDtype))
            or str(dtype) in _MASKED_DTYPES | _INT_DTYPES | _FLOAT_DTYPES
            or (isinstance(dtype, np.dtype) and dtype.kind in "bmM")
        ):
            raise CannotSave(f"{name}: columns of type {dtype} can't be saved yet.")


def pin_key(pin: dict[str, Any]) -> str:
    """A pin's identity, spelled like the app's chart_key."""

    return "|".join(str(pin.get(field) or "") for field in PIN_FIELDS)


# --------------------------------------------------
# Reading
# --------------------------------------------------


def loads_session(data: bytes) -> SavedSession:
    """Read and validate a .visift file. Raises UploadError on any problem."""

    if len(data) > MAX_FILE_BYTES:
        raise UploadError(
            f"This file is larger than {MAX_UPLOAD_MB} MB, the most Visift can reopen.",
            hint="Saved analyses are smaller than that; check that this is the right file.",
            detail=f"{len(data):,} bytes",
        )

    if not data.startswith(b"\x1f\x8b"):
        raise UploadError(
            NOT_A_SESSION, hint=NOT_A_SESSION_HINT, detail="Not gzip-compressed."
        )

    document = _parse_by_column(data)  # refuses files over the limits first

    if document is None:  # damaged, or unusual: read it as it is
        raw = _gunzip(data)

        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as error:
            raise UploadError(
                DAMAGED, hint=DAMAGED_HINT, detail=f"UTF-8: {error}"
            ) from None

        del raw

        try:
            # First without keeping what is read (type() replaces every object), so
            # that a damaged file doesn't need memory for all of its values.
            json.loads(
                text,
                object_hook=type,
                parse_constant=_reject_constant,
                parse_int=_parse_int,
            )
            document = json.loads(
                text, parse_constant=_reject_constant, parse_int=_parse_int
            )
        except (ValueError, RecursionError) as error:
            raise UploadError(
                DAMAGED, hint=DAMAGED_HINT, detail=f"JSON: {error}"
            ) from None

        del text  # parsed now; free it before the columns are decoded

    if not isinstance(document, dict) or document.get("format") != FORMAT:
        raise UploadError(
            NOT_A_SESSION, hint=NOT_A_SESSION_HINT, detail="Missing format marker."
        )

    version = document.get("format_version")

    if not isinstance(version, int) or isinstance(version, bool):
        raise UploadError(DAMAGED, hint=DAMAGED_HINT, detail="format_version")

    if version > FORMAT_VERSION:
        raise UploadError(
            f"This analysis was saved by a newer version of Visift (file format "
            f"{version}); this version reads format {FORMAT_VERSION}.",
            hint="Update Visift, then reopen the file.",
            detail=f"saved_with: {document.get('saved_with')}",
        )

    if version < FORMAT_VERSION:
        raise UploadError(
            f"File format {version} isn't supported.",
            hint=f"This version of Visift reads format {FORMAT_VERSION}.",
        )

    return _read_document(document)


_TOO_LARGE_HINT = (
    "Save analysis only writes files Visift can reopen, so this file was changed "
    "or saved by an earlier version with looser limits. Reopen the original "
    "data and save the analysis again, with fewer columns if needed."
)


def _estimate(size: int, separators: int, brackets: int) -> int:
    """Bytes that parsing JSON of this shape would take (see MAX_PARSE_BYTES)."""

    return 2 * size + 40 * separators + 72 * brackets


def _parse_estimate(text: bytes) -> int:
    return _estimate(
        len(text),
        text.count(b",") + text.count(b":"),
        text.count(b"{") + text.count(b"["),
    )


def _gunzip(data: bytes) -> bytearray:
    """
    Unpack in two passes. The first keeps nothing: it measures the size and
    the parse estimate chunk by chunk, so a file over the limits is refused
    before any of it is held. The second unpacks into a buffer of exactly that
    size (no growing and copying).
    """

    size = 0
    separators = 0
    brackets = 0

    def measure(chunk: bytes) -> None:
        nonlocal size, separators, brackets
        size += len(chunk)
        separators += chunk.count(b",") + chunk.count(b":")
        brackets += chunk.count(b"{") + chunk.count(b"[")
        estimate = _estimate(size, separators, brackets)

        if size > MAX_JSON_BYTES or estimate > MAX_PARSE_BYTES:
            raise UploadError(
                "This saved analysis is too large to reopen: reading it would "
                "need more memory than Visift allows.",
                hint=_TOO_LARGE_HINT,
                detail=(
                    f"Stopped after {size:,} bytes unpacked (limit "
                    f"{MAX_JSON_BYTES:,}), estimated {estimate:,} bytes to read "
                    f"(limit {MAX_PARSE_BYTES:,})."
                ),
            )

    _inflate(data, measure)
    unpacked = bytearray(size)
    view = memoryview(unpacked)
    position = 0

    def copy(chunk: bytes) -> None:
        nonlocal position
        if position + len(chunk) > size:  # can't happen: both passes match
            raise UploadError(DAMAGED, hint=DAMAGED_HINT, detail="gzip size")
        view[position : position + len(chunk)] = chunk
        position += len(chunk)

    _inflate(data, copy)
    view.release()
    return unpacked


def _inflate(data: bytes, sink: Callable[[bytes], None]) -> None:
    """Decompress data, passing at most 1 MB at a time to sink."""

    inflater = zlib.decompressobj(16 + zlib.MAX_WBITS)

    try:
        for start in range(0, len(data), 1 << 20):
            pending = data[start : start + (1 << 20)]

            while pending:
                sink(inflater.decompress(pending, 1 << 20))
                pending = inflater.unconsumed_tail

        if not inflater.eof or inflater.unused_data:
            raise UploadError(
                DAMAGED, hint=DAMAGED_HINT, detail="The file is cut short."
            )

    except zlib.error as error:
        raise UploadError(DAMAGED, hint=DAMAGED_HINT, detail=f"gzip: {error}") from None


_COLUMN_KEYS = {"name", "type", "values"}
# A character that is written as an escape and isn't ASCII, from the first of the
# backslashes before its u. If their number is even, they are only backslashes.
_ESCAPE = re.compile(rb"\\(?<!\\\\)\\*u(?!00[0-7])")


def _read_text(data: bytes) -> tuple[str, bool]:
    """
    The text of a file for the parser, and whether it is the file's UTF-8 with a
    character for each byte. One curly quote or emoji makes Python hold a whole text at
    2 or 4 bytes per character. If its UTF-8 is smaller than that, the parser gets it
    instead. It finds the same in it, because all but the texts in a file is ASCII.
    """

    raw = _gunzip(data)
    decoder = codecs.getincrementaldecoder("utf-8")()
    characters = 0
    highest = 0

    for start in range(0, len(raw), 1 << 16):
        piece = raw[start : start + (1 << 16)]
        characters += len(decoder.decode(piece))  # raises if it isn't UTF-8
        highest = max(highest, int(np.max(np.frombuffer(piece, np.uint8))))

    decoder.decode(b"", final=True)
    width = 1 if highest < 0xC4 else 2 if highest < 0xF0 else 4

    if width * characters <= len(raw) or (
        any(len(run[0]) % 2 == 0 for run in _ESCAPE.finditer(raw))
    ):
        return raw.decode("utf-8"), False

    return raw.decode("latin-1"), True


def _as_text(text: str) -> str:
    """The text whose UTF-8 this is, with a character for each byte."""

    return text if text.isascii() else text.encode("latin-1").decode("utf-8")


class _Utf8(list[Any]):
    """A column's values with every text as its UTF-8: a character for each byte."""

    def texts(self) -> Iterator[Any]:
        """The values with their texts as text."""

        return (_as_text(value) if isinstance(value, str) else value for value in self)

    def to_arrow(self) -> Any:
        """The texts for PyArrow, which holds them as UTF-8, too: none is decoded."""

        import pyarrow as pa

        text = io.BytesIO()
        text.writelines(value.encode("latin-1") for value in self if value)
        # No file has more text than 32 bits can count.
        ends = np.cumsum([0, *(len(value or "") for value in self)], dtype=np.int32)
        is_there = pa.array([value is not None for value in self])

        return pa.StringArray.from_buffers(
            len(self),
            pa.py_buffer(ends),
            pa.py_buffer(text.getvalue()),
            is_there.buffers()[1],
        )


def _with_texts(node: dict[str, Any]) -> dict[str, Any]:
    """
    An object from the UTF-8 of a file with its texts as text, except for a column's
    values. The parser hands objects over from the inside out: those in it are ready.
    """

    def convert(value: Any) -> Any:
        if isinstance(value, str):
            return _as_text(value)
        if isinstance(value, list):
            return [convert(item) for item in value]
        return value

    def mark(values: list[Any]) -> list[Any]:
        try:
            ascii_only = all(map(str.isascii, filter(None, values)))
        except TypeError:  # not only texts
            ascii_only = False
        return values if ascii_only else _Utf8(values)

    is_column = node.keys() <= _COLUMN_KEYS  # or the categories of one

    return {
        _as_text(key): mark(value)
        if is_column and key == "values" and isinstance(value, list)
        else convert(value)
        for key, value in node.items()
    }


def _parse_by_column(data: bytes) -> Any:
    """
    The document in a file, except that columns of the table can have a Series as
    their "values". The parser hands over every object once it has read it. Columns
    are decoded then, so that only one column's values are in memory as Python
    objects. All of them together take several times the table's memory.

    None if the file has to be read as it is: to say what is wrong with it, because
    something other than a column of the table looks like one, or because values are
    nested so deep that the parser can't call decode as well.
    """

    found: list[dict[str, Any]] = []
    is_utf8 = False

    def decode(node: dict[str, Any]) -> dict[str, Any]:
        if is_utf8:
            node = _with_texts(node)

        if node.keys() == _COLUMN_KEYS and len(found) < MAX_COLUMNS:
            found.append(node)
            _decode_early(node)

        return node

    try:
        text, is_utf8 = _read_text(data)
        document = json.loads(
            text,
            object_hook=decode,
            parse_constant=_reject_constant,
            parse_int=_parse_int,
        )
    except UploadError:  # over the limits, or not all of the file is there
        raise
    except (ValueError, RecursionError):
        return None

    try:
        columns = document["data"]["columns"][:MAX_COLUMNS]  # may hold millions
    except (TypeError, LookupError):
        columns = []

    known = {id(column) for column in columns}
    return document if all(id(node) in known for node in found) else None


def _decode_early(column: dict[str, Any]) -> None:
    """
    Decode a column while the rest of the file is still being parsed. One that can't
    be decoded keeps its values: whatever is wrong with the file is found, in the
    usual order, by the checks that follow the parsing.
    """

    try:
        column_type, values = column["type"], column["values"]
        if _is_light(column_type, values):
            column["values"] = _decode_column(column_type, values, len(values), "")
    except Exception:
        pass


def _is_light(column_type: Any, values: Any) -> bool:
    """
    Whether a column can be decoded while the text of the whole file is in memory.
    Long text and nested values can't: decoding copies them, which would take more
    memory than it frees. They wait until the text is freed.
    """

    if len(values) > MAX_ROWS:
        return False

    kind = column_type["kind"]

    if kind == "category":
        categories = column_type["categories"]
        return _is_light(categories["type"], categories["values"])

    if kind == "string":  # besides its characters, an object takes about 50 bytes
        return sum(map(len, filter(None, values))) <= 50 * len(values)

    if kind == "object":
        nested = any(
            isinstance(value, dict) and isinstance(value.get("v"), list)
            for value in values
        )
        copied = (
            [v for v in values if isinstance(v, str)]
            if isinstance(values, _Utf8)
            else []
        )
        return not nested and sum(map(len, copied)) <= 50 * len(values)

    return True


def _reject_constant(name: str) -> None:
    raise ValueError(f"{name} is not allowed")


# Python 3.11+ refuses longer integer literals; 3.10 would parse them slowly.
_MAX_INT_DIGITS = 4300


def _parse_int(text: str) -> int:
    if len(text) > _MAX_INT_DIGITS:
        raise ValueError(f"an integer with {len(text):,} digits is not allowed")
    return int(text)


class _Damaged(Exception):
    """Internal: where the document breaks the schema."""


def _need(condition: bool, where: str) -> None:
    if not condition:
        raise _Damaged(where)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _optional_str(value: Any) -> bool:
    return value is None or isinstance(value, str)


def _one_of(value: Any, allowed: set[str]) -> bool:
    """Membership for a value read from the file (which may be unhashable)."""

    return isinstance(value, str) and value in allowed


def _read_document(document: dict[str, Any]) -> SavedSession:
    try:
        return _read_document_checked(document)
    except _Damaged as where:
        raise UploadError(DAMAGED, hint=DAMAGED_HINT, detail=f"At {where}.") from None
    except (
        TypeError,
        ValueError,
        LookupError,
        AttributeError,
        OverflowError,
        RecursionError,
        decimal.InvalidOperation,
    ) as error:
        # The checks above should catch every malformed file; this keeps one
        # they missed from surfacing as a crash instead of a plain refusal.
        raise UploadError(
            DAMAGED, hint=DAMAGED_HINT, detail=f"{type(error).__name__}: {error}"
        ) from None


def _read_document_checked(document: dict[str, Any]) -> SavedSession:
    saved_with: Any = document.get("saved_with")
    _need(isinstance(saved_with, dict), "saved_with")
    _need(isinstance(saved_with.get("visift"), str), "saved_with.visift")
    _need(isinstance(document.get("saved_at"), str), "saved_at")

    source: Any = document.get("source")
    _need(isinstance(source, dict), "source")
    _need(isinstance(source.get("name"), str) and source["name"].strip(), "source.name")
    _need(len(source["name"]) <= 500, "source.name")
    _need(source.get("kind") in ("upload", "sample"), "source.kind")

    notices: Any = document.get("load_notices")
    _need(isinstance(notices, list) and len(notices) <= MAX_NOTICES, "load_notices")
    _need(all(isinstance(notice, str) for notice in notices), "load_notices")

    data: Any = document.get("data")
    _need(isinstance(data, dict), "data")
    rows: Any = data.get("rows")
    columns: Any = data.get("columns")
    _need(_is_int(rows) and 1 <= rows <= MAX_ROWS, "data.rows")
    _need(
        isinstance(columns, list) and 1 <= len(columns) <= MAX_COLUMNS, "data.columns"
    )

    for field in ("rows_in_file", "columns_in_file"):
        _need(_is_int(source.get(field)), f"source.{field}")
    _need(source["rows_in_file"] >= rows, "source.rows_in_file")
    _need(source["columns_in_file"] >= len(columns), "source.columns_in_file")

    frame = {}

    for index, column in enumerate(columns):
        where = f"data.columns[{index}]"
        _need(isinstance(column, dict), where)
        name = column.get("name")
        _need(isinstance(name, str) and name != "", f"{where}.name")
        _need(name not in frame, f"{where}.name (duplicate)")
        values = column.pop("values", None)
        if isinstance(values, pd.Series) and len(values) == rows:
            frame[name] = values  # decoded while the file was parsed
        else:
            frame[name] = _decode_column(column.get("type"), values, rows, where)
        del values  # free the parsed list as the table grows

    df = pd.DataFrame(frame, copy=False)  # the columns are new; no second copy
    _need(df.shape == (rows, len(columns)), "data")

    settings: Any = document.get("settings")
    _need(isinstance(settings, dict), "settings")
    _need(_optional_str(settings.get("target")), "settings.target")

    overrides: Any = settings.get("type_overrides")
    _need(isinstance(overrides, dict), "settings.type_overrides")
    _need(
        all(isinstance(value, str) for value in overrides.values()),
        "settings.type_overrides",
    )

    filters: Any = settings.get("filters")
    _need(isinstance(filters, dict), "settings.filters")
    chart_types: Any = filters.get("chart_types")
    _need(
        chart_types is None
        or (
            isinstance(chart_types, list)
            and all(isinstance(chart, str) for chart in chart_types)
        ),
        "settings.filters.chart_types",
    )
    for field in ("minimum_score", "max_recommendations"):
        _need(
            filters.get(field) is None or _is_int(filters[field]),
            f"settings.filters.{field}",
        )
    _need(
        isinstance(filters.get("show_all_distributions", False), bool),
        "settings.filters.show_all_distributions",
    )

    pins: Any = document.get("pins")
    _need(isinstance(pins, list) and len(pins) <= MAX_SAVED_PINS, "pins")

    for index, pin in enumerate(pins):
        where = f"pins[{index}]"
        _need(isinstance(pin, dict), where)
        _need(pin.get("kind") in PIN_KINDS, f"{where}.kind")
        _need(isinstance(pin.get("chart"), str), f"{where}.chart")
        for field in PIN_FIELDS[1:]:
            _need(_optional_str(pin.get(field)), f"{where}.{field}")
        _need(isinstance(pin.get("title", ""), str), f"{where}.title")

    ignored = _unknown_keys(document, settings, filters, pins)

    # Visift never writes half of a character, and nothing it reads can show one.
    refuse_half_characters(df)
    texts = [
        *df.columns, *notices, *overrides, *overrides.values(), *(chart_types or []),
        *(pin.get(field) for pin in pins for field in (*PIN_FIELDS, "title")),
        source["name"], settings.get("target"), saved_with["visift"],
        document["saved_at"], *ignored,
    ]  # fmt: skip
    _need(
        not any(half_character(text) for text in texts if text),
        "a text with half of a character",
    )

    return {
        "ignored": ignored,
        "df": df,
        "source": dict(source),
        "notices": list(notices),
        "settings": {
            "target": settings.get("target"),
            "type_overrides": dict(overrides),
            "filters": {
                "chart_types": chart_types,
                "minimum_score": filters.get("minimum_score"),
                "max_recommendations": filters.get("max_recommendations"),
                "show_all_distributions": filters.get("show_all_distributions", False),
            },
        },
        "pins": [
            {
                "kind": pin["kind"],
                **{field: pin.get(field) for field in PIN_FIELDS},
                "title": pin.get("title", ""),
            }
            for pin in pins
        ],
        "saved_with": saved_with["visift"],
        "saved_at": document["saved_at"],
    }


_DOCUMENT_KEYS = {
    "format", "format_version", "saved_with", "saved_at", "source",
    "load_notices", "data", "settings", "pins",
}  # fmt: skip
_SETTINGS_KEYS = {"target", "type_overrides", "filters"}
_FILTER_KEYS = {
    "chart_types", "minimum_score", "max_recommendations", "show_all_distributions"
}  # fmt: skip
_PIN_KEYS = {"kind", *PIN_FIELDS, "title"}


def _unknown_keys(
    document: dict[str, Any],
    settings: dict[str, Any],
    filters: dict[str, Any],
    pins: list[dict[str, Any]],
) -> list[str]:
    found = [
        f"{prefix}{key}"
        for prefix, node, known in (
            ("", document, _DOCUMENT_KEYS),
            ("settings.", settings, _SETTINGS_KEYS),
            ("settings.filters.", filters, _FILTER_KEYS),
        )
        for key in node
        if key not in known
    ]
    found += [
        f"pins[{index}].{key}"
        for index, pin in enumerate(pins)
        for key in pin
        if key not in _PIN_KEYS
    ]
    return found


# --------------------------------------------------
# Columns
# --------------------------------------------------

_INT_DTYPES = {"int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"}
_FLOAT_DTYPES = {"float16", "float32", "float64"}
_MASKED_DTYPES = {
    "Int8", "Int16", "Int32", "Int64", "UInt8", "UInt16", "UInt32", "UInt64",
    "Float32", "Float64", "boolean",
}  # fmt: skip
_TIME_UNITS = {"s", "ms", "us", "ns"}
_NP_SCALAR_DTYPES = {"bool", *_INT_DTYPES, *_FLOAT_DTYPES}


def _encode_float(value: float) -> float | str | None:
    if math.isnan(value):
        return None
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    return value


def _decode_float(value: Any, where: str) -> float:
    if value is None:
        return math.nan
    if value == "inf":
        return math.inf
    if value == "-inf":
        return -math.inf
    _need(isinstance(value, (int, float)) and not isinstance(value, bool), where)
    return float(value)


def _tz_spec(tz: Any) -> Any:
    """A JSON-safe spelling of a time zone that DatetimeTZDtype accepts back."""

    if isinstance(tz, dt.timezone) and tz is not dt.timezone.utc:
        offset = tz.utcoffset(None)
        return {"offset_seconds": int(offset.total_seconds())}

    return getattr(tz, "key", None) or getattr(tz, "zone", None) or str(tz)


def _tz_from_spec(spec: Any, where: str) -> Any:
    if isinstance(spec, dict):
        seconds: Any = spec.get("offset_seconds")
        _need(_is_int(seconds) and abs(seconds) < 86_400, where)
        return dt.timezone(dt.timedelta(seconds=seconds))

    _need(isinstance(spec, str) and spec != "", where)
    return spec


def _encode_column(series: pd.Series, name: str) -> tuple[dict[str, Any], list[Any]]:
    dtype = series.dtype
    missing = series.isna().to_numpy()  # noqa: F841 (used below by some kinds)

    if isinstance(dtype, pd.CategoricalDtype):
        categories = pd.Series(dtype.categories)
        category_type, category_values = _encode_column(categories, name)
        column_type = {
            "kind": "category",
            "ordered": bool(dtype.ordered),
            "categories": {"type": category_type, "values": category_values},
        }
        return column_type, series.cat.codes.astype("int64").tolist()

    if isinstance(dtype, pd.StringDtype):
        na_value = getattr(dtype, "na_value", pd.NA)
        column_type = {
            "kind": "string",
            "storage": dtype.storage,
            "na": "NA" if na_value is pd.NA else "nan",
        }
        values = series.astype(object).tolist()
        return column_type, [
            None if gone else value for value, gone in zip(values, missing, strict=True)
        ]

    if isinstance(dtype, pd.DatetimeTZDtype) or (
        isinstance(dtype, np.dtype) and dtype.kind in "mM"
    ):
        if isinstance(dtype, pd.DatetimeTZDtype):
            kind, unit, tz = "datetime", str(dtype.unit), _tz_spec(dtype.tz)
        else:
            kind = "datetime" if dtype.kind == "M" else "timedelta"
            unit, tz = str(np.datetime_data(dtype.str)[0]), None

        if unit not in _TIME_UNITS:
            raise CannotSave(f"{name}: time unit {unit!r} can't be saved.")

        ticks = np.asarray(series.array.asi8 if tz else series.to_numpy().view("int64"))
        values = [
            None if gone else int(tick)
            for tick, gone in zip(ticks, missing, strict=True)
        ]
        return {"kind": kind, "unit": unit, "tz": tz}, values

    if str(dtype) in _MASKED_DTYPES:
        values = []
        for value in series.astype(object).tolist():
            if value is pd.NA:
                values.append(None)
            elif str(dtype) == "boolean":
                values.append(bool(value))
            elif str(dtype).startswith("Float"):
                values.append("nan" if math.isnan(value) else _encode_float(value))
            else:
                values.append(int(value))
        return {"kind": "masked", "dtype": str(dtype)}, values

    if isinstance(dtype, np.dtype) and str(dtype) in _INT_DTYPES:
        return {"kind": "int", "dtype": str(dtype)}, series.tolist()

    if isinstance(dtype, np.dtype) and str(dtype) in _FLOAT_DTYPES:
        return {"kind": "float", "dtype": str(dtype)}, [
            _encode_float(value) for value in series.astype("float64").tolist()
        ]

    if isinstance(dtype, np.dtype) and dtype == np.bool_:
        return {"kind": "bool"}, [bool(value) for value in series.tolist()]

    if isinstance(dtype, np.dtype) and dtype == np.object_:
        return {"kind": "object"}, [
            _encode_value(value, name) for value in series.tolist()
        ]

    raise CannotSave(f"{name}: columns of type {dtype} can't be saved yet.")


def _decode_column(column_type: Any, values: Any, rows: int, where: str) -> pd.Series:
    _need(isinstance(column_type, dict), f"{where}.type")
    _need(isinstance(values, list) and len(values) == rows, f"{where}.values")

    kind = column_type.get("kind")

    if kind == "category":
        categories_spec = column_type.get("categories")
        _need(isinstance(categories_spec, dict), f"{where}.type.categories")
        category_values = categories_spec.get("values")
        _need(isinstance(category_values, list), f"{where}.type.categories")
        categories = _decode_column(
            categories_spec.get("type"),
            category_values,
            len(category_values),
            f"{where}.type.categories",
        )
        _need(
            bool(categories.notna().all()) and categories.is_unique,
            f"{where}.type.categories",
        )
        _need(isinstance(column_type.get("ordered"), bool), f"{where}.type.ordered")
        _need(
            all(_is_int(code) and -1 <= code < len(categories) for code in values),
            f"{where}.values",
        )
        category_dtype = pd.CategoricalDtype(
            pd.Index(categories), ordered=column_type["ordered"]
        )
        return pd.Series(pd.Categorical.from_codes(values, dtype=category_dtype))

    if kind == "string":
        storage = column_type.get("storage")
        na = column_type.get("na")
        _need(storage in ("python", "pyarrow") and na in ("NA", "nan"), f"{where}.type")
        _need(all(_optional_str(value) for value in values), f"{where}.values")
        try:
            dtype: Any = (
                pd.StringDtype(storage, na_value=np.nan)
                if na == "nan"
                else pd.StringDtype(storage)
            )
        except TypeError:  # pandas before 2.3 has no na_value
            dtype = pd.StringDtype(storage)
        except ImportError:  # saved with pyarrow, reopened without it
            return _decode_column(
                {**column_type, "storage": "python"}, values, rows, where
            )
        if isinstance(values, _Utf8):
            if storage == "pyarrow":
                return pd.Series(dtype.__from_arrow__(values.to_arrow()))
            values = list(values.texts())
        return pd.Series(values, dtype=dtype)

    if kind in ("datetime", "timedelta"):
        unit = column_type.get("unit")
        _need(_one_of(unit, _TIME_UNITS), f"{where}.type.unit")
        _need(
            all(value is None or _is_int(value) for value in values), f"{where}.values"
        )
        nat = np.iinfo(np.int64).min
        _need(
            all(
                value is None or nat < value <= np.iinfo(np.int64).max
                for value in values
            ),
            f"{where}.values",
        )
        ticks = np.array(
            [nat if value is None else value for value in values], dtype="int64"
        )
        letter = "M" if kind == "datetime" else "m"
        series = pd.Series(ticks.view(f"{letter}8[{unit}]"))
        tz = column_type.get("tz")
        if tz is not None:
            _need(kind == "datetime", f"{where}.type.tz")
            try:
                series = series.dt.tz_localize("UTC").dt.tz_convert(
                    _tz_from_spec(tz, f"{where}.type.tz")
                )
            except (ValueError, KeyError, LookupError) as error:
                raise _Damaged(f"{where}.type.tz ({error})") from None
        return series

    if kind == "masked":
        name = column_type.get("dtype")
        _need(_one_of(name, _MASKED_DTYPES), f"{where}.type.dtype")
        decoded: list[Any] = []
        for value in values:
            if value is None:
                decoded.append(pd.NA)
            elif name == "boolean":
                _need(isinstance(value, bool), f"{where}.values")
                decoded.append(value)
            elif name.startswith("Float"):
                decoded.append(
                    math.nan if value == "nan" else _decode_float(value, where)
                )
            else:
                _need(_is_int(value), f"{where}.values")
                decoded.append(value)
        try:
            return pd.Series(pd.array(decoded, dtype=name))
        except (TypeError, ValueError, OverflowError):
            raise _Damaged(f"{where}.values") from None

    if kind == "int":
        name = column_type.get("dtype")
        _need(_one_of(name, _INT_DTYPES), f"{where}.type.dtype")
        _need(all(_is_int(value) for value in values), f"{where}.values")
        info = np.iinfo(name)
        _need(all(info.min <= value <= info.max for value in values), f"{where}.values")
        return pd.Series(np.array(values, dtype=name))

    if kind == "float":
        name = column_type.get("dtype")
        _need(_one_of(name, _FLOAT_DTYPES), f"{where}.type.dtype")
        floats = [_decode_float(value, f"{where}.values") for value in values]
        return pd.Series(np.array(floats, dtype="float64").astype(name))

    if kind == "bool":
        _need(all(isinstance(value, bool) for value in values), f"{where}.values")
        return pd.Series(np.array(values, dtype=bool))

    if kind == "object":
        cells = np.empty(rows, dtype=object)
        texts = values.texts() if isinstance(values, _Utf8) else values
        for index, value in enumerate(texts):
            cells[index] = _decode_value(value, f"{where}.values")
        return pd.Series(cells, dtype=object)

    raise _Damaged(f"{where}.type.kind")


def _check_round_trip(original: pd.Series, decoded: pd.Series) -> None:
    name = original.name

    if str(original.dtype) != str(decoded.dtype):
        raise CannotSave(f"{name}: type {original.dtype} doesn't round-trip.")

    if original.dtype == np.object_:
        for before, after in zip(original.tolist(), decoded.tolist(), strict=True):
            if not _same_value(before, after):
                raise CannotSave(f"{name}: value {before!r} doesn't round-trip.")
        return

    try:
        pd.testing.assert_series_equal(
            original.reset_index(drop=True).rename(str(name)),
            decoded.set_axis(range(len(decoded))).rename(str(name)),
            check_exact=True,
            check_dtype=False,
            check_categorical=True,
        )
    except AssertionError:
        raise CannotSave(f"{name}: values don't round-trip exactly.") from None


def _same_value(before: Any, after: Any) -> bool:
    if type(before) is not type(after):
        return False
    if isinstance(before, float) and math.isnan(before):
        return math.isnan(after)
    if isinstance(before, (list, tuple)):
        return len(before) == len(after) and all(map(_same_value, before, after))
    if isinstance(before, dict):
        return list(before) == list(after) and all(
            _same_value(before[key], after[key]) for key in before
        )
    if before is pd.NA or before is pd.NaT:
        return after is before
    if isinstance(before, (dt.datetime, dt.time)):
        return before == after and str(before.tzinfo) == str(after.tzinfo)
    return bool(before == after)


# --------------------------------------------------
# Values of object columns (tagged where JSON alone would be ambiguous)
# --------------------------------------------------


def _encode_value(value: Any, name: str) -> Any:
    if value is None or isinstance(value, (str, bool)):
        return value

    if value is pd.NA:
        return {"$": "NA"}

    if value is pd.NaT:
        return {"$": "NaT"}

    if isinstance(value, int):
        return value

    if isinstance(value, float):
        if math.isnan(value):
            return {"$": "nan"}
        if math.isinf(value):
            return {"$": "float", "v": _encode_float(value)}
        return value

    if isinstance(value, np.generic) and not isinstance(
        value, (np.datetime64, np.timedelta64)
    ):
        item = value.item()
        if isinstance(item, float):
            item = _encode_float(item) if not math.isnan(item) else "nan"
        return {"$": "np", "dtype": str(value.dtype), "v": item}

    if isinstance(value, pd.Timestamp):
        return {
            "$": "timestamp",
            "ns": int(value.value),
            "unit": value.unit,
            "tz": None if value.tzinfo is None else _tz_spec(value.tzinfo),
        }

    if isinstance(value, pd.Timedelta):
        return {"$": "pd_timedelta", "ns": int(value.value), "unit": value.unit}

    if isinstance(value, dt.datetime):
        if value.tzinfo is not None and not isinstance(value.tzinfo, dt.timezone):
            raise CannotSave(
                f"{name}: a date with time zone {value.tzinfo} can't be saved."
            )
        return {"$": "datetime", "v": value.isoformat()}

    if isinstance(value, dt.date):
        return {"$": "date", "v": value.isoformat()}

    if isinstance(value, dt.time):
        if value.tzinfo is not None:
            raise CannotSave(f"{name}: a time of day with a time zone can't be saved.")
        return {"$": "time", "v": value.isoformat()}

    if isinstance(value, dt.timedelta):
        return {
            "$": "timedelta",
            "us": (value.days * 86_400 + value.seconds) * 1_000_000
            + value.microseconds,
        }

    if isinstance(value, decimal.Decimal):
        return {"$": "decimal", "v": str(value)}

    if isinstance(value, (list, tuple)):
        return {
            "$": "list" if isinstance(value, list) else "tuple",
            "v": [_encode_value(item, name) for item in value],
        }

    if isinstance(value, dict):
        return {
            "$": "dict",
            "v": [
                [_encode_value(key, name), _encode_value(item, name)]
                for key, item in value.items()
            ],
        }

    raise CannotSave(
        f"{name}: values of type {type(value).__name__} can't be saved yet."
    )


def _decode_value(value: Any, where: str) -> Any:
    if value is None or isinstance(value, (str, bool, int, float)):
        return value

    _need(isinstance(value, dict) and isinstance(value.get("$"), str), where)
    tag = value["$"]
    payload = value.get("v")

    try:
        if tag == "NA":
            return pd.NA
        if tag == "NaT":
            return pd.NaT
        if tag == "nan":
            return math.nan
        if tag == "float":
            _need(payload in ("inf", "-inf"), where)
            return _decode_float(payload, where)
        if tag == "np":
            _need(_one_of(value.get("dtype"), _NP_SCALAR_DTYPES), where)
            dtype = np.dtype(value["dtype"])
            if dtype.kind == "f":
                payload = (
                    math.nan if payload == "nan" else _decode_float(payload, where)
                )
            else:
                _need(isinstance(payload, (bool, int)), where)
            return dtype.type(payload)
        if tag == "timestamp":
            ns = value.get("ns")
            unit = value.get("unit")
            _need(_is_int(ns) and _one_of(unit, _TIME_UNITS), where)
            stamp = pd.Timestamp(ns, unit="ns")
            if value.get("tz") is not None:
                stamp = stamp.tz_localize("UTC").tz_convert(
                    _tz_from_spec(value["tz"], where)
                )
            return stamp.as_unit(unit)
        if tag == "pd_timedelta":
            ns = value.get("ns")
            unit = value.get("unit")
            _need(_is_int(ns) and _one_of(unit, _TIME_UNITS), where)
            return pd.Timedelta(ns, unit="ns").as_unit(unit)
        if tag == "datetime":
            _need(isinstance(payload, str), where)
            return dt.datetime.fromisoformat(payload)
        if tag == "date":
            _need(isinstance(payload, str), where)
            return dt.date.fromisoformat(payload)
        if tag == "time":
            _need(isinstance(payload, str), where)
            return dt.time.fromisoformat(payload)
        if tag == "timedelta":
            micros = value.get("us")
            _need(_is_int(micros), where)
            return dt.timedelta(microseconds=micros)
        if tag == "decimal":
            _need(isinstance(payload, str), where)
            return decimal.Decimal(payload)
        if tag in ("list", "tuple"):
            _need(isinstance(payload, list), where)
            items = [_decode_value(item, where) for item in payload]
            return items if tag == "list" else tuple(items)
        if tag == "dict":
            _need(isinstance(payload, list), where)
            result = {}
            for pair in payload:
                _need(isinstance(pair, list) and len(pair) == 2, where)
                key = _decode_value(pair[0], where)
                try:
                    result[key] = _decode_value(pair[1], where)
                except TypeError:
                    raise _Damaged(where) from None
            return result
    except (
        TypeError,
        ValueError,
        LookupError,  # includes an unknown time zone
        OverflowError,
        decimal.InvalidOperation,
    ):
        raise _Damaged(where) from None

    raise _Damaged(f"{where} (unknown tag {tag!r})")
