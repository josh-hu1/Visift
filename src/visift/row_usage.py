"""
Row usage: how many of the analyzed table's rows a chart draws on, which rows
it leaves out and why, and what it does with the rows it uses.

Counts only, taken from the frame the chart is drawn from
(visift.visualization.renderer.chart_data). Four kinds of fact are kept apart
and never added into one number:

- excluded: rows whose value in a chart column is empty, unreadable as a
  number or date, or infinite;
- not drawn: rows that passed those checks but are left off the drawing for a
  stated display reason (a histogram's far tails beyond the display range);
- sampled: a scatter draws a fixed-seed random subset of the rows it uses;
- aggregated: the rows used are averaged, counted, binned or cross-tabulated
  into fewer marks.

Nothing here says why values are absent or what leaving rows out does to a
result: the wording is fixed templates around counts and column names.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from visift.value_normalization import (
    coerce_numeric_or_boolean,
    infinite_mask,
    to_datetimes,
)

ColumnKind = Literal["any", "numeric", "numeric_or_boolean", "datetime"]

# Parts of the line are joined with this; a line is wrapped between parts (and
# between the reasons of one part) once it would pass WRAP_CHARACTERS, so it
# fits a half-width card.
SEPARATOR = " · "
WRAP_CHARACTERS = 62


@dataclass(frozen=True)
class RowUsage:
    """
    available: rows in the analyzed table.
    used: rows behind the drawn marks (and any computed line).
    excluded: (reason, rows) for rows dropped for an empty, unreadable or
        infinite value, each row counted once.
    not_drawn: (reason, rows) for usable rows left off the drawing for a
        display reason.
    drawn: points drawn, when a scatter shows a random sample of `used`.
    trend_rows: rows the trend line is fitted on, when a sampled scatter
        computes one.
    aggregation: how the rows used became the marks ("averaged into 2 bars,
        one per Sex"), or None when every row is its own mark.
    marks: number of bars, points, bins, boxes or cells, when aggregated.
    empty_periods: weeks or months with no rows, which get no point.
    period: "week" or "month" when empty_periods is set.

    Always: used + sum(excluded) + sum(not_drawn) == available.
    """

    available: int
    used: int
    excluded: tuple[tuple[str, int], ...] = ()
    not_drawn: tuple[tuple[str, int], ...] = ()
    drawn: int | None = None
    trend_rows: int | None = None
    aggregation: str | None = None
    marks: int | None = None
    empty_periods: int = 0
    period: str | None = None

    @property
    def excluded_total(self) -> int:
        return sum(count for _, count in self.excluded)

    @property
    def not_drawn_total(self) -> int:
        return sum(count for _, count in self.not_drawn)

    def parts(self) -> list[str]:
        """The line's parts, in order (see text())."""

        available, used = self.available, self.used

        if available == 0:
            return ["No rows available"]

        if used == available:
            head = (
                f"All {available:,} rows used" if available > 1 else "1 of 1 row used"
            )
        else:
            head = f"{used:,} of {available:,} {_rows(available)} used"

        parts = [head]

        if self.excluded:
            parts.append(_listed("excluded", self.excluded))

        if self.not_drawn:
            parts.append(_listed("not drawn", self.not_drawn))

        if self.drawn is not None:
            sampled = f"{self.drawn:,} drawn (fixed-seed random sample)"
            if self.trend_rows is not None:
                sampled += f"; trend line uses all {self.trend_rows:,}"
            parts.append(sampled)

        if self.aggregation and used > 0:
            parts.append(self.aggregation)

        if self.empty_periods and self.period:
            word = self.period if self.empty_periods == 1 else f"{self.period}s"
            parts.append(f"{self.empty_periods:,} {word} with no rows skipped")

        return parts

    def text(self) -> str:
        """One line: '1,045 of 1,309 rows used · 264 excluded: 263 no Age ...'."""

        return SEPARATOR.join(self.parts())

    def wrapped(self, width: int = WRAP_CHARACTERS) -> list[str]:
        """text() broken into lines of about `width` characters, between parts."""

        return wrap_parts(self.parts(), width)

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly: counts, reasons as {"reason", "rows"} lists, and text."""

        return {
            "available": self.available,
            "used": self.used,
            "excluded": [{"reason": r, "rows": n} for r, n in self.excluded],
            "not_drawn": [{"reason": r, "rows": n} for r, n in self.not_drawn],
            "drawn": self.drawn,
            "trend_rows": self.trend_rows,
            "aggregation": self.aggregation,
            "marks": self.marks,
            "empty_periods": self.empty_periods,
            "text": self.text(),
        }


def wrap_parts(parts: list[str], width: int = WRAP_CHARACTERS) -> list[str]:
    """
    Parts joined with SEPARATOR into lines of about `width` characters,
    breaking between parts (and between the reasons of a long part).
    """

    lines: list[str] = []
    current = ""

    for part in parts:
        pieces = _split_long(part, width)
        for index, piece in enumerate(pieces):
            joiner = SEPARATOR if index == 0 else " "
            candidate = f"{current}{joiner}{piece}" if current else piece
            if current and len(candidate) > width:
                lines.append(current)
                current = piece
            else:
                current = candidate

    if current:
        lines.append(current)

    return lines


def _rows(count: int) -> str:
    return "row" if count == 1 else "rows"


def _listed(label: str, reasons: tuple[tuple[str, int], ...]) -> str:
    total = sum(count for _, count in reasons)
    if len(reasons) == 1:
        return f"{total:,} {label}: {reasons[0][0]}"
    listed = ", ".join(f"{count:,} {reason}" for reason, count in reasons)
    return f"{total:,} {label}: {listed}"


def _split_long(part: str, width: int) -> list[str]:
    """
    A part longer than width, split after its commas (the reasons), and a
    reason still longer than width split between its words, so that no line
    is longer than width unless a single word is.
    """

    if len(part) <= width:
        return [part]
    pieces = part.split(", ")
    pieces = [
        piece + ("," if i < len(pieces) - 1 else "") for i, piece in enumerate(pieces)
    ]
    return [
        word
        for piece in pieces
        for word in (piece.split(" ") if len(piece) > width else [piece])
    ]


def column_faults(
    series: pd.Series, kind: ColumnKind
) -> tuple[pd.Series, np.ndarray, np.ndarray, np.ndarray]:
    """
    The column converted as a chart of this kind reads it, and three masks
    over its rows: empty (no value in the source), unreadable (a value the
    conversion can't read as a number or date) and infinite (+/-inf in a
    numeric kind, or in a float column of kind any). The masks don't overlap.
    """

    empty = series.isna().to_numpy()

    if kind == "any":
        converted = series
    elif kind == "numeric":
        converted = pd.to_numeric(series, errors="coerce")
    elif kind == "numeric_or_boolean":
        converted = coerce_numeric_or_boolean(series)
    elif kind == "datetime":
        converted = to_datetimes(series)
    else:  # pragma: no cover - a programming error, not data
        raise ValueError(f"unknown column kind {kind!r}")

    unreadable = converted.isna().to_numpy() & ~empty

    if kind in ("numeric", "numeric_or_boolean"):
        values = pd.to_numeric(converted, errors="coerce").to_numpy(
            dtype=float, na_value=np.nan
        )
        infinite = np.isinf(values)
    elif kind == "any":
        # A numeric column used as categories: +/-inf is no category. Text
        # such as "inf" in a text column stays a label.
        infinite = infinite_mask(series)
    else:
        infinite = np.zeros(len(series), dtype=bool)

    return converted, empty, unreadable, infinite


def usable_rows(
    df: pd.DataFrame,
    kinds: Mapping[Hashable, ColumnKind],
    label: Callable[[Hashable], str] = str,
) -> tuple[pd.DataFrame, tuple[tuple[str, int], ...]]:
    """
    The chart columns of df (in the order of kinds), converted as the chart
    reads them, keeping the rows where every one holds a usable value; and the
    rows dropped, by reason.

    kinds: "any" (any non-empty value), "numeric" (pd.to_numeric),
    "numeric_or_boolean" (coerce_numeric_or_boolean: yes/no text as 1/0) or
    "datetime" (pd.to_datetime; a time of day with no date, such as "12:30",
    is unreadable). Numeric kinds also drop +/-inf.

    A row is counted once, under the first check it fails: columns in the
    order given, and for each column empty, then unreadable, then infinite.
    """

    columns = list(kinds)
    frame = df[columns].copy()
    keep = np.ones(len(frame), dtype=bool)
    excluded: list[tuple[str, int]] = []

    for column, kind in kinds.items():
        name = label(column)
        (converted, empty, unreadable, infinite) = column_faults(frame[column], kind)

        checks = (
            (f"no {name} value", empty),
            (f"{name} not a {'date' if kind == 'datetime' else 'number'}", unreadable),
            (f"{name} infinite", infinite),
        )

        for reason, failed in checks:
            hit = int((failed & keep).sum())
            if hit:
                excluded.append((reason, hit))
            keep &= ~failed

        frame[column] = converted

    return frame[keep], tuple(excluded)
