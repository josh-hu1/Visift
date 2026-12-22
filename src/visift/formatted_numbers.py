"""
Numbers written as text with a currency sign or thousands separators:
"$1,234.50", "-€1.234,50", "(1,234.50)", "1 234,50 €".

A text column is read as numbers only when every non-missing value is such a
number in one consistent format: the same currency sign (or none), and one
way of writing separators, either US ("1,234.50") or European ("1.234,50" or
"1 234,50"). Anything else keeps the column as text, unchanged:

- a value that isn't a number ("call us"), so nothing is silently dropped;
- two currencies ("$12" and "€15");
- separators that read two ways ("1,234" is 1234 in the US and 1.234 in
  Europe) with no value in the column that settles which;
- integers with a leading zero ("$0123"), which are codes, not amounts;
- digits grouped by spaces or dots with no currency sign or decimal comma
  ("612 345 678"), which is also how phone numbers are written;
- columns with no currency sign or separator at all, which were text for
  another reason.

Missing-value spellings follow pandas' read_csv defaults ("N/A", "NA", "null",
"" and the rest), so a column reads the same whatever file format it came in.
"""

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

# pandas' read_csv default na_values (pandas._libs.parsers.STR_NA_VALUES);
# a test keeps the two in step.
MISSING_SPELLINGS = frozenset(
    {
        "",
        "#N/A",
        "#N/A N/A",
        "#NA",
        "-1.#IND",
        "-1.#QNAN",
        "-NaN",
        "-nan",
        "1.#IND",
        "1.#QNAN",
        "<NA>",
        "N/A",
        "NA",
        "NULL",
        "NaN",
        "None",
        "n/a",
        "nan",
        "null",
    }
)

_CURRENCY = r"(?:[A-Z]{1,2}\$|\$|€|£|¥|₹)"
_SPACES = "   "
_VALUE = re.compile(
    rf"(?P<sign1>[-−])?\s*(?P<cur1>{_CURRENCY})?\s*(?P<sign2>[-−])?\s*"
    rf"(?P<body>\d[\d.,{_SPACES}]*)\s*(?P<cur2>{_CURRENCY})?"
)

US = "US"  # 1,234.50
EU = "EU"  # 1.234,50 or 1 234,50

_US_GROUPED = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?")
_US_DECIMAL = re.compile(r"\d+\.\d+")
_EU_GROUPED = re.compile(rf"\d{{1,3}}(?:([.{_SPACES}])\d{{3}})(?:\1\d{{3}})*(?:,\d+)?")
_EU_DECIMAL = re.compile(r"\d+,\d+")
_PLAIN = re.compile(r"\d+")


@dataclass(frozen=True)
class _Reading:
    currency: str | None
    # Format -> value under that format. Both formats for a plain integer.
    values: dict[str, float]
    formatted: bool  # carries a currency sign or a thousands/decimal comma
    body: str


def _read_value(text: str) -> _Reading | None:
    """One value read as a number, or None when it isn't one."""

    text = text.strip()
    negative = False
    if text.startswith("(") and text.endswith(")"):
        negative = True
        text = text[1:-1].strip()

    match = _VALUE.fullmatch(text)
    if match is None:
        return None
    if match["cur1"] and match["cur2"]:
        return None
    signs = bool(match["sign1"]) + bool(match["sign2"])
    if signs > 1 or (signs and negative):
        return None
    negative = negative or signs == 1

    body = match["body"].strip(_SPACES)
    values: dict[str, float] = {}
    if _PLAIN.fullmatch(body):
        values = {US: float(body), EU: float(body)}
    else:
        if _US_GROUPED.fullmatch(body) or _US_DECIMAL.fullmatch(body):
            values[US] = float(body.replace(",", ""))
        if _EU_GROUPED.fullmatch(body) or _EU_DECIMAL.fullmatch(body):
            plain = re.sub(rf"[.{_SPACES}]", "", body).replace(",", ".")
            values[EU] = float(plain)
        if not values:
            return None

    if negative:
        values = {key: -value for key, value in values.items()}
    currency = match["cur1"] or match["cur2"]
    # Evidence of formatting: a currency sign, a comma, a space grouping or
    # repeated dot groups. A plain "12.50" is not: pandas would already have
    # read it, so text like that is text for another reason.
    formatted = (
        currency is not None
        or "," in body
        or any(space in body for space in _SPACES)
        or body.count(".") > 1
    )
    return _Reading(currency, values, formatted, body)


def _leading_zero(reading: _Reading) -> bool:
    integer = re.split(rf"[.,{_SPACES}]", reading.body)[0]
    return len(integer) > 1 and integer.startswith("0")


@dataclass(frozen=True)
class Conversion:
    values: pd.Series  # floats (or ints), NaN where the value was missing
    currency: str | None
    style: str  # US or EU
    missing_spellings: int  # values such as "N/A" read as missing here


def read_formatted_numbers(series: pd.Series) -> Conversion | str | None:
    """
    The column as numbers when every non-missing value is a number in one
    consistent, unambiguous format with a currency sign or separators.

    Otherwise the column stays as it is, and the result says why when it
    looks like amounts (most values read as formatted numbers): a short
    reason such as "it mixes $ and €". None when it doesn't look like amounts.
    """

    if not (
        pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)
    ):
        return None

    readings: list[_Reading | None] = []
    spelled_missing = 0
    unread = 0
    first_unread = ""
    for value in series:
        if not isinstance(value, str):
            if pd.isna(value):
                readings.append(None)
                continue
            return None  # a real number or another type mixed in: leave it
        if value.strip() in MISSING_SPELLINGS:
            spelled_missing += 1
            readings.append(None)
            continue
        reading = _read_value(value)
        if reading is None:
            if not unread:
                first_unread = value
            unread += 1
        readings.append(reading)

    found = [reading for reading in readings if reading is not None]
    formatted = [reading for reading in found if reading.formatted]
    if not formatted:
        return None
    looks_like_amounts = len(found) >= 0.8 * (len(found) + unread)
    if not looks_like_amounts:
        return None

    if unread:
        return f"some values aren't numbers (such as {first_unread.strip()!r})"

    codes = [reading for reading in found if _leading_zero(reading)]
    if codes:
        return f"values such as {codes[0].body!r} start with 0, like codes"

    currencies = sorted({r.currency for r in found if r.currency is not None})
    if len(currencies) > 1:
        return f"it mixes {' and '.join(currencies)}"

    styles = {US, EU}
    for reading in found:
        styles &= set(reading.values)
    if not styles:
        return "it mixes 1,234.50 and 1.234,50 styles"
    if len(styles) == 2:
        # Every value reads both ways. That is only safe when the two
        # readings agree (no separators at all, e.g. "$12", "$40").
        split = next(
            (reading for reading in found if len(set(reading.values.values())) > 1),
            None,
        )
        if split is not None:
            us, eu = split.values[US], split.values[EU]
            return f"{split.body} could be {us:g} or {eu:g}"
        style = US
    else:
        (style,) = styles
    if style == EU and not currencies and not any("," in r.body for r in found):
        # Digits grouped by spaces or dots with no currency and no decimal
        # comma are also how phone numbers and codes are written
        # ("612 345 678"), so they are not taken for amounts.
        grouped = next(r for r in found if r.formatted)
        return f"values such as {grouped.body!r} could be numbers or codes"

    numbers = np.array(
        [np.nan if reading is None else reading.values[style] for reading in readings]
    )
    result = pd.Series(numbers, index=series.index, name=series.name)
    decimal = "." if style == US else ","
    if not np.isnan(numbers).any() and not any(
        decimal in reading.body for reading in found
    ):
        result = result.astype("int64")  # "$12" reads as 12, "$12.00" as 12.0

    return Conversion(
        values=result,
        currency=currencies[0] if currencies else None,
        style=style,
        missing_spellings=spelled_missing,
    )
