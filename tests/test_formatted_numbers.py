"""Text columns of amounts ("$1,234.50", "1.234,50 €") read as numbers only
when the whole column is one consistent, unambiguous format."""

import math

import numpy as np
import pandas as pd
import pytest
from pandas._libs.parsers import STR_NA_VALUES

from visift import recommend
from visift.formatted_numbers import (
    EU,
    MISSING_SPELLINGS,
    US,
    Conversion,
    read_formatted_numbers,
)
from visift.io import load_table


def _read(values):
    return read_formatted_numbers(pd.Series(values, dtype=object))


def _numbers(values):
    result = _read(values)
    assert isinstance(result, Conversion), result
    return result


def _same(actual, expected):
    assert len(actual) == len(expected)
    for a, e in zip(actual, expected, strict=True):
        assert (math.isnan(a) and math.isnan(e)) or a == e, (actual, expected)


def test_missing_spellings_match_pandas_read_csv_defaults():
    assert MISSING_SPELLINGS == frozenset(STR_NA_VALUES)


@pytest.mark.parametrize(
    ("values", "expected", "style"),
    [
        (["$1,234.50", "$12.00", "$1,000,000.25"], [1234.5, 12.0, 1000000.25], US),
        (["1,234.50", "12.75", "980.00"], [1234.5, 12.75, 980.0], US),
        (["€1.234,50", "€12,00", "€1.000.000,25"], [1234.5, 12.0, 1000000.25], EU),
        (["1.234,50 €", "12,00 €", "7,5 €"], [1234.5, 12.0, 7.5], EU),
        (["1 234,50", "12,00", "1 000 000,25"], [1234.5, 12.0, 1000000.25], EU),
        (["1 234,50 €", "12,00 €"], [1234.5, 12.0], EU),
        (["£12.50", "£7.25"], [12.5, 7.25], US),
        (["US$12.50", "US$1,207.25"], [12.5, 1207.25], US),
    ],
)
def test_us_and_decimal_comma_formats(values, expected, style):
    result = _numbers(values)
    assert result.style == style
    _same(result.values.tolist(), expected)


def test_style_settled_by_one_value_applies_to_the_whole_column():
    # "1,234" alone reads two ways; "5,678.10" can only be US.
    _same(_numbers(["$1,234", "$5,678.10"]).values.tolist(), [1234.0, 5678.1])
    # ... and "12,5" can only be a decimal comma.
    _same(_numbers(["€1,234", "€12,5"]).values.tolist(), [1.234, 12.5])


@pytest.mark.parametrize(
    ("text", "number"),
    [
        ("-$5.25", -5.25),
        ("$-5.25", -5.25),
        ("−$5.25", -5.25),
        ("($1,000.00)", -1000.0),
        ("- $5.25", -5.25),
        ("-5,25 €", -5.25),
    ],
)
def test_negatives(text, number):
    other = "$1.50" if "$" in text else "1,50 €"
    assert _numbers([text, other]).values.iloc[0] == number


@pytest.mark.parametrize("text", ["--$5", "(-$5)", "$5$", "$€5"])
def test_doubled_signs_are_not_numbers(text):
    assert _read([text, "$1.50", "$2.50", "$3.50", "$4.50"]) == (
        f"some values aren't numbers (such as {text!r})"
    )


def test_blanks_and_na_spellings_are_missing_and_counted():
    result = _numbers(["$1.50", "", "  ", "N/A", "n/a", "NULL", None, np.nan, "$2"])
    _same(result.values.tolist(), [1.5] + [math.nan] * 7 + [2.0])
    assert result.missing_spellings == 5  # "", "  ", N/A, n/a, NULL


def test_whole_dollar_amounts_stay_integers():
    result = _numbers(["$12", "$40", "$1200"])
    assert result.values.dtype == "int64"
    assert result.values.tolist() == [12, 40, 1200]
    assert _numbers(["$12.00", "$40.00"]).values.dtype == "float64"
    assert _numbers(["$12", None]).values.dtype == "float64"


@pytest.mark.parametrize(
    "bad", ["call us", "$12abc", "1,23,456", "$1,2345.00", "12.345.6", "5%"]
)
def test_a_malformed_value_keeps_the_whole_column_as_text(bad):
    values = ["$1,234.50", "$12.00", "$3.10", "$4.20", bad]
    reason = _read(values)
    assert reason == f"some values aren't numbers (such as {bad!r})"


def test_mixed_currencies_are_kept():
    assert _read(["$12.50", "€15,00", "$3.00"]) == "it mixes $ and €"
    assert _read(["$12.50", "£15.00"]) == "it mixes $ and £"


def test_mixed_separator_styles_are_kept():
    assert _read(["1,234.50", "1.234,50"]) == "it mixes 1,234.50 and 1.234,50 styles"


@pytest.mark.parametrize(
    ("values", "reason"),
    [
        (["$1,234", "$5,678"], "1,234 could be 1234 or 1.234"),
        (["1,500", "2,250", "12"], "1,500 could be 1500 or 1.5"),
        (["€1.234", "€5"], "1.234 could be 1.234 or 1234"),
    ],
)
def test_ambiguous_separators_are_kept(values, reason):
    assert _read(values) == reason


@pytest.mark.parametrize(
    "values", [["$0123", "$0456"], ["0012,50 €", "12,50 €"], ["01 234", "12 345"]]
)
def test_leading_zero_identifiers_are_kept(values):
    reason = _read(values)
    assert isinstance(reason, str) and "start with 0, like codes" in reason


@pytest.mark.parametrize(
    "values", [["612 345 678", "699 001 234"], ["612.345.678", "699.001.234"]]
)
def test_grouped_digits_without_currency_or_decimals_are_kept(values):
    assert _read(values) == f"values such as {values[0]!r} could be numbers or codes"


def test_grouped_digits_with_a_currency_or_decimal_comma_are_amounts():
    _same(_numbers(["612 345 €", "1 000 €"]).values.tolist(), [612345.0, 1000.0])
    _same(_numbers(["1 234 567", "12,5"]).values.tolist(), [1234567.0, 12.5])


def test_zero_point_amounts_are_not_codes():
    _same(_numbers(["$0.50", "$0.05", "$10.00"]).values.tolist(), [0.5, 0.05, 10.0])


@pytest.mark.parametrize(
    "values",
    [
        ["12.5", "abc", "7.25"],  # ordinary text column
        ["C00012", "C00013"],  # identifiers
        ["5%", "10%"],  # percentages are a separate format
        ["12.5", "3.25"],  # no currency or separator
        ["0123", "0456"],  # zero-padded codes, no formatting at all
        ["$12", "see notes", "TBD", "unknown", "n/k"],  # mostly words
    ],
)
def test_columns_that_dont_look_like_amounts_are_left_alone(values):
    assert _read(values) is None


def test_numeric_and_mixed_type_columns_are_left_alone():
    assert read_formatted_numbers(pd.Series([1.5, 2.5])) is None
    assert _read(["$12", 4.0]) is None


def test_pandas_string_dtype_is_read():
    series = pd.Series(["$1,234.50", None, "$5.00"], dtype="string")
    _same(_numbers(series).values.tolist(), [1234.5, math.nan, 5.0])


def test_index_and_name_are_kept():
    series = pd.Series(["$1", "$2"], index=[7, 9], name="Spend", dtype=object)
    result = read_formatted_numbers(series)
    assert isinstance(result, Conversion)
    assert result.values.index.tolist() == [7, 9]
    assert result.values.name == "Spend"


# Loader -----------------------------------------------------------------


def _load(text: str, filename: str = "data.csv"):
    return load_table(text.encode("utf-8"), filename)


def test_upload_reads_currency_column_and_says_so():
    text = 'id,spend\nC001,"$1,234.50"\nC002,$7\nC003,$12.00\nC004,"($5.00)"\n'
    table = _load(text)
    df = table["df"]
    _same(df["spend"].tolist(), [1234.5, 7.0, 12.0, -5.0])
    assert df["id"].tolist() == ["C001", "C002", "C003", "C004"]
    assert "Read “spend” as numbers (written like $1,234.50)." in table["notices"]


@pytest.mark.parametrize(
    ("text", "filename"),
    [
        # read_csv has already made "" and "N/A" missing ...
        ("id,spend\n1,$4.50\n2,\n3,N/A\n4,$1.00\n", "data.csv"),
        # ... JSON keeps them as text for this module to read.
        (
            '[{"id": 1, "spend": "$4.50"}, {"id": 2, "spend": ""},'
            ' {"id": 3, "spend": "N/A"}, {"id": 4, "spend": "$1.00"}]',
            "data.json",
        ),
    ],
)
def test_upload_counts_blank_and_na_values_in_the_notice(text, filename):
    table = _load(text, filename)
    assert (
        "Read “spend” as numbers (written like $4.50). "
        "2 blank or N/A value(s) count as missing." in table["notices"]
    )
    _same(table["df"]["spend"].tolist(), [4.5, math.nan, math.nan, 1.0])


def test_upload_reads_decimal_comma_amounts_in_semicolon_files():
    text = "region;revenue\nNorth;1.234,50 €\nSouth;99,25 €\nEast;-10,00 €\n"
    df = _load(text)["df"]
    _same(df["revenue"].tolist(), [1234.5, 99.25, -10.0])


@pytest.mark.parametrize(
    ("values", "reason"),
    [
        (["$12.50", "€15,00", "$3.00"], "it mixes $ and €"),
        (["$1,234", "$5,678", "$9,000"], "1,234 could be 1234 or 1.234"),
        (["$0123", "$0456", "$0789"], "values such as '0123' start with 0, like codes"),
        (["$1.50", "$2.50", "$3.50", "$4.50", "ask"], "some values aren't numbers"),
    ],
)
def test_upload_keeps_unclear_columns_as_text_and_says_why(values, reason):
    rows = "\n".join(f'{i},"{value}"' for i, value in enumerate(values))
    table = _load("id,amount\n" + rows + "\n")
    kept = [n for n in table["notices"] if n.startswith("Kept “amount” as text: ")]
    assert len(kept) == 1 and reason in kept[0]
    assert table["df"]["amount"].tolist() == values


def test_upload_leaves_ordinary_columns_untouched():
    text = "code,name,score\n007,Anna,3.5\n012,Björn,4.0\n"
    table = _load(text)
    assert not any("as numbers" in n or "as text" in n for n in table["notices"])
    assert table["df"]["score"].tolist() == [3.5, 4.0]


def test_converted_column_is_typed_and_charted():
    rng = np.random.default_rng(3)
    spend = rng.uniform(5, 2000, 120)
    churned = np.where(spend + rng.normal(0, 300, 120) > 1000, "Yes", "No")
    lines = ["Spend,Region,Churned"]
    for i, (amount, outcome) in enumerate(zip(spend, churned, strict=True)):
        lines.append(f'"${amount:,.2f}",{"NSEW"[i % 4]},{outcome}')
    df = _load("\n".join(lines) + "\n")["df"]
    result = recommend(df, target="Churned", top=None)
    types = {
        p["name"]: p["semantic_type"]
        for p in result.analysis["profile"]["column_profiles"]
    }
    assert types["Spend"] == "numeric_continuous"
    assert any("Spend" in (r.x, r.y) for r in result)
