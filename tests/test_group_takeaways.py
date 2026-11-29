"""Takeaways for charts of a value by group: values, rates and named groups."""

import pandas as pd

from visift.insight import plain_english_insight


def _takeaway(df, x, y):
    return plain_english_insight(
        df, {"chart": "bar", "x": x, "y": y, "aggregation": "mean"}
    )


def test_a_yes_no_outcome_is_described_as_a_rate():
    df = pd.DataFrame(
        {
            "sex": ["female"] * 4 + ["male"] * 6,
            "survived": [
                "yes",
                "yes",
                "yes",
                "no",
                "yes",
                "no",
                "no",
                "no",
                "no",
                "no",
            ],
        }
    )
    assert _takeaway(df, "sex", "survived") == (
        "Survived is 75% for female against 17% for male (40% overall)."
    )


def test_numeric_groups_are_named_and_means_given():
    df = pd.DataFrame({"pclass": [1, 1, 3, 3], "fare": [80.0, 95.0, 10.0, 16.0]})
    assert _takeaway(df, "pclass", "fare") == (
        "Average Fare is highest for Pclass 1 (87.5) and lowest for Pclass 3 (13.0)."
    )


def test_rates_near_zero_or_one_keep_a_decimal():
    df = pd.DataFrame(
        {"group": ["a"] * 200 + ["b"] * 200, "flag": [1] + [0] * 199 + [1] * 199 + [0]}
    )
    assert _takeaway(df, "group", "flag") == (
        "Flag is 99.5% for b against 0.5% for a (50% overall)."
    )


def test_one_group_is_said_plainly():
    df = pd.DataFrame({"group": ["a"] * 5, "value": [1.0, 2.0, 3.0, 4.0, 5.0]})
    assert _takeaway(df, "group", "value") == "There is only one usable Group group."


def test_currency_means_keep_their_sign():
    # Currency is recognized from the column name, as in the box takeaway.
    df = pd.DataFrame(
        {"tier": ["gold", "gold", "basic"], "price": [1200.0, 1000.0, 300.0]}
    )
    assert _takeaway(df, "tier", "price") == (
        "Average Price is highest for gold ($1,100) and lowest for basic ($300)."
    )


def test_box_takeaway_names_numeric_groups():
    df = pd.DataFrame(
        {"season": [1] * 5 + [3] * 5, "rentals": list(range(5)) + list(range(10, 15))}
    )
    candidate = {"chart": "box", "x": "season", "y": "rentals", "statistics": {}}
    assert plain_english_insight(df, candidate) == (
        "Group medians for Rentals vary across Season, ranging from about 2.0 for "
        "Season 1 to 12.0 for Season 3."
    )


def test_small_means_keep_two_significant_digits():
    df = pd.DataFrame({"season": [1, 1, 3, 3], "temp": [0.29, 0.306, 0.70, 0.712]})
    assert _takeaway(df, "season", "temp") == (
        "Average Temp is highest for Season 3 (0.71) and lowest for Season 1 (0.30)."
    )


def test_close_means_get_the_decimals_that_tell_them_apart():
    df = pd.DataFrame({"group": ["a", "b"], "value": [190.01, 190.04]})
    assert _takeaway(df, "group", "value") == (
        "Average Value is highest for b (190.04) and lowest for a (190.01)."
    )


def test_equal_means_are_not_ranked():
    df = pd.DataFrame({"group": ["a", "a", "b", "b"], "value": [1.0, 3.0, 2.0, 2.0]})
    assert _takeaway(df, "group", "value") == (
        "Average Value is the same (2.0) for every Group group."
    )


def test_small_currency_means_keep_cents():
    df = pd.DataFrame({"size": ["large", "small"], "price": [3.5, 2.75]})
    assert _takeaway(df, "size", "price") == (
        "Average Price is highest for large ($3.50) and lowest for small ($2.75)."
    )


def test_count_takeaway_gives_shares_and_names_numeric_groups():
    df = pd.DataFrame({"holiday": [0] * 97 + [1] * 3})
    candidate = {
        "chart": "bar",
        "x": "holiday",
        "aggregation": "count",
        "components": {"signal": 90},
    }
    assert plain_english_insight(df, candidate) == (
        "Holiday categories show a strong frequency imbalance: Holiday 0 is "
        "the most common (97% of rows), while Holiday 1 is the least common (3%)."
    )


def test_box_takeaway_with_equal_medians():
    df = pd.DataFrame({"group": ["a"] * 3 + ["b"] * 3, "value": [1, 2, 3, 0, 2, 9]})
    candidate = {"chart": "box", "x": "group", "y": "value", "statistics": {}}
    assert plain_english_insight(df, candidate) == (
        "Value has the same median (2.0) in every Group group."
    )
