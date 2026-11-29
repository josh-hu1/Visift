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
