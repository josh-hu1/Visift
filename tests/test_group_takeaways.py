"""Takeaways for charts of a value by group: values, rates and named groups."""

import pandas as pd

from visift.datasets import load_sample
from visift.insight import plain_english_insight
from visift.pipeline import analyze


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
        "Average Fare is 87.5 for Pclass 1 against 13.0 for Pclass 3."
    )


def test_rates_near_zero_or_one_keep_a_decimal():
    df = pd.DataFrame(
        {"group": ["a"] * 200 + ["b"] * 200, "flag": [1] + [0] * 199 + [1] * 199 + [0]}
    )
    assert _takeaway(df, "group", "flag") == (
        "Flag is 99.5% for Group b against 0.5% for Group a (50% overall)."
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
        "Average Price is $1,100 for gold against $300 for basic."
    )


def test_box_takeaway_names_numeric_groups():
    df = pd.DataFrame(
        {"season": [1] * 5 + [3] * 5, "rentals": list(range(5)) + list(range(10, 15))}
    )
    candidate = {"chart": "box", "x": "season", "y": "rentals", "statistics": {}}
    assert plain_english_insight(df, candidate) == (
        "The median Rentals is 12.0 for Season 3 against 2.0 for Season 1."
    )


def test_small_means_keep_two_significant_digits():
    df = pd.DataFrame({"season": [1, 1, 3, 3], "temp": [0.29, 0.306, 0.70, 0.712]})
    assert _takeaway(df, "season", "temp") == (
        "Average Temp is 0.71 for Season 3 against 0.30 for Season 1."
    )


def test_close_means_get_the_decimals_that_tell_them_apart():
    df = pd.DataFrame({"group": ["a", "b"], "value": [190.01, 190.04]})
    assert _takeaway(df, "group", "value") == (
        "Average Value is 190.04 for Group b against 190.01 for Group a."
    )


def test_equal_means_are_not_ranked():
    df = pd.DataFrame({"group": ["a", "a", "b", "b"], "value": [1.0, 3.0, 2.0, 2.0]})
    assert _takeaway(df, "group", "value") == (
        "Average Value is the same (2.0) for every Group group."
    )


def test_small_currency_means_keep_cents():
    df = pd.DataFrame({"size": ["large", "small"], "price": [3.5, 2.75]})
    assert _takeaway(df, "size", "price") == (
        "Average Price is $3.50 for large against $2.75 for small."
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


def _box(df, statistics):
    candidate = {"chart": "box", "x": "group", "y": "value", "statistics": statistics}
    return plain_english_insight(df, candidate)


SPREAD = {"dispersion_score": 30, "location_score": 0, "outlier_score": 0}
OUTLIERS = {"outlier_score": 30, "location_score": 0, "dispersion_score": 0}


def test_spread_takeaway_names_the_widest_and_narrowest_groups():
    df = pd.DataFrame(
        {
            "group": ["wide"] * 20 + ["narrow"] * 20,
            "value": [float(i) for i in range(20)] + [i / 2 for i in range(20)],
        }
    )
    assert _box(df, SPREAD) == (
        "Across Group groups, Value is much more spread out for wide than for "
        "narrow: the middle half of values covers a range about 2.0× as wide."
    )


def test_a_small_spread_gap_is_not_overstated():
    df = pd.DataFrame(
        {
            "group": [1] * 20 + [2] * 20,
            "value": [1.2 * i for i in range(20)] + [float(i) for i in range(20)],
        }
    )
    assert _box(df, SPREAD) == (
        "Across Group groups, Value is a little more spread out for Group 1 than "
        "for Group 2: the middle half of values covers a range about 1.2× as wide."
    )


def test_outlier_takeaway_with_two_groups_names_the_other():
    df = pd.DataFrame(
        {
            "group": ["a"] * 20 + ["b"] * 20,
            "value": [float(i % 5) for i in range(18)]
            + [50.0, 60.0]
            + [float(i % 5) for i in range(20)],
        }
    )
    assert _box(df, OUTLIERS) == (
        "Across Group groups, potential outliers in Value are most common for "
        "Group a (10.0% of its rows, against none for Group b)."
    )


def test_outlier_takeaway_with_more_groups_uses_a_typical_group():
    values = [float(i % 5) for i in range(18)]
    df = pd.DataFrame(
        {
            "group": ["a"] * 20 + ["b"] * 20 + ["c"] * 20,
            "value": values + [50.0, 60.0] + values + [50.0, 1.0] + values + [1, 2],
        }
    )
    assert _box(df, OUTLIERS) == (
        "Across Group groups, potential outliers in Value are most common for "
        "Group a (10.0% of its rows, against 5.0% in a typical group)."
    )


def test_spread_takeaway_agrees_with_the_box_scorer():
    df = load_sample("titanic")
    boxes = [r for r in analyze(df)["scored"] if r["chart"] == "box"]
    checked = 0
    for candidate in boxes:
        statistics = candidate["statistics"]
        takeaway = plain_english_insight(df, candidate)
        if "spread out" in takeaway:
            assert f"{statistics['dispersion_ratio']:.1f}×" in takeaway
            checked += 1
        elif "potential outliers" in takeaway:
            assert f"{statistics['maximum_group_outlier_rate']:.1%} of its" in takeaway
            checked += 1
    assert checked >= 3


def test_one_letter_groups_are_named():
    # Titanic's ports are C, Q and S: "for C" alone reads as a typo.
    df = pd.DataFrame(
        {"embarked": ["C"] * 4 + ["S"] * 6, "survived": [1, 1, 1, 0] + [1, 0] * 3}
    )
    assert _takeaway(df, "embarked", "survived") == (
        "Survived is 75% for Embarked C against 50% for Embarked S (60% overall)."
    )


def test_three_or_more_groups_name_the_highest_and_lowest():
    df = pd.DataFrame(
        {"tier": ["a1", "b2", "c3"] * 2, "value": [1.0, 5.0, 3.0, 1.0, 5.0, 3.0]}
    )
    assert _takeaway(df, "tier", "value") == (
        "Average Value is highest for b2 (5.0) and lowest for a1 (1.0)."
    )
    candidate = {"chart": "box", "x": "tier", "y": "value", "statistics": {}}
    assert plain_english_insight(df, candidate) == (
        "Group medians for Value vary across Tier, ranging from about 1.0 for a1 "
        "to 5.0 for b2."
    )


def test_count_shares_that_round_alike_get_a_decimal():
    df = pd.DataFrame({"weekday": [6] * 253 + [0] * 250 + [1] * 249 + [5] * 248})
    candidate = {
        "chart": "bar",
        "x": "weekday",
        "aggregation": "count",
        "components": {"signal": 5},
    }
    assert plain_english_insight(df, candidate) == (
        "Weekday categories show a very weak frequency imbalance: Weekday 6 is "
        "the most common (25.3% of rows), while Weekday 5 is the least common "
        "(24.8%)."
    )


def test_rates_that_round_alike_get_a_decimal():
    df = pd.DataFrame(
        {
            "group": ["a"] * 1000 + ["b"] * 1000,
            "flag": [1] * 296 + [0] * 704 + [1] * 304 + [0] * 696,
        }
    )
    assert _takeaway(df, "group", "flag") == (
        "Flag is 30.4% for Group b against 29.6% for Group a (30.0% overall)."
    )


def test_equal_rates_are_said_plainly():
    df = pd.DataFrame({"group": ["a"] * 4 + ["b"] * 4, "flag": [1, 0] * 4})
    assert _takeaway(df, "group", "flag") == (
        "Flag is the same (50%) for every Group group."
    )


def test_rates_across_three_or_more_groups_name_the_highest_and_lowest():
    df = pd.DataFrame(
        {
            "port": ["C"] * 4 + ["Q"] * 4 + ["S"] * 4,
            "survived": [1, 1, 1, 0] + [1, 1, 0, 0] + [1, 0, 0, 0],
        }
    )
    assert _takeaway(df, "port", "survived") == (
        "Survived is highest for Port C (75%) and lowest for Port S (25%), "
        "against 50% overall."
    )
