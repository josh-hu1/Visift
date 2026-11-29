"""Scatter takeaways quote the correlation the scorer picked."""

from visift.insight import plain_english_insight


def _takeaway(statistics):
    return plain_english_insight(
        None,
        {"chart": "scatter", "x": "temp", "y": "rentals", "statistics": statistics},
    )


def test_a_pearson_relationship_gives_its_correlation():
    assert _takeaway(
        {
            "linear_signal": 63.0,
            "nonlinear_signal": 40.0,
            "pearson": 0.6275,
            "spearman": 0.61,
            "selected_correlation_method": "pearson",
        }
    ) == (
        "Higher Temp tends to be associated with higher Rentals, with a "
        "moderate positive relationship (correlation 0.63)."
    )


def test_a_spearman_relationship_says_rank_correlation():
    assert _takeaway(
        {
            "linear_signal": 45.0,
            "nonlinear_signal": 30.0,
            "pearson": 0.16,
            "spearman": -0.4456,
            "selected_correlation_method": "spearman",
        }
    ) == (
        "Higher Temp tends to be associated with lower Rentals, with a "
        "moderate negative relationship (rank correlation -0.45)."
    )


def test_without_a_named_method_the_larger_correlation_is_quoted():
    assert _takeaway({"linear_signal": 30.0, "pearson": 0.21, "spearman": 0.35}) == (
        "Higher Temp tends to be associated with higher Rentals, with a "
        "weak positive relationship (rank correlation 0.35)."
    )
