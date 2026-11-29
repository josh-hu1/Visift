"""
Heatmap scorer for two category columns.

Pre-registered in evaluation/heatmap_preregistration.md. The signal is the
bias-corrected Cramér's V (on the same 0-100 scale the scatter scorer uses
for |r|, which V equals for a 2 x 2 table) through the chi-square test's
significance ramp. Suitability reuses the bar-chart functions, so no new
constants are introduced.
"""

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

from visift.scoring.bar import (
    category_readability_score,
    combine_quality_and_signal,
    data_quality_score,
    get_semantic_type,
    sample_support_score,
    semantic_fit_score,
)
from visift.scoring.binary_rate import clamp, significance_reliability
from visift.types import Candidate, DatasetProfile, ScoreResult


def category_codes(series: pd.Series) -> tuple[np.ndarray, pd.Index]:
    """Integer codes and sorted labels; mixed types are compared as text."""

    try:
        codes, labels = pd.factorize(series, sort=True)
    except TypeError:
        codes, labels = pd.factorize(series.astype(str), sort=True)

    return codes, pd.Index(labels)


def contingency_table(df: pd.DataFrame, x: str, y: str) -> pd.DataFrame:
    """
    Counts of each category pair over the rows where both columns are
    present: one row per category of y, one column per category of x,
    both in sorted order.
    """

    clean = df[[x, y]].dropna()

    x_codes, x_labels = category_codes(clean[x])
    y_codes, y_labels = category_codes(clean[y])

    counts = np.zeros((len(y_labels), len(x_labels)), dtype=np.int64)
    np.add.at(counts, (y_codes, x_codes), 1)

    return pd.DataFrame(counts, index=y_labels, columns=x_labels)


def association_statistics(table: np.ndarray) -> dict[str, float]:
    """
    Pearson chi-square test of independence (no continuity correction) and
    the bias-corrected Cramér's V of Bergsma (2013).
    """

    table = np.asarray(table, dtype=float)
    rows, columns = table.shape if table.ndim == 2 else (0, 0)
    n = float(table.sum())

    if rows < 2 or columns < 2 or n < 2:
        return {"cramers_v": 0.0, "chi_square": 0.0, "p_value": 1.0, "dof": 0.0}

    result = chi2_contingency(table, correction=False)
    chi_square = float(result.statistic)
    p_value = float(result.pvalue)

    phi_squared = chi_square / n
    corrected_phi_squared = max(0.0, phi_squared - (columns - 1) * (rows - 1) / (n - 1))
    corrected_rows = rows - (rows - 1) ** 2 / (n - 1)
    corrected_columns = columns - (columns - 1) ** 2 / (n - 1)
    denominator = min(corrected_rows - 1, corrected_columns - 1)

    cramers_v = (
        float(np.sqrt(corrected_phi_squared / denominator)) if denominator > 0 else 0.0
    )

    return {
        "cramers_v": min(1.0, cramers_v),
        "chi_square": chi_square,
        "p_value": p_value if np.isfinite(p_value) else 1.0,
        "dof": float((rows - 1) * (columns - 1)),
    }


def score_heatmap(
    df: pd.DataFrame, candidate: Candidate, profile: DatasetProfile
) -> ScoreResult:
    """
    Score one heatmap of two category columns from 0 to 100.

    Visualization quality uses the bar-chart weights (semantic fit 30%,
    readability 20%, data quality 20%, sample support 30%), and the signal
    scales it exactly as for bar charts.
    """

    x = candidate["x"]
    y = candidate["y"]

    x_type = get_semantic_type(profile, x)
    y_type = get_semantic_type(profile, y)

    semantic_fit = (semantic_fit_score(x_type) + semantic_fit_score(y_type)) / 2

    clean = df[[x, y]].dropna()

    quality = data_quality_score(df, [x, y], clean)

    table = contingency_table(clean, x, y)

    x_counts = table.sum(axis=0)
    y_counts = table.sum(axis=1)

    readability = min(
        category_readability_score(len(x_counts)),
        category_readability_score(len(y_counts)),
    )

    support = min(sample_support_score(x_counts), sample_support_score(y_counts))

    statistics: dict[str, Any] = association_statistics(table.to_numpy())

    raw_signal = clamp(statistics["cramers_v"] * 100)

    reliability = significance_reliability(statistics["p_value"])

    signal = raw_signal * reliability

    final_score, visualization_quality = combine_quality_and_signal(
        semantic_fit, readability, quality, support, signal
    )

    statistics.update(
        {
            "x_categories": int(len(x_counts)),
            "y_categories": int(len(y_counts)),
            "reliability": float(reliability),
        }
    )

    reasons = [
        f"Semantic types: {x_type} and {y_type}.",
        f"{len(x_counts)} × {len(y_counts)} categories "
        f"({int(table.to_numpy().sum())} rows with both values).",
        f"Data completeness: {quality:.1f}%.",
        f"Association strength (Cramér's V): {statistics['cramers_v']:.2f}.",
        (
            f"Chi-square test of independence: p={statistics['p_value']:.3g} "
            f"(reliability {reliability:.2f})."
        ),
        f"Reliability-adjusted signal: {signal:.1f}/100.",
    ]

    return {
        "score": round(final_score, 2),
        "components": {
            "semantic_fit": round(semantic_fit, 2),
            "readability": round(readability, 2),
            "sample_support": round(support, 2),
            "data_quality": round(quality, 2),
            "signal": round(signal, 2),
            "visualization_quality": round(visualization_quality, 2),
        },
        "statistics": statistics,
        "reasons": reasons,
    }
