# Pre-registration: heatmaps for two category columns

Written and committed **before** the chart family was implemented or run on
any data. Results, whatever they are, go in the pull request and in
`docs/design.md`.

## Problem

Two category columns get no chart at all today. Visift draws rate bars when
one column is yes/no, but a pair such as penguin species and island, or
passenger class and port of embarkation, is never shown, however strong the
association. On Penguins, Gentoo live only on Biscoe and Chinstrap only on
Dream, and nothing in the ranking says so.

## Rule

**Candidate.** For every pair of columns whose semantic types are both
category-like (`categorical`, `ordinal`, `boolean`, `geographic`), except
the pairs that already get a rate bar (one `boolean` column and one
`categorical`, `ordinal` or `geographic` column):
`{"chart": "heatmap", "x": col1, "y": col2}`, in column order. Generated
with and without a target, like every other two-column chart.

**Table.** The cross-tabulation of the rows where both columns are present,
categories in sorted order. Fewer than 2 categories on either side gives
signal 0.

**Signal.** Bias-corrected Cramér's V (Bergsma, 2013) from the Pearson
chi-square statistic without continuity correction. For a 2 × 2 table V is
the absolute correlation, so the raw signal is V × 100, the same scale the
scatter scorer uses for |r|. Reliability is the chi-square test's p-value
through the existing significance ramp used by the box and binary-rate
scorers (full weight at p ≤ 0.001, zero at p ≥ 0.10, log-linear between).
Signal = raw signal × reliability.

**Suitability.** The existing bar-chart functions, with no new constants:

- semantic fit: the mean of the bar chart's semantic fit for the two types;
- readability: the lower of the two axes' category readability;
- support: the lower of the two axes' sample support (from each margin's
  category counts);
- data quality: completeness of the two columns.

The score combines these with the signal exactly as bar charts do.

**Ranking.** Unchanged: no boosts and no new thresholds. Charts between
redundant columns are set aside in the dataset notes like any other chart.
The effect-size baseline skips heatmaps so its committed numbers stay
identical. The expectations in `evaluation/real_world/expectations.py` are
not edited; none of them is a pair of category columns, so heatmaps can
only push expected insights down.

## Acceptance criteria (decided now)

1. **False positives:** two independent category columns with 2 × 2,
   3 × 4 and 5 × 8 categories, with even and with skewed margins (one
   category holds 60% of rows), at n = 100, 300, 1,000 and 5,000, 500
   seeds per cell. A heatmap scores ≥ 50 ("Moderate") in at most 1% of
   cases in every cell, and never ≥ 65 ("Strong").
2. **Detection, reported and gated:** planted associations of strength
   V = 0.3 and V = 0.5 on the same shapes, with even margins, n = 300,
   1,000 and 5,000, 100 seeds per cell. Each row's second category follows
   the first one-to-one with probability w and is drawn independently
   otherwise, with w set so the population V is exactly 0.3 or 0.5. At V = 0.5 and n ≥ 300 the median score
   is ≥ 65 in every cell; at V = 0.3 and n ≥ 1,000 the median score is ≥ 50
   in every cell.
3. **Real-world benchmark:** report every number before and after, with and
   without an outcome, on the datasets available in this environment
   (Penguins, Titanic, Bike Sharing) and on the bundled 5,000-row Bank
   Marketing sample standing in for the full file, which cannot be
   downloaded here. With an outcome, Recall@3, @5, @10 and MRR must not
   fall. Without an outcome, Recall@10 may fall by at most one expected
   insight in total, because the new charts are real associations that the
   benchmark has no expectations for. A full-Bank run is still owed before
   merging if this one is borderline.
4. **Synthetic suites:** the hardened synthetic benchmark
   (`python -m evaluation.benchmark`) keeps its top-1/3/5 retrieval, and its
   null ≥ 50 rate stays at 0%.
5. **Nothing else moves:** every existing chart's score, components,
   statistics and reasons on the bundled samples and the wide synthetic
   tables is byte-identical. Heatmaps only add candidates.

If a criterion fails, the rule is not adjusted to pass on the same data.
Any amendment is disclosed with the reason, and the failed version is
reported too.
