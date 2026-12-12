# Pre-registration: show each numeric twin's own distribution

Written and committed **before** the change was implemented, and before the
validation check below was run. Results, whatever they are, go in the
Results section, the pull request and `docs/design.md`.

## Problem

On the held-out Diamonds data, the width column `y` holds impossible values
(zeros, and widths of 31.8 and 58.9 mm where the rest are under 11 mm), and
Visift never shows its histogram. Diamonds is where the problem was found,
so its results here are **development evidence**, not an independent test.

## Root cause

`find_redundancies()` calls two numeric columns near-duplicates when
|Spearman| ≥ 0.97. Spearman uses ranks, so it certifies that the two columns
put the rows in nearly the same order. That justifies treating their
**relationship** charts as interchangeable (price vs carat says what price vs
width says). It says nothing about each column's **own values**: ranks do
not change under a monotone transform such as a cube root, and a handful of
extreme rows barely move a rank correlation over 54,000 rows (carat vs `y`:
Spearman 0.996).

The pipeline nonetheless uses the same alias map for every chart, including
single-column charts. `candidate_signature()` maps `y` to its cluster's
representative, `carat`, so the histogram of `y` gets the same signature as
the histogram of `carat` and becomes an alternative view behind it. The
histograms of `x`, `y` and `z` all score higher than carat's (67.5, 67.3 and
71.1 against 64.0) and are all hidden. Any numeric twin's own distribution
is hidden the same way, whatever it contains.

## Hypothesis

Folding single-column charts by numeric rank agreement hides distributions
that differ. Not folding them exposes each twin's own distribution,
including values that are wrong in only one of the twins, at a small cost:
at most one extra chart per twin.

## Change

1. Numeric near-duplicates (Spearman) still fold **two-column** charts, and
   charts between the twins still move to the dataset notes. Nothing changes
   for them.
2. **Single-column** charts (histograms, count bars) are no longer folded by
   numeric near-duplicate aliases: each column's distribution is ranked on
   its own score.
3. Categorical near-duplicates still fold single-column charts. They are
   only labeled near-duplicates when each column determines the other
   (conditional entropy ≤ 5% both ways), so their count bars show the same
   distribution under a relabeling of the categories.

No threshold, score or scorer changes; no new constant. The `aliases` map
that `analyze()` returns is unchanged.

## Validation check (fresh synthetic data)

`python -m evaluation.twin_distribution_check`. Each table has a base
column, a rank twin (linear, cube root or log of the base, with 1%
multiplicative noise), an outcome that depends on the base, three
independent numeric columns and one category column. In three of four
conditions a few rows of the twin only get impossible values: zeros,
values 5 to 10 times its largest value, or both (k = max(2, 0.1% of rows)
of each). Grid: n = 300, 2,000 and 20,000; base lognormal, gamma or normal;
3 transforms; 4 contamination conditions; 4 seeds per cell: 432 tables.
Seeds start at 20261212 and were not used before. The generator was
smoke-tested for twin detection on other seeds only. Tables whose twin is
not flagged as a near-duplicate (contamination can push Spearman below
0.97) are excluded from the criteria, and their count is reported. Run once
on `main` (`--label before`) and once with the change (`--label after`).

## Acceptance criteria (decided now)

1. **Exposure:** in every table whose twin is flagged, the twin's histogram
   is a ranked recommendation of its own after the change (expected before:
   never).
2. **Bounded crowding:** in every flagged table, the rank of the base–outcome
   relationship chart gets worse by at most one place, and its median rank
   does not change.
3. **Original real-world suite (regression guard).** Penguins and Titanic
   have no numeric twins; Bike Sharing (temp, atemp) and Bank Marketing
   (pdays, previous) do. With and without an outcome, R@3, R@5 and R@10 may
   each fall by at most one insight (5 points), and MRR by at most 0.01.
4. **Held-out suite.** Tips, Auto MPG and Pima have no numeric twins: their
   results must be identical. Diamonds (development evidence): the
   `width_unusual_values` insight must be ranked in both modes; its rank is
   reported. Over all 20 held-out insights, MRR must not fall in either mode,
   and R@3, R@5 and R@10 may each fall by at most one insight.
5. **Synthetic calibration suites:** the hardened synthetic benchmark and
   the cross-chart calibration give the same results as on `main`, apart
   from runtimes.
6. **Tests:** new unit tests for the rule; the existing test that says a
   twin is never a primary view is narrowed to two-column charts, which is
   the behavior being changed; the full suite, ruff and mypy pass.

**Reported, not gated:** how often the contaminated twin's histogram reaches
the top 10, its median rank, and the same for clean twins. Whether the
histogram scorer rates a few impossible values highly is a separate
question; this change only stops hiding the chart.

If a criterion fails, the rule is not adjusted to pass on the same data.
Any amendment is disclosed with the reason, and the failed version is
reported too.

## Results

Run on 12 December 2026 after the pre-registration (`4295b42`) and the
change (`5a5ee9c`) were pushed. **Criterion 3 failed, so this change is not
proposed for merging.** Nothing was adjusted after the runs.

| | Criterion | Result |
|---|---|---|
| 1 | Twin's histogram ranked on its own | **Pass**: 358 of 358 flagged tables after, 0 before (74 of 432 tables excluded because contamination pushed Spearman below 0.97) |
| 2 | Base–outcome chart moves at most one place, median unchanged | **Pass**: rank 1 in every table, before and after |
| 3 | Original suite: R@k falls by at most one insight, MRR by at most 0.01 | **Fail**: without an outcome, R@10 falls from 55% to 45% (two insights) |
| 4 | Held-out suite | **Pass**: Tips, Auto MPG and Pima identical; Diamonds' width insight goes from unranked to 6th without an outcome and 11th with one; MRR 0.254 → 0.258 and 0.349 → 0.352; R@10 with an outcome 80% → 75% (one insight, within the limit) |
| 5 | Synthetic calibration suites unchanged | **Pass**: every column apart from runtimes identical |
| 6 | Tests, ruff, mypy | **Pass**: 539 passed |

**Why criterion 3 failed.** Bike Sharing's `atemp` and Bank Marketing's
`previous` have clean twins (`temp`, `pdays`) whose histograms look alike.
Unfolding them adds one histogram to each ranking, and that pushes one
expected insight in each dataset from 10th to 11th: Bike's season vs
rentals and Bank's previous outcome vs subscription. Full 45,211-row Bank
file, no outcome: Visift R@10 55% → 45%, MRR 0.211 → 0.210 (Bike MRR
0.152 → 0.149, Bank 0.045 → 0.042). With an outcome nothing moves. The
5,000-row Bank sample gives the same picture.

**Reported, not gated (synthetic check).** The twin's histogram reaches the
top 10 in 65 to 93% of contaminated tables (median rank 3) and in 63 to 78%
of clean ones, so the histogram scorer barely separates a twin with a few
impossible values from a clean one: exposing the chart is not the same as
flagging the values.

**Conclusion.** Unfolding every numeric twin's histogram fixes Diamonds but
costs clean twins too. A narrower rule, unfolding only a twin with values
far from where its partner's ranks put them, is pre-registered and tested
separately (PR #60).
