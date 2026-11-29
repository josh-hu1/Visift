# Pre-registration: chance-corrected outcome-rate bars

Written and committed **before** the rule was implemented or run on the
seeds below, the real-world benchmark or the synthetic suites. Results,
whatever they are, go in the pull request and in `docs/design.md`.

## Problem

`evaluation/rate_bar_noise_calibration.py` (#36) measured outcome-rate bars
(the rate of a yes/no outcome across the groups of a category column) on
pure noise: 2, 3, 5 and 8 groups, outcome rates of 10%, 30% and 50%,
n = 100 to 5,000, 500 seeds per cell. Pure noise scored ≥ 50 in more than
1% of rate bars in 10 of 48 cells (up to 2.8%), and ≥ 65 in two cells (at
most 0.4%, highest 70.8). Box plots had the same kind of tail before their
significance gates, and the binned-rate bars in #21 failed their noise
criterion in the same range because they reuse this scorer.

Two things let a chance gap through. The effect is the gap between the
highest and lowest group rate taken at face value, and with small groups
that gap is large by chance alone. And the chi-square ramp that should
weigh it down is softened by a square root (p = 0.03 keeps 51% of the
effect instead of 26%).

## Rule

Two changes to `binary_rate_signal_score`, with no new constants:

1. **Chance correction.** Each group's deviation from the overall rate is
   multiplied by `sqrt(max(0, 1 - (G - 1) / chi_square))`, where `G` is the
   number of groups and `chi_square` the Pearson statistic the scorer
   already computes. This is the correction behind the bias-corrected
   Cramér's V (Bergsma, 2013) used by the heatmap pre-registration
   (φ² − (G − 1)/(n − 1) ≈ φ² · (1 − (G − 1)/χ²)): under independence the
   expected χ² is G − 1, so a typical chance gap shrinks to about zero and a
   clear one is barely touched. The rate gap and the top group's lift are
   computed from the corrected rates. With χ² = 0 the factor is 0.
2. **Plain significance ramp.** The effect is multiplied by the existing
   ramp (full weight at p ≤ 0.001, zero at p ≥ 0.10, log-linear between)
   directly, not by its square root, as the box-plot gates and the line
   scorer's level-shift and volatility checks do (and the heatmap in #34).

The minority-event reliability, the absolute and relative scales and the
bar chart's suitability are unchanged. The reported `rate_range_pp` and
`max_lift` stay the observed values; the correction factor is reported as
`chance_correction`. Everything that calls the binary-rate scorer changes
with it (category rate bars, and boolean-by-boolean rate bars in target
mode). Nothing else changes.

## Exploration disclosed

Before writing this, four variants were compared on development seeds
only (200 per null cell with seed tag 99, and 100 per power cell with tag
98; none of these are reused below):

| Variant | Null cells > 1% (of 48) | Worst cell | Cells with a score ≥ 65 | Highest |
|---|---:|---:|---:|---:|
| Current | 8 | 3.0% | 1 | 65.6 |
| Plain ramp only | 1 | 1.5% | 1 | 65.1 |
| Chance correction only | 4 | 2.0% | 0 | 63.1 |
| **Both (this rule)** | **0** | **1.0%** | **0** | **62.5** |

On the same development seeds, planted 20-point gaps at n ≥ 1,000 kept
94–100% of their detections, and 10-point gaps lost some (50% → 36% scoring
≥ 50 at a 10% base rate and n = 1,000). The rule was picked because it was
the only variant under the bar on development seeds, so the criteria below
run on fresh seeds.

## Acceptance criteria (decided now)

1. **False positives:** the #36 grid on fresh seeds (seed tag 2030): pure
   noise scores ≥ 50 in at most 1% of rate bars in every cell, and never
   ≥ 65.
2. **Detection:** 4 groups, one group's rate raised by 20 percentage points
   over a base rate of 10% or 30%, n = 1,000 and 5,000, 200 fresh seeds per
   cell (tag 2031): the share scoring ≥ 50 falls by at most 5 percentage
   points in every cell, compared with the current scorer on the same data.
   Reported, not gated: 10-point gaps, and n = 300.
3. **Real-world benchmark:** on the datasets available here (Penguins,
   Titanic, Bike Sharing, and the bundled 5,000-row Bank Marketing sample
   standing in for the full file), Recall@3, @5, @10 and MRR do not fall,
   with or without an outcome. A full-Bank run is owed before merging.
4. **Synthetic suites:** the hardened benchmark keeps its top-1/3/5
   retrieval and its 0% null ≥ 50 rate. The existing binary-rate
   calibration (`evaluation/binary_rate_calibration.py`) is reported before
   and after, not gated.
5. **Nothing else moves:** every chart that is not a rate bar has a
   byte-identical score, components, statistics and reasons on the bundled
   samples and the wide synthetic tables.

If a criterion fails, the rule is not adjusted to pass on the same data.
Any amendment is disclosed with the reason, and the failed version is
reported too.
