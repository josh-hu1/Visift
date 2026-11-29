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

## Results

Run on the committed rule above, unchanged. Verdict: **FAILED**, on two
criteria and by small margins. Criteria 2, 4 and 5 pass.

| Criterion | Result |
|---|---|
| 1. False positives | **Fail (half).** Pure noise scores ≥ 50 in at most 1.0% of rate bars in every one of the 48 cells, where #36 measured more than 1% in 10 cells (up to 2.8%). But 3 cells still have one chart in 500 at ≥ 65 (3 groups, 50%, n = 100: 68.6; 5 groups, 50%, n = 100: 65.2; 8 groups, 50%, n = 300: 67.3). #36 had 2 such cells, with up to 2 charts in 500 and a highest score of 70.8 |
| 2. Detection | **Pass.** 20-point gaps at n ≥ 1,000 keep 94–100% of their detections (largest fall 3 points, 97% → 94% at a 30% base and n = 1,000). Reported: 10-point gaps lose more (21.5% → 10% at 30% and n = 1,000; 55.5% → 45.5% at 10%), and so does n = 300 (55% → 47% for a 20-point gap at 30%) |
| 3. Real-world benchmark | **Fail, by 0.00007.** Recall@3/5/10 are unchanged in both modes, and MRR with an outcome is unchanged (0.4154). Without an outcome, MRR moves from 0.23034 to 0.23027: on the Bank sample, job vs subscription rate moves from rank 18 to 19 (score 63.3 → 62.7), while education vs subscription rate moves from 47 to 46 and balance by subscription from 36 to 35 |
| 4. Synthetic suites | **Pass.** The hardened benchmark's output is identical to main's apart from run times. In the existing binary-rate calibration, every strength tier keeps its order; medians fall by up to 3.0 points (most by under 1), and pure-noise medians and maxima fall |
| 5. Nothing else moves | **Pass.** Every chart that is not a rate bar is byte-identical on the four samples, the synthetic sales table and the two 26-column tables. 26 of 56 rate bars score lower, by 0.03 to 5.4 points (largest: Bank job vs default, 51.6 → 46.2) |

Criterion 3 used the Bank sample in place of the full Bank file. MRR is the
mean over the four datasets, as in the README.

**What failed, plainly.** The rule did what it was for on the "Moderate"
line: no setting is above 1% any more. It did not make "Strong" impossible
on pure noise. Under independence a p-value of 0.001 or less still happens
0.1% of the time, and with about 33 rows per group such a table has a
gap of roughly 40 points that the correction barely shrinks, so a few noise charts in
24,000 still reach 65. The MRR miss is one Bank insight moving one place.

No rule was changed after these runs. Reproduce criteria 1 and 2 with
`python -m evaluation.rate_bar_chance_correction`; criterion 4 with
`python -m evaluation.benchmark` and `python -m evaluation.binary_rate_calibration`.
