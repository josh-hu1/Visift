# Pre-registration: near-duplicate twins with values their partner can't explain

Written and committed **before** the rule was implemented or run on the
seeds below, the real-world benchmarks or the synthetic suites. Results,
whatever they are, go in the pull request and in `docs/design.md`.

## Problem

The held-out benchmark (#59) found that Diamonds' `y` (width) is never
shown. `find_redundancies` calls two numeric columns near-duplicates when
|Spearman| ≥ 0.97, and `duplicate_aliases` then folds every chart of a twin
into the matching chart of the cluster's representative. `carat`, `x`, `y`
and `z` form one cluster with `carat` as representative, so the histogram
of `y` becomes an alternative view of the `carat` histogram, and the
recommendation is "about" `carat`, not `y`.

**Root cause.** Spearman works on ranks. It tells us two columns order the
rows the same way, so their *relationships* with other columns look alike.
It says nothing about whether their *values* tell the same story: a few
impossible values in one column (zeros, a width of 59 mm) barely move the
ranks of 53,940 rows, so the pair still passes at 0.996. Folding a twin's
own distribution chart assumes its distribution is the representative's
up to a monotone rescaling, and that assumption is exactly what a
data-quality problem in only one column breaks. Nothing in Diamonds is
special here; any pair of rank-twins where one column has bad values hides
them the same way.

**Development evidence (not validation).** Before writing this rule I
measured, on the eight real-world benchmark datasets, how many rows of each
twin are "far out" of line with its partner in the sense defined below:
Diamonds `x`, `y`, `z` have 5–22 such rows against `carat` and each other
(the zeros and the 32 and 59 mm values); Bike `temp`/`atemp` have none;
Bank `pdays`/`previous` cannot be checked (both have an interquartile
range of 0). These numbers informed the rule and are not evidence that it
works. The seeds below are fresh.

## Rule

One change, for numeric near-duplicate clusters only:

- For each member `m` of a cluster other than its representative `r`, on
  the rows where both are present, map each row's percentile rank in `r`
  to the value at that quantile of `m` (the monotone rescaling that the
  rank match implies). A row is **far out** when `m` differs from that
  mapped value by more than 3 × IQR(`m`), Tukey's "far out" distance.
  If IQR(`m`) is 0 the check does not apply.
- If `m` has at least one far-out row, **`m`'s single-column charts are
  not folded** into `r`'s: its histogram is ranked on its own score like
  any other chart. Every chart involving `m` and another column is still
  folded as before, and the near-duplicate note stays, with one added
  sentence saying how many of `m`'s values are far out of line with `r`
  and that its distribution is shown separately.

No scores change, and the only constants are Tukey's conventional 3 × IQR
and "at least one row" (a single impossible value is worth a look).
Categorical near-duplicates are unchanged.

## Evaluation (`evaluation/near_duplicate_anomaly_calibration.py`)

Synthetic twin pairs: `a` from Normal, log-normal or uniform (n = 200,
1,000, 10,000), `b = f(a) + noise` with `f` linear, exponential or a cube
(as carat to width), noise Normal or Student-t(3), scaled so the pair passes
Spearman ≥ 0.97 (pairs that fail are discarded and counted). Fresh seeds,
tag 4210.

1. **No false unfolding.** With nothing planted, the share of pairs whose
   twin is unfolded is at most 5% in every cell (500 seeds per cell).
2. **Detection.** With k = 1, 5 or 20 rows of `b` replaced by an impossible
   value (0 for a positive column, or 8 × the column's maximum), the twin is
   unfolded in at least 95% of pairs in every cell (200 seeds per cell).
3. **Real-world benchmarks** (original four and held-out four, both
   modes): every expected-insight rank outside Diamonds is unchanged;
   Diamonds' `width_unusual_values` is ranked (any rank; the rank is
   reported); overall MRR of the held-out set does not fall in either mode.
4. **Synthetic suites unchanged:** the hardened benchmark's retrieval and
   null rates, and every recommendation (order, chart, columns, score) on
   the bundled samples and the 26- and 50-column synthetic tables.
5. **Speed:** `analyze()` on Diamonds and on the 50 × 10,000 synthetic
   table is no more than 5% slower (median of 3 runs, back to back).

If a criterion fails, the rule is not adjusted to pass on the same data;
any amendment is disclosed with its reason and the failed result kept.

---

## Results (added after running; the rule above is unchanged)

Reproduce with `python -m evaluation.near_duplicate_anomaly_calibration`
and `python -m evaluation.real_world.benchmark --suite {original,holdout}`.

| Criterion | Result |
|---|---|
| 1. No false unfolding (≤ 5% per cell) | **FAIL, 1 of 50 cells.** 7.0% with Student-t(3) noise, exponential link, n = 10,000. Every other cell ≤ 1.4%; with Normal noise ≤ 0.8%. |
| 2. Detection (≥ 95% per cell) | **FAIL for planted zeros.** Values of 8 × the maximum are caught in ≥ 99% of every cell. Zeros are caught in 0–100% (median 0% for uniform, 41% log-normal, 82% Normal columns). |
| 3. Real-world benchmarks | **PASS.** Original four: every rank identical in both modes. Held-out: `width_unusual_values` goes from unranked to 6th without an outcome and 11th with one; MRR 0.2541 → 0.2581 and 0.3489 → 0.3520. |
| 4. Nothing else moves | **PASS.** All 11 recommendation lists on the bundled samples and the 26- and 50-column tables are identical; hardened benchmark identical (retrieval 100%, null ≥ 50 at 0%, highest null 43.25). |
| 5. Speed (≤ 5% slower) | **PASS.** Diamonds 4.57 → 4.44 s, 50 × 10,000 table 16.00 → 14.85 s (medians of 3). |

**Why criterion 2 fails.** In the synthetic columns, 0 sits about half a
standard deviation below the smallest real value, which is inside 3 × IQR
of where the partner's rank puts it, so by the rule's own definition it is
not "far out". That is a real limit, not only a test artefact: the rule
finds impossible values only when they are also statistically extreme.
Diamonds' 7 zero widths were all caught, two of them with little margin
(3.15 to 4.62 IQRs from where `carat`'s rank puts them, against a cut-off
of 3).

**Side effects on Diamonds.** `x` and `z` are unfolded too (they also hold
zeros, and `z` a 31.8 mm depth). Their histograms push `carat_distribution`
from 6th to 9th without an outcome and from 10th to 13th with one, so
held-out top-10 recall with an outcome falls from 80% to 75% even though
MRR rises.

**Status:** two of five pre-registered criteria failed, so this is not
proposed for merge as is. Options are listed in the pull request.

---

## Amendment 1 (written and committed before implementing or running it)

The owner chose to amend for impossible zeros and retest (PR #60). The
rule above, its results and its failures stay on record.

**Why the first version failed.**
1. *Zeros:* it judges a value only by its distance from where the
   partner's rank puts it, in units of IQR. An impossible value that is
   not statistically extreme, like a zero just below a positive column's
   smallest real value, is never "far out". Planted zeros were caught in
   0–100% of cells.
2. *False unfolding:* one heavy-tailed cell (Student-t(3) noise,
   exponential link, n = 10,000) unfolded 7.0% of clean pairs. A value-only
   test is exposed to large gaps between neighbouring values in a skewed
   tail, where the rank-to-value mapping is unstable even though the row's
   ranks agree.

**What both failures have in common.** An impossible value is a row the
two columns rank very differently: a zero width sits at the bottom of the
twin and in the middle of the partner. Chance gaps in a skewed tail do
not change ranks. So the amended rule asks for *rank* disagreement first.

**Amended rule.** For a twin `m` of representative `r`, on rows where both
are present:

- `d` = percentile rank of the row in `m` minus its percentile rank in `r`
  (with `r` reversed when the pair moves in opposite directions).
- The row's ranks disagree when `d` is far out of the distribution of `d`
  over all rows: below Q1 − 3 × IQR(`d`) or above Q3 + 3 × IQR(`d`), the
  same Tukey distance as before, now on ranks.
- The row is **out of line** when its ranks disagree **and** either
  (a) its value is far out as in the original rule, or (b) its value is
  the twin's own minimum or maximum (the edge of the column, where an
  impossible value in a bounded column ends up).
- If IQR(`m`) = 0 nothing is checked (as before). If IQR(`d`) = 0, (a)
  alone applies.
- As before: at least one out-of-line row keeps the twin's own histogram,
  its charts with other columns still fold, and the note gives the count.

No dataset or column names; the only constants remain Tukey's 3 × IQR and
"at least one row". Nothing was tuned to Diamonds.

**Development evidence (disclosed, not validation).** On the eight
real-world datasets, before writing this amendment: Bike `atemp` and Bank
`previous` stay folded (0 rows); Diamonds `x`, `y`, `z` are flagged with 8,
8 and 21 rows, including all 7 zero widths. No synthetic seed was run.

**Evaluation.** Exactly the five criteria and limits above, unchanged, on
**new seeds never used before (tag 4211)**: the same synthetic grid for
criteria 1 and 2, both real-world suites (original with the full
45,211-row Bank file, and held-out), the regression dump and hardened
benchmark for criterion 4, and the same speed check. If a criterion fails,
the rule is not adjusted again on the same data.

## Amendment 1 results (the amended rule is unchanged)

New seeds (tag 4211), results in `evaluation/results/near_duplicate_anomaly_v2/`.

| Criterion | Original rule (v1) | Amendment 1 |
|---|---|---|
| 1. No false unfolding (≤ 5% per cell) | FAIL: 1 of 50 cells, worst 7.0% | **FAIL: 17 of 50 cells, worst 73.2%** (all heavy-tailed noise; Normal noise up to 12.6%) |
| 2. Detection (≥ 95% per cell) | FAIL: 66 of 150 cells; zeros 0–100%, huge ≥ 99% | **FAIL: 19 of 150 cells, weakest 88.5%;** zeros ≥ 88.5%, huge values ≥ 91% |
| 3. Real-world benchmarks | PASS | **PASS**, identical to v1: original four unchanged; Diamonds width 6th / 11th; held-out MRR 0.2541 → 0.2581 and 0.3489 → 0.3520 |
| 4. Nothing else moves | PASS | **PASS:** 11 recommendation lists identical to main; hardened benchmark identical; cross-chart and Simpson calibration output identical to main |
| 5. Speed (≤ 5% slower) | PASS | **PASS:** Diamonds +1.4% (4.30 → 4.36 s), 50 × 10,000 +2.4% (14.80 → 15.16 s), back to back against main |

**Why criterion 1 got worse.** The edge path ("value at the twin's own
minimum or maximum") is the cause. Under heavy-tailed noise a column's
minimum or maximum is often a noise draw, and because near-duplicates'
ranks agree so closely, the spread of rank differences is tiny (an IQR of
about 0.01 of the ranks), so even a modest rank shift at the edge counts
as far out. A unit test written during implementation hit exactly this
and was mis-read as a genuine outlier; that test now uses Normal noise.

**Why criterion 2 still fails.** Requiring rank disagreement fixed zeros,
but it costs detection of huge values that land on a row the partner
already ranks near the top (the row's ranks then agree).

**Status:** both synthetic criteria fail again; the three others pass.
Per the protocol the rule is not adjusted again on this data. Not proposed
for merge as is.
