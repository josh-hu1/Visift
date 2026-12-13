# Pre-registration: list distributions apart from relationships

Written and committed **before** the change was implemented, and before
Visift was run on any of the four confirmation datasets. Results, whatever
they are, go in the Results section, the pull request and `docs/design.md`.

## Problem (development evidence)

Without an outcome, single-column charts (histograms and count bars) take
27 of the 80 top-10 places across the eight development datasets (the
original four and the held-out four). On those datasets the median
histogram scores 67.5, and 53% of histograms score "Strong" (≥ 65), against
23% of two-column charts.

The reason is the null each family is calibrated against. A two-column
chart is scored against independence, and most real pairs are close to
independent. A histogram is scored against a normal distribution, and real
columns are rarely normal: counts, money and durations are skewed by
nature. A "Strong" histogram therefore means "not normal", which is common,
while a "Strong" scatter means "related", which is not. The cross-chart
calibration (`cross_chart_calibration.py`) could not catch this because it
uses planted strengths, not real base rates.

On the development data, ranking two-column charts on their own would lift
top-10 recall for the 34 relationship insights from 56% to 68%, and their
MRR from 0.226 to 0.290. Those datasets were used to find the problem, so
they are development evidence only.

## Change

1. `analyze()` returns single-column recommendations (histograms and count
   bars, with their alternative views) in a new `distributions` list, in
   score order. `recommendations` (and `drivers` / `others` with an outcome)
   hold the two-column charts only.
2. Nothing else changes: every score, the folding of near-duplicates, the
   dataset notes and the relative order of the two-column charts are the
   same as on `main`. Diversification already keeps single-column and
   two-column charts apart, so the split happens after it.
3. The app shows distributions in their own section, after the relationship
   ranking; the CLI, the HTML report and the Python API (`recs.distributions`)
   do the same.
4. The real-world harness looks up a single-column expected insight in
   `distributions` when the analysis has that list, and in
   `recommendations` otherwise (so `main`, the baseline and the pre-Phase-2
   engine are scored exactly as before).

No new threshold, score or constant.

## Confirmation datasets

Four public datasets Visift had never been run on, from the Rdatasets
collection, used exactly as distributed. Only the header line, row count
and checksum of each file were seen before this commit. The 16 expected
insights (14 relationships, 2 distributions) are in
[`confirmation_expectations.py`](real_world/confirmation_expectations.py),
written from each dataset's documentation and published analyses.

| Dataset | File | Rows | SHA-256 | Insights |
|---|---|---:|---|---:|
| Cars93 (MASS) | `cars93.csv` | 93 | `76e89540…cc64fa76` | 6 (1 distribution) |
| US economics (ggplot2) | `economics.csv` | 574 | `4d31c9d8…a464fb` | 4 |
| Black cherry trees (datasets) | `trees.csv` | 31 | `7547a8a9…2f7948` | 2 |
| NYC weather 2013 (nycflights13) | `nyc_weather.csv` | 26,115 | `e69580cc…6451cf` | 4 (1 distribution) |

Full checksums are in
[`download_confirmation.py`](real_world/download_confirmation.py), which
refuses a changed file. Known harness limitation, the same before and after:
an expectation naming a column that Visift folds into a near-duplicate
(possibly Cars93's `Price`, next to `Min.Price` and `Max.Price`) counts as a
miss, because the matcher reads the primary chart's columns.

## Comparison

"Before" is `main` (`864e15d`): one combined ranking, as today. "After" is
the change: relationship insights ranked in `recommendations`, distribution
insights in `distributions`. Both modes (no outcome, and each dataset's
outcome above). Metrics: R@3, R@5, R@10 and MRR, misses counting 0, as in
the other suites.

Removing single-column charts from a list cannot move a two-column chart
down, and a shorter list cannot move a distribution down either. So the
questions are whether the gain is material on new data, whether
distribution findings stay visible, and whether anything else moves.

## Acceptance criteria (decided now)

1. **Material gain (confirmation, no outcome):** the 14 relationship
   insights gain at least one insight in R@10 or at least 0.02 in MRR.
2. **No loss (confirmation, both modes):** no relationship insight ranks
   lower than before.
3. **Distributions stay visible (confirmation, both modes):** both
   distribution insights rank in the top 10 of the distributions list.
4. **Nothing else moves:** on all 12 real-world datasets and the bundled
   samples, every chart's score and components, the dataset notes, the
   charts set aside, and the relative order of two-column charts are
   identical to `main`.
5. **Synthetic benchmark:** in `python -m evaluation.benchmark`, each
   planted pattern looked up in its own list (relationships or
   distributions) keeps top-1 accuracy at 100%, and the null rate of
   charts scoring ≥ 50 stays at 0%.
6. **Tests:** targeted tests for the split, the API, CLI and report
   sections and the app section; the full suite, ruff and mypy pass.

**Reported, not gated:** the same before/after numbers on the original and
held-out suites (development evidence), and both modes in full per dataset.

If a criterion fails, the change is not adjusted to pass on the same data
and no PR is opened. Any amendment is disclosed with its reason, and the
failed version is reported too.

## Results

To be added after the runs.
