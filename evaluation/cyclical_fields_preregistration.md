# Pre-registration: cyclical calendar fields

Written and committed before the rule was implemented. All 12 real-world
datasets are development data, and the rule's effect on them was simulated
first on main d039da0 with the existing `types=` override (no code change;
script and output: `evaluation/results/cyclical_fields_v1/simulate_main.py`
and `sim_main.json`, copied here unchanged). The benchmark values below are
therefore known in advance. They are pre-registered as the values the
implementation must reproduce, not as a test of a gain.

Discovery labelling (Valid@k, Artifact@k) was closed as exploratory, so no
discovery metric judges this change. Its value on the charts it adds is left
to a by-eye review (requirement 10).

## Problem

Integer month, quarter and day-of-month columns (`mnth` 1-12, `day` 1-31)
are typed `temporal` by name. A `temporal` column with a cyclical name is not
a valid line axis, and `temporal` is not a grouping type, so these columns get
no charts at all, not even a distribution. On the benchmark this hides Bike
`mnth`, Bank `day`, and NYC Weather `month` and `day`; "temperature by month"
in NYC Weather is an expected insight that is never generated.

## Rule

A column that `is_temporal_numeric` types as `temporal` because of a cyclical
name gets a new type when its values are whole numbers in that name's range:

| Names | Range | New type |
|---|---|---|
| month, mnth, month_num, month_number | 1-12 or 0-11 | ordinal |
| quarter, qtr, quarter_num, quarter_number | 1-4 or 0-3 | ordinal |
| day, day_num, day_number | 1-31 | ordinal |
| week, wk, week_num, week_number | 1-53 | numeric_discrete (a histogram and scatters, no line) |

"In range" means the minimum and maximum lie inside one of the listed ranges
(so `month` holding only 3..9 is ordinal; `month` holding both 0 and 12 is not).

Unchanged: `year`, `yr`, `calendar_year`, `fiscal_year` (genuine time axes);
text month and weekday names and weekday codes (already categorical); `hour`
(numeric today; a follow-up with its own proposal).

**Line eligibility.** A `temporal` column with a cyclical name is rejected as
a line axis only when its values lie in that name's calendar range (month
0-12, quarter 0-4, week 0-53, day 0-31). A day counter running 1..400
(elapsed days) stays `temporal` and becomes a valid line axis. Names outside
these four families keep today's name-only check.

**Ordering and readability.** Ordinal levels are shown in calendar order
(1, 2, ..., 12; not by value). Bar and box charts on a calendar field use a
category axis with one tick per level, so all 31 days are labelled. Takeaways
name a level with its column ("Month 7", "Day 31"), as they already do for
numeric groups.

**Overrides.** A user type still wins: `types={"mnth": "temporal"}` restores
today's behaviour exactly (no line, no grouping charts).

No scorer changes.

## Simulated effect (pre-registered values)

Only Bike (`mnth`), Bank (`day`), NYC Weather (`month`, `day`) and the samples
`sample_bike` (`mnth`) and `sample_bank` (`day`) change. Bank is the full
45,211-row file.

Candidates (charts with a y): Bike 90 -> 105 (both modes); Bank 175 -> 195
without an outcome, 178 -> 198 with one; NYC 85 -> 128 (both modes);
sample_bike 90 -> 105; sample_bank 175 -> 195. Each reclassified column gains
exactly one distribution.

Pooled over the 48 relationship insights:

| Metric | No outcome, today | No outcome, rule | Outcome, today | Outcome, rule |
|---|---|---|---|---|
| R@3 | 12 | 12 | 23 | 24 |
| R@5 | 22 | 22 | 30 | 31 |
| R@10 | 32 | 32 | 43 | 44 |
| CR@3 | 34.3% | 34.3% | 65.7% | 68.6% |
| CR@5 | 46.8% | 46.8% | 63.8% | 66.0% |
| CR@10 | 66.7% | 66.7% | 89.6% | 91.7% |
| MRR | 0.2868 | **0.2851** | 0.4084 | 0.4122 |

**MRR without an outcome is expected to fall, from 0.2868 to 0.2851
(-0.0017).** The fall comes from Bike alone: new month charts rank above
expected Bike insights. This is pre-registered as a known cost and is not a
gate failure; MRR differing from 0.2851 is (requirement 3).

Every expected-insight rank that moves:

| Dataset, mode | Insight | Today | Rule |
|---|---|---|---|
| Bike, no outcome | date vs total rentals | 2 | 3 |
| Bike, no outcome | temperature vs total rentals | 4 | 6 |
| Bike, no outcome | season vs total rentals | 7 | 9 |
| Bike, no outcome | weather situation vs total rentals | 9 | 12 |
| Bike, no outcome | humidity vs total rentals | 17 | 22 |
| Bike, outcome | weather situation vs total rentals | 4 | 5 |
| Bike, outcome | humidity vs total rentals | 6 | 7 |
| Bank, no outcome | education vs subscription rate | 44 | 49 |
| Bank, no outcome | balance by subscription | 31 | 35 |
| Bank, no outcome | age by subscription | 50 | 55 |
| Bank, outcome | balance by subscription | 4 | 5 |
| Bank, outcome | education vs subscription rate | 7 | 8 |
| Bank, outcome | age by subscription | 9 | 10 |
| NYC, no outcome | temperature by month | not generated | 4 |
| NYC, outcome | temperature by month | not generated | 3 |

New charts in a top 5 (for the by-eye review):

1. Bike, no outcome, 2nd: `heatmap|season|mnth` (season mostly follows month;
   seasons change around the 21st, so the determinism check does not fold it.
   Reported, not special-cased).
2. Bike, no outcome, 4th: `bar|mnth|temp|mean`.
3. Bike, outcome, 4th: `box|mnth|cnt`.
4. Bank, outcome, 4th: `bar|day|y|mean` (subscription rate by day of month).
5. NYC, no outcome, 4th: `bar|month|temp|mean` (an expected insight).
6. NYC, outcome, 3rd: `bar|month|temp|mean` (the same insight).

NYC `bar|month|dewp|mean` also enters the no-outcome top 10, at 7th.

## Requirements (all must pass; a failure is reported as failed, and none is loosened afterwards)

1. **Detection.** On the 16 bundled tables, exactly these columns change type:
   Bike and sample_bike `mnth`, NYC `month` and `day`, Bank and sample_bank
   `day`, all to `ordinal`. No other column changes type; `year`, `yr` and
   Penguins `year` stay `temporal`.
2. **Unit tests** for every edge case: month 1-12 and 0-11, quarter 1-4 and
   0-3, day 1-31 become ordinal; week 1-53 becomes numeric_discrete; a month
   with a stray 13 is unchanged (not temporal, not ordinal); month 0..12 stays
   temporal and not line-eligible; a day counter 1..400 stays temporal and is
   line-eligible, and gets a line chart; `year`/`yr` unchanged; text months
   unchanged; float-valued `day` (1.5) unchanged; an override
   `types={"mnth": "temporal"}` restores today's type and charts, and
   `types={"day": "temporal"}` on 1..400 keeps the line. Calendar ordering:
   bar, box, count bar and heatmap list levels 1..12 / 1..31 in numeric order
   regardless of row order or values. Readability: a 31-level day chart has
   all 31 levels as category ticks, in order. One existing expectation changes
   on purpose: `tests/test_semantic_types.py` expects numeric `mnth` 1-12 to
   be `temporal`; it becomes `ordinal`. No other existing test changes.
3. **Reproduces the simulation exactly.** For every table and mode in
   `sim_main.json`, the implementation (no overrides) gives the same set of
   candidates, the same score for every chart, the same recommendation order,
   the same distributions and the same expected-insight ranks as the `C` run.
   So every value in the tables above must be met exactly, MRR included.
4. **Scores preserved.** Every chart that does not involve a reclassified
   column keeps an identical score and the same relative order as on main.
5. **Candidates.** Every new candidate involves a reclassified column, and
   each reclassified column gets exactly one distribution.
6. **Benchmarks** (full Bank file, all three suites, both modes): R@3, R@5,
   R@10, CR@3, CR@5 and CR@10 are not lower in either mode; MRR equals the
   simulated value in each mode (0.2851 and 0.4122); every rank move matches
   the table above; NYC temperature by month is generated in both modes.
7. **Synthetic suites.** The synthetic benchmark and the calibration suites
   are identical to main (timings excluded), except the time-semantics suite.
   There, only `inferred_type` changes, only for its month, day, quarter and
   week scenarios, and every line decision and the desired-match rate stay
   the same.
8. **CI.** Full test suite, ruff check, ruff format and mypy pass, and all six
   CI checks are green.
9. **Explanations.** Charts and takeaways list months and days in calendar
   order and name them in plain words. Checked on the NYC and Bike charts.
10. **By-eye review.** The PR shows the 6 new top-5 charts as images, each
    beside the chart it displaced from that top 5, for Josh to judge. Their
    value is not measured by any metric, and the PR says so.
