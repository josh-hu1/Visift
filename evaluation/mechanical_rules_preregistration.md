# Pre-registration: mechanical relationships and collection-design caveats

Written and committed before any production code, and before any synthetic
or external result for these rules was seen. The commit that adds this file
is the freeze. It also adds, unchanged afterwards:

- `evaluation/mechanical_rules/reference.py`: the frozen reference
  detectors. Every threshold is a module constant there.
- `evaluation/mechanical_rules/synthetic.py`: positive controls, hard
  negative controls and pure-noise tables, with sizes, replicate counts,
  seeds and pass rates. Only the generators were executed before the
  freeze, to check that each builds a table without an error. No detector
  was run on them.
- `evaluation/mechanical_rules/run_external.py`: the external corpus, pinned
  to fixed git revisions, and the blinded judging sheet. Not run.
- `evaluation/mechanical_rules/run_development.py` and
  `evaluation/results/mechanical_rules_v1/development.json`: the detectors
  on the 12 development datasets. These values become the regression gates.

The rules and caveats come from the mechanical-relationships audit (labels,
occupancy, false-positive scans and per-rule detail), which used only the 12
development datasets. All 12 are development data, so nothing measured on
them is evidence that a rule works. They supply regression gates only.

**Exposure, stated up front.** The external corpus below is the one the
row-number pre-registration used. That check read every table's columns to
look for row labels. Separately, `airquality` and `Seatbelts` were named for
the halted discovery pilot 3. No mechanical rule or caveat has been run on
any external table. I also know many of these classic tables from general
knowledge. No threshold was set by looking at them.

## Actions

Scores never change. No chart is deleted, and eligibility rules do not change.

| Rule | Action | What the user sees |
|---|---|---|
| R1 whole near-duplicate clusters | Suppress | The chart leaves the ranking and appears in the dataset notes (`notes`, `noted_charts`) with the reason, as the redundancy rules already do |
| R2 timestamp components | Suppress | Same |
| R3 sentinel-coded missingness | Suppress | Same |
| R5 calendar schedules | Suppress | Same |
| R4 shared trend | Annotate | A caveat line on the chart's takeaway; rank unchanged |
| R6 nonlinear joint determination | Annotate | A dataset note naming the three columns; no chart caveat; rank unchanged |
| K1 uneven calendar coverage with a mix shift | Annotate | A caveat line on the chart's takeaway |
| K2 calendar gaps tied to the measure | Annotate | Same |
| K3 selective recording | Annotate | Same |

Demotion is not used.

## Rules (summary; `reference.py` is authoritative)

- **R1.** Two members of one near-duplicate cluster (the existing Spearman
  ≥ 0.97 groups, read from `aliases`), whose own pair is not already noted,
  with |Spearman| ≥ 0.90 between them.
- **R2.** A numeric column equals one part of a datetime column (hour, day,
  month, year or weekday, with Monday as 0 and hour and weekday taken
  modulo 24 and 7) plus at most two fixed offsets, in ≥ 99% of rows (one
  offset if one alone reaches 99%). The part takes ≥ 3 values (2 for year)
  among all matched rows, and among the rows of each offset used. Only the
  column's chart against its own datetime is suppressed.
- **R3.** A numeric column X has an edge value s (its minimum or maximum),
  held by ≥ 5% of non-missing rows, with ≥ 30 other rows. One of two
  conditions holds:
  - Y is numeric, and X = s puts Y at one of Y's own edge values v in
    ≥ 99% of those rows, against ≤ 50% of the other rows.
  - Y is not numeric, and its modal level v among the X = s rows coincides
    with X = s both ways, ≥ 99% each.

  Then, on rows with neither code (≥ 30), the association falls below 0.30.
  For a numeric Y that is |Spearman|; otherwise it is η, the square root of
  η². The outcome column is never X or Y.
- **R4.** One row per time point of a datetime column. Two numeric columns
  that are not folded as near-duplicates, each with |Spearman with time|
  ≥ 0.50, and |Spearman| ≥ 0.50 with each other. The yearly values are
  taken in the month of the series' first row, over consecutive years. The
  changes are log changes when both series are strictly positive, else
  plain changes. The rule needs ≥ 20 changes, and it fires when their
  Spearman has p ≥ 0.10.
- **R5.** The datetime spans ≥ 730 days and ≥ 2 calendar years. A column
  with 2 to 12 levels takes a single level on each month-day in ≥ 99% of
  month-days, and changes level at most (levels + 1) times per year. It is
  suppressed against the datetime and against that datetime's R2 month and
  day columns.
- **R6.** Three numeric columns that are not folded, with no pair already
  noted and ≥ 100 complete rows (up to 50,000, sampled with seed 0). Some
  orientation passes three tests:
  - a quadratic least-squares prescreen with in-sample R² ≥ 0.99;
  - each single input ≤ 0.99, both in that prescreen and in
    cross-validation;
  - gradient boosting (200 iterations, seed 0) on 5 shuffled folds (seed 0)
    giving a mean R² ≥ 0.999.
- **K1.** Applies to a bar, box or heatmap with a calendar column (a
  month/quarter/day/week number, month names or weekday names). The largest
  level has ≥ 3 times the median level's rows. Another column, which must
  not be calendar, on the chart, an R2/R5 partner or a noted partner, has
  bias-corrected V (≤ 31 levels) or η (numeric) ≥ 0.30 with p ≤ 0.001.
  The caveat names the strongest such column.
- **K2.** Applies to a bar or box with a calendar column. Another column
  with 2 to 12 levels, not float and with the same exclusions as K1, has
  empty calendar × level cells whose expected count is ≥ 5. It must also be
  linked to the chart's measure: Kruskal-Wallis p ≤ 0.001 and η² ≥ 0.01,
  or chi-squared p ≤ 0.001 and V ≥ 0.10.
- **K3.** A scatter using < 50% of rows. Rows where its sparser column is
  recorded differ from the rest on another numeric column (≥ 3 values,
  ≥ 30 rows on each side), with Mann-Whitney p ≤ 0.001 and |rank-biserial|
  ≥ 0.30. The caveat names the largest such difference.

Caveats are checked on the top 10 ranked charts after suppression.

## Development values (exact; `development.json`)

Suppressed charts. R1, R2, R3 and R5 flag 28 column pairs across the 24
table-modes. Most have no chart, because the column is folded or the pair
is not charted. These charts leave the ranking:

| Dataset | Chart | Rule | Rank, no outcome | Rank, outcome |
|---|---|---|---|---|
| Bank | pdays by poutcome (`bar|poutcome|pdays|mean`) | R3 | 1 | 15 |
| Pima | skin thickness vs insulin | R3 | 2 | 9 |
| Cars93 | Min.Price vs Max.Price | R1 | 2 | 24 |
| Bike | season by month heatmap | R5 | 2 | 13 |
| NYC Weather | hour over time | R2 | 6 | 17 |

Annotations:

- R4: US Economics pce vs unemploy (levels 0.59, changes −0.13, p 0.38) and
  pce vs uempmed (0.73, −0.17, p 0.26), in both modes. It does not fire on
  pce vs psavert (p 0.051), on the psavert pairs (levels |ρ| 0.27 and 0.46,
  under 0.50) or on uempmed vs unemploy (p < 0.001).
- R6: NYC Weather temp, dewp and humid, in both modes. Temp scores 0.9995
  and dewp 0.9996; humid does not pass.

Caveats:

- K1: four Bank charts. Without an outcome, these are housing by month,
  subscription by month, and contact × month, where the partner is housing
  (V 0.50); for the first two it is contact (V 0.51). With an outcome, it is
  subscription by month.
- K3: NYC wind speed vs gust (no outcome) and temperature vs gust (outcome).
- K2: none.

Pooled over the 48 relationship insights, with R1/R2/R3/R5 suppressed:

| Metric | No outcome, main | No outcome, rules | Outcome, main | Outcome, rules |
|---|---|---|---|---|
| R@3 | 12 | 14 | 24 | 24 |
| R@5 | 22 | 24 | 31 | 31 |
| R@10 | 32 | 33 | 44 | 44 |
| CR@3 | 34.3% | 40.0% | 68.6% | 68.6% |
| CR@5 | 46.8% | 51.1% | 66.0% | 66.0% |
| CR@10 | 66.7% | 68.8% | 91.7% | 91.7% |
| MRR | 0.2851 | 0.2964 | 0.4122 | 0.4123 |

No expected insight is suppressed. Every expected-insight rank that moves
goes up by exactly one place: Bike 5, Bank 6, Pima 2 and Cars93 8. The full
list is in `development.json`. Annotations and caveats move nothing.

## Hard negative controls

**Development** (gated exactly as below, in both modes):

- NYC dew point vs temperature (an expected insight) and every other
  expected insight are never suppressed.
- Trees volume, girth and height get no R6 note.
- Auto MPG cylinders vs origin is not flagged by R3.
- Pima pregnancies (14.5% zeros) is not flagged by R3.
- US Economics uempmed vs unemploy gets no R4 caveat.
- Bike workingday, holiday and weathersit are not flagged by R2 or R5.
- Tips day charts get no K2 caveat. This is the motivating case, and it is a
  known miss, recorded as such.
- Bike weekday × workingday and Bank month × default get no K2 caveat.

**Synthetic** (`synthetic.py`, each at 50, 200, 1,000, 5,000 and 50,000
rows; 100 replicates, or 20 at 50 and at 50,000 rows):

| Rule | Hard negatives (must stay silent) |
|---|---|
| R1 | Column correlated 0.89 with a cluster but outside it |
| R2 | Hour with ±1 noise in 5% of rows; holiday, workingday and a 99.5%-zero flag beside date-only stamps |
| R3 | Rain and runoff (shared zeros, real link on the rest); every 8-cylinder car American (one-way); two unrelated zero-inflated counts |
| R5 | Frost from a noisy seasonal temperature; workingday; season on a one-year table |
| R4 | Co-moving walks (shared shocks, ρ 0.8); cointegrated pair |
| R6 | Tree volume with 10% multiplicative noise; three columns sharing one factor (ρ ≈ 0.9) |
| K1 | Uneven months with an independent partner; even months with a shifted partner |
| K2 | The same weekday gaps with the measure unrelated to meal; impossible dates (month × day) |
| K3 | Gust missing completely at random |

Positive controls: noisy readings (R1); hourly local time with daylight
saving and daily codes (R2); shared "not measured" zeros and a −1
"never contacted" code (R3); astronomical seasons and fiscal quarters (R5);
independent random walks with drift (R4); a Magnus humidity formula and a
share x1/(x1+x2) (R6); and the planted K1, K2 and K3 scenarios. Pure-noise
tables (a date, numeric, categorical, flag and month columns) run every
rule and caveat.

## Per-rule external validation (all must pass for a rule to ship)

1. **Synthetic positives** fire in ≥ 95% of replicates at each gated size:
   - R1, R2, R3, K1 and K3: 200 to 50,000 rows;
   - R5 and K2: 1,000 to 50,000 rows (R5 needs two years of daily rows);
   - R4: 21, 40, 80 and 160 years;
   - R6: 50,000 rows only. NYC passes on its full 26,114 rows but not on a
     4,000-row sample, so R6 is a large-table check.

   Smaller sizes are reported, not gated.
2. **Synthetic hard negatives** fire in ≤ 1% of replicates at every gated
   size; the cointegrated R4 pair may fire in ≤ 5%. Pure-noise tables
   produce nothing from any rule or caveat in ≥ 99%.
3. **External corpus**, pinned:
   - seaborn-data at `71e2436a092d714350de0fc409ca8a8714e7e78f`: its 21
     tables minus diamonds, mpg, penguins, tips and titanic.
   - Rdatasets at `1dcc2bf5f955cc1224a3e1307256e1fe86b68dae`: every table in
     `datasets`, `ggplot2` and `MASS` with 20 to 50,000 rows, minus Cars93,
     economics, economics_long, trees, ggplot2 diamonds, Pima.tr, Pima.tr2,
     Pima.te and Titanic. These are the same data as a development table.

   Every flag, note and caveat goes into a shuffled judging sheet without
   its rule. Josh judges each against the dataset's documentation, before
   the key is opened.
   - A **set-aside item** is judged mechanical, informative or unsure. Both
     informative and unsure count as false positives.
   - A **note or caveat** is judged true and relevant, true but irrelevant,
     or misleading. Every number in it is also recomputed automatically,
     and any mismatch fails that rule.

   Limits:

   | Rule | Limit |
   |---|---|
   | R1, R2 | 0 false positives |
   | R3, R5 | ≤ 1 false positive each |
   | R4, R6 | ≤ 1 misleading each |
   | K1, K2, K3 | 0 misleading, and ≤ 1 in 5 irrelevant where ≥ 5 fire (fewer: reported) |

   Tables that fail to load or run are listed, never dropped silently.
4. Each failed criterion is reported as failed. A failed rule does not ship.
   Its threshold is not loosened afterwards.

## Regression gates (each implementation PR)

1. **Exact reproduction.** On all 12 development datasets in both modes,
   the production flags, suppressed charts, notes, annotations, caveats and
   expected-insight ranks equal `development.json` for the rules in that PR.
2. **Scores preserved.** Every chart keeps an identical score. Unsuppressed
   charts keep their relative order. The candidate set and the distribution
   list are unchanged.
3. **Accessible with explanations.** Every suppressed chart is in
   `noted_charts`, with a note whose reason names the rule's evidence. This
   holds in the API, the CLI and the UI.
4. **Metrics.** The table above is met exactly for the rules in the PR (each
   PR states its own expected subset in advance). R@k and CR@k are never
   lower than main in either mode.
5. **Hard negatives.** Every development hard negative above holds.
6. **Synthetic benchmark suites** are unchanged except where the PR names a
   change in advance. Tests, ruff, ruff format, mypy and all six CI checks
   pass.
7. **Runtime.** On the 12 datasets, median `analyze()` time rises ≤ 25% and
   no table more than doubles.

## Rollback criteria (after a rule ships)

A rule is reverted by reverting its own PR. Each rule ships alone, in this
order: R2, R1, R3, R5, K1, K3, K2, R4, R6. It is reverted if any of these
happens:

- a confirmed false positive suppresses an expected insight in any
  benchmark suite;
- a confirmed false positive is reported by a user and judged by Josh. For
  R1 and R2 one is enough; for R3 and R5 two;
- a caveat confirmed as misleading;
- any score changes;
- a runtime gate regression.

## Freeze rules

After this commit, `reference.py`, every threshold and `synthetic.py` do not
change. A bug fix in a runner that leaves the detectors, thresholds and
generators alone is allowed, and is listed with its diff. If a detector bug
is found after external results are seen, the affected rule fails this
round. A corrected version needs its own pre-registration and a corpus
fixed before it is run. Any difference between the reference detectors and a
production implementation is reported, and is not resolved by editing
`reference.py`.
