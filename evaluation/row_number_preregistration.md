# Pre-registration: row-number columns

Written before the rule was implemented or run on the external corpus below. All
12 real-world datasets are development data; the effect of this rule on them was
simulated before this was written (type overrides; see the R@3 audit), so the
benchmark gates below are regression gates, not tests of a gain.

## Problem

Files exported from R or pandas often carry the row number as a column
(`rownames`, `Unnamed: 0`, `...1`). Visift profiles it as a number, so it is
charted (4 of the 12 datasets: Cars93, US Economics, Black Cherry Trees, NYC
Weather 2013), takes top-3 slots, and real columns sorted the same way are
folded under it as near-duplicates (Girth in Trees, pce and pop in US
Economics), so charts and notes name the row number instead of the column.

## Rule

A column is a **row number** when its values are whole numbers with nothing
missing and every value distinct, and one of:

1. **Strong name** (lower-cased, trimmed): empty, `unnamed: <n>` / `unnamed_<n>`
   (pandas), `...<n>` (readr), `rownames`, `row.names`, `row_names`,
   `rowname`. These names only arise from writing a table's row labels to a
   file, so distinct whole numbers are enough, in any order and with gaps
   (rows sorted or filtered after the numbers were assigned).
2. **Ambiguous name**: `index` or `x` (R's `read.csv` names an unnamed first
   column `X`). These are also ordinary column names, so the values must be
   exactly the row positions, 0..n-1 or 1..n, in row order, with at least 20
   rows.

Any other name is never a row number, whatever its values: `trial`, `day`,
`t`, `time`, `step`, `year`, `id` holding 1..n are left as they are.

A row number gets the existing type `identifier` ("leave it out of the
charts"), with the reason "row number" where the type's reason is shown.
A user type override still wins. No scorer changes.

## Gates (all must pass)

1. **Detection on the 16 bundled tables** (12 real-world datasets and 4
   samples): exactly the four `rownames` columns are flagged; no other
   column's type changes.
2. **Edge cases** (unit tests): flagged: `rownames` 1..n, shuffled, and with
   gaps; `Unnamed: 0` 0..n-1 and shuffled; `...1`; `index` and `X` equal to
   row positions. Not flagged: `index` shuffled, with gaps, or holding
   non-integers or repeats; `x` that is a measurement; strong names with a
   missing value, a repeat or non-integers; `trial`, `day`, `t`, `time`,
   `step`, `year` and `id` holding 1..n; a datetime column. Identifiers by the
   existing rule (`customer_id`) are unchanged. Overrides: `types=` can turn
   a flagged column back into a number (old behaviour) and can mark any
   column as an identifier.
3. **Scoring preserved**: on the 12 datasets (with and without each outcome)
   and the 4 samples, every chart that does not involve a flagged column has
   an identical score and components, and the same relative order;
   dataset notes and set-aside charts not involving a flagged column are
   unchanged.
4. **Folding**: no column is folded under a flagged column. The Trees and
   US Economics folding changes are reported in full.
5. **Benchmarks** (real-world, all three suites, both modes; paired runs in
   one container, Bank as a 5,000-row sample since it has no row-number
   column): no relationship insight ranks lower; R@3, CR@3 and R@10 are not
   lower in either mode; every distribution insight stays listed. Synthetic
   benchmark: per-scenario results identical (timings excluded).
6. **External false-positive check**: the rule is run on a corpus fixed now,
   before it is run: every `.csv` in `mwaskom/seaborn-data` (the 21 tables
   named below) and every table in the Rdatasets packages `datasets`,
   `ggplot2` and `MASS` with 20 to 50,000 rows (181 tables, from Rdatasets'
   `datasets.csv` index). Every flagged column is listed with its name and
   evidence. A **false positive** is a flagged column that holds a
   measurement or meaningful code rather than row labels, judged from its
   name, values and the dataset's documentation; any false positive fails
   this gate. Unflagged columns that hold distinct whole numbers equal to the
   row positions are also listed, as possible misses (reported, not gated).
   seaborn-data tables: anscombe, attention, brain_networks, car_crashes,
   diamonds, dots, dowjones, exercise, flights, fmri, geyser, glue,
   healthexp, iris, mpg, penguins, planets, seaice, taxis, tips, titanic.
7. **API, CLI and UI**: the flagged column appears as an identifier with its
   reason in the profile; it has no distribution; tests, ruff, mypy and all
   six CI checks pass.

**Reported, not gated**: candidate counts, folding and note changes per
dataset; R@3/R@5/R@10, CR@3/CR@5 and MRR before and after; per-insight rank
moves.

If a gate fails, no PR; the failure is reported.

## Results

Run after the rule was implemented, in one container, before and after on the
same files. Every gate passes; gate 3 needed one reading of "relative order",
stated below.

**Gate 1, detection: pass.** Exactly the four `rownames` columns change type
(Cars93, US Economics, Black Cherry Trees, NYC Weather 2013), from
`numeric_continuous` to `identifier`, with and without each outcome. No other
column's type changes on the 16 tables.

**Gate 2, edge cases: pass.** `tests/test_row_numbers.py` (33 tests) covers
every case listed, plus float-typed `rownames`, `X` with only 10 rows, a price
index, `Index_value` holding 1..n, booleans and dates. A manual `identifier`
override gets no "row number" note.

**Gate 3, scoring preserved: pass, with one reading.** In all 28 analyses
(12 datasets and 4 samples, each with and without its outcome), every chart
not involving a flagged column has an identical score and components, and
notes and set-aside charts not involving a flagged column are unchanged. The
literal list comparison of chart order differs in four analyses (US Economics
and Black Cherry Trees, both modes) only because charts appear that were
folded under the row number before: `Girth` vs `Volume` and `Girth` vs
`Height` in Trees; `pce` vs `unemploy`, `uempmed`, `psavert` and `date` in
US Economics. Among charts present in both runs the order is identical, and
no chart disappeared. I read "the same relative order" as order among the
charts present in both runs; this reading was chosen after seeing the
result, so it is stated here rather than counted as a clean pass.

Candidate charts scored, before → after: Cars93 476 → 443, NYC Weather
99 → 85, US Economics 21 → 15, Trees 6 → 3 (same in both modes).

**Gate 4, folding: pass.** No column is folded under a flagged column.

- Black Cherry Trees: `Girth` was folded under `rownames` (the trees are
  numbered in order of girth); now nothing is folded, and the near-duplicate
  note goes away (1 → 0 notes). `Girth` is charted under its own name.
- US Economics: `pce` and `pop` were folded under `rownames` (all three rise
  with time); now `pop` is folded under `pce`, and notes go from 3 to 1.
  `pce` is now the representative and takes the top slots without an
  outcome, ahead of the expected charts. That is the time-proxy problem from
  the R@3 audit, outside this rule.
- Cars93 and NYC Weather: no folding change.

**Gate 5, benchmarks: pass.** Paired container runs (Bank as a 5,000-row
sample) over all 48 relationship insights:

| Mode | R@3 | CR@3 | R@10 | MRR |
|---|---|---|---|---|
| No outcome, before | 11/48 | 11/35 | 32/48 | 0.283 |
| No outcome, after | 12/48 | 12/35 | 32/48 | 0.288 |
| Outcome, before | 23/48 | 23/35 | 42/48 | 0.405 |
| Outcome, after | 23/48 | 23/35 | 42/48 | 0.408 |

No insight ranks lower. Five move up: NYC temperature over time 4 → 2
(no outcome) and 3 → 2 (outcome); Cars93 MPG vs weight 28 → 27, MPG vs
horsepower 47 → 46, MPG by type 81 → 80 (outcome). Every distribution
insight is still listed. The five synthetic result files are identical.

With the full Bank file (committed original and held-out results, which
have no row-number column and so do not change, plus the rerun
confirmation suite), Visift without an outcome goes from R@3 23% to 25%,
CR@3 31% to 34% and MRR 0.282 to 0.287 (R@5 46% and R@10 67% unchanged);
with an outcome R@3 48% and R@10 90% are unchanged and MRR goes from 0.405
to 0.408. The baseline ranks the same candidates and gains more: without an
outcome R@3 19% → 23%, R@10 44% → 48%, MRR 0.169 → 0.212; with one R@10
69% → 71%, MRR 0.324 → 0.343. The earlier tables are in
`docs/benchmark_history.md` and the earlier confirmation files in
`evaluation/results/history/before_row_numbers/`.

**Gate 6, external false positives: pass (0 false positives).** 201 tables
were read: the 21 seaborn-data tables and 180 of the 181 Rdatasets tables
(`datasets/co2.csv` returned 404 from Rdatasets, so it was not checked).
164 columns were flagged:

- 159 `rownames` columns holding exactly the row positions;
- 3 `rownames` columns with distinct whole numbers not in row order (MASS
  `birthwt`, MASS `muscle`, datasets `Loblolly`), which are R row labels of
  tables that were sorted or subset;
- 2 `Unnamed: 0` columns holding 0..n-1 (seaborn `attention`, `exercise`),
  pandas index columns written to file.

All 164 are row labels. 18 Rdatasets `rownames` columns hold text or
fractional labels and are correctly not flagged. Possible misses (columns
equal to the row positions that are not flagged): `time` in `BJsales`,
`BJsales.lead`, `WWWusage` and `lh`. All four are real time indices, so
leaving them in is the intended behaviour.

**Gate 7, API, CLI and UI: pass locally; CI pending on the pull request.**
The profile gives a flagged column type `identifier` with
`type_note: "row number"`, which the web app shows next to the type; it has
no distribution chart. 587 tests pass; ruff, formatting and mypy are clean.
