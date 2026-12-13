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

To be added after the runs.
