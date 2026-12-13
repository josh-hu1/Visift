# Results: cyclical calendar fields

Checked against the [pre-registration](cyclical_fields_preregistration.md),
which was committed (98d98c2) before any code changed. Every requirement is
listed with its result, and nothing in the pre-registration was changed after
it was committed. All runs were in a 4-core Linux container, on main d039da0
and on this branch, with the full 45,211-row Bank Marketing file.

**Summary: all 10 requirements pass (all six CI checks green on ea15cd0). One
deviation, disclosed below: the override the pre-registration names did not
exist, so it was added.** The new charts' value is not measured by any metric
(requirement 10 is a by-eye review).

One small change came after the suite and benchmark runs: the line check keeps
reading column names exactly as it did on main (spaces and hyphens to
underscores), rather than a stricter normalisation that would also have
matched names such as `month.`. On the final code, the 28 table-modes were
rerun and are identical, and the time-semantics suite is identical. No other
suite or benchmark table has a calendar-named column.

## Requirements

| # | Requirement | Result |
|---|---|---|
| 1 | Detection on the 16 tables | **Pass.** Exactly Bike and sample_bike `mnth`, NYC `month` and `day`, Bank and sample_bank `day` change, all from `temporal` to `ordinal`. Penguins `year`, Bike `yr` and NYC `year` stay `temporal`. |
| 2 | Unit tests | **Pass**, with the deviation below. [`tests/test_calendar_fields.py`](../tests/test_calendar_fields.py) has 47 tests covering each listed edge case. The one changed expectation is in `tests/test_semantic_types.py` (numeric `mnth` 1-12: `temporal` to `ordinal`). No other existing test changed. Full suite: 634 passed. |
| 3 | Reproduces the simulation exactly | **Pass.** 28 table-modes (16 tables, plus the 12 with an outcome), 0 mismatches in candidates, scores, order, distributions and expected-insight ranks ([`compare.py`](results/cyclical_fields_v1/compare.py) against [`sim_main.json`](results/cyclical_fields_v1/sim_main.json); output in [`implementation.json`](results/cyclical_fields_v1/implementation.json)). |
| 4 | Scores preserved | **Pass.** Main was rerun with the same script ([`main_d039da0.json`](results/cyclical_fields_v1/main_d039da0.json)) and matches the simulation's "today" run exactly. Against it, every chart that existed on main keeps its exact score, none is lost, and the charts not involving a reclassified column keep their order ([`req45.py`](results/cyclical_fields_v1/req45.py)). |
| 5 | Candidates | **Pass.** Every new chart involves a reclassified column (Bike +15, Bank +20, NYC +43, the samples alike), and each reclassified column gains exactly one distribution. |
| 6 | Benchmarks | **Pass.** Every value below equals its pre-registered value, MRR included, and every rank move matches the pre-registered table, with no other move. NYC temperature by month is generated in both modes. |
| 7 | Synthetic suites | **Pass.** All 15 suites were run fresh on main and on the branch. Every result CSV and console log is identical apart from timing columns, except the time-semantics suite. There, only `inferred_type` changes, only for its month, day, quarter and week scenarios, and every line decision and the 100% desired-match rate stay the same. The red-noise seasonality suite reports FAILED on both main and the branch, with identical output; that is an existing criterion, not a change ([`diff_suites.py`](results/cyclical_fields_v1/diff_suites.py), [output](results/cyclical_fields_v1/synthetic_suites_diff.txt)). |
| 8 | CI | **Pass.** Tests, ruff check, ruff format and mypy pass locally, and all six CI checks are green (PR 66, head ea15cd0). |
| 9 | Explanations | **Pass.** Bar, box, count bar and heatmap list months and days 1, 2, ..., 31 in order, whatever the row order (unit tests and the gallery). Takeaways name a level with its column, as for other numeric groups: "Average Temp is highest for Month 7 (80.1) and lowest for Month 2 (34.3)". For Bike Sharing the column is called `mnth`, so it reads "Mnth 7"; months are not turned into names such as "July". |
| 10 | By-eye review | Delivered: the [gallery](results/cyclical_fields_v1/gallery/README.md) shows the 6 new top-5 charts, each beside the chart it pushed out of that top 5. It is for Josh to judge. |

## Deviation: the `temporal` override

Requirement 2 says an override `types={"mnth": "temporal"}` restores today's
behaviour. On main, `temporal` was not an accepted override (it raised
"unknown type"), and the nearest existing one, `datetime`, refuses month
numbers because they don't parse as dates. So `temporal` was added to the
override types: whole numbers only ("its values are not whole numbers"
otherwise), described as "whole numbers that mark time (years, month numbers):
a line axis, except a month, quarter, week or day within its calendar range".
It appears in the app's type menu and the CLI help. It changes no inferred
type and no score, and with it a month column gets no charts again, as on
main (tested).

## Benchmark values

All 12 datasets, 48 relationship insights, as listed:

| Metric | No outcome, main | No outcome, now | Outcome, main | Outcome, now |
|---|---|---|---|---|
| R@3 | 12 | 12 | 23 | 24 |
| R@5 | 22 | 22 | 30 | 31 |
| R@10 | 32 | 32 | 43 | 44 |
| CR@3 | 34.3% | 34.3% | 65.7% | 68.6% |
| CR@5 | 46.8% | 46.8% | 63.8% | 66.0% |
| CR@10 | 66.7% | 66.7% | 89.6% | 91.7% |
| MRR | 0.2868 | **0.2851** | 0.4084 | 0.4122 |

The fall in MRR without an outcome (-0.0017) was pre-registered and comes
from Bike Sharing. Rank moves (all pre-registered, no others):

| Dataset, mode | Insight | Main | Now |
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

The gates are pooled over the 48 insights, which hides a split by suite
(R@3 / R@5 / R@10, MRR, as listed):

| Suite | No outcome, main | No outcome, now | Outcome, main | Outcome, now |
|---|---|---|---|---|
| Original (19) | 21 / 42 / 68%, 0.248 | 21 / 37 / 63%, 0.231 | 53 / 68 / 100%, 0.425 | 53 / 68 / 100%, 0.417 |
| Held-out (15) | 27 / 53 / 67%, 0.339 | unchanged | 53 / 73 / 93%, 0.446 | unchanged |
| Confirmation (14) | 29 / 43 / 64%, 0.283 | 29 / 50 / 71%, 0.301 | 36 / 43 / 71%, 0.345 | 43 / 50 / 79%, 0.369 |

So the original suite loses (Bike Sharing's insights move down; weather
situation leaves the top 10 without an outcome) and the confirmation suite
gains (NYC temperature by month). The effect-size baseline ranks the same
candidates, so it changes too: without an outcome 25 / 29 / 46%, 0.218 (was
23 / 27 / 48%, 0.212), with one 40 / 54 / 71%, 0.345 (was 42 / 54 / 71%,
0.343).

## Files

- Rule: [`semantic_types.py`](../src/visift/semantic_types.py)
  (`calendar_field`, `calendar_field_type`, `is_calendar_position_axis`),
  range-based line check in
  [`candidate_generator.py`](../src/visift/candidate_generator.py), and one
  labelled tick per level in
  [`renderer.py`](../src/visift/visualization/renderer.py)
  (`apply_calendar_axis`, calendar fields only; other numeric groups keep
  their axis).
- Benchmark result files: `evaluation/results/real_world*_v1/` (original and
  confirmation suites rerun; the held-out suite reran identically apart from
  timings and float rounding in the last digits, so its files were left as
  they were). Earlier files:
  [`history/before_cyclical_fields/`](results/history/before_cyclical_fields/).
  Console logs: [`logs/cyclical_fields/`](results/logs/cyclical_fields/).
- Checks: [`results/cyclical_fields_v1/`](results/cyclical_fields_v1/). The
  scripts ran in the container and refer to its scratch paths.
