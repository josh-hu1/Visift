# Held-out real-world set: pre-registration

Written 7 December 2026, and committed and pushed before Visift, the baseline
or the pre-Phase-2 engine was run on any of these files. The commit that adds
this file is the record of that order; the results come in later commits.

## Why

The real-world benchmark's four datasets (Palmer Penguins, Bike Sharing,
Titanic, Bank Marketing) have been in use since Phase 1. Every scoring change
since then was checked on them, so they are no longer a clean test of how
Visift does on data it has not seen. This set adds four more datasets whose
expected insights were written down before any run, so that:

1. we learn whether the original headline numbers hold up on new data, and
2. future scoring changes have data to be checked on that they were not
   developed on.

The original suite, its expectations and its result directories are not
changed. The held-out set is scored and reported separately.

## Datasets

All four are used exactly as distributed. The download script
(`python -m evaluation.real_world.download_holdout`) refuses a file whose
SHA-256, row count or columns differ from these.

| Dataset | File | Source URL | Rows | SHA-256 | Target |
|---|---|---|---:|---|---|
| Restaurant Tips | `tips.csv` | https://raw.githubusercontent.com/mwaskom/seaborn-data/master/tips.csv | 244 | `e54cc4d2ce1bff65d32ca60b3e4b802e06bde1d7e7caf6f796f6bf7370e863b0` | `tip` |
| Diamonds | `diamonds.csv` | https://raw.githubusercontent.com/mwaskom/seaborn-data/master/diamonds.csv | 53,940 | `9574730b03aba241d899c4a97511c5061b19358fab89510774fb6c24168345c4` | `price` |
| Auto MPG | `auto_mpg.csv` | https://raw.githubusercontent.com/mwaskom/seaborn-data/master/mpg.csv | 398 | `c14b8b855ea7ee86cb9736bf8caaf281c4685ca08826f3eb2acaccaaf40f0d5a` | `mpg` |
| Pima Diabetes | `pima_diabetes.csv` | https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv | 768 | `698c203a14aa31941d2251175330c9199f3ccdb31597abbba2a3e35416257a72` | `Outcome` |

Citations, licences and full rationales are in
[`holdout_expectations.py`](holdout_expectations.py).

## The 20 expected insights

An insight counts as found when a recommendation uses exactly its variables
and the recommended chart, or one of its alternative views, is one of the
acceptable charts, with the required orientation where one is given. This is
the same matcher the original suite uses.

| Dataset | Insight | Variables | Acceptable charts | Orientation | Source of the finding |
|---|---|---|---|---|---|
| Tips | `tip_vs_total_bill` | total_bill, tip | scatter | | Bryant and Smith 1995; Cook and Swayne 2007 |
| Tips | `tip_distribution` | tip | histogram | x = tip | Cook and Swayne 2007 (rounding shows in the histogram) |
| Tips | `party_size_vs_total_bill` | size, total_bill | scatter, box, bar | | Standard second variable in analyses of the data |
| Tips | `day_vs_meal` | day, time | heatmap | | Collection design: Thursday is lunch, weekends are dinner |
| Diamonds | `price_vs_carat` | carat, price | scatter | | Wickham and Grolemund 2017 |
| Diamonds | `carat_distribution` | carat | histogram | x = carat | Wickham and Grolemund 2017 |
| Diamonds | `price_by_cut` | cut, price | box, bar | x = cut, y = price | Wickham and Grolemund 2017 (the cut paradox) |
| Diamonds | `price_by_color` | color, price | box, bar | x = color, y = price | Wickham and Grolemund 2017 |
| Diamonds | `carat_by_cut` | cut, carat | box, bar | x = cut, y = carat | Wickham and Grolemund 2017 (explains the paradox) |
| Diamonds | `width_unusual_values` | y | histogram | x = y | Wickham and Grolemund 2017 (unusual values) |
| Auto MPG | `mpg_vs_weight` | weight, mpg | scatter | | James et al. 2021 |
| Auto MPG | `mpg_vs_horsepower` | horsepower, mpg | scatter | | James et al. 2021 (non-linear fit example) |
| Auto MPG | `mpg_by_cylinders` | cylinders, mpg | box, bar, scatter | | James et al. 2021 |
| Auto MPG | `mpg_by_origin` | origin, mpg | box, bar | x = origin, y = mpg | James et al. 2021 |
| Auto MPG | `mpg_by_model_year` | model_year, mpg | line, scatter, box, bar | | James et al. 2021 |
| Auto MPG | `mpg_distribution` | mpg | histogram | x = mpg | Outcome distribution |
| Pima | `glucose_by_outcome` | Outcome, Glucose | box, bar | | Smith et al. 1988; diagnosis is by this test |
| Pima | `bmi_by_outcome` | Outcome, BMI | box, bar | | Established risk factor |
| Pima | `age_by_outcome` | Outcome, Age | box, bar | | Established risk factor |
| Pima | `insulin_zero_values` | Insulin | histogram | x = Insulin | Best-known data-quality trap: zeros coding missing values |

Semantic-type expectations for every column are in the same file. They are
scored and reported, with no hypothesis attached.

## Who wrote these, and what they saw

Claude (the AI assistant doing this work) chose the datasets and wrote the
expectations. It knows Visift's chart families and the matcher's rules, which
is needed to write expectations in the harness's terms, and it has seen how
Visift ranks the original four datasets. Before this commit it had seen only
the header line, row count and checksum of each new file, and had not run
Visift, the baseline or any other analysis on them.

Each insight is a standard finding from the cited source rather than a guess
at what Visift will rank well. That lowers, but does not remove, the risk that
the author picked insights Visift happens to find. A sign of that bias would
be held-out scores well above the original suite's.

## What is run

* Engine: Visift as of `main` at `999d535`, with no change to `src/visift` in
  this work.
* Systems: the effect-size-only baseline, Visift before Phase 2 (`4aa4729`,
  no-target mode only, as in the original comparison) and Visift now.
* Modes: no-target (the default ranking) and target (each dataset's target
  above).
* Command: `python -m evaluation.real_world.benchmark --suite holdout --ranker
  all`, which writes `evaluation/results/real_world_holdout_*` and
  `evaluation/results/real_world_holdout_comparison.csv`.
* Default settings only. No configuration, threshold or seed is chosen for
  this set.

## Metrics

Recall@3, Recall@5, Recall@10 and mean reciprocal rank (MRR) over the 20
insights, with a miss counting 0, the same as the original suite. MRR is the
primary metric. With 20 insights each one moves recall by 5 points, so no
significance test is claimed; per-insight ranks are reported in full.

## Hypotheses and how each is judged

| | Hypothesis | Supported if |
|---|---|---|
| H1 | Visift beats the baseline without a target | Visift's MRR is higher **and** Visift ranks more insights higher than the baseline does than lower (by reciprocal rank, misses as 0) |
| H2 | Visift beats the baseline with a target | The same, in target mode |
| H3 | The Phase 2 changes help on new data | Visift now has a higher no-target MRR than Visift before Phase 2 |
| H4 | Naming the outcome helps | Visift's target-mode MRR is higher than its no-target MRR |

Each is reported as supported or not supported, and a not-supported result is
reported as a failure, not explained away.

**Do the original numbers hold up?** On the original suite (current `main`),
Visift scores R@10 55% and MRR 0.211 without a target, and R@10 100% and MRR
0.409 with one. We will say the original numbers hold up if, in each mode,
Visift's held-out R@10 is no more than 15 points lower and its held-out MRR is
no more than 0.10 lower. Otherwise we will say the original suite overstates
how Visift does on new data, by how much, and in which mode. Held-out scores
well above the original are reported as a possible sign of the authoring bias
described above.

## Rules after the run

1. The expectations, acceptable charts, orientations and checksums are not
   changed because of any result. An expectation found to be wrong (for
   example, naming a column that does not exist) is reported and left in
   place, scored as it stands.
2. If the harness fails on one of these files, a fix to the harness or a bug
   fix in Visift may be made. It is described in the results write-up, and
   the original suite is rerun to show its numbers did not change.
3. No scoring change is made in this work.
4. From now on, a scoring change is developed on the original suite and the
   synthetic benchmark, pre-registered, and then checked once on this set. A
   change motivated by a miss on this set is reported as in-sample for this
   set, and needs new held-out data to be checked out of sample.
