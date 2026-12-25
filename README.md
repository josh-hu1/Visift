# Visift

[![CI](https://github.com/josh-hu1/Visift/actions/workflows/ci.yml/badge.svg)](https://github.com/josh-hu1/Visift/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://visift.streamlit.app/)

**Visualization recommendations, ranked by insight.**

Visift is an explainable visualization recommendation engine. It profiles a table (CSV, Excel, JSON or Parquet), generates the charts that make sense for its columns, scores how informative each one is likely to be, and ranks a short list with the evidence behind each chart.

**Who it's for:** someone exploring an unfamiliar table, such as an analyst or a student handed a new dataset, who wants to know which charts to look at first instead of building every possible chart by hand. It suggests where to look; it does not replace checking the data or knowing the domain.

**Results so far:** on 12 public datasets with 48 expected relationships written down before Visift was run on each, Visift places 92% of them in its top 10 when you name the outcome you care about, against 71% for a baseline that sorts the same charts by plain effect size. Without an outcome it is 67% against 46%, and level in the top 3 (25% each). The expectations were written by Visift's author, and every dataset has since been used during development, so this is a small development benchmark. It has not been tested with users. Details in [Evaluation](#evaluation).

[Live Demo](https://visift.streamlit.app/) · [Design doc](docs/design.md) · [GitHub Repository](https://github.com/josh-hu1/Visift)

---

## Try It in Two Minutes

- **In the browser:** open the [live demo](https://visift.streamlit.app/). It opens on Palmer Penguins; for the example below, open [Titanic, who survived?](https://visift.streamlit.app/?dataset=titanic&target=survived).
- **On your machine** (Python 3.10+):

  ```bash
  pip install "git+https://github.com/josh-hu1/Visift"
  visift analyze --sample titanic --top 5
  ```

### Example finding

The Titanic sample preselects `survived` as the outcome. The #1 chart is **Survived rate by Sex**, scored 73.4 out of 100 (Strong), with this takeaway:

> Survived is 73% for female against 19% for male (38% overall).

The evidence behind it is under **Recommendation details** in the app and in the `--json` output:

- All 1,309 rows used, averaged into 2 bars, one per Sex; the smallest group has 466 passengers.
- Score: 73.4 = 100 chart suitability × 0.73 pattern factor (pattern strength 59 out of 100).
- A **Python code** tab rebuilds the chart's data with pandas and Plotly.

This is a well-known pattern in a well-known dataset. It shows how Visift reports a finding and its evidence, not that Visift finds patterns an analyst would miss.

---

## Preview

![Visift demo](assets/demo.gif)

25 s tour: Simpson's paradox on Penguins, evidence for the #1 chart, pinning to My board, then Titanic's drivers of survival.

Analyses can also be saved to a file and reopened later: [see the save and reopen demo](#save-an-analysis-and-reopen-it-later).

![Visift opening on Palmer Penguins: a Simpson's paradox chart above the fold](assets/app-preview.png)

The app opens on Palmer Penguins, where bill depth and body mass go in opposite directions overall (Spearman ρ = −0.43) but together within every species (ρ = +0.65). Four more public datasets are one click away, and every sample view has its own link: [Titanic, who survived?](https://visift.streamlit.app/?dataset=titanic&target=survived) · [Bike Sharing, what drives rentals?](https://visift.streamlit.app/?dataset=bike&target=cnt) · [Bank Marketing, who subscribes?](https://visift.streamlit.app/?dataset=bank&target=y).

---

## Why Visift?

Most visualization tools help users build charts after they already know what they want to inspect.

Visift addresses an earlier question:

> **Which visualizations are actually worth looking at first?**

Given a dataset, Visift:

1. profiles each column,
2. infers semantic data types,
3. generates valid visualization candidates,
4. measures chart-specific statistical patterns,
5. scores chart suitability and pattern strength,
6. globally ranks the candidates, and
7. removes redundant views while preserving useful alternatives.

The result is a short, explainable list of recommended visualizations rather than an exhaustive chart gallery.

---

## Features

- **Automatic semantic type inference** for numeric, categorical, ordinal, boolean, geographic, identifier, temporal, datetime, text, and empty fields
- **Six chart types:** scatterplots, line charts, histograms, bar charts, box plots, and heatmaps of two category columns, plus a dedicated **binary-rate scorer** for outcome-rate bar charts (e.g. survival rate by passenger class) and **binned-rate bars** that show a yes/no column's rate across quintiles of a numeric column, for effects that are high at both ends
- **Chart-specific statistical scoring** of relationships between columns instead of one generic heuristic
- **Distributions, unscored:** every numeric column's histogram and every category column's count bar, listed after the ranked relationships in the order of the file, with a factual takeaway ("Precip ranges from 0.0 to 1.2 … 0.0 is the most common value (93% of rows)"). Visift does not rank distributions: two attempts to score how interesting a distribution is failed their pre-registered checks ([research notes](docs/research/histogram_scoring/README.md))
- **Global 0–100 recommendation scores** calibrated across visualization types
- **Pattern-aware explanations** describing why a chart was recommended
- **Alternative-view detection** to avoid ranking redundant charts separately
- **Dataset notes for redundant columns:** near-duplicates (e.g. `temp` and `atemp`, Spearman 0.99) count as one variable, and charts between trivially related columns are set aside with the statistic that explains why instead of topping the ranking. That includes a column determined by two others together, such as `workingday` from `weekday` and `holiday`, or a total that is the sum of two other columns
- **Target-aware ranking:** optionally pick an outcome column (Visift suggests one, e.g. a binary `churned` or `y`) to get a "Drivers of <target>" section first; on the 12-dataset real-world benchmark this lifts Recall@10 from 67% to 92% (an effect-size baseline goes from 46% to 71% in the same setting)
- **Missing-data and sample-size reliability adjustments**
- **Sample gallery:** Palmer Penguins, Titanic, Bike Sharing, a Bank Marketing sample and synthetic sales load in one click, with their known outcome preselected ([sources and licenses](src/visift/samples/README.md))
- **Interactive Streamlit interface** with file upload (CSV, TSV, Excel, JSON, JSON Lines or Parquet), filtering, score breakdowns, and Plotly charts; the first chart is visible without scrolling on a laptop screen
- **My board:** pin up to 4 charts from any dataset view and compare them side by side on a **My board** tab (pins survive outcome and filter changes), then download the board as one HTML page
- **Save and reopen:** **Save analysis** downloads a `.visift` file with the analyzed data, outcome, column types, filters and pinned charts; **Reopen a saved analysis** recomputes the analysis from it and restores the rest, saying what (if anything) couldn't be restored ([how](#save-an-analysis-and-reopen-it-later))
- **Export:** every chart has a **Python code** tab with a short pandas + Plotly snippet that rebuilds its data (checked to match the app's chart data exactly on 98 charts across all samples), a **Download HTML report** button saves a self-contained, offline page of the charts shown, and each chart's camera button downloads a sharp PNG
- **Fix a misread column:** if an ID or ZIP code is read as a number, or ratings 1–5 as a measurement, set its type in the Dataset tab, with `types=` in the notebook API or with `--type col=type` on the command line. Each change is checked against the values and refused with a reason if it doesn't fit
- **Shareable links:** every sample view has its own link (`?dataset=titanic&target=survived`), and the address bar follows your choices; uploads are never put in a link
- **Correlation overview:** the Dataset tab shows a clustered heatmap of Spearman correlations between the numeric columns, a map of the table before reading the ranked charts. It is context only: nothing in it is scored, and it changes no ranking
- **Key findings:** a few plain sentences at the top of the HTML report, in the CLI output, in the app sidebar and as `recs.summary` (strongest drivers, Simpson's paradoxes, redundant columns), built from the computed evidence with fixed templates, so the same data always gives the same summary
- **Command line and notebook API:** `visift analyze data.csv --target y --html report.html`, or `visift.recommend(df, target="y")` in a notebook, with the same ranking, takeaways and report as the app; the command line also reads a table piped on stdin ([Install and Use](#install-and-use))
- **Feedback:** 👍 / 👎 on every recommendation (with an optional reason after a 👎) is saved to a local SQLite file with the chart, its rank and score components, never any data values; uploaded files are stored as "upload", and their column names are replaced by a token salted per session, so they can't be read back. `python -m evaluation.feedback_report` summarizes approval by chart type and score band. Set `VISIFT_FEEDBACK=off` to turn it off

---

## How It Works

```text
CSV / Dataset
    ↓
1. Data ingestion
    ↓
2. Dataset profiling
    ↓
3. Semantic type inference
    ↓
4. Visualization candidate generation
    ↓
5. Chart-specific pattern scoring
    ↓
6. Global ranking
    ↓
7. Recommendation diversification
    ↓
8. Plotly + Streamlit presentation
```

### 1. Profile

Visift examines:

- pandas data types
- missing values
- cardinality
- numeric distributions
- column names
- observed values

These signals are used to infer how each column should be interpreted.

A row number written out as a column (`rownames`, `Unnamed: 0`, `...1`, or `index`/`X` holding exactly 1..n) is treated as an identifier and left out of the charts, so it cannot take a top slot or stand in for a real column that happens to be sorted the same way. Other columns holding 1..n, such as `trial`, `day` or `year`, are kept ([rule and checks](evaluation/row_number_preregistration.md)).

Whole-number month, quarter and day-of-month columns (`mnth` 1–12, `quarter` 1–4, `day` 1–31) are positions in a cycle, not a time axis, so they are treated as ordered groups: a bar or box chart by month, in calendar order with every month labelled. Week numbers 1–53 are treated as a count. A `day` that runs past 31 (1..400, elapsed days) stays a time axis and gets a line chart, and `year` is unchanged. Override with `types={"mnth": "temporal"}` to get the old behaviour ([rule and checks](evaluation/cyclical_fields_preregistration.md)).

A date and a time that end in a UTC offset, such as `2024-01-05 14:30-05:00`, are the instant they name, with or without seconds and whatever the other offsets in the column are. If they differ, the column is shown in UTC. If only some dates have an offset, it is not read as dates, because nothing says which instants the others are. Only the way a value is written decides this, so a schedule with entries such as `2024-01-05 09:00-10:00` is read as times ten hours behind UTC, too. Keep the start and the end of a schedule in columns of their own, or set the column to Categorical. A range that can't be mistaken for an offset, such as `09:00-17:00`, `9:00-5:00`, `9 AM-5 PM`, `09:00 to 10:00` or `09:00/PT1H`, is never read as a date.

### 2. Generate

Candidate generation is intentionally permissive. If a visualization is semantically reasonable, Visift creates it as a candidate.

Examples:

- numeric → histogram, categorical → count bar chart (listed as distributions, not scored)
- numeric + numeric → scatterplot
- temporal + numeric → line chart
- categorical + numeric → mean bar chart and box plot
- categorical + categorical → heatmap
- numeric + yes/no column → binned-rate bar (the rate in each quintile)

Generation answers:

> **Can this chart make sense?**

Scoring answers:

> **Is this chart likely to be useful?**

### 3. Score

Each candidate receives two high-level measurements:

- **Chart suitability** — semantic fit, readability, data quality, and sample support
- **Pattern strength** — chart-specific evidence that the visualization contains informative structure

A chart cannot receive a very high recommendation score solely because it is technically valid.

Conceptually:

```text
recommendation score
=
chart suitability
×
pattern-strength adjustment
```

### 4. Rank and Diversify

All supported visualization types compete on a shared 0–100 score.

Visift then groups recommendations using the same variables so that redundant charts do not dominate the final list. The highest-scoring chart becomes the primary recommendation, while other valid views are retained as alternatives.

---

## Chart-Specific Signals

### Scatterplots

Scatterplots evaluate both linear and nonlinear relationships using:

- Pearson correlation
- Spearman correlation
- p-value-based reliability calibration
- mutual information
- permutation-based nonlinear null calibration

This allows Visift to surface strong nonlinear relationships even when ordinary correlation is weak.

### Line Charts

Line charts can detect:

- monotonic trends
- seasonality
- persistent level shifts
- volatility shifts

The temporal scorer also accounts for sample size, missingness, temporal support, and statistical reliability.

### Distributions (histograms and count bars)

Not scored. Each eligible column gets its own chart, in the order of the file, with plain facts (range, median, mean, middle half, missing share, and the most common value when at least 10% of rows hold it). The earlier histogram scorer measured distance from a normal curve, so uniform columns, row indexes and skewed amounts reached Strong while 93% zeros scored as ordinary; two replacements were tested and failed. See [docs/research/histogram_scoring](docs/research/histogram_scoring/README.md).

### Bar Charts

Mean bars measure how strongly group membership explains differences in a numeric variable.

### Box Plots

Box plots can be recommended because of:

- differences in group location
- differences in within-group dispersion
- differential outlier behavior

This makes box plots useful for more than simple mean or median comparisons.

---

## Recommendation Scale

| Score | Interpretation |
|---:|---|
| 80–100 | Excellent |
| 65–79 | Strong |
| 50–64 | Moderate |
| 35–49 | Weak |
| <35 | Very weak |

The thresholds and chart-family scoring scales were calibrated using dedicated synthetic evaluation suites.

**How a score is built.** Every chart type uses the same formula:

```text
chart suitability = 0.30 semantic fit + 0.20 readability + 0.20 data quality + 0.30 sample support
pattern factor    = 0.35 + 0.65 × pattern strength / 100
score             = chart suitability × pattern factor
```

Worked example (synthetic sales, #1, Units vs Revenue): chart suitability 99.6 and pattern strength 73.5 give a pattern factor of 0.35 + 0.65 × 0.735 = 0.83, so the score is 99.6 × 0.83 = 82.5. In the app, each recommendation shows this as a bar from 0 to 100: the score, then what each part of the formula cost (hover a segment), with the same sentence underneath.

**Why noise sits around 35:** the pattern factor never drops below 0.35, so a perfectly suitable chart with no pattern at all still scores about 35. A chart needs a real pattern to climb above the "Weak" band.

---

## Evaluation

### Real-world benchmark

Twelve public datasets in three suites, each with **expected insights written down before Visift was run on it** ([original](evaluation/real_world/expectations.py), [held-out](evaluation/real_world/holdout_expectations.py), [confirmation](evaluation/real_world/confirmation_expectations.py); the rule is never to add an expectation because Visift ranked it highly). A recommendation counts if it shows the expected variables with an acceptable chart type. The insights and each dataset's outcome column were chosen by the same person who built Visift. Every dataset has since been used while developing some change, so **all twelve are now development data, not a clean held-out test**. Treat these numbers as a small, honest sample rather than a definitive score.

What it establishes: whether charts showing relationships someone expected in advance rank near the top, compared with a plain effect-size sort. What it does not establish: whether Visift helps people find or understand things faster. No user study has been run, and automated walkthroughs of the app are not a substitute for one.

Ranking metrics cover the **48 relationship insights** (two or more columns). Visift lists every column's histogram or count bar unscored, in column order, so the 8 single-column insights are checked as *listed*, and all 8 are. R@k is the share of expected insights in the top k; MRR is the mean reciprocal rank. CR@k (capacity-adjusted recall) divides the hits in the top k by the most that could be there: a dataset with n expected insights can place at most min(k, n) of them in a top k, so with 2 to 6 insights per dataset R@3 can reach at most 73%, while CR@k reaches 100%. Bank Marketing uses the full 45,211-row file.

Five systems are compared on the same candidate charts:

- **Baseline**: sorts charts by one standard effect size (|Spearman ρ|, correlation ratio η, or Cramér's V; single-variable charts last), with no significance tests, calibration, redundancy handling or diversity ([definition](evaluation/real_world/baseline.py), committed before it was run). With an outcome it lists the charts involving the outcome first, then the rest. That rule was amended after the first results; the pre-registered version kept only the outcome's charts, and the fix can only raise the baseline's numbers.
- **Visift before Phase 2**: the engine at commit `4aa4729`. It had no target mode, so its plain ranking is shown in both modes.
- **Visift before unscored distributions**: the engine at commit `864e15d`. It has the same two-column scorer as now, but still scored histograms and count bars and ranked them among the relationships.
- **Visift before cyclical calendar fields**: the published results from just before whole-number month and day columns (Bike Sharing `mnth`, Bank `day`, NYC Weather `month` and `day`) became ordered groups. The baseline row above is rerun, because it ranks the same candidate charts, so the new month and day charts reach it too ([earlier tables](docs/benchmark_history.md)).
- **Visift now**.

Each run is read in two ways, to keep **ranking** gains apart from **scorer** gains:

- **As listed**: the rank in the list the system shows, including any single-column charts in between. A change in what the list holds is a ranking change, and it shows up here.
- **Two-column only**: the rank among two-column charts only, so every system is judged on the same kind of chart. Only a change in how charts are scored and ordered against each other shows up here.

All 12 datasets, 48 relationship insights (R@3 / R@5 / R@10, MRR):

| System | No outcome, as listed | No outcome, two-column only | Outcome, as listed | Outcome, two-column only |
|---|---|---|---|---|
| Baseline | 25 / 29 / 46%, 0.218 | 25 / 29 / 46%, 0.218 | 40 / 54 / 71%, 0.345 | 40 / 54 / 71%, 0.345 |
| Visift before Phase 2 | 10 / 23 / 38%, 0.157 | 15 / 29 / 46%, 0.186 | (no target mode) | (no target mode) |
| Visift before unscored distributions | 19 / 38 / 56%, 0.232 | 23 / 46 / 67%, 0.282 | 48 / 62 / 88%, 0.404 | 48 / 62 / 90%, 0.405 |
| Visift before cyclical calendar fields | 25 / 46 / 67%, 0.287 | 25 / 46 / 67%, 0.287 | 48 / 62 / 90%, 0.408 | 48 / 62 / 90%, 0.408 |
| **Visift now** | **25 / 46 / 67%, 0.285** | 25 / 46 / 67%, 0.285 | **50 / 65 / 92%, 0.412** | 50 / 65 / 92%, 0.412 |

Capacity-adjusted recall for the same runs (as listed; CR@3 / CR@5; at most 35 of the 48 insights fit in a top 3 and 47 in a top 5):

| System | No outcome | Outcome |
|---|---|---|
| Baseline | 34 / 30% | 54 / 55% |
| Visift before Phase 2 | 14 / 23% | (no target mode) |
| Visift before unscored distributions | 26 / 38% | 66 / 64% |
| Visift before cyclical calendar fields | 34 / 47% | 66 / 64% |
| **Visift now** | **34 / 47%** | **69 / 66%** |

CR@10 equals R@10 here, because no dataset has more than 10 expected insights.

How to read it:

- **Ranking gain from unscored distributions.** The scorer did not change: in the two-column view, "before unscored distributions" matched the run published right after it on every insight, in both modes and all three suites ([history](docs/benchmark_history.md)). The whole gain came from taking single-column charts out of the ranked list. Without an outcome, R@10 rose from 56% to 67% and MRR from 0.232 to 0.282. With an outcome the gain was small (88% to 90%), because there target mode already put the outcome's relationships first.
- **Candidate change from cyclical calendar fields.** No existing chart's score changed; month and day columns that had no charts now get them ([rule, pre-registered values and checks](evaluation/cyclical_fields_preregistration.md), [results](evaluation/cyclical_fields_results.md)). With an outcome, NYC temperature by month (an expected insight that was never generated) comes in 3rd, so R@3, R@5 and R@10 each gain one insight and MRR rises from 0.408 to 0.412. Without an outcome, NYC temperature by month comes in 4th, but new month charts push five Bike Sharing insights down (weather situation leaves the top 10), so R@k is unchanged and MRR falls from 0.287 to 0.285, as pre-registered. By suite, the original suite loses (R@10 68% to 63% without an outcome, MRR 0.425 to 0.417 with one) and the confirmation suite gains.
- **Scorer gain over the baseline.** On two-column charts only, Visift beats plain effect size by 21 points of R@10 without an outcome (67% vs 46%) and by 21 points with one (92% vs 71%). The baseline lists single-column charts last, so its two views are the same.
- **Scorer gain over Phase 1.** On two-column charts only, R@10 is 46% before Phase 2 and 67% now without an outcome. The listed view (38%) also includes the cost of the histograms it ranked in between.
- **Where the baseline holds up.** Without an outcome it has the higher MRR on Palmer Penguins (0.415 vs 0.394), where the insights are strong, simple correlations. On US Economics it has the higher MRR in both modes (0.215 vs 0.151 without an outcome, 0.204 vs 0.154 with one), because Visift ranks personal consumption against the other trending series ahead of the expected charts. With an outcome it is ahead on Titanic (0.424 vs 0.400). At R@3 with an outcome, Visift leads by 10 points (50% vs 40%).

By suite (as listed; R@3 / R@5 / R@10, MRR):

| Suite (insights) | Baseline, no outcome | Visift now, no outcome | Baseline, outcome | Visift now, outcome |
|---|---|---|---|---|
| Original: Penguins, Bike Sharing, Titanic, Bank (19) | 21 / 26 / 37%, 0.191 | 21 / 37 / 63%, 0.231 | 37 / 47 / 74%, 0.354 | 53 / 68 / 100%, 0.417 |
| Held-out: Tips, Diamonds, Auto MPG, Pima (15) | 20 / 27 / 53%, 0.186 | 27 / 53 / 67%, 0.339 | 40 / 67 / 80%, 0.358 | 53 / 73 / 93%, 0.446 |
| Confirmation: Cars93, Economics, Trees, NYC Weather (14) | 36 / 36 / 50%, 0.291 | 29 / 50 / 71%, 0.301 | 43 / 50 / 57%, 0.319 | 43 / 50 / 79%, 0.369 |

On the confirmation suite, the baseline is ahead at R@3 without an outcome (36% vs 29%) and level with one (43%). Per-dataset numbers for every system and both views are in [`real_world_comparison.csv`](evaluation/results/real_world_comparison.csv), [`real_world_holdout_comparison.csv`](evaluation/results/real_world_holdout_comparison.csv) and [`real_world_confirmation_comparison.csv`](evaluation/results/real_world_confirmation_comparison.csv). The per-insight ranks are under [`evaluation/results/`](evaluation/results/).

```bash
python -m evaluation.real_world.download_datasets      # also download_holdout, download_confirmation
python -m evaluation.real_world.benchmark --suite original --ranker all   # likewise --suite holdout, confirmation
```

**Where it still misses** (with an outcome, 4 of 48 insights are outside the top 10):

- **Cars93, city MPG** against weight, horsepower and car type ranks 27th, 46th and 80th when Price is the outcome. These charts don't involve the outcome, so target mode drops them, by design.
- **Diamonds, carat by cut** ranks 14th with price as the outcome, for the same reason.
- **Without an outcome, Bank Marketing** finds 2 of 6 expected insights in the top 10. All six are about the subscription outcome and compete with every unrelated pair; age by subscription ranks 55th, because the effect is U-shaped and the box plot misses it.

Earlier versions of these tables are kept in [`docs/benchmark_history.md`](docs/benchmark_history.md), and their result files in [`evaluation/results/history/`](evaluation/results/history/).

### Calibration and false-positive control (synthetic)

The synthetic suites plant known patterns, so they check calibration and false positives, not accuracy. Retrieving a planted pattern at rank 1 is a sanity check.

| Check | Result |
|---|---:|
| Planted relationships retrieved at rank 1 (80 positive datasets; the 15 single-column ones are listed under Distributions) | 100% (sanity check) |
| Pure-noise candidates scoring ≥ 50 / ≥ 65 (30 null datasets) | 0% / 0% |
| Highest pure-noise score observed | 43.25 |
| Box plots on pure noise scoring ≥ 50: standard case / 2–8 groups of 20 or 100 rows (500 seeds each) | 0.2% / 0.0–1.2% |
| Outcome-rate bars on pure noise scoring ≥ 50: 2–8 groups, n = 100 to 5,000 (48 settings × 500 seeds) | at most 1.0% (up to 2.8% before the chance correction) |
| Stronger planted pattern wins a cross-chart competition (150 datasets) | 100% |
| Simpson's paradox: planted reversals detected / null datasets flagged | 94.5% / 0 of 320 |

The cross-chart suite also checks that the 0–100 scale means the same thing across chart types (median spread between chart families of 1–9 points per strength tier). Per-family suites for histograms, scatters, grouped charts, time series and binary rates live in [`evaluation/`](evaluation/); outputs go to `evaluation/results/`. The box-plot scorer gates each of its grouped signals (location, spread, outlier rates) on a significance test (Kruskal–Wallis, Brown–Forsythe, and a permutation test of outlier rates), which cut its noise tail from about 5% (and up to 81% with ~20 rows per group) to at most about 1%; see [`box_calibration.py`](evaluation/box_calibration.py).

---

## Simpson's Paradox: "Worth a Closer Look"

Some relationships reverse once you split the data into groups. In Palmer Penguins, longer bills go with *shallower* bills across all penguins (Spearman ρ = −0.22), but with *deeper* bills within every species (pooled within-species ρ = +0.47). Visift checks every numeric pair against up to three grouping columns and lists reversals above the recommendations, with a grouped scatter (one trend line per group plus the dashed overall trend):

![Simpson's paradox in Palmer Penguins: bill length vs bill depth by species](assets/simpson-penguins.png)

A pair is flagged only when the overall and within-group Spearman correlations have opposite signs, both have magnitude ≥ 0.15, both survive a Bonferroni correction over every pair and grouping checked, and groups holding at least two thirds of the rows agree on the within-group direction. The rule was fixed before it was run on real data (and designed knowing the Penguins example). On synthetic data (`python -m evaluation.simpson_calibration`) it detects 94.5% of planted reversals that are visible in the sample and flags none of 320 null datasets; the misses are groups so far apart that x and y become near-duplicates overall, which the redundancy check sets aside. The findings are not scored and do not change any ranking.

---

## Performance

Wall time for the full pipeline (`analyze()`: profiling, candidates, scoring, redundancy checks, ranking), measured with `python -m benchmarks.perf --real-world --jobs 4 --repeats 2` on an 8-core Apple-silicon Mac before the box-plot significance gates were added; those gates add roughly 5–35% on wide tables, depending on table and machine (measured back to back). Synthetic tables are fixed-seed mixes of numeric, categorical, boolean and date columns.

| Dataset | Columns × rows | Before | After (serial, default) | After (4 warm workers) |
|---|---|---|---|---|
| synthetic | 10 × 2,000 | 1.3 s | 0.6 s | 0.2 s |
| synthetic | 26 × 2,000 | 11.5 s | 3.7 s | 1.6 s |
| synthetic | 50 × 2,000 | 38.8 s | 13.6 s | 5.6 s |
| synthetic | 26 × 10,000 | 11.5 s | 5.5 s | 2.0 s |
| synthetic | 50 × 10,000 | 49.5 s | 18.3 s | 8.3 s |
| Bank Marketing | 16 × 45,211 | 3.9 s | 3.1 s | 2.5 s |

What changed: profiling showed 82% of the time in the scatter scorer's permutation test for mutual information (18 estimator calls per pair). When the observed mutual information is already below the minimum effect size, no permutation result can produce a signal, so those permutations are skipped. This is exact: every score, ranking and benchmark result is unchanged.

Later, the box and scatter scorers stopped repeating work within a chart: each now drops missing rows, groups the data and computes each group's quartiles once, and shares the result across its components ([#23](https://github.com/josh-hu1/Visift/pull/23)). The categorical redundancy checks moved to integer codes ([#22](https://github.com/josh-hu1/Visift/pull/22)). Every score is byte-for-byte unchanged. Serial wall time on a 4-core Linux container, before and after these two changes: 50 × 2,000 from 25.5 s to 16.0 s, 50 × 10,000 from 31.9 s to 20.5 s, 26 × 2,000 from 7.1 s to 5.2 s. Then the box scorer moved its per-group work (means, quartiles, the outlier permutation test) onto NumPy arrays, again with every value unchanged: measured back to back, 50 × 2,000 from 16.6 s to 13.7 s, 50 × 10,000 from 21.5 s to 18.7 s, 26 × 2,000 from 5.0 s to 4.2 s.

On pandas 3, selecting two columns of a wide table and dropping missing rows costs about 0.6 ms, and the scorers do it for nearly every chart. Exact shortcuts for it ([#41](https://github.com/josh-hu1/Visift/pull/41)) give the same frame in less than half the time, with every score and analysis byte-identical. Measured back to back on today's main: 50 × 2,000 from 19.6 s to 16.5 s, 50 × 10,000 from 25.3 s to 23.1 s, 26 × 2,000 from 5.9 s to 5.3 s.

Parallel scoring is available (`analyze(df, n_jobs=4)` or `VISIFT_N_JOBS=4`) and gives identical results, but the default is serial: starting worker processes costs several seconds the first time, which is slower than a typical upload on its own. It pays off in a long-running process or for very wide tables. Hosted Streamlit apps reportedly get at most ~2 cores, so the live demo runs serially.

---

## Project Structure

```text
Visift/
├── web_app.py                  # Streamlit UI (streamlit run web_app.py)
├── app.py                      # command-line demo on synthetic_sales.csv
├── pyproject.toml              # package metadata, dependencies, ruff/mypy/pytest config
├── requirements.txt            # Streamlit Cloud entry point: -e .[app]
├── LICENSE                     # MIT
├── .github/workflows/ci.yml    # ruff + mypy, pytest on Python 3.10-3.13, wheel build + install
├── synthetic_sales.csv
│
├── tests/                      # pytest suite; fixtures/ holds small CSVs
├── benchmarks/perf.py          # wall-time benchmark (python -m benchmarks.perf)
├── scripts/
│   └── generate_synthetic_sales.py   # regenerates synthetic_sales.csv
│
├── src/visift/                 # the recommendation engine (installable package)
│   ├── __init__.py             # recommend(), report(), analyze(), load_sample()
│   ├── api.py                  # the notebook API
│   ├── cli.py                  # the visift command (visift analyze ...)
│   ├── insight.py              # plain-English takeaways
│   ├── datasets.py             # bundled samples by short name
│   ├── overview.py             # correlation overview (context, not ranked)
│   ├── samples/                # sample datasets (sources and licenses in README)
│   ├── types.py                # TypedDict records passed through the pipeline
│   ├── profiler.py
│   ├── semantic_types.py
│   ├── value_normalization.py
│   ├── candidate_generator.py
│   ├── target.py               # target suggestion and drivers-first ranking
│   ├── redundancy.py           # near-duplicate / near-deterministic columns
│   ├── paradox.py              # Simpson's paradox detection
│   ├── pipeline.py             # analyze(df, target=None): the whole pipeline in one call
│   ├── export.py               # chart_code() snippets and html_report()
│   ├── io.py                   # load_table(): robust CSV/Excel upload loading
│   ├── feedback.py             # 👍/👎 events and their SQLite store
│   ├── scoring/
│   │   ├── engine.py
│   │   ├── bar.py
│   │   ├── binary_rate.py
│   │   ├── box.py
│   │   ├── histogram.py
│   │   ├── line.py
│   │   └── scatter.py
│   └── visualization/
│       └── renderer.py
│
├── evaluation/
│   ├── benchmark.py
│   ├── *_calibration.py
│   ├── feedback_report.py      # approval by chart type and score band
│   ├── real_world/
│   │   ├── benchmark.py
│   │   ├── download_datasets.py
│   │   ├── expectations.py
│   │   ├── download_holdout.py      # held-out set, checksummed
│   │   └── holdout_expectations.py
│   └── results/
│
└── assets/
    ├── app-preview.png
    ├── demo.gif
    ├── save-reopen.gif
    ├── simpson-penguins.png
    ├── upload-preview.png
    └── upload-preview-narrow.png
```

---

## Tech Stack

- **Python**
- **pandas**
- **NumPy**
- **SciPy**
- **scikit-learn**
- **Plotly**
- **Streamlit**

---

## Install and Use

Install the package and command line from GitHub (Python 3.10+; not yet on PyPI):

```bash
pip install "git+https://github.com/josh-hu1/Visift"
```

**Command line.** Rank the charts in any CSV, TSV, TXT, Excel, JSON / JSON Lines or Parquet file:

```bash
visift analyze sales.csv --target churned --top 10
visift analyze sales.csv --target churned --html report.html --json recs.json
visift analyze workbook.xlsx --sheet Data
visift analyze shops.csv --type zip=categorical --type id=identifier   # fix misread columns
visift analyze --sample penguins          # bundled samples: penguins, titanic, bike, bank
visift samples                            # list the bundled samples
cat data.csv | visift analyze -            # read a table from stdin
```

It prints a ranked table (score, band, chart, columns and a one-line takeaway; drivers of the outcome are marked `*`), then any Simpson's paradoxes and dataset notes. `--html` writes the same offline report as the app, `--json -` prints machine-readable recommendations with their evidence and score breakdown. Exit codes: 0 ok, 1 the file could not be read (with a plain explanation), 2 usage error (including a `--json` or `--html` path that can't be written, which is checked before the analysis runs).

**Notebook.**

```python
import pandas as pd
import visift

df = pd.read_csv("sales.csv")
recs = visift.recommend(df, target="churned", top=5)
recs  # ranked table in Jupyter
recs[0].figure()  # Plotly figure, as in the app
# "Churned is highest for North (31%) and lowest for South (12%), against 19% overall."
recs[0].takeaway
print(recs[0].code())  # pandas + Plotly snippet that rebuilds the chart
recs.paradoxes, recs.notes
recs.distributions  # every column's histogram or count bar, in column order (unscored)
visift.recommend(df, types={"zip": "categorical"})  # override an inferred type
recs.correlation_overview()  # Spearman heatmap of the numeric columns
visift.report(df, "report.html", target="churned")
```

The notebook API and the command line do not need Streamlit.

---

## Run Locally

Clone the repository:

```bash
git clone https://github.com/josh-hu1/Visift.git
cd Visift
```

Create a virtual environment and install Visift with the Streamlit extra (Python 3.10+):

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` installs the `visift` package from `src/` in editable mode. For development tools (ruff, pytest), use `pip install -e ".[app,dev]"` instead.

Launch the Streamlit application:

```bash
streamlit run web_app.py
```

Run the test suite (about 3 minutes; `pytest -m "not slow"` skips the app and end-to-end tests and takes about a minute):

```bash
pip install -e ".[app,dev]"
pytest --cov
ruff check . && ruff format --check .
mypy                      # type-checks src/visift
```

---

## Using Visift

1. Launch the application or open the live demo. It opens on Palmer Penguins.
2. Pick another sample from **Choose a dataset** (Titanic, Bike Sharing, Bank Marketing, synthetic sales) or choose **Upload your own file**.
   Uploads can be CSV, TSV or TXT (comma, semicolon, tab or pipe separated; UTF-8 or Windows-1252; decimal commas are recognized, and amounts such as "$1,234.50" or "1.234,50 €" are read as numbers when the column's format is consistent and unambiguous), Excel `.xlsx` (pick the sheet), JSON (a list of records; nested fields are flattened), JSON Lines or Parquet (a file with columns of lists, structs, maps or binary data is refused, and the message names them), up to 50 MB. Visift tidies headers (blank or duplicate names) and drops empty rows and columns, telling you what it changed; files over 100,000 rows are analyzed on a fixed random sample. Before anything is analyzed, **Check your data** shows the first rows and each column's inferred type: correct a type, choose the columns (up to 50) and optionally an outcome, then click **Analyze**. Until that succeeds your current analysis stays on screen, and **Change columns, types or outcome** opens the check again ([how it works](docs/upload_preview.md)). Unreadable files get a plain explanation instead of an error trace, and your current analysis stays on screen.
   The page URL follows your choice (`?dataset=titanic&target=survived`), so a sample view can be shared as a link; uploads are never put in the URL.
3. Optionally pick the column you want to explain under **Focus on an outcome**. Samples preselect theirs (e.g. `survived` for Titanic); choose **None** to see the general ranking.
4. Read **Worth a closer look** (Simpson's paradoxes, if any), then the **Drivers of** your outcome and the other recommendations, each with a plain-English takeaway.
5. Expand **Recommendation details** for statistical evidence, score components, and a **Python code** tab you can copy to rebuild the chart in your own notebook.
6. Check the **Dataset** tab for inferred column types, any dataset notes (redundant columns) and the correlation overview of the numeric columns. If a column was misread (an ID or ZIP code taken for a number, ratings 1–5 taken for a measurement), use **Fix a column type** there; the recommendations are recomputed, and **Reset column types** undoes it.
7. Filter by chart type, minimum score, or number of recommendations in the sidebar.
8. Click **📌 Pin to board** under up to 4 charts to compare them on the **My board** tab; it has its own **Download board as HTML** button.
9. Save what you found: **Download HTML report** (sidebar) for a one-page, offline report of the charts shown, or hover any chart and click its camera icon for a PNG at 2× resolution.
10. Rate recommendations with 👍 / 👎 next to **Pin to board**; after a 👎 you can say why (obvious, wrong chart type, misleading, not interesting). Votes help tune the ranking and store no data values (see the **How it works** tab).
11. Click **Save analysis** (sidebar) to download a `.visift` file, and reopen it later from **Choose a dataset → Reopen a saved analysis** (see below).

### Where your data is processed, and how long it stays

The app analyzes your data on the server it runs on, not in your browser. For the live demo that is a hosted server shared by everyone who opens it. If you run Visift yourself, it is your own computer.

What you upload stays in that server's memory while your session uses it: the analysis on screen, and a file you are checking. No other session can get it. It isn't removed at once when you replace it or close the tab: Streamlit keeps a session that ended for at least two minutes, in case your browser comes back, and longer when nobody else uses the server. **Save analysis** doesn't remove anything from the server. Summaries of the columns (names, counts, ranges, averages and most frequent values) of up to 16 tables, counted across everyone using that server, stay until newer ones replace them or it restarts; a session finds one only by loading the same table itself. The app doesn't write any of this to disk ([details](docs/saved_analysis_memory.md#what-the-app-keeps-in-memory-and-who-shares-it)).

If your data shouldn't be on a shared server, run Visift on your own machine.

### Save an analysis and reopen it later

![Uploading a file to Visift, checking it, saving the analysis and reopening it in a new session](assets/save-reopen.gif)

50 s demo (pauses shortened) on a made-up customer table: upload it, and under **Check your data** set `Support calls` to Categorical, leave out `Notes` and pick **Churned** as the outcome. Click **Analyze**, pin a chart, save, reload the page for a new session, then reopen the file. The outcome, the type and the pinned chart come back, and the scores are recomputed.

For example, with `customers.csv`:

1. Upload `customers.csv`. Under **Check your data**, set `Support calls` to Categorical and choose **Churned** as the outcome, then click **Analyze**. Lower **Minimum score** to 25 and pin two charts to **My board**.
2. Read the note above **Save analysis** in the sidebar, then click it to download `customers.visift`.
3. Later, in a new browser session, choose **Choose a dataset → Reopen a saved analysis** and pick `customers.visift`. Visift recomputes the analysis from the saved data, then restores the outcome, column types, filters and board. A note at the top says what was reopened and lists anything this version of Visift couldn't restore (for example a pinned chart it no longer generates, or a setting it doesn't know).

What the file holds:

- **The data exactly as analyzed**, with its column types and missing values, plus the file name and the load notices. For a file over 100,000 rows this is the random sample Visift analyzed, not the original upload. For a wide table, it is only the columns you chose. Anyone with the file can read that data, so share it as you would the data itself.
- **Your choices:** outcome, column types, filters and pinned charts, which are identified by chart type and columns.
- **No scores or rankings.** They are always recomputed, so a reopened analysis can't show stale numbers.

It is gzip-compressed JSON with a format version (`gunzip -c customers.visift | head -c 500` shows the start), never a pickle, and nothing in it is executed. Damaged files, files that aren't saved analyses, and files from a newer Visift are refused with a reason and a next step. Whatever the reason, your current analysis stays on screen with its outcome, filters, column types and pins. A saved analysis replaces it only once the file has passed every check.

**Size limits:** a saved analysis can be at most 50 MB as a file and 64 MB once unpacked, and Visift must estimate that parsing it takes no more than 300 MB of memory. In practice:

- 100,000 rows × 50 columns of numbers fit with up to about 10 characters per number. Full-precision random decimals fit up to about 100,000 × 33.
- **Save analysis** applies the same limits. If the analysis is too large, it says so and suggests choosing fewer columns.
- A file over the limits is refused before it is parsed. This can include files saved before these limits were added; load the original data and save again.

The limits lower the memory risk, but they don't guarantee that a reopen, or a large upload, fits on a small host. See [what was measured and what wasn't](docs/saved_analysis_memory.md).

In a reopened analysis, the **Python code** tab reads the `.visift` file with `visift.session_file.loads_session` (so it needs the visift package) instead of naming a CSV, and its comments say when that table is a sample, has fewer columns than the original, or was cleaned on load.

---

## Design Principles

Visift was built around several principles:

- **Separate validity from usefulness.** A chart can be appropriate without being informative.
- **Use chart-specific evidence.** Different visualization types reveal different kinds of structure.
- **Account for reliability.** Small samples and missing data should reduce confidence.
- **Prefer effect size plus evidence.** Statistical significance alone should not determine usefulness.
- **Keep weak but valid candidates.** Low-information charts are ranked lower rather than silently removed.
- **Make rankings explainable.** Recommendation scores should be traceable to interpretable components.
- **Evaluate globally.** A score should remain meaningful when different visualization types compete.

---

## Current Limitations

Visift currently focuses on tabular data and six chart types.

Known limitations include:

- seasonality on unevenly spaced time steps is checked on an interpolated, evenly spaced copy of the series, but only from 100 points up; shorter uneven series get no seasonality check ([evaluation](evaluation/results/irregular_seasonality_v2/README.md))
- the [real-world benchmark](evaluation/real_world/README.md) covers 12 datasets and 48 relationship insights, written by the same person who built Visift, and all 12 have been used during development, so none is a clean held-out test
- Visift has not been evaluated with users; the benchmark measures ranking against expectations written in advance, not usefulness to people
- without an outcome column, ranking beats plain effect size clearly at R@10 (67% vs 46%) but not at R@3 (25% each), and effect size still wins on simple, strongly correlated data such as Palmer Penguins (see [Evaluation](#evaluation))
- trivial relationships are caught for single columns and for one column determined by two others; definitions that need three or more columns are not
- non-monotonic group effects (e.g. a U-shaped rate by age) are underrated by the box-plot scorer
- with very small groups (~20 rows each), pure noise still reaches "Moderate" in up to about 1% of box plots, and genuine spread differences that small are often missed because the significance test has little power there
- with under 40 rows per group, pure noise can still make an outcome-rate bar "Strong": 3 of 24,000 measured noise charts reached 65 ("Moderate" stays at or under 1% in every setting; see [`rate_bar_chance_correction.py`](evaluation/rate_bar_chance_correction.py))
- wide tables are slow: 50 columns × 2,000 rows take about 16.5 s serially on a 4-core Linux container (19.6 s on the same machine before [#41](https://github.com/josh-hu1/Visift/pull/41)); most of the rest is scikit-learn's mutual information in the scatter scorer and the box scorer's significance tests
- semantic inference is heuristic and can misclassify ambiguous columns (you can override a column's type in the app, the CLI and the API)
- high-cardinality or domain-specific visualizations are outside the current scope

---

## Future Work

The [design doc](docs/design.md) explains the scoring formula, the statistic behind each chart family, how calibration and the benchmark were run, and the known failure modes. Potential extensions include:

- additional visualization families
- more datasets in the [real-world benchmark](evaluation/real_world/README.md)
- learning to rank from the 👍 / 👎 feedback, compared against the hand-calibrated scorer
- domain-aware semantic inference
- richer multivariate visualization recommendations

---

## Author

Built by **Josh Hu**, a Data Science student at the University of California, San Diego.
