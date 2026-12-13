# Visift

[![CI](https://github.com/josh-hu1/Visift/actions/workflows/ci.yml/badge.svg)](https://github.com/josh-hu1/Visift/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://visift.streamlit.app/)

**Visualization recommendations, ranked by insight.**

Visift is an explainable visualization recommendation engine that automatically profiles a CSV dataset, generates semantically valid chart candidates, scores how informative each visualization is likely to be, and ranks the strongest recommendations.

Instead of showing every chart that *can* be made, Visift prioritizes the charts most likely to reveal useful structure.

**Results so far:** on a small, pre-registered real-world benchmark (4 public datasets, 20 expected insights), Visift puts all 20 expected insights in its top 10 when you name the outcome you care about, versus 75% for a baseline that sorts the same charts by plain effect size. Without an outcome it is only modestly ahead of that baseline (55% vs 45% in the top 10). Details in [Evaluation](#evaluation).

[Live Demo](https://visift.streamlit.app/) · [Design doc](docs/design.md) · [GitHub Repository](https://github.com/josh-hu1/Visift)

---

## Preview

![Visift demo](assets/demo.gif)

25 s tour: Simpson's paradox on Penguins, evidence for the #1 chart, pinning to My board, then Titanic's drivers of survival.

![Visift opening on Palmer Penguins: a Simpson's paradox chart above the fold](assets/app-preview.png)

The app opens on Palmer Penguins, where bill depth and body mass go in opposite directions overall but together within every species. Four more public datasets are one click away, and every sample view has its own link: [Titanic, who survived?](https://visift.streamlit.app/?dataset=titanic&target=survived) · [Bike Sharing, what drives rentals?](https://visift.streamlit.app/?dataset=bike&target=cnt) · [Bank Marketing, who subscribes?](https://visift.streamlit.app/?dataset=bank&target=y).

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
- **Target-aware ranking:** optionally pick an outcome column (Visift suggests one, e.g. a binary `churned` or `y`) to get a "Drivers of <target>" section first; on the real-world benchmark this lifts Recall@10 from 55% to 100% with pre-registered targets (an effect-size baseline reaches 75% in the same setting)
- **Missing-data and sample-size reliability adjustments**
- **Sample gallery:** Palmer Penguins, Titanic, Bike Sharing, a Bank Marketing sample and synthetic sales load in one click, with their known outcome preselected ([sources and licenses](src/visift/samples/README.md))
- **Interactive Streamlit interface** with file upload (CSV, TSV, Excel, JSON, JSON Lines or Parquet), filtering, score breakdowns, and Plotly charts; the first chart is visible without scrolling on a laptop screen
- **My board:** pin up to 4 charts from any dataset view and compare them side by side on a **My board** tab (pins survive outcome and filter changes), then download the board as one HTML page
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

> **Since distributions became unscored (December 2026):** Visift lists every column's histogram or count bar in column order instead of ranking it, so a single-column expected insight is now reported as *listed* and the ranking metrics cover relationship insights only (`python -m evaluation.real_world.report` recomputes every system that way from the saved per-insight ranks). A folded near-duplicate's alternative view now also counts as a match. The tables below were measured before both changes, over all insights; [the pre-registration](evaluation/unscored_distributions_preregistration.md) has the before/after numbers.

Four public datasets, each with **expected insights written down before running Visift on it** (pre-registered in [`expectations.py`](evaluation/real_world/expectations.py); the rule is never to add an expectation because Visift ranked it highly). A recommendation counts if it shows the expected variables with an acceptable chart type. The insights and the outcome column for each dataset were chosen by the same person who built Visift, and there are only 20 of them, so treat these numbers as a small, honest sample rather than a definitive score.

Three rankers see exactly the same candidate charts:

- **Baseline**: sorts charts by one standard effect size (|Spearman ρ|, correlation ratio η, or Cramér's V; single-variable charts last), with no significance tests, calibration, redundancy handling or diversity ([definition](evaluation/real_world/baseline.py), committed before it was run). In target mode it lists the charts involving the outcome first (like an analyst sorting by correlation with it), then the rest, mirroring how Visift's target mode is scored. That target-mode rule was amended after the first results: the pre-registered version kept only the outcome's charts, which made 3 of the 20 insights unreachable for the baseline; the fix can only raise its numbers.
- **Visift before Phase 2**: the engine at the end of Phase 1 (commit `4aa4729`), scored against the same answer key. It had no target mode.
- **Visift now**: target-aware ranking, redundancy handling and Simpson's paradox detection.

Headline (all 20 insights; R@k = share of expected insights in the top k, MRR = mean reciprocal rank):

| | Baseline | Visift before Phase 2 | Visift now |
|---|---:|---:|---:|
| No outcome selected: R@3 / R@5 / R@10 | 20% / 25% / 45% | 15% / 25% / 45% | 20% / 35% / 55% |
| No outcome selected: MRR | 0.190 | 0.192 | 0.211 |
| Outcome selected: R@3 / R@5 / R@10 | 40% / 50% / 75% | 15% / 25% / 45% | **50% / 65% / 100%** |
| Outcome selected: MRR | 0.352 | 0.192 | **0.409** |

**Where the baseline holds up:** without an outcome, Visift is only modestly ahead (R@10 55% vs 45%, MRR 0.211 vs 0.190), the two tie at R@3 (20%), and the baseline is better on Palmer Penguins (MRR 0.415 vs 0.394), where the expected insights are strong, simple correlations. With an outcome selected the baseline is also close on Titanic (it ties at R@3 and R@5 and has a slightly higher MRR, 0.343 vs 0.340), though Visift finds all five Titanic insights in its top 10 versus three. Most of Visift's gain comes from target-aware ranking, which turns the question into "what drives this outcome?".

Per dataset (R@3 / R@5 / R@10, MRR):

| Dataset (outcome) | Baseline | Visift before Phase 2 | Visift now |
|---|---|---|---|
| Palmer Penguins, no outcome | 50 / 75 / 100%, 0.415 | 25 / 75 / 100%, 0.394 | 25 / 75 / 100%, 0.394 |
| Palmer Penguins (species) | 50 / 50 / 100%, 0.397 | 25 / 75 / 100%, 0.394* | 50 / 75 / 100%, 0.473 |
| Bike Sharing, no outcome | 0 / 0 / 40%, 0.086 | 0 / 0 / 40%, 0.081 | 20 / 40 / 60%, 0.152 |
| Bike Sharing (cnt) | 40 / 60 / 100%, 0.365 | 0 / 0 / 40%, 0.081* | 60 / 80 / 100%, 0.450 |
| Titanic, no outcome | 40 / 40 / 60%, 0.298 | 40 / 40 / 60%, 0.324 | 40 / 40 / 60%, 0.324 |
| Titanic (survived) | 40 / 40 / 60%, 0.343 | 40 / 40 / 60%, 0.324* | 40 / 40 / 100%, 0.340 |
| Bank Marketing, no outcome | 0 / 0 / 0%, 0.037 | 0 / 0 / 0%, 0.041 | 0 / 0 / 17%, 0.045 |
| Bank Marketing (y) | 33 / 50 / 50%, 0.317 | 0 / 0 / 0%, 0.041* | 50 / 67 / 100%, 0.390 |

\* Before Phase 2 there was no target mode, so the plain ranking is shown for both rows.

Reproduce every number with one command, which also writes [`real_world_comparison.csv`](evaluation/results/real_world_comparison.csv) and the per-insight ranks under [`evaluation/results/`](evaluation/results/):

```bash
python -m evaluation.real_world.download_datasets
python -m evaluation.real_world.benchmark --ranker all
```

**Where it still misses:**

- **Bank Marketing, age vs subscription** ranks 9th with the outcome selected, still outside the top 5. The effect is U-shaped (24% of under-25s and 42% of over-60s subscribe, but medians are nearly equal), so the box plot misses it; the binned-rate bar of subscription by age quintile catches it, but only lifts it from 11th to 9th.
- **Palmer Penguins with species selected:** the body mass vs flipper length scatter ranks 7th. Target mode puts every chart involving the outcome first, and two species heatmaps now come before it: species × island (5th, a real association) and species × sex (6th, no signal). This is the one insight that category heatmaps cost ([#34](https://github.com/josh-hu1/Visift/pull/34)).
- **Without an outcome, Bank Marketing** finds only 1 of 6 expected insights in the top 10: they are all about the subscription outcome and compete with every unrelated pair.
- **Charts that do not involve the outcome drop in target mode** (Titanic fare by class falls from #1 to #8), by design.

### Held-out check

Every scoring change so far was checked on the four datasets above, so they are no longer a clean test. Four more public datasets (Restaurant Tips, Diamonds, Auto MPG, Pima Diabetes) with 20 more expected insights, taken from published analyses of each, were [pre-registered](evaluation/real_world/holdout_preregistration.md) and pushed before Visift was run on them, along with what would count as the original numbers holding up. [Results](evaluation/real_world/holdout_results.md):

| | Baseline | Visift before Phase 2 | Visift now |
|---|---:|---:|---:|
| No outcome selected: R@3 / R@5 / R@10 | 15% / 20% / 40% | 10% / 20% / 35% | 20% / 35% / 60% |
| No outcome selected: MRR | 0.145 | 0.146 | **0.254** |
| Outcome selected: R@3 / R@5 / R@10 | 30% / 50% / 60% | 10% / 20% / 35% | 40% / 55% / 80% |
| Outcome selected: MRR | 0.274 | 0.146 | **0.349** |

- **All four pre-registered hypotheses held:** Visift beats the baseline with and without an outcome (it ranks 13 of the 20 insights higher in both modes, and lower on 6 and 2), the Phase 2 changes help on new data, and naming the outcome helps.
- **With an outcome selected, the 100% above is too high.** Top-10 recall on the new data is 80%, which fails the pre-registered limit of a 15-point drop. The four misses: Visift folds Diamonds' `y` into `carat` because their ranks agree almost perfectly, which hides the impossible widths in `y`; a histogram of the outcome itself ranks low in target mode (tips 14th, mpg 28th); and target mode pushes Diamonds' carat by cut down to 20th, by design. MRR stays within its limit.
- **Without an outcome the original numbers hold** (R@10 60% vs 55%, MRR 0.254 vs 0.211), and Visift's lead over the baseline is larger here than on the original four.

These datasets stay held out: a future scoring change is developed on the original four and checked once here.

```bash
python -m evaluation.real_world.download_holdout
python -m evaluation.real_world.benchmark --suite holdout --ranker all
```

### Calibration and false-positive control (synthetic)

The synthetic suites plant known patterns, so they check calibration and false positives, not accuracy. Retrieving a planted pattern at rank 1 is a sanity check.

| Check | Result |
|---|---:|
| Planted patterns retrieved at rank 1 (95 positive datasets) | 100% (sanity check) |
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
    └── simpson-penguins.png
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

It prints a ranked table (score, band, chart, columns and a one-line takeaway; drivers of the outcome are marked `*`), then any Simpson's paradoxes and dataset notes. `--html` writes the same offline report as the app, `--json -` prints machine-readable recommendations with their evidence and score breakdown. Exit codes: 0 ok, 1 the file could not be read (with a plain explanation), 2 usage error.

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
   Uploads can be CSV, TSV or TXT (comma, semicolon, tab or pipe separated; UTF-8 or Windows-1252; decimal commas are recognized), Excel `.xlsx` (pick the sheet), JSON (a list of records; nested fields are flattened), JSON Lines or Parquet, up to 50 MB. Visift tidies headers (blank or duplicate names) and drops empty rows and columns, telling you what it changed; files over 100,000 rows are analyzed on a fixed random sample, and tables over 50 columns let you choose which 50 to analyze. Unreadable files get a plain explanation instead of an error trace.
   The page URL follows your choice (`?dataset=titanic&target=survived`), so a sample view can be shared as a link; uploads are never put in the URL.
3. Optionally pick the column you want to explain under **Focus on an outcome**. Samples preselect theirs (e.g. `survived` for Titanic); choose **None** to see the general ranking.
4. Read **Worth a closer look** (Simpson's paradoxes, if any), then the **Drivers of** your outcome and the other recommendations, each with a plain-English takeaway.
5. Expand **Recommendation details** for statistical evidence, score components, and a **Python code** tab you can copy to rebuild the chart in your own notebook.
6. Check the **Dataset** tab for inferred column types, any dataset notes (redundant columns) and the correlation overview of the numeric columns. If a column was misread (an ID or ZIP code taken for a number, ratings 1–5 taken for a measurement), use **Fix a column type** there; the recommendations are recomputed, and **Reset column types** undoes it.
7. Filter by chart type, minimum score, or number of recommendations in the sidebar.
8. Click **📌 Pin to board** under up to 4 charts to compare them on the **My board** tab; it has its own **Download board as HTML** button.
9. Save what you found: **Download HTML report** (sidebar) for a one-page, offline report of the charts shown, or hover any chart and click its camera icon for a PNG at 2× resolution.
10. Rate recommendations with 👍 / 👎 next to **Pin to board**; after a 👎 you can say why (obvious, wrong chart type, misleading, not interesting). Votes help tune the ranking and store no data values (see the **How it works** tab).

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

Visift currently focuses on tabular CSV data and six chart types.

Known limitations include:

- seasonality on unevenly spaced time steps is checked on an interpolated, evenly spaced copy of the series, but only from 100 points up; shorter uneven series get no seasonality check ([evaluation](evaluation/results/irregular_seasonality_v2/README.md))
- the [real-world benchmark](evaluation/real_world/README.md) covers only four datasets and 20 expected insights, written by the same person who built Visift
- without an outcome column, ranking is only slightly better than sorting by plain effect size (see [Evaluation](#evaluation))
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
