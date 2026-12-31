# Visift design doc

How Visift decides which charts to show first, why it is built that way, how it was checked, and where it still fails. Every number here comes from the repository (the [guide](guide.md), `evaluation/results/`, `benchmarks/perf.py`, the source comments) or from the merged pull requests linked next to it.

---

## 1. Problem and framing

A table with 20 columns supports hundreds of valid charts. Most chart tools answer "which charts *can* I make from these fields?". Visift answers a different question: **which few charts are worth looking at first, and why?**

That splits the problem into two questions that are deliberately kept apart:

- **Validity:** can this chart make sense for these column types? It is answered permissively by the candidate generator.
- **Usefulness:** does this chart show structure that is unlikely to be noise? It is answered by chart-specific statistics, gated on significance and reliability.

A chart that is valid but shows nothing is ranked low, not deleted. Every score can be traced to named components, and the app shows that trace.

Visift also has to work for two kinds of users. One just wants an overview of the dataset. The other already knows the outcome they care about ("what drives churn?"). That second case turned out to be the main lever on the real-world benchmark (section 6).

---

## 2. Pipeline

```mermaid
flowchart TD
    A[Table: CSV, TSV or Excel upload, or a sample] --> B[Profile columns<br/>dtype, missingness, cardinality, names, values]
    B --> C[Infer semantic types<br/>numeric, categorical, ordinal, boolean, temporal, identifier, ...]
    C --> D[Generate valid candidates<br/>histogram, count/mean bar, box, scatter, line,<br/>binary-rate and binned-rate bars, heatmap;<br/>extra target-oriented ones]
    D --> E[Score each candidate<br/>chart suitability Q and pattern strength S]
    C --> P[Simpson's paradox check<br/>numeric pairs x up to 3 grouping columns]
    B --> R[Redundancy and triviality check<br/>near-duplicate and near-deterministic pairs]
    E --> F{Chart between a<br/>redundant pair?}
    R --> F
    F -- yes --> N[Dataset notes<br/>kept with its score, not ranked]
    F -- no --> G[Diversify<br/>same variables fold into one recommendation;<br/>near-duplicate twins count as one variable]
    G --> H{Outcome selected?}
    H -- yes --> I[Drivers of the outcome first,<br/>then everything else, by the same score]
    H -- no --> J[One global ranking]
    P --> K[Worth a closer look<br/>listed above the ranking, never scored]
    I --> L[App, HTML report, Python snippets]
    J --> L
    K --> L
    N --> L
```

`visift.pipeline.analyze(df, target=None)` runs all of this in one call. The app, the benchmark and the HTML report all use it, so they can't drift apart.

Some details:

- **Target-aware ranking** (`visift/target.py`) has no boost constant. When an outcome is chosen, every two-variable recommendation that involves it goes into a "Drivers of <outcome>" list. Both lists are ordered by the same calibrated score, so scores stay comparable with and without an outcome. Visift also suggests an outcome from column names (`target`, `label`, `y`, `churned`, `survived`, ...), and the samples preselect theirs.
- **Redundancy and triviality** (`visift/redundancy.py`) catch pairs that are related by construction: `temp` and `atemp`, two encodings of the same contact history, a flag computed from another column. The thresholds were pre-registered:
  - near-duplicate numeric columns: |Spearman| ≥ 0.97;
  - near-duplicate categorical columns: bias-corrected Cramér's V ≥ 0.95, plus determination both ways;
  - categorical → categorical determination: normalized conditional entropy H(Y|X)/H(Y) ≤ 0.05;
  - categorical → numeric determination: η² ≥ 0.95;
  - a column determined by two others together (added later, fixed before the benchmark was rerun; one disclosed amendment in the module docstring): H(Y|X1,X2)/H(Y) ≤ 0.05 for categoricals, the pairwise threshold plus a shuffle check against small-cell flukes, or R² ≥ 0.999 for a sum or product of two numeric columns. Neither input may determine it alone. This catches Bike Sharing's `workingday` (a weekday that is not a holiday), which used to rank #3 as "weekday vs workingday".

  A chart between such columns is moved to the dataset notes, with the statistic that explains why. Scores are never changed and nothing is deleted. The categorical checks run on integer codes, so a 40-column categorical table takes about a second instead of 15 ([#22](https://github.com/josh-hu1/Visift/pull/22)).
- **Diversification** folds charts on the same variables into one recommendation. The best-scoring view is the primary one and the others are listed as alternatives.

---

## 3. The score

Every chart family produces the same five components and combines them with one formula (`visift/explain.py`):

```text
chart suitability  Q = 0.30 semantic fit + 0.20 readability + 0.20 data quality + 0.30 sample support
pattern factor       = 0.35 + 0.65 × S / 100         (S = pattern strength, 0–100)
score                = Q × pattern factor
```

**Why multiply and not add?** With a weighted sum, a perfectly valid chart could reach a high score on suitability alone. Multiplying means suitability sets the ceiling and the pattern decides how much of it is reached. A clean, readable chart of pure noise can't look "Strong".

**Why a 0.35 floor?** It keeps weak but valid charts in the list, ranked low rather than removed. It also gives scores a stable meaning: a perfectly suitable chart with no pattern at all scores about 35, the bottom of the "Weak" band (35–49). To climb above it, a chart needs evidence. On 30 synthetic pure-noise datasets, the highest score observed is 43.25, and no noise candidate reaches 50.

**Why these suitability weights?** Semantic fit and sample support carry the most weight (0.30 each) because they decide whether the chart can be trusted at all. Readability and data quality (0.20 each) mostly separate good charts from slightly worse ones.

**The breakdown bar.** Read downward from 100, the score splits exactly into non-negative pieces:

```text
100 = Σ wᵢ (100 − cᵢ)          suitability deductions (sum to 100 − Q)
    + Q × 0.65 × (1 − S/100)   pattern shortfall
    + score                    what remains
```

Each recommendation in the app shows this as one stacked bar, with a sentence underneath: score, then each deduction, then the pattern shortfall. For example, on synthetic sales the #1 chart (Units vs Revenue) has Q = 99.6 and S = 73.5, so the factor is 0.83 and the score is 82.5. The breakdown matches the stored score exactly on all 430 recommendations across the samples ([#15](https://github.com/josh-hu1/Visift/pull/15)).

**Score bands:** 80–100 Excellent, 65–79 Strong, 50–64 Moderate, 35–49 Weak, under 35 Very weak.

---

## 4. Per-family statistics

Each family measures the kind of structure its chart actually shows. Most families turn a p-value into a 0–1 reliability with the same log-linear ramp: full weight at p ≤ 0.001, and linear in log₁₀(p) up to p = 0.10. At p ≥ 0.10 the box, binary-rate and line-volatility signals drop to zero, while correlation keeps a floor of 0.35 and count-bar imbalance a floor of 0.20. A smooth ramp avoids a cliff at any single α.

| Family | Pattern strength measures | Why this statistic | Significance gate |
|---|---|---|---|
| **Scatter** | Pearson and Spearman correlation; symmetric mutual information above a permutation null | Correlation covers linear and monotonic relationships. MI catches nonlinear ones (a U-shape) that correlation misses | Correlation p-value through the ramp, with a floor of 0.35 (significance isn't effect size). MI must exceed both 0.10 and the null mean + 3 SD of 8 permutations, on at most 1,000 rows |
| **Line** | Monotonic trend, seasonality (FFT period confirmed by a positive autocorrelation at that lag), level shifts, volatility shifts | The four things a time-series chart is good at showing | Trend: correlation p-value ramp. Seasonality: the peak tested against a red-noise (AR(1)) background through the ramp, so random walks aren't called seasonal. Volatility shift: Levene (median-centred) through the ramp. Support for observations and distinct time points |
| **Histogram** | Robust tail asymmetry, unusual tails, multimodality | Moment skewness is dominated by single outliers, so robust quantile asymmetry is the main skew signal | Multimodality needs all three: a BIC gain of 2 Gaussians over 1, component separation and component balance (geometric mean), fitted on at most 2,000 rows |
| **Count bar** | Category-frequency imbalance | A count bar is only interesting when categories are uneven | Chi-square goodness of fit through the ramp (floor 0.20) |
| **Mean bar** | η² (share of variance explained by the groups) | Directly measures "group membership explains the numeric value" | Scaled by √(sample support) so small groups count for less |
| **Binary-rate bar** | Gap in outcome rate across groups (e.g. survival by class), in absolute and relative terms, after a chance correction of each group's deviation from the overall rate (the factor behind the bias-corrected Cramér's V) | Means of a 0/1 column are rates; reading them as rates is more honest than η². With small groups, the raw gap between the highest and lowest rate is large by chance alone | Chi-square test of independence through the ramp (zero at p ≥ 0.10); enough minority events per group. Pre-registered in [`rate_bar_chance_correction_preregistration.md`](../evaluation/rate_bar_chance_correction_preregistration.md) |
| **Binned-rate bar** (numeric column × yes/no column) | The binary-rate signal above, on the yes/no column's rate in each quintile of the numeric column | A U-shaped effect, high at both ends, leaves the medians nearly equal, so the box plot misses it; the rate per bin shows it directly | The binary-rate tests and constants, unchanged; nothing new. Pre-registered in [`binned_rate_preregistration.md`](../evaluation/binned_rate_preregistration.md), and measured on the chance-corrected scorer in [`binned_rate_on_chance_correction.md`](../evaluation/binned_rate_on_chance_correction.md) |
| **Box plot** | Location difference, spread difference (IQR ratio), outlier-rate difference; the maximum of the three | A box plot shows more than medians, so it should get credit for spread and outlier differences too | Each component is gated by its own test: **Kruskal–Wallis** (location), **Brown–Forsythe** (spread, groups ≥ 8 rows), and a **permutation test** of the outlier-rate chi-square (raw values permuted and fences recomputed each time, with Besag–Clifford early stopping after 20 exceedances, up to 999 permutations). Because the signal is a maximum of three, the p-values are **Bonferroni ×3** before the ramp |
| **Heatmap** (two category columns) | Bias-corrected Cramér's V (Bergsma, 2013) of the cross-tabulation | Cramér's V is the standard effect size for two categorical variables and equals the absolute correlation on a 2 × 2 table, so V × 100 sits on the scatter scorer's scale; the bias correction keeps sparse tables from inflating it | Chi-square test of independence (no continuity correction) through the ramp. Suitability reuses the bar-chart functions, with the smaller of the two margins' support. Pre-registered in [`heatmap_preregistration.md`](../evaluation/heatmap_preregistration.md) |

The box-plot gates were the only change in this table driven by a measured failure; section 5 has the story.

---

## 5. Calibration and false-positive control

The synthetic suites (`evaluation/*_calibration.py`, results in `evaluation/results/`) plant known patterns at known strengths. They test calibration and false positives, not accuracy: finding a planted pattern at rank 1 is a sanity check.

| Check | Result |
|---|---:|
| Planted patterns retrieved at rank 1 (95 positive datasets) | 100% (sanity check) |
| Pure-noise candidates scoring ≥ 50 / ≥ 65 (30 null datasets) | 0% / 0% |
| Highest pure-noise score observed | 43.25 |
| Outcome-rate bars on pure noise scoring ≥ 50 / ≥ 65: 2–8 groups, n = 100–5,000, 48 settings × 500 seeds | up to 1.0% / up to 0.2% (up to 2.8% / 0.4% before the chance correction) |
| Binned-rate bars on pure noise scoring ≥ 50 / ≥ 65: base rate 10–50%, n = 100–5,000, 12 settings × 500 fresh seeds | up to 0.4% / 0% (up to 2.0% / 0% before the chance correction) |
| Stronger planted pattern wins a cross-chart competition (150 datasets) | 100% |
| Median spread between chart families, per strength tier | 1–9 points |
| Simpson's paradox: planted reversals detected / null datasets flagged | 94.5% / 0 of 320 |

**The box-plot story.** In Phase 1, a seeded test showed a pure-noise box plot (4 groups of about 100 N(0,1) rows) scoring "Moderate". Rather than assert on one seed, the test was rewritten to measure the rate across seeds. Over 500 seeds, 4.4% of null box plots scored ≥ 50 (max 55.9, [#3](https://github.com/josh-hu1/Visift/pull/3)). The cause: the spread signal took chance IQR ratios between groups at face value.

Phase 2.6 ([#12](https://github.com/josh-hu1/Visift/pull/12)) measured it properly before fixing it. On the test-suite case, 4.8% of nulls reached ≥ 50. With about 20 rows per group it was far worse: 20.5% for 2 groups, 48.5% for 3, 71% for 5 and 81% for 8. The gates in section 4 were pre-registered (commit `9ce488f`), and that version **failed** its own acceptance criteria (up to 5.0% per cell). Two amendments were then made and disclosed in the code:

1. The pre-registered outlier test permuted 0/1 outlier flags. That is invalid, because each flag depends on its own group's fences, so the flags aren't exchangeable. Under the null it gave p < 0.01 in 3–6% of cases. It now permutes the raw values and recomputes all fences each time.
2. Bonferroni ×3 across the three components, because the signal is their maximum.

After the fix, pure noise reaches ≥ 50 in 0.2% of the standard case and 0.0–1.2% across the grid of 2–8 groups of 20 or 100 rows (500 seeds each). One cell (5×20) stays at 1.2%, narrowly missing the "≤ 1% everywhere" criterion. That miss was reported in the PR, not tuned away. The hardened benchmark still retrieves 100% at top-1, 3 and 5, and its highest null score fell from 46.65 to 43.25.

The cost is power on very small groups. With 2 groups of 20 rows, genuine spread differences are detected far less often (see [#12](https://github.com/josh-hu1/Visift/pull/12) for the full table). Before the fix, those detections sat on top of a 20–81% noise rate, so they weren't worth much.

**Simpson's paradox rule.** A pair is flagged only when all four conditions hold:

- the overall and within-group Spearman correlations have opposite signs;
- both have magnitude ≥ 0.15;
- both survive Bonferroni over every pair and grouping checked;
- groups holding at least two thirds of the rows agree on the within-group direction.

The rule was fixed before it was run on real data. It was designed knowing the Penguins example: bill length vs bill depth has ρ = −0.22 overall and +0.47 within species. Paradox findings are listed separately and never change a score.

---

## 6. Evaluation on real data

**Setup.** Four public datasets: Palmer Penguins, Titanic, Bike Sharing and Bank Marketing. Each has expected insights **written before running Visift on it**, 20 in total, pre-registered in [`expectations.py`](../evaluation/real_world/expectations.py). The rule is never to add an expectation because Visift ranked it highly. A recommendation counts if it shows the expected variables with an acceptable chart type. Metrics: R@k (share of expected insights in the top k) and MRR.

**Three rankers see exactly the same candidates:**

- **Effect-size baseline** ([`baseline.py`](../evaluation/real_world/baseline.py), committed before it was run): sort by one standard effect size (|Spearman ρ|, correlation ratio η, or Cramér's V; single-variable charts last). It uses no significance tests, calibration, redundancy handling or diversity.
- **Visift before Phase 2:** the engine at commit `4aa4729`, with no target mode.
- **Visift now:** target-aware ranking, redundancy handling and the paradox check.

**Disclosed amendment.** The pre-registered baseline target mode kept *only* the outcome's charts, which made 3 of the 20 insights unreachable for it. It was changed to "outcome charts first, then the rest", mirroring Visift's target mode. That change can only raise the baseline's numbers.

| | Baseline | Visift before Phase 2 | Visift now |
|---|---:|---:|---:|
| No outcome: R@3 / R@5 / R@10 | 20% / 25% / 45% | 15% / 25% / 45% | 20% / 35% / 55% |
| No outcome: MRR | 0.190 | 0.192 | 0.211 |
| Outcome selected: R@3 / R@5 / R@10 | 40% / 50% / 75% | 15% / 25% / 45% | **50% / 65% / 100%** |
| Outcome selected: MRR | 0.352 | 0.192 | **0.409** |

**How to read it honestly:**

- **Without an outcome, Visift is only modestly ahead of sorting by effect size** (R@10 55% vs 45%; it was 50% before two-column determinism moved Bike Sharing's "weekday vs workingday" out of the ranking). The two tie at R@3, and the baseline is better on Penguins, where the expected insights are strong, simple correlations.
- **Most of the gain comes from target-aware ranking**, which turns "what's interesting?" into "what drives this outcome?". With an outcome, Visift finds all 20 insights in its top 10 versus 75% for the baseline given the same outcome. Its top 5 holds 65%: category heatmaps cost one Penguins insight there and binned-rate bars brought Bank's age effect into the top 10 ([#34](https://github.com/josh-hu1/Visift/pull/34), [#21](https://github.com/josh-hu1/Visift/pull/21)).
- **20 insights is a small benchmark,** written by the same person who built Visift. A single insight moves R@k by 5 points. Treat these numbers as an honest sample, not a definitive score.

**Held-out check (December 2026).** Every scoring change above was checked on these four datasets, so four more (Restaurant Tips, Diamonds, Auto MPG, Pima Diabetes) with 20 more insights from published analyses were [pre-registered](../evaluation/real_world/holdout_preregistration.md), with pass/fail criteria, before any run. All four hypotheses held: Visift beats the baseline without an outcome (MRR 0.254 vs 0.145) and with one (0.349 vs 0.274), Phase 2 helps (0.254 vs 0.146 before it), and naming the outcome helps. But with an outcome, top-10 recall is 80% on the new data against 100% on the original four, which fails the pre-registered 15-point limit, so the 100% above overstates it. Without an outcome the original numbers hold (R@10 60% vs 55%). Details and the misses are in the [results](../evaluation/real_world/holdout_results.md). The set stays held out: changes are developed on the original four and checked once there.

Per-dataset numbers, the reproduce commands and the per-insight ranks are in the [guide](guide.md#evaluation) and [`evaluation/results/`](../evaluation/results/).

---

## 7. Speed

Profiling showed 82% of the time in the scatter scorer's permutation test for mutual information. Each pair took 18 estimator calls: two directions × (1 observed + 8 permutations). Three changes ([#9](https://github.com/josh-hu1/Visift/pull/9)):

- **Two-stage check, exact:** first compute the observed MI. If it is at or below the minimum effect size, no permutation result could produce a signal, so the permutations are skipped. Every score, ranking and benchmark result is unchanged.
- **Downsampling inside expensive estimators:** MI uses at most 1,000 rows and the histogram mixture models at most 2,000, both with fixed seeds. Uploads over 100,000 rows are analyzed on a fixed-seed sample of 100,000, with a notice.
- **Opt-in parallelism** with joblib: `analyze(df, n_jobs=4)` or `VISIFT_N_JOBS=4` gives identical results. The default is serial because starting workers costs 2–7 s the first time, and the hosted demo reportedly gets about 2 cores.

Full pipeline wall time on an 8-core Apple-silicon Mac (`python -m benchmarks.perf`), measured before the box gates were added:

| Table | Before | After (serial, default) | After (4 warm workers) |
|---|---:|---:|---:|
| synthetic 10 × 2,000 | 1.3 s | 0.6 s | 0.2 s |
| synthetic 26 × 2,000 | 11.5 s | 3.7 s | 1.6 s |
| synthetic 50 × 2,000 | 38.8 s | 13.6 s | 5.6 s |
| synthetic 50 × 10,000 | 49.5 s | 18.3 s | 8.3 s |
| Bank Marketing 16 × 45,211 | 3.9 s | 3.1 s | 2.5 s |

Later, the box and scatter scorers stopped repeating work within a chart: missing-row removal, grouping and per-group quartiles are computed once and shared by the components, with byte-identical scores ([#23](https://github.com/josh-hu1/Visift/pull/23)). Together with the integer-code redundancy checks ([#22](https://github.com/josh-hu1/Visift/pull/22)), 50 × 2,000 went from 25.5 s to 16.0 s serially on a 4-core Linux container. Moving the box scorer's per-group work onto NumPy arrays then took it to about 13.7 s, with every value unchanged. Measured again before [#41](https://github.com/josh-hu1/Visift/pull/41), on a later main and another container, it took about 19.6 s; that PR's exact shortcuts for the two-column select-and-drop that nearly every scorer starts with brought it to about 16.5 s on the same machine, measured back to back.

The box-plot significance gates add roughly 5–35% on wide tables, depending on table and machine (measured back to back: +5–15% serial on a 4-core Linux container, up to about 35% on the Mac). The bundled samples analyze in 0.7–2.9 s on a 2-core Linux check ([#13](https://github.com/josh-hu1/Visift/pull/13)).

---

## 8. Product decisions

- **Lead with the answer.** The app opens on Palmer Penguins with its outcome preselected. The first chart starts 537 px from the top at 1440×900 (it used to be at 950–1,072 px on laptop screens), and the dataset summary is one line. A recruiter or analyst sees a ranked chart before scrolling ([#13](https://github.com/josh-hu1/Visift/pull/13)).
- **Sample gallery.** Penguins, Titanic, Bike Sharing, a 5,000-row Bank Marketing sample and synthetic sales load in one click, with licenses noted, so nobody needs a CSV to try it.
- **A map before the ranking.** The Dataset tab opens with a correlation overview: a heatmap of Spearman ρ between numeric columns, clustered so related columns sit together. It is deliberately not part of the score: a strong ρ on a small or skewed sample still has to pass its chart's significance checks to be recommended.
- **Explain every number.** Each card has a plain-English takeaway, the score bar from section 3, and the statistical evidence in an expander.
- **Takeaways say what the data shows, not which statistic fired** ([#42](https://github.com/josh-hu1/Visift/pull/42) to [#51](https://github.com/josh-hu1/Visift/pull/51)). The evidence expander keeps the statistics; the takeaway translates them:
  - values in the column's own units and precision ("0.71 against 0.30", "$3.50", "4,157.6"), yes/no outcomes as rates ("73% for female against 19% for male (38% overall)"), count bars as shares;
  - groups by name ("Pclass 1", "Embarked C"), two groups compared and three or more ranked, equal groups said to be equal;
  - time series in calendar terms: a period as "roughly yearly (every 366 days)", a step or a change in variability with the date it starts, a trend with its fitted start and end values;
  - two-group histograms by where the groups sit ("centered around 191.0 and 216.1"), spread and outlier differences by which group and how much.

  The numbers come from the scorer's own computation (its groups, quartiles, mixture fit or split), recorded in the chart's statistics or rebuilt with the same rule, and tests check they match. When a model quantity would mislead a reader, the takeaway quotes something plainer: a level step measured against the series' trend can be far larger than the change in the plain average (Bike humidity: a 0.14 step, averages 0.64 to 0.61), so the takeaway gives the averages. None of this changes a score.
- **Export** ([#14](https://github.com/josh-hu1/Visift/pull/14)):
  - every chart has a short pandas + Plotly snippet that rebuilds its data, checked to match the app's chart data exactly on 98 charts;
  - an offline one-page HTML report of the charts shown;
  - a 2× PNG from each chart.
- **My board** ([#17](https://github.com/josh-hu1/Visift/pull/17)): pin up to 4 charts from any view, compare them side by side, and download the board as HTML. Pins survive outcome and filter changes.
- **Robust uploads** ([#16](https://github.com/josh-hu1/Visift/pull/16)):
  - UTF-8 or Windows-1252, comma/semicolon/tab/pipe separators, decimal commas;
  - Excel with a sheet picker that skips cover sheets;
  - blank and duplicate headers fixed, and the user is told what changed;
  - 50 MB and 100,000-row limits; above 50 columns, the user picks which 50 to analyze;
  - a plain explanation instead of a stack trace.
- **Feedback** ([#18](https://github.com/josh-hu1/Visift/pull/18)): 👍/👎 on every recommendation, with an optional reason after a 👎 ("Obvious / trivial", "Wrong chart type", "Misleading", "Not interesting").
  - **What each vote stores:** the chart identity, its rank, score and components, and a random session id. That is what a learning-to-rank model needs.
  - **What it never stores:** data values.
  - **Uploads:** the file name becomes "upload", and column names become an HMAC token keyed by a random per-session salt that is itself never stored. A dictionary of common names ("age", "income") can't reverse a token, and tokens can't be linked across sessions.
  - **Storage and reporting:** SQLite in WAL mode, one short-lived connection per call; a failed write is logged, never shown. `python -m evaluation.feedback_report` prints approval by chart type and score band. `VISIFT_FEEDBACK=off` turns it off.

---

## 9. Known failure modes

- **Definitions spanning three or more columns are not caught.** Redundancy checks cover one column determined by another, or by two others together (Bike Sharing's `workingday` from `weekday` and `holiday`). A column computed from three inputs still gets ranked charts.
- **Non-monotonic group effects are only partly caught.** In Bank Marketing, subscription is U-shaped in age: 24% of under-25s and 42% of over-60s subscribe, but medians are nearly equal, so the box plot misses it. The binned-rate bar of subscription by age quintile catches it, but on the full file that only lifts age vs subscription from 11th to 9th with the outcome selected, and it stays outside the top 10 without one. Binned-rate bars also need rows: a +30-point U-shape at 300 rows reaches "Moderate" only 34–44% of the time.
- **Wide tables are slow.** 50 columns × 2,000 rows take about 16.5 s serially on a 4-core Linux container, down from 19.6 s on the same machine before the column-selection shortcuts in `visift/frames.py`. What is left is mostly scikit-learn's mutual information estimator in the scatter scorer (about 5 s) and the box scorer's significance tests (about 3 s). The hosted tier, with about 2 cores, runs serially and is likely no faster.
- **The box gates cost runtime:** roughly 5–35% on wide tables, depending on table and machine. The outlier permutation test is the expensive part, which early stopping limits.
- **Outcome-rate bars on small tables.** Before the chance correction, pure noise scored "Moderate" in up to 2.8% of rate bars with 300 rows or fewer and a common outcome (30–50%), and "Strong" in up to 0.4% (highest 70.8); see [`rate_bar_noise_calibration.py`](../evaluation/rate_bar_noise_calibration.py). With it, "Moderate" is at most 1.0% in every measured setting, but "Strong" is not impossible: 3 of 24,000 noise charts reached 65 (highest 68.6), all with under 40 rows per group, where a chance result at p ≤ 0.001 comes with a large gap.
- **Yearly cycles can look like level shifts.** The line scorer's level-shift check fits a straight trend plus one step. Bike Sharing's humidity rises through each year and drops at the new year, which that model reads as a 0.14 step down ("noticeable"), although the plain average only moves from 0.64 to 0.61. The takeaway quotes the plain averages ([#48](https://github.com/josh-hu1/Visift/pull/48)), but the score still counts it. A fix changes scores, so it needs a pre-registered test, alongside the random-walk seasonality fix in #33.
- **Small groups.** With about 20 rows per group, pure noise still reaches "Moderate" in up to about 1% of box plots, and genuine spread differences that small are often missed.
- **The hosted feedback store can reset.** On the hosted demo, votes live in a SQLite file on the server, which can be wiped on redeploy. Fine for a demo, not for collecting training data.
- **The benchmark is small:** 4 datasets, 20 insights, all written by the builder. Without an outcome, Visift is only slightly ahead of a plain effect-size sort. The held-out set doubles it, and shows the original four flatter target mode: top-10 recall with an outcome is 80% there, not 100%.
- **Folding near-duplicate columns can hide a data problem.** Two columns whose ranks agree almost perfectly are treated as one variable. In Diamonds, `y` (width) is folded into `carat`, so its histogram is never shown, although `y` holds impossible values (zeros, and widths of 32 and 59 mm) that `carat` does not. Spearman works on ranks, so a few extreme values do not break the match. Three attempts to catch this automatically failed and are kept as research history, not merged: showing every twin's own histogram (pre-registered; it cost Bike Sharing and Bank Marketing one top-10 insight each without an outcome; branch `claude/redundancy-data-quality`); showing it only when a twin has values far from where its partner's ranks put them (pre-registered twice; it missed zeros that are not statistically extreme, and the amendment wrongly unfolded up to 73% of clean twins with heavy-tailed noise; [PR 60](https://github.com/josh-hu1/Visift/pull/60), closed); and a separate row-level consistency check between twins, dropped in development because no noise model held: 52–100% of clean synthetic tables got a false flag against a 1% target. Telling an impossible value from a real one needs outside knowledge: a column of valid zeros (a credit card balance) can look more isolated than a column of placeholder zeros (Pima's insulin). Visift therefore makes no anomaly claims. Since distributions became unscored, every column keeps its own histogram under **Distributions**, so Diamonds' `y` (minimum 0.0, maximum 58.9) is always shown; folded two-column charts stay available under a chart's **Recommendation details**.
- **Distributions are not ranked.** Histograms and count bars are listed unscored, in column order, after the relationships, so a striking distribution (NYC precipitation is 93% zeros) is not brought forward, and a wide table shows its first six columns until **Show all**. This replaced a histogram scorer that measured distance from a normal curve: it rated uniform columns, row indexes and lognormal amounts Strong (58% of plain synthetic shapes reached Moderate) and gave the precipitation column 35. Two replacements failed their pre-written checks: spikes and dips against a log-concave reference on distinct values (it read unit-conversion grids and invisible heaping as structure and lost very large point masses), and the same on the drawn bins (unstable across bin placement; a plain normal at 20,000 rows was flagged in 20% of samples). Scoring distributions inside the ranking had also failed as a separate scored section (branch `claude/distributions-section`, criterion 3). The outcome's own distribution, which ranked low in target mode, is now always listed. Research notes: [docs/research/histogram_scoring](research/histogram_scoring/README.md).
- **Charts of the outcome always come first, even with no signal.** Target mode puts every chart that involves the outcome ahead of every other chart, so a no-signal driver can outrank a strong chart without the outcome: Bike Sharing's `yr` vs `cnt` line (signal 0) is 10th, ahead of everything that doesn't involve `cnt`. Heatmaps add more such charts (Penguins' species × sex, signal 0, is 6th with `target=species`).
- **Heuristic semantic types.** Inference from names and values can misclassify ambiguous columns, for example a numeric code that is really categorical. Users can override a column's type (Dataset tab, `--type col=categorical`, `types=` in the API); an override is checked first, so a column is never given a type its values can't support.
- **Calendar positions are recognised by name.** Whole-number `month`/`mnth` (1–12 or 0–11), `quarter`/`qtr` (1–4 or 0–3) and `day` (1–31) columns are ordered groups, and `week` (1–53) a count; a column named otherwise (`m`, `period`) is not, and `hour` is still a number (a follow-up). The new month charts can be near-restatements of another column: in Bike Sharing, season by month ranks 2nd without an outcome because seasons change around the 21st, so season is not an exact function of month and the determinism check does not fold it. Without an outcome, the month charts also push five Bike Sharing insights down (MRR 0.287 to 0.285 over all 48; [results](../evaluation/cyclical_fields_results.md)).

---

## 10. Next (Phase 4)

1. ✅ **A CLI and a notebook API.** Done: `visift analyze data.csv --target y --html report.html` and `visift.recommend(df, target="y")`, with `.figure()` and `.code()` per chart; CI builds the wheel and runs it from a fresh install. Publishing to PyPI is still open.
2. **More chart families** where the benchmark misses point: stacked rate bars are still open. ✅ The correlation overview is in ([#24](https://github.com/josh-hu1/Visift/pull/24)). ✅ Binned-rate bars for U-shaped effects are in ([#21](https://github.com/josh-hu1/Visift/pull/21)). Pre-registered, they failed their noise criterion on the old rate-bar scorer (up to 2.0% of noise charts scored "Moderate") and passed all four criteria on fresh seeds with the chance-corrected one; see the [measurement](../evaluation/binned_rate_on_chance_correction.md). ✅ Categorical × categorical heatmaps are in. They were pre-registered, passed four of five criteria and failed the real-world gate by one insight (with an outcome, R@5 70% → 65% on Penguins); the owner accepted that result. See the [pre-registration](../evaluation/heatmap_preregistration.md#results).
3. ✅ **A grounded summary.** Done as Key findings: up to five sentences built only from the computed evidence with fixed templates, so the core stays deterministic (report, CLI, app sidebar, `recs.summary`). A generated narrative on top of it is still open, and would have to stay clearly labeled and off by default.
4. **Learning to rank:** once there are enough votes, fit a light model over the existing score components and compare it with the hand-calibrated scorer on the real-world benchmark. It has to beat the hand-calibrated scorer to replace it.
