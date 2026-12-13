# Benchmark history

Earlier README benchmark sections, kept as they were published. Newer sections go on top. Each records what was measured at the time; links are relative to the repository root.

## Before cyclical calendar fields (README at d039da0, with row-number columns left out)

Measured on the full Bank file before whole-number month and day columns (Bike Sharing `mnth`, Bank `day`, NYC Weather `month` and `day`) became ordered groups; until then they had no charts. The original and confirmation suites and the baseline changed; their result files are in [`evaluation/results/history/before_cyclical_fields/`](../evaluation/results/history/before_cyclical_fields/). The held-out suite and the archived engines did not change.

All 12 datasets, 48 relationship insights (R@3 / R@5 / R@10, MRR):

| System | No outcome, as listed | No outcome, two-column only | Outcome, as listed | Outcome, two-column only |
|---|---|---|---|---|
| Baseline | 23 / 27 / 48%, 0.212 | 23 / 27 / 48%, 0.212 | 42 / 54 / 71%, 0.343 | 42 / 54 / 71%, 0.343 |
| Visift before Phase 2 | 10 / 23 / 38%, 0.157 | 15 / 29 / 46%, 0.186 | (no target mode) | (no target mode) |
| Visift before unscored distributions | 19 / 38 / 56%, 0.232 | 23 / 46 / 67%, 0.282 | 48 / 62 / 88%, 0.404 | 48 / 62 / 90%, 0.405 |
| Visift before row-number columns | 23 / 46 / 67%, 0.282 | 23 / 46 / 67%, 0.282 | 48 / 62 / 90%, 0.405 | 48 / 62 / 90%, 0.405 |
| **Visift now** | **25 / 46 / 67%, 0.287** | 25 / 46 / 67%, 0.287 | **48 / 62 / 90%, 0.408** | 48 / 62 / 90%, 0.408 |

Capacity-adjusted recall for the same runs (as listed; CR@3 / CR@5; at most 35 of the 48 insights fit in a top 3 and 47 in a top 5):

| System | No outcome | Outcome |
|---|---|---|
| Baseline | 31 / 28% | 57 / 55% |
| Visift before Phase 2 | 14 / 23% | (no target mode) |
| Visift before unscored distributions | 26 / 38% | 66 / 64% |
| Visift before row-number columns | 31 / 47% | 66 / 64% |
| **Visift now** | **34 / 47%** | **66 / 64%** |

CR@10 equals R@10 here, because no dataset has more than 10 expected insights.

How to read it:

- **Ranking gain from unscored distributions.** The scorer did not change: in the two-column view, "before unscored distributions" and "before row-number columns" match on every insight, in both modes and all three suites. The whole gain comes from taking single-column charts out of the ranked list. Without an outcome, R@10 rises from 56% to 67% and MRR from 0.232 to 0.282. With an outcome the gain is small (88% to 90%), because there target mode already put the outcome's relationships first.
- **Candidate gain from leaving row numbers out.** No score changed; the four `rownames` columns simply stopped being charted. Without an outcome, NYC temperature over time moves from 4th to 2nd, lifting R@3 from 23% to 25% and CR@3 from 31% to 34%. With an outcome, R@3 and R@10 are unchanged and MRR rises from 0.405 to 0.408.
- **Scorer gain over the baseline.** On two-column charts only, Visift beats plain effect size by 19 points of R@10 without an outcome (67% vs 48%) and by 19 points with one (90% vs 71%). The baseline lists single-column charts last, so its two views are the same.
- **Scorer gain over Phase 1.** On two-column charts only, R@10 is 46% before Phase 2 and 67% now without an outcome. The listed view (38%) also includes the cost of the histograms it ranked in between.
- **Where the baseline holds up.** Without an outcome it has the higher MRR on Palmer Penguins (0.415 vs 0.394), where the insights are strong, simple correlations. On US Economics it has the higher MRR in both modes (0.215 vs 0.151 without an outcome, 0.204 vs 0.154 with one), because Visift ranks personal consumption against the other trending series ahead of the expected charts. With an outcome it is ahead on Titanic (0.424 vs 0.400). At R@3 with an outcome, Visift leads by only 6 points (48% vs 42%).

By suite (as listed; R@3 / R@5 / R@10, MRR):

| Suite (insights) | Baseline, no outcome | Visift now, no outcome | Baseline, outcome | Visift now, outcome |
|---|---|---|---|---|
| Original: Penguins, Bike Sharing, Titanic, Bank (19) | 21 / 26 / 47%, 0.199 | 21 / 42 / 68%, 0.248 | 42 / 53 / 79%, 0.369 | 53 / 68 / 100%, 0.425 |
| Held-out: Tips, Diamonds, Auto MPG, Pima (15) | 20 / 27 / 53%, 0.186 | 27 / 53 / 67%, 0.339 | 40 / 67 / 80%, 0.358 | 53 / 73 / 93%, 0.446 |
| Confirmation: Cars93, Economics, Trees, NYC Weather (14) | 29 / 29 / 43%, 0.258 | 29 / 43 / 64%, 0.283 | 43 / 43 / 50%, 0.293 | 36 / 43 / 71%, 0.345 |

On the confirmation suite with an outcome, the baseline is ahead at R@3 (43% vs 36%). Per-dataset numbers for every system and both views are in [`real_world_comparison.csv`](../evaluation/results/real_world_comparison.csv), [`real_world_holdout_comparison.csv`](../evaluation/results/real_world_holdout_comparison.csv) and [`real_world_confirmation_comparison.csv`](../evaluation/results/real_world_confirmation_comparison.csv). The per-insight ranks are under [`evaluation/results/`](../evaluation/results/).

## Before row-number columns (README at 4d6508f, with capacity-adjusted recall)

Measured on the full Bank file before a row number written out as a column was left out of the charts. Only the confirmation suite and the baseline changed; the confirmation result files are in [`evaluation/results/history/before_row_numbers/`](../evaluation/results/history/before_row_numbers/). The other systems' rows are the same as in the current README.

All 12 datasets, 48 relationship insights (R@3 / R@5 / R@10, MRR):

| System | No outcome, as listed | No outcome, two-column only | Outcome, as listed | Outcome, two-column only |
|---|---|---|---|---|
| Baseline | 19 / 27 / 44%, 0.169 | 19 / 27 / 44%, 0.169 | 42 / 54 / 69%, 0.324 | 42 / 54 / 69%, 0.324 |
| Visift before Phase 2 | 10 / 23 / 38%, 0.157 | 15 / 29 / 46%, 0.186 | (no target mode) | (no target mode) |
| Visift before unscored distributions | 19 / 38 / 56%, 0.232 | 23 / 46 / 67%, 0.282 | 48 / 62 / 88%, 0.404 | 48 / 62 / 90%, 0.405 |
| **Visift now** | **23 / 46 / 67%, 0.282** | 23 / 46 / 67%, 0.282 | **48 / 62 / 90%, 0.405** | 48 / 62 / 90%, 0.405 |

Capacity-adjusted recall for the same runs (as listed; CR@3 / CR@5; at most 35 of the 48 insights fit in a top 3 and 47 in a top 5):

| System | No outcome | Outcome |
|---|---|---|
| Baseline | 26 / 28% | 57 / 55% |
| Visift before Phase 2 | 14 / 23% | (no target mode) |
| Visift before unscored distributions | 26 / 38% | 66 / 64% |
| **Visift now** | **31 / 47%** | **66 / 64%** |

CR@10 equals R@10 here, because no dataset has more than 10 expected insights.

How to read it:

- **Ranking gain from unscored distributions.** The scorer did not change: in the two-column view, "before unscored distributions" and "now" match on every insight, in both modes and all three suites. The whole gain comes from taking single-column charts out of the ranked list. Without an outcome, R@10 rises from 56% to 67% and MRR from 0.232 to 0.282. With an outcome the gain is small (88% to 90%), because there target mode already put the outcome's relationships first.
- **Scorer gain over the baseline.** On two-column charts only, Visift beats plain effect size by 23 points of R@10 without an outcome (67% vs 44%) and by 21 points with one (90% vs 69%). The baseline lists single-column charts last, so its two views are the same.
- **Scorer gain over Phase 1.** On two-column charts only, R@10 is 46% before Phase 2 and 67% now without an outcome. The listed view (38%) also includes the cost of the histograms it ranked in between.
- **Where the baseline holds up.** Without an outcome it has the higher MRR on Palmer Penguins (0.415 vs 0.394), where the insights are strong, simple correlations. With an outcome it is ahead on Titanic (0.424 vs 0.400) and level on NYC Weather. At R@3 with an outcome, Visift leads by only 6 points (48% vs 42%).

By suite (as listed; R@3 / R@5 / R@10, MRR):

| Suite (insights) | Baseline, no outcome | Visift now, no outcome | Baseline, outcome | Visift now, outcome |
|---|---|---|---|---|
| Original: Penguins, Bike Sharing, Titanic, Bank (19) | 21 / 26 / 47%, 0.199 | 21 / 42 / 68%, 0.248 | 42 / 53 / 79%, 0.369 | 53 / 68 / 100%, 0.425 |
| Held-out: Tips, Diamonds, Auto MPG, Pima (15) | 20 / 27 / 53%, 0.186 | 27 / 53 / 67%, 0.339 | 40 / 67 / 80%, 0.358 | 53 / 73 / 93%, 0.446 |
| Confirmation: Cars93, Economics, Trees, NYC Weather (14) | 14 / 29 / 29%, 0.111 | 21 / 43 / 64%, 0.265 | 43 / 43 / 43%, 0.226 | 36 / 43 / 71%, 0.333 |

## Before unscored distributions (README at 864e15d)

Measured on the full Bank file, over all insights (single-column ones ranked among the relationships), with the matcher that did not yet count a folded twin's alternative view. Result files: [`evaluation/results/history/before_unscored_distributions/`](../evaluation/results/history/before_unscored_distributions/).

Four public datasets, each with **expected insights written down before running Visift on it** (pre-registered in [`expectations.py`](../evaluation/real_world/expectations.py); the rule is never to add an expectation because Visift ranked it highly). A recommendation counts if it shows the expected variables with an acceptable chart type. The insights and the outcome column for each dataset were chosen by the same person who built Visift, and there are only 20 of them, so treat these numbers as a small, honest sample rather than a definitive score.

Three rankers see exactly the same candidate charts:

- **Baseline**: sorts charts by one standard effect size (|Spearman ρ|, correlation ratio η, or Cramér's V; single-variable charts last), with no significance tests, calibration, redundancy handling or diversity ([definition](../evaluation/real_world/baseline.py), committed before it was run). In target mode it lists the charts involving the outcome first (like an analyst sorting by correlation with it), then the rest, mirroring how Visift's target mode is scored. That target-mode rule was amended after the first results: the pre-registered version kept only the outcome's charts, which made 3 of the 20 insights unreachable for the baseline; the fix can only raise its numbers.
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

Reproduce every number with one command, which also writes [`real_world_comparison.csv`](../evaluation/results/real_world_comparison.csv) and the per-insight ranks under [`evaluation/results/`](../evaluation/results/):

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

Every scoring change so far was checked on the four datasets above, so they are no longer a clean test. Four more public datasets (Restaurant Tips, Diamonds, Auto MPG, Pima Diabetes) with 20 more expected insights, taken from published analyses of each, were [pre-registered](../evaluation/real_world/holdout_preregistration.md) and pushed before Visift was run on them, along with what would count as the original numbers holding up. [Results](../evaluation/real_world/holdout_results.md):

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

