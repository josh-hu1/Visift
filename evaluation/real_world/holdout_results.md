# Held-out real-world set: results

Run on 7 December 2026, after the [pre-registration](holdout_preregistration.md)
was committed and pushed (commit `2dd6360`). Engine: `main` at `999d535`, with
no change to `src/visift`. No expectation, harness setting or engine setting
was changed after the run.

Reproduce:

```bash
python -m evaluation.real_world.download_holdout
python -m evaluation.real_world.benchmark --suite holdout --ranker all
```

## Headline (all 20 held-out insights)

| | Baseline | Visift before Phase 2 | Visift now |
|---|---:|---:|---:|
| No outcome: R@3 / R@5 / R@10 | 15% / 20% / 40% | 10% / 20% / 35% | 20% / 35% / 60% |
| No outcome: MRR | 0.145 | 0.146 | **0.254** |
| Outcome selected: R@3 / R@5 / R@10 | 30% / 50% / 60% | 10% / 20% / 35%\* | 40% / 55% / 80% |
| Outcome selected: MRR | 0.274 | 0.146\* | **0.349** |

\* Before Phase 2 there was no target mode, so its plain ranking is shown in
both rows.

Per dataset (R@3 / R@5 / R@10, MRR):

| Dataset (outcome) | Baseline | Visift before Phase 2 | Visift now |
|---|---|---|---|
| Restaurant Tips, no outcome | 50 / 50 / 50%, 0.383 | 25 / 50 / 75%, 0.212 | 50 / 75 / 100%, 0.408 |
| Restaurant Tips (tip) | 25 / 25 / 25%, 0.281 | 25 / 50 / 75%, 0.212\* | 25 / 25 / 75%, 0.329 |
| Diamonds, no outcome | 0 / 0 / 17%, 0.038 | 0 / 0 / 17%, 0.056 | 17 / 17 / 33%, 0.226 |
| Diamonds (price) | 17 / 33 / 50%, 0.142 | 0 / 0 / 17%, 0.056\* | 33 / 50 / 67%, 0.289 |
| Auto MPG, no outcome | 0 / 17 / 50%, 0.095 | 0 / 17 / 33%, 0.101 | 0 / 17 / 33%, 0.101 |
| Auto MPG (mpg) | 33 / 67 / 83%, 0.326 | 0 / 17 / 33%, 0.101\* | 33 / 67 / 83%, 0.331 |
| Pima Diabetes, no outcome | 25 / 25 / 50%, 0.142 | 25 / 25 / 25%, 0.284 | 25 / 50 / 100%, 0.372 |
| Pima Diabetes (Outcome) | 50 / 75 / 75%, 0.388 | 25 / 25 / 25%, 0.284\* | 75 / 75 / 100%, 0.486 |

Semantic types: 35 of 35 columns matched their pre-registered types.

Full per-insight ranks are in `evaluation/results/real_world_holdout_*/expected_insight_ranks.csv`,
and the table above is in
[`real_world_holdout_comparison.csv`](../results/real_world_holdout_comparison.csv).

## Hypotheses

| | Hypothesis | Result | Evidence |
|---|---|---|---|
| H1 | Visift beats the baseline without a target | **Supported** | MRR 0.254 vs 0.145; Visift ranks 13 insights higher, 6 lower, 1 tied |
| H2 | Visift beats the baseline with a target | **Supported** | MRR 0.349 vs 0.274; 13 higher, 2 lower, 5 tied |
| H3 | The Phase 2 changes help on new data | **Supported** | No-target MRR 0.254 vs 0.146 before Phase 2 |
| H4 | Naming the outcome helps | **Supported** | MRR 0.349 with the outcome vs 0.254 without |

One caveat on H1 and H2: the baseline leaves heatmaps out by its definition
(see [`heatmap_preregistration.md`](../heatmap_preregistration.md)), so one
held-out insight, Tips' day × meal heatmap, is out of its reach. Without that
insight Visift still leads: MRR 0.215 vs 0.153 with 12 higher and 6 lower
without an outcome, and 0.360 vs 0.289 with 12 higher and 2 lower with one.
This is reported for context; the pre-registered judgement uses all 20.

## Do the original numbers hold up?

| | Original suite | Held-out | Gap | Pre-registered limit | Holds? |
|---|---:|---:|---:|---:|---|
| No outcome, R@10 | 55% | 60% | +5 | ≥ −15 | Yes |
| No outcome, MRR | 0.211 | 0.254 | +0.043 | ≥ −0.10 | Yes |
| Outcome selected, R@10 | 100% | 80% | **−20** | ≥ −15 | **No** |
| Outcome selected, MRR | 0.409 | 0.349 | −0.060 | ≥ −0.10 | Yes |

**With an outcome selected, the original suite overstates Visift's top-10
recall by 20 points**: 100% there, 80% on new data, which fails the
pre-registered limit of 15. MRR is within its limit. Without an outcome the
original numbers hold, and the held-out scores are slightly higher. That rise
is small (one insight at R@10), so it is not the "well above" sign of authoring
bias the pre-registration named, but it is consistent with some.

Visift's lead over the baseline is larger on the held-out data without an
outcome (MRR +0.109, against +0.021 on the original suite) and similar with one
(+0.075, against +0.057).

## The four insights Visift misses in its top 10 with an outcome

- **Diamonds, the impossible widths (`width_unusual_values`): not ranked at
  all.** Visift treats `y` as the same variable as `carat` because their ranks
  agree almost perfectly (Spearman 1.00), so it drops `y`'s charts. Spearman
  works on ranks, so the zeros and the 32 mm and 59 mm widths do not break the
  match. Folding near-duplicate columns together hides a data-quality problem
  that lives in only one of them. Visift before Phase 2, which had no such
  folding, ranked it 15th.
- **The outcome's own distribution ranks low: tips 14th, mpg 28th.** Target
  mode puts charts that pair the outcome with another column first, and a
  histogram of the outcome alone is not one of them. Both histograms also rank
  outside the top 10 without an outcome (tips 10th, mpg 28th).
- **Diamonds, carat by cut, ranks 20th.** It does not involve price, so target
  mode moves it down, as designed. It is the chart that explains the
  cut-price paradox, which is the case for showing it next to price by cut.

Other patterns worth knowing:

- **Weak outcome charts come before strong other charts.** In Tips with
  `tip` selected, mean tip by day, by meal and by sex and the tip rate by
  smoking section (scores 34 to 36) rank 3rd to 6th, and the day × meal
  heatmap (score 96, first without an outcome) drops to 7th. This is the known failure mode in
  [design.md §9](../../docs/design.md#9-known-failure-modes), seen again on new
  data.
- **Related engine measurements crowd the top without an outcome.** In Auto
  MPG, displacement, horsepower, weight and cylinders all correlate strongly
  (but below the threshold for folding them together). Scatters between them
  take 5 of the top 10 places and other charts of displacement take 3 more,
  leaving room for only 2 expected insights (4th and 7th). The baseline does
  better here at R@10 (50% vs 33%).
- **Where Visift's extra checks pay off:** price vs carat ranks 1st (baseline
  8th, after six scatters of carat, x, y and z against each other, which
  Visift folds into one variable), and Pima's zero insulin
  values rank 1st without an outcome (baseline 49th).

## What this changes

Nothing in the engine, by the pre-registration's rules. The misses above are
candidates for future work; any change aimed at them would be in-sample for
this set and would need new held-out data to be checked out of sample.
