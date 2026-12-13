# Pre-registration: unscored distributions in column order

Development only. Written and committed before the change is implemented.
Josh accepted this fallback after two scoring attempts failed (see
"Background"). This is a presentation change: every gate below is a
regression gate on development data; no gain is claimed.

## Background
- **Separate distributions section, scored** (branch
  `claude/distributions-section`, kept): failed its criterion 3 because the
  histogram scorer ranked NYC precipitation 11th of 12.
- **Histogram scoring audit** (development): main's histogram scorer flags
  58% of plain synthetic shapes (normal, uniform, lognormal...) as Moderate
  or better and misses heaping and 92% zeros; on the 83 development
  histograms 38 of 59 plain or skew-only charts reach Moderate.
- **Approach B** (structure beyond a log-concave reference, on distinct
  values) and **approach R** (the same on the drawn bins) both failed their
  pre-written synthetic and visual-label checks. Their plans, prototypes,
  labels and results are kept under `docs/research/histogram_scoring/`.

## The change
1. Histograms (numeric columns) and count bars (category columns) are no
   longer scored or ranked. `analyze()` returns them in a new
   `distributions` list: exactly one per eligible column (the same
   eligibility as candidate generation), in the dataset's column order, not
   folded into near-duplicates, with no score.
2. `recommendations` / `drivers` / `others` hold the two-column charts, with
   their scores, alternatives and relative order unchanged.
3. Distribution takeaways are factual: range, median, mean, middle half,
   missing share and, when one value holds at least 10% of rows, that value
   and its share. No strength or evidence words. Count bars keep their
   existing factual takeaway.
4. The Python API returns `recs.distributions` as a list of a new
   `Distribution` type (no score, band or breakdown); `top` limits
   relationships only. CLI and HTML report gain a Distributions section.
5. The app shows Distributions after the relationships as a compact grid:
   the first six columns, then "Show all".
6. Evaluation: a single-column expected insight counts as **listed** when
   its column has a distribution; it is no longer ranked. The synthetic
   single-column scenarios become listed checks. Histogram and count-bar
   calibration suites stay as history and are not gates.

## Baseline for comparison
`main` (864e15d) plus two evaluation-only commits on this branch: the
confirmation suite ported as development data, and the folded-alternative
matcher fix (a folded twin's alternative view now counts as a match). The
matcher fix alone changes main's reported numbers; they are reported
separately. Paired runs in this container use the 5,000-row Bank file.

## Regression gates (all must pass)
1. **Ranking.** On all 12 development datasets (with and without each
   outcome) and the four bundled samples: every two-column chart's score
   and components, the dataset notes, the charts set aside, the two-column
   alternatives and the relative order of two-column recommendations are
   identical to the baseline.
2. **Distributions.** For the same analyses: exactly one distribution per
   eligible column, in column order, including folded twins; none carries a
   score.
3. **API.** On the four samples: `recommend()` returns only two-column
   charts; `recs.distributions` holds `Distribution` objects in column
   order regardless of `top`; `figure()`, `code()` and `to_dict()` work for
   every one, and `to_dict()` has no score; CLI JSON has a `distributions`
   key without scores; the HTML report has a Distributions section after
   the recommendations.
4. **UI.** The app renders all four samples without exceptions; with no
   outcome and with one, a Distributions section follows the
   relationships, shows six charts, and shows all after "Show all"; no
   distribution card shows a score.
5. **Explanations.** Every distribution takeaway on the 12 datasets and four
   samples avoids the words evidence, strong, moderate, noticeable, weak,
   mix of, groups, ordinary and skewed; its median, minimum and maximum
   match the data; NYC precipitation states that 93% of rows are 0 and
   visibility that 84% are 10.
6. **Benchmarks.** Real-world (original, held-out, confirmation; both
   modes): no relationship insight ranks lower than the baseline, and every
   distribution insight is listed. Synthetic: every relationship scenario
   keeps top-1 at 100%, the null rate of charts scoring >= 50 stays 0%, and
   every single-column scenario is listed.
7. **Tests.** Targeted tests for each item above; the full suite, ruff and
   mypy pass; all six CI checks green.

**Reported, not gated:** median `analyze()` time over three runs for each of
the 12 datasets and four samples, baseline vs change, measured one after
the other in the same container; relationship R@3/5/10 and MRR before and
after; the matcher fix's own effect.

If a gate fails, no pull request is opened, the change is not adjusted to
pass on the same data, and the failure is reported.

## Results
Run on this branch against the baseline, one after the other in the same
container (5,000-row Bank sample). Every gate passed.

1. **Ranking: pass.** 28 analyses (12 datasets with and without their
   outcome, four samples): 0 differences in two-column scores and
   components, notes, charts set aside, two-column alternatives or the
   order of two-column recommendations.
2. **Distributions: pass.** In every analysis the distributions are exactly
   the columns that had a single-column candidate on the baseline, once
   each, in column order (Diamonds keeps `x`, `y` and `z`), with no score.
3. **API: pass.** `tests/test_distributions.py` (all four samples with
   `top=2`, `figure()`, `code()`, `to_dict()`, CLI JSON, report section).
4. **UI: pass.** `tests/test_web_app.py`: all four samples render; with and
   without an outcome, Distributions follows the relationships, shows six
   (Penguins), then all seven after "Show all"; no score on the cards.
5. **Explanations: pass.** 162 takeaways (101 histograms, 61 count bars):
   no listed judgement word; every median, minimum and maximum matches the
   data to its printed rounding. NYC: "0.0 is the most common value (93% of
   rows)" and "10.0 is the most common value (84% of rows)". The check
   script first matched the literal text "10 is"; the takeaway prints the
   column's one decimal ("10.0"), so the script was changed to accept
   either form. The value and share are the pre-registered ones.
   A formatting fix made before this run: a median of 0 next to a mean of
   0.0045 had printed as "0.0000"; each figure is now rounded on its own.
6. **Benchmarks: pass.** Real-world: 96 relationship insights over six
   suite/mode runs, none ranked lower, 32 ranked higher (single-column
   charts no longer take places above them); 16 distribution insights, all
   listed. Synthetic: top-1 stays 100% for all 16 relationship types (80
   datasets); null rate of charts scoring >= 50 stays 0% (mean null scores
   fall slightly because histograms no longer count); 15 of 15
   single-column scenarios listed. *Correction after merge:* the check
   script first read an older top-level `positive_scenarios.csv` (8 types)
   instead of the run's `hardened_v1_2b/` files; rechecked on the right
   files (16 types, 30 null datasets), the result is the same.
7. **Tests: pass** locally (full suite of 551 before the formatting fix,
   then the affected test files; ruff; mypy); CI on the pull request.

**Reported, not gated.**

Relationship-only R@3 / R@5 / R@10 / MRR, baseline -> change:

| Suite, mode | n | Baseline | Change |
|---|---:|---|---|
| Original, no outcome | 19 | .16 / .32 / .53 / .21 | .21 / .47 / .68 / .25 |
| Original, outcome | 19 | .53 / .68 / .95 / .42 | .53 / .68 / .95 / .42 |
| Held-out, no outcome | 15 | .20 / .40 / .60 / .25 | .27 / .53 / .67 / .34 |
| Held-out, outcome | 15 | .53 / .73 / .93 / .44 | .53 / .73 / .93 / .45 |
| Confirmation, no outcome | 14 | .21 / .43 / .57 / .25 | .21 / .43 / .64 / .27 |
| Confirmation, outcome | 14 | .36 / .43 / .64 / .33 | .36 / .43 / .71 / .33 |

Median `analyze()` time (three runs, no outcome), seconds, baseline ->
change: Penguins 0.49 -> 0.44, Bike 0.81 -> 0.62, Titanic 1.00 -> 0.73,
Bank (5,000 rows) 1.95 -> 1.16, Tips 0.37 -> 0.26, Diamonds 6.43 -> 5.25,
Auto MPG 0.89 -> 0.84, Pima 0.90 -> 0.69, Cars93 6.80 -> 6.73, Economics
1.23 -> 0.99, Trees 0.22 -> 0.21, NYC weather 4.13 -> 3.22; samples
Penguins 0.56 -> 0.42, Titanic 0.85 -> 0.79, Bike 0.73 -> 0.69, Bank 1.33
-> 1.25. Total 28.7 s -> 24.3 s (-15%). Single-column charts are no longer
scored; the baseline was timed earlier in the same session, so small
differences are within noise.

Matcher fix alone (main's engine, old vs fixed matcher, original and
held-out suites): one insight changes, Diamonds `width_unusual_values`,
from not found to rank 6 (no outcome) and rank 10 (outcome). It is a
distribution insight and is now listed.
