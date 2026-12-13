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
To be added after the runs.
