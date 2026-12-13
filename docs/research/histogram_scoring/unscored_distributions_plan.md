# Plan: unscored distributions in column order

Status: plan only, no implementation. Two-column scoring is unchanged.

## What changes

### Ranking (engine)
- `analyze()` returns two-column charts only in `recommendations` /
  `drivers` / `others`. Scores and relative order are unchanged (the
  distributions-section branch verified this mechanically: 28 analyses
  identical).
- New `distributions`: one chart per column (histogram for numeric, count
  bar for category), in the dataset's original column order, with no score,
  band or breakdown.
- Histogram and count-bar scores leave the pipeline. The scorer modules can
  stay for one release (tests and history) or go; the histogram scorer's GMM
  is the main cost per numeric column, so dropping it should speed analysis
  (not measured).
- Folding: single-column charts no longer compete for slots, so folding
  twins' histograms is no longer needed to protect the ranking. Option A:
  keep folding (twins stay as alternative views, as now). Option B: list
  every column. B would show Diamonds' `y` histogram (with its impossible
  zeros) directly, which is the original Diamonds problem. Decision below.
- Dataset notes, paradoxes, aliases for two-column charts: unchanged.

### Explanations
- Histogram takeaways come from the failed signals and are wrong on
  development data: NYC `hour` and the row index read "looks like a mix of
  two groups (moderate evidence)"; `precip` (93% zeros) reads "fairly
  ordinary"; `visib` (84% at its ceiling of 10) reads "right-skewed".
- Proposed: plain facts with no strength words, for example range, median,
  middle 50%, missing share, and the most common value with its share when
  it is at least a stated share of rows ("93% of rows are 0"). Skew is said
  as context ("most values are below the mean"), never as a finding.
- Count-bar takeaways are already factual ("Holiday 0 is the most common
  (97% of rows)"); keep them.
- Score breakdown and formula: not shown for distributions.

### Count bars
- The audit found the same objective problem: imbalance against equal
  frequencies (a 90/10 yes/no split scores about 80, a 50/50 split 34).
  Proposed: treat them exactly like histograms (unscored, column order).
- Two-column bars (mean, binned rate, outcome rate) are unaffected.

### UI (app)
- Recommendations tab: ranked relationships (drivers first with an
  outcome), then a Distributions section in column order.
- Sidebar: minimum score and "Maximum recommendations" apply to
  relationships only; chart-type filter can still hide histograms / count
  bars.
- Distribution cards: title, takeaway, chart, pin and feedback; no score
  badge, band or breakdown. Board and report must accept a card without a
  score.
- Folded-twin picker (PR 61) stays if folding stays; drop the score from its
  labels.
- Key findings: "The strongest pattern" names the top relationship (it can
  currently name a histogram).
- "How it works" tab: replace the histogram-scoring description.

### API, CLI, HTML report
- `recs` holds relationships; `recs.distributions` holds every column's
  distribution in column order (`top` applies to relationships only).
- Distribution items need a type without score/band/breakdown, or the
  existing `Recommendation` with `score=None` (decision below).
- CLI: a "Distributions" table without score/band columns; JSON key
  `distributions` without scores. HTML report: a Distributions section after
  the recommendations.
- Breaking change (pre-1.0): code that read histograms from `recs` must use
  `recs.distributions`. CHANGELOG entry.

### Evaluation and tests
- Real-world harness: relationship insights ranked in `recommendations`;
  distribution insights (1 original, 5 held-out, 2 confirmation) reported as
  listed / not listed (a rank in column order means nothing). The matcher
  should also count a folded alternative, which caused the Cars93 Price miss.
- Synthetic benchmark: the three single-column scenarios (skewed,
  outlier, category imbalance) leave the ranking benchmark or become
  "listed" checks; histogram rows leave the null false-positive rate.
- Histogram, categorical-count and cross-chart calibration suites: marked
  historical, no longer run as gates.
- Tests: reuse the branch's split, API, CLI, report and app tests; add
  column order, no score fields, relationship order unchanged, takeaways
  factual (a uniform column never says "two groups"); update histogram
  takeaway tests.
- Committed real-world results need a full-Bank run on the Mac.

### Documentation
- README: chart list, "How scoring works / Histograms", benchmark numbers
  and the note about outcome histograms ranking low.
- docs/design.md section 9: the audit, the failed B and R tests, and this
  decision.
- CHANGELOG: behaviour change and API change.

## Reuse from claude/distributions-section (84dc4ae, kept untouched)
Port onto a new branch from main rather than reviving it:
- pipeline split and `distributions` key; `recs.distributions` plumbing;
  CLI section and JSON key; `html_report(distributions=...)` with the
  shared card helper; the app section and its unique widget keys;
  harness lookup by list (`ranked_in`) and the synthetic own-list lookup;
  updated equivalence tests (paradox, redundancy) and the new API, CLI and
  app tests; the confirmation-suite downloader and the criterion-4 state
  dump script.
- Change: order (score -> column order), cards without scores, the app
  caption, distribution metrics (listed, not ranked).

## Lessons from the failed pre-registration
1. Gate only what the change controls. Criterion 3 failed on the
   histogram scorer's quality (precip scored 35), which a presentation
   change could not fix.
2. Fix the harness blind spot first: folded alternatives count as misses.
3. Confirmation sets get used up: Cars93, economics, trees and NYC weather
   are now development evidence. A confirmatory claim needs new data.
4. The measurable gain was real but modest (relationship R@10 +1 of 14).
   The case for this change is honesty about distributions, not a metric.
5. Paired runs here used the 5,000-row Bank file; committed numbers need
   the full file.

## Unresolved product decisions
1. Where distributions live: after relationships on the Recommendations
   tab (proposed), or on the Dataset tab as a per-column overview.
2. How many to show: all columns in a compact grid, or the first N with
   "show all" (wide tables can have dozens).
3. Count bars unscored too (proposed: yes).
4. With an outcome, show the outcome's own distribution first (the one
   exception to column order), or keep strict order.
5. Takeaways: plain facts (proposed), or drop takeaways for distributions.
6. Folding: keep twins as alternative views, or list every column (which
   would show Diamonds' `y` directly).
7. API: a new `Distribution` type (proposed) or `Recommendation` with
   `score=None`.
8. Validation: pre-register as a presentation change with no-regression
   gates on development data only, or also require new unseen datasets.
