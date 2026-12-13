# Discovery pilot 2: results

Scored on 2026-12-13 with the frozen `score_pilot2.py` (commit cffe39b) against the gates in
`pilot2_freeze.md`. Nothing was relabelled, re-run or tuned after the raters finished. Raw outputs:
`pilot2_results/` (both label files, both suspected-decoy files, both prompts as sent, `score.json`).

**Decision under the pre-registered rule: revise.** 10 of 13 gates are met. P3, K1 and K2 fail. No stop
condition is triggered.

## Raters

Two fresh Claude Opus 5.5 subagents, run side by side at about 21:22 UTC, each given only its own
folder (`packet.md` plus 67 PNGs). The packet each read matches the frozen hash. Both wrote 63 rows; no
item is unlabelled. Same-model raters: every agreement figure below measures one model's consistency
with itself, not inter-rater reliability between people.

## Gates

| Gate | Result | Threshold | Met |
|---|---|---|---|
| C1 null decoys | A 4/4, B 4/4 | 4 of 4 | yes |
| C2 shared-trend decoys | A 3/4, B 4/4 | at least 3 of 4 | yes |
| C3 answer key | A 8/8, B 8/8 | at least 7 of 8 | yes |
| C4 shared-trend rule | A 12/15, B 12/15 | at least 12 of 15 | yes |
| C5 nonzero decoys named | A 2/6, B 2/6 | at most 3 of 6 | yes |
| A1 validity kappa (real vs rest) | 0.955 (95% CI 0.84 to 1.00) | at least 0.60, lower bound at least 0.30 | yes |
| A2 novelty weighted kappa | 0.883 (n = 48, CI 0.72 to 1.00) | at least 0.50 | yes |
| A3 usefulness weighted kappa | 0.816 (CI 0.70 to 0.91) | at least 0.40 | yes |
| P1 chance decoys not real (final) | 2/2 | 2 of 2 | yes |
| P2 shared-trend decoys (final) | 4/4 | 4 of 4 | yes |
| P3 missing-code checks vs raters | raters called nothing a code artifact; H2b flagged 2 items; 0% each way | at least 80% each way | **no** |
| K1 information gaps (both raters) | 3 items | 0 | **no** |
| K2 readability (either rater) | 3 items | 0 | **no** |

Also reported: kappa on all four validity labels 0.916; Gwet's AC1 (real vs rest) 0.975; unsure rate
A 33%, B 29%.

## Against the predictions written before rating

- P1 and P2 met, as the build had already shown. They say nothing about the raters.
- P3 failed, as predicted: H2b flags Diamonds x vs y and x vs z (8 and 20 paired zero rows out of 53,940),
  and both raters called both "real relationship, novelty 1". The raters are right; the rule is too broad.
- C2 held (A 3/4). The one miss is the predicted kind: rater A called a shared-trend decoy "no visible
  relationship" because its raw panel could not be read (see K2).
- C3 held at 8/8 for both, including Diamonds cut vs price (both: real, novelty 3).
- C5 held, but the detail matters: both raters named **both chance decoys** (2 of 2), from domain
  knowledge (highway MPG should fall steeply with weight; revs per mile should rise with MPG). They named
  none of the four shared-trend decoys. Both also named the Cars93 null decoy (Origin vs Weight). The
  chance decoys are therefore distinguishable, which the gate's 6-item pooling hides.
- A1 was very high, as expected for two copies of one model. It is weak evidence.

## Failures in detail

- **P3.** H2b has no share threshold, so 8 coded rows in 53,940 make a strong physical relationship an
  "artifact". Both raters disagree with the pipeline here.
- **K1** (both raters): Rev.per.mile had no column description (a dictionary gap; it is used only by a
  chance decoy). The two Cars93 Manufacturer charts pool 20 makes into "other" without listing them.
  Either rater alone also flagged: temp vs wind_dir (how calm-wind 0 is handled) and hour vs time_hour
  (hour is local time, time_hour is UTC).
- **K2**: hexbin layers drawn on symmetric-log axes are misplaced (the hexagons are binned in linear
  space, then drawn on a log axis), which broke precip vs visibility and humidity vs wind speed. NYC wind
  speed has a value near 1,000 mph; one row that the sentinel screen's 1% rule cannot catch stretches the
  axis. Hour vs time_hour renders as a solid block.

## Disagreements (2 of 63)

| Item | A | B | Pipeline |
|---|---|---|---|
| NYC temp vs wind_dir (pool) | shared trend only: "detrending a circular direction is dubious" | real: warm hours come with southerly winds | not supported |
| NYC humidity vs wind speed (shared-trend decoy) | no visible relationship: raw panel unreadable | shared trend only | shared trend only |

C4 misses shared by both raters: NYC humidity vs temperature (raw rho 0.097, below the floor; detrended
0.18 passes, so the pipeline says real; both raters said no visible relationship) and NYC temp vs wind
gust (detrended -0.14 passes; both said shared trend only). Under the draft C4 set that S1 replaced
(14 items, without the first of these), both raters would score 12 of 14, so S1 did not change the outcome.

## Rubric ambiguities the raters raised

- No visual cut-off for when a weak detrended relationship still counts as visible.
- Whether "shared trend only" applies when the raw relationship is itself barely visible.
- Whether visible missing codes (x = 0, calm wind 0) make an item an artifact when the pattern does not
  depend on them.
- Derived columns (hour from time_hour; humidity from temperature and dew point): artifact "other" or
  real with novelty 1.
- Circular variables (wind direction) under Spearman rho and detrending.
- Category axes in alphabetical rather than quality order (Diamonds cut, clarity).
- Duplicate pairs (the same pair as box and bar) and how they bear on usefulness; whether "top 5" means
  per dataset.

## Descriptive, AI-rated only (D5)

Share of each system's pool items (top-5 charts outside the answer key) with final label "real", and
real with both raters at novelty 2+ or usefulness 2+:

| List | Items | Valid | Novel-valid | Useful-valid |
|---|---|---|---|---|
| Visift, no target | 14 | 0.79 | 0.50 | 0.50 |
| Visift, target | 10 | 0.70 | 0.70 | 0.50 |
| Baseline, no target | 19 | 0.89 | 0.37 | 0.21 |
| Baseline, target | 11 | 0.64 | 0.45 | 0.18 |

Small, AI-rated and from one same-model pair; not a result about either system.

## Notes

- The frozen script counts any item code that appears in a suspected-decoy file. Rater A's file mentions
  answer-key item UA41 inside a reason. It is not a decoy, so no gate changed.
- The 14 "not supported" final labels come from the pipeline's replication rule, including two NYC
  answer-key and pool time lines (temperature and dew point against time) that both raters call real.
  This is outside the gates but belongs in version 3's review.

## What version 3 would need (not started)

Give H2b the same 1% share threshold as H2; describe every column a decoy uses; list pooled "other"
levels; bin hexbins in the transformed space; screen single extreme values; drop hour-vs-timestamp
charts or mark them derived; order ordinal categories; add rubric cut-offs for weak detrended links and
for derived columns; choose chance decoys from pairs with no known strong relationship, and gate C5
per decoy type. Version 3 would be tested on the kept-back items, with a rater from another model family.
