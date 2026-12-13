# Discovery pilot 2: addendum (disclosures)

Written 2026-12-13, after pilot 2 was scored. It adds disclosures only; `pilot2_freeze.md`,
`pilot2_results.md`, the labels and `score.json` are unchanged, and no pilot 2 result is recomputed.

## 1. Timing of the C4 correction (S1)

The freeze doc lists S1 but not what the builder knew when it was made.

| Time (UTC) | Event |
|---|---|
| 19:53 | Item set frozen. The builder sees every item's pipeline verdict, including the item S1 later adds. |
| about 21:15 | Packets rebuilt after the pre-rater text fixes. |
| about 21:17 | S1: the C4 set goes from 14 to 15 items, matching the frozen table. |
| 21:21:28 | Freeze committed (cffe39b), including S1. |
| about 21:22 | Both raters start. |
| 21:25:54 | Results committed (181b733). |

S1 added NYC humidity vs temperature: raw rho 0.097 (below the floor), detrended rho 0.18 (passes, so
the pipeline expects "real"). The draft script had dropped it by an effect-floor filter that the frozen
doc never specified. When S1 was made, the builder knew this item's verdict but no rater label existed.
Both raters later called it "no visible relationship". C4 passes either way: 12 of 15 with S1, 12 of 14
without.

## 2. Effect intervals shown to raters

- Time-ordered items (17) used an i.i.d. bootstrap (400 resamples). Pilot 1 used a block bootstrap for
  time-ordered data, and pilot 2 should have too. This deviation was not disclosed. Re-estimated with
  month-long blocks (31 days; 744 hours), 16 of the 17 intervals get 1.1 to 22 times wider (median 4.6);
  the 17th (hour against timestamp) is degenerate. Raters saw overconfident intervals. No gate reads them.
- The two withheld intervals (pre-rater fix F2) are the Cars93 Manufacturer items: 32 makes, the smallest
  with one car. Resampling duplicates rows within tiny groups and inflates epsilon-squared (bootstrap
  mean 0.486 against an estimate of 0.297). The other 15 epsilon-squared items show a bias of 0.016 or less.
- Scoring bootstraps (A1 to A3): no resample was skipped or degenerate (0 of 2,000 each). Those
  intervals stand.

## 3. A practice item that is also a reserved item

Practice item 4 (Auto MPG cylinders vs displacement, with a reference answer) is also one of the 28
items reserved for a later pilot. Pilot 3 excludes it from its primary analysis.

## 4. Suspected-decoy parsing

The scoring script counts any item code that appears anywhere in a suspected-decoy file. Rater A's file
names answer-key item UA41 inside a reason. It is not a decoy, so no gate changed.
