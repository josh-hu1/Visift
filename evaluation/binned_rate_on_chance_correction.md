# Binned-rate bars (#21) on the chance-corrected rate scorer (#37)

Written and committed **before** running anything on this combination.

## Why

Binned-rate bars (#21) failed their pre-registered noise criterion: pure
noise scored ≥ 50 in up to 2.0% of charts at n ≤ 300 (limit 1%). #36 then
showed that the same tail comes from the shared binary-rate scorer, not from
the binning, and #37 changed that scorer (each group's deviation from the
overall rate is shrunk by the bias-corrected V factor, and the significance
ramp is applied directly). Both are drafts waiting for the owner. This
measures what the two give together, so that decision can be made with the
combined numbers in hand.

## What is fixed

- **The rule is #21's, unchanged:** `evaluation/binned_rate_preregistration.md`
  (candidates, quintile bins, scoring through the binary-rate path, ranking).
- **The scorer is #37's, unchanged:** `src/visift/scoring/binary_rate.py` as
  on `claude/rate-bar-chance-correction`.
- **The criteria are #21's four, unchanged,** with the same thresholds:
  1. Pure noise (base rates 10%, 30%, 50%; n = 100, 300, 1,000, 5,000;
     500 seeds per cell) scores ≥ 50 in at most 1% of each cell, never ≥ 65.
  2. Power on planted U-shaped and linear effects, reported, not gated.
  3. Real-world benchmark: target-mode R@10 and MRR must not fall against
     main.
  4. Hardened synthetic benchmark keeps its top-1/3/5 retrieval and a 0%
     null ≥ 50 rate.

## Seeds

- **Fresh seeds are the verdict:** `np.random.default_rng([seed, 2032])`
  for the noise grid and `[seed, 2033]` for power. Tags 2029 to 2031 were
  used by #36 and #37; these have not been used before.
- **#21's original seeds** (`default_rng(seed)` and `10_000 + seed`) are run
  too, as a like-for-like comparison with #21's table. They are not the
  verdict, since #21's failure was seen on them.

## Disclosure

- Nothing is tuned. If a criterion fails, it is reported as failed.
- Criterion 3 needs the full Bank Marketing file, which lives only on the
  owner's Mac. Here the Bank row uses the bundled 1,000-row sample in its
  place, so its numbers are a proxy and are labeled as such. The other three
  datasets are the real files.
- This is a measurement, not a pull request. The decisions on #21 and #37
  stay with the owner.
