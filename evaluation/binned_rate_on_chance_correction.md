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

---

## Results (added after running; nothing above was changed)

Reproduce with `python -m evaluation.binned_rate_on_chance_correction`,
`python -m evaluation.benchmark` and the real-world benchmark. Raw grids are
in `evaluation/results/binned_rate_on_chance_correction_v1/`.

**Verdict: all four of #21's criteria pass with #37's scorer.**

### Criterion 1, false positives: passed

Share of pure-noise binned-rate charts scoring ≥ 50 (500 seeds per cell).
"#21 alone" is #21's own table, on its original seeds.

| Base rate, n | Fresh seeds | Original seeds | #21 alone |
|---|---:|---:|---:|
| 10%, 100 | 0.0% | 0.0% | 0.0% |
| 10%, 300 | 0.0% | 0.0% | 0.0% |
| 10%, 1,000 | 0.0% | 0.4% | 0.4% |
| 10%, 5,000 | 0.0% | 0.0% | 0.0% |
| 30%, 100 | 0.2% | 0.0% | 0.8% |
| 30%, 300 | 0.0% | 0.6% | **1.2%** |
| 30%, 1,000 | 0.0% | 0.0% | 0.2% |
| 30%, 5,000 | 0.0% | 0.0% | 0.0% |
| 50%, 100 | 0.2% | 0.2% | **1.4%** |
| 50%, 300 | 0.4% | 0.4% | **2.0%** |
| 50%, 1,000 | 0.0% | 0.4% | 0.4% |
| 50%, 5,000 | 0.0% | 0.0% | 0.0% |

Nothing reached ≥ 65: the highest noise score was 61.9 on fresh seeds and
55.7 on the original seeds (59.8 for #21 alone).

### Criterion 2, power (reported, not gated)

Share of planted effects scoring ≥ 50 (100 seeds per cell; base rate 10%).

| Shape, lift, n | Fresh seeds | Original seeds | #21 alone |
|---|---:|---:|---:|
| U-shape +20 pp, 1,000 | 26% | 27% | 39% |
| U-shape +30 pp, 300 | 34% | 44% | 53% |
| U-shape +30 pp, 1,000 | 90% | 83% | 91% |
| U-shape +30 pp, 5,000 | 95% | 100% | 100% |
| Linear +20 pp, 1,000 | 34% | 34% | 47% |
| Linear +30 pp, 300 | 39% | 50% | 64% |
| Linear +30 pp, 1,000 | 91% | 96% | 99% |
| Linear +30 pp, 5,000 | 100% | 100% | 100% |

The price of the lower noise tail is power at 300 rows and for +20-point
effects: on the same seeds, a +30-point U-shape at 300 rows is found 44% of
the time instead of 53%. At 5,000 rows nothing changes. +10-point effects
rarely reach "Moderate" in any version: 0% to 4% here, 0% to 7% for #21
alone (full grids in the CSVs).

### Criterion 3, real-world benchmark: passed (Bank Marketing is a proxy)

Against current main, which has neither #21 nor #37:

| | Main | #21 + #37 |
|---|---:|---:|
| No outcome: R@3 / R@5 / R@10 | 20% / 35% / 55% | 20% / 35% / 55% |
| No outcome: MRR | 0.2132 | 0.2132 |
| Outcome: R@3 / R@5 / R@10 | 50% / 70% / 95% | 50% / 70% / 95% |
| Outcome: MRR | 0.4102 | 0.4109 |

Bank age vs subscription moves from rank 13 to 11 with the outcome selected
(80 to 55 without), through the binned-rate view; Titanic age vs survival
keeps rank 7, now matched by its binned-rate view. Bank job and education
move by one or two places without an outcome (18 to 20, 47 to 46). These
Bank numbers come from the bundled 1,000-row sample standing in for the full
file, so they are a proxy: #21's own run on the full file moved age from 11
to 9. The full file should be rerun on the owner's Mac before merging.

**Full Bank file (added later).** The owner's Mac ran the real-world
benchmark on the full 45,211-row file at main with #37 (fd21494) and at #21
on top of it (c9b2671):

| | Main + #37 | #21 + #37 |
|---|---:|---:|
| No outcome: R@3 / R@5 / R@10 | 20% / 35% / 55% | 20% / 35% / 55% |
| No outcome: MRR | 0.2118 | 0.2119 |
| Outcome: R@3 / R@5 / R@10 | 50% / 70% / 95% | 50% / 70% / 100% |
| Outcome: MRR | 0.4109 | 0.4119 |

Bank age vs subscription moves from rank 11 to 9 with the outcome selected,
which brings Bank's R@10 with an outcome from 83% to 100%. Nothing else
moves. Criterion 3 passes on the full file too.

### Criterion 4, hardened synthetic benchmark: passed

Top-1/3/5 retrieval 100%, null candidates ≥ 50 0%, highest null 43.25, all
unchanged from main.
