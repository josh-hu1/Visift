# Approach B development test: plan and criteria (written before any B run)

Development only. Production code, count bars, the distributions-section
branch and its pre-registration are untouched. Fresh synthetic seeds
9000-9019 (earlier audit runs used 0, 3, 7, 1000-1004, 2000-2004).

## Methods compared
- **Current**: main's `score_histogram`; "flagged" = score >= 50 (Moderate).
- **Baseline**: Kolmogorov distance to a fitted normal; flagged = D above the
  1% Lilliefors critical value (1.031 / sqrt(n)); ranked by D.
- **B (structure beyond a smooth unimodal shape; skew is context)**:
  1. Spikes: each distinct value's count against a leave-one-out
     log-polynomial fit to its neighbours' counts (log-linear at the ends);
     a spike is significant at Bonferroni alpha = 0.01 over distinct values.
     Spike mass = summed significant excess share.
  2. Modes: Hartigan's dip test on the rest (spike values removed, ties
     spread within half the local resolution, seeded); significant at
     p < 0.01; non-unimodal mass = 2 x dip x remaining share.
  Structure mass = spike mass + non-unimodal mass. Flagged = any significant
  feature. Ranked by structure mass; unflagged columns are context (no score).
- **C (unscored)**: B's detectors list features per column; no ranking
  beyond flagged / not flagged.

No threshold is tuned on the results below; the only constants are the two
significance levels above.

## Synthetic criteria for B (n = 30, 100, 300, 1000, 5000, 20000; 20 seeds)
- S1 Plain shapes (normal, uniform, exponential, lognormal, gamma(2),
  beta(2,5), t(5), Poisson(3), Poisson(30), integer-rounded normal,
  geometric(0.3)): flagged in at most 5% of samples, for every shape and n.
- S2 Structured shapes (bimodal 50/50 at 4 sd, bimodal 80/20 at 5 sd,
  trimodal at 5 sd, zero-inflated 30/60/92%, heaping on multiples of 5,
  25% top-coded at a ceiling, 3% at one far value, normal with |z| < 0.5
  removed): flagged in at least 80% of samples at every n >= 300.
- S3 Monotone in effect (n = 1000): median structure mass never falls by
  more than 0.01 as the zero share rises through 10/30/50/70/90/97% or the
  bimodal separation rises through 1/2/3/4/6 sd.
- S4 No point-mass cliff (n = 5000): median structure mass never falls by
  more than 0.05 between adjacent zero shares from 20% to 97% in 5-point
  steps.
- S5 Affine invariance: identical flags and structure mass (to 1e-9) under
  x -> a x + b for a in {-3, 0.001, 1000}.
Current and baseline are reported on S1-S2 with their own flag rules.

## Real-data checks (development evidence, 83 numeric histograms)
- Each histogram is rendered with Visift's own renderer and labelled by eye
  (plain, skew only, spike, several modes, gap, far cluster) **before** B's
  output is looked at. Disclosed: some current scores (precip, visib, hour,
  wind_dir, row indexes) were seen in the earlier audit.
- Agreement of each method's flag with the visual label.
- Each dataset's top five under current, baseline and B, with displaced
  charts named.

## Amendment before any validation run (disclosed)
A smoke test on development seed 42 (not a validation seed) showed the
leave-one-out log-polynomial reference flags Poisson(3) at n = 20,000: near
the low end of a small discrete support it under-predicts a smooth peak, and
removing the false spike then made the dip test fire. The spike reference is
replaced by the discrete **log-concave maximum-likelihood fit** to the counts
over the ordered distinct values (the standard shape constraint: it contains
normal, uniform, exponential, gamma >= 1, Poisson, binomial and geometric
shapes). A spike is a value whose count exceeds that fit at Bonferroni
alpha = 0.01. Columns with more than 3,000 distinct values compare repeated
values with a flat count. Criteria S1-S5 are unchanged. Known consequence:
a sharp single mode in a small discrete support (e.g. a party size of 2) is
log-concave and is not a spike.
