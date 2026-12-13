# Bounded follow-up R: structure in the drawn bins (pre-registered)

Written before any R code. Development only; production code, count bars,
the distributions-section branch and its pre-registration are untouched.
One run, no tuning afterwards. If any gate below fails, the recommendation
is unscored distributions in column order.

## Method R
1. **The drawn bins.** Visift's own display data
   (`prepare_histogram_display_data`, which trims extreme tails) and bin
   count (`histogram_bin_count`, Freedman-Diaconis clamped to 10-60), as
   equal-width bins from the display minimum to maximum. (Plotly rounds the
   edges to "nice" values; the bin-stability check covers that.)
2. **Point masses, explicitly.** When bins hold several distinct values
   (median bin has 2 or more), a bin is a point-mass bin if one distinct value
   holds more than half of its count. Those bins are left out of the
   reference fit. When bins hold one value each (a discrete display), there
   is no separate point-mass step: each bar is a value.
3. **Smooth unimodal reference.** The log-concave maximum-likelihood fit
   (Poisson likelihood) to the remaining bin counts, evaluated on every bin,
   including the left-out ones. Log-concave shapes are unimodal and have no
   jumps beyond a geometric rate (normal, uniform, exponential, gamma >= 1,
   Poisson and geometric bars all qualify).
4. **Structure.** A bin's excess count over the reference is significant at
   Bonferroni alpha = 0.01 over the bins (one-sided Poisson z). Structure
   mass = summed significant excess / n. Flagged = any significant bin.
   Features named: "point mass at v (share)" for point-mass bins, otherwise
   "excess at [a, b)". Ranked by structure mass; unflagged columns are
   context with no score.

The only constants are alpha = 0.01 and the production binning.

## Gates (fresh seeds 9500-9519; 20 seeds per cell)
- **S1 plain shapes** (as before: normal, uniform, exponential, lognormal,
  gamma(2), beta(2,5), t(5), Poisson(3), Poisson(30), integer-rounded normal,
  geometric(0.3)): flagged in at most 5% of samples, every shape, every n in
  30, 100, 300, 1000, 5000, 20000.
- **S2 structured shapes** (as before): flagged in at least 80% at every
  n >= 300.
- **S3 monotone** (n = 1000): median structure mass never falls by more than
  0.01 as the zero share rises (10, 30, 50, 70, 90, 97%) or the separation
  rises (1, 2, 3, 4, 6 sd).
- **S4 / point-mass continuity** (n = 5000): median structure mass never
  falls by more than 0.05 between adjacent shares from 20% to 97% in 5-point
  steps, for (a) zeros below an exponential and (b) a point mass at the
  centre of a normal.
- **S5 affine invariance**: identical flags and mass (to 1e-9) under
  a x + b, a in {-3, 0.001, 1000}.
- **Bin stability**: over 9 binnings (bin width x0.75, x1, x1.33; origin
  shifted 0, 1/3, 2/3 of a bin), the flag is unanimous in at least 90% of
  samples for every S1 and S2 shape at n >= 300, and in at least 90% of the
  83 real histograms.
- **Measurement grids** (plain shapes on awkward grids; flagged in at most
  5% at every n >= 100): normal in Celsius rounded to 0.5 then converted to
  Fahrenheit and rounded to 0.01; normal on a 1.0 grid with 3% of values at
  half-steps; lognormal rounded to 2 significant digits.
- **Unequal mixtures**: flagged in at least 80% for 80/20 at 5 sd (n >= 300)
  and 90/10 at 6 sd (n >= 1000).

## Gates on the frozen visual labels (83 development histograms)
Labels frozen at 06:14 UTC (`visual_labels.csv`), before B or R.
Positive = visible structure (S or W).
- **Precision** above current scoring's (current flag = score >= 50).
- **Recall** of S labels at least 80%.
- **Top-five coverage**: the share of S-labelled histograms that appear in
  their dataset's top five is at least current scoring's.
Reported, not gated: the same for baseline and B, W recall, and every
dataset's top five with displaced charts.

## Implementation note before the validation run (disclosed)
A smoke test on development seed 77 showed the first implementation fitted
the reference across empty bins between integer values (e.g. Poisson(3) drawn
with 0.2-wide bins), which contradicts step 2's "each bar is a value". In a
discrete display the reference now runs over the bars in order, skipping
empty bins between values. Nothing else changed. The same smoke test also
flagged a lognormal at n = 20,000 (tail excess about 4%); that is left as is
and will count against S1 if it recurs.

## Results (one run, no tuning): R failed
| Gate | Result |
|---|---|
| S1 plain shapes <= 5% | Fail: 12 of 66 cells (lognormal 100% at n >= 5000, normal 15-20% at n >= 5000, t(5) 40% at 20,000, Poisson(30) up to 65%) |
| S2 structured >= 80% at n >= 300 | Fail: 4 of 40 cells (two-group 50/50 and 80/20 at n = 300, gap 70%, 92% zeros 65%) |
| S3 monotone | Fail: zero share 90% -> 97% at n = 1000 drops 0.91 -> 0.12 |
| S4 point-mass continuity (n = 5000) | Pass, both variants |
| S5 affine invariance | Fail: 48 of 300 cases differ (bins anchor at the minimum, so mirroring moves them) |
| Bin stability | Fail: 25 of 84 synthetic cells under 90%; 75% of real histograms stable |
| Measurement grids | Fail: 11 of 15 cells over 5% |
| Unequal mixtures | Fail for 80/20 at n = 300 (35%); 90/10 at 6 sd passes |
| Precision vs current | Pass: 0.50 vs 0.37 |
| Recall of S labels | Pass: 0.89 |
| Top-five coverage vs current | Fail: 0.78 vs 0.83 |
Recommendation as pre-registered: unscored distributions in column order.
