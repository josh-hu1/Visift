# Histogram scoring audit and two failed replacements (December 2026)

Development research kept as history. None of this code is used by Visift.

## What was found
`sweep.py`, `real.py` (outputs `hist_sweep.csv`, `bar_sweep.csv`,
`real_hist.csv`): main's histogram scorer measures distance from a normal
curve. Uniform columns, row indexes, exponentials and lognormals reach
Strong; the bimodality signal grows with sample size (BIC gain); quantile
statistics break when one value holds 90% or more of rows (88% zeros score
94.8, 90% score 35); 60% of normal samples at n = 50 reach Moderate. Count
bars score imbalance against equal frequencies (a 90/10 split scores about
80). On the 83 numeric columns of the 12 development datasets, 72% of
histograms reach Moderate.

## Visual labels
`visual_labels.csv`: every one of the 83 histograms, drawn with Visift's
renderer, labelled by eye (S structure, W weak structure, P plain, K skew
only) before approaches B and R were run.

## Approach B (failed)
`b_validation_plan.md`, `methods.py`, `validate.py`, `s345.py`, `real_b.py`;
results `validation.csv`, `real_joined.csv`, `top5.txt`. Spikes against a
log-concave fit over distinct values plus a dip test. Plain shapes were
almost never flagged (0.2%), but it failed point-mass continuity (S3, S4)
and one unequal-mixture cell (S2), and flagged 17 of 59 plain or skewed real
histograms, mostly heaping the drawn chart cannot show and unit-conversion
grids (NYC temperature became the top NYC histogram).

## Approach R (failed)
`r_preregistration.md` (pre-registered gates and results), `method_r.py`,
`validate_r.py`, `s345_r.py` (`s345_r.log`), `real_r.py`; results
`validation_r.csv`, `real_r.csv`. The same idea on the drawn bins with
explicit point masses. It passed point-mass continuity at n = 5000,
precision (0.50 vs 0.37) and recall (0.89) but failed S1, S2, S3, S5, bin
stability, measurement grids, the 80/20 mixture at n = 300 and top-five
coverage. A plain normal at n = 20,000 was flagged in 20% of samples.

## Decision
`unscored_distributions_plan.md`: list distributions unscored, in column
order. The scripts need `diptest` (B) and run from the repository root with
the development datasets downloaded.
