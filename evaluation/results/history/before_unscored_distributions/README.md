# Real-world results before unscored distributions

These are the real-world result files as they stood on `main` at 864e15d (last
written in f35c38e, with the full 45,211-row Bank Marketing file), kept
unchanged when the benchmark was rerun after distributions became unscored
([PR 62](https://github.com/josh-hu1/Visift/pull/62)).

They differ from the current files in three ways:

- Visift still scored histograms and count bars and ranked them among the
  relationships, so single-column expected insights have a rank.
- The metrics in `dataset_summary.csv` and the comparison CSVs cover all
  insights, single-column ones included.
- A folded near-duplicate's alternative view did not count as a match
  (fixed in PR 62), so Diamonds `width_unusual_values` was not found.

The README tables based on these files are kept in
[`docs/benchmark_history.md`](../../../../docs/benchmark_history.md).
