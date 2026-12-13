# Pilot 2 build log (UTC)

Every run of the pilot-2 build and every code change, before any rater sees anything.

| Time | Event | Outputs |
|---|---|---|
| 19:35 | Build run 1 (pilot2.py) crashed in apply_decoy (shared-trend decoy): "assignment destination is read-only" when filling NaN residuals in a NumPy view. No items, packets, labels or scores were produced. | none |
| 19:36 | Fix: copy the residual array before filling (`resid.to_numpy(dtype=float, copy=True)`). | |
| 19:36 | Build run 2 started. | /tmp/claude-0/p2_out (to be preserved as run2/) |
| 19:43 | Build run 2 finished: 45 pool, 1 near-miss, 8 answer-key, 8 decoys (61 items). No chance-association decoys: their effect had to fall within the dataset pool's range, and Cars93's pool runs from abs(rho) 0.73 to 0.98, which chance at n = 93 cannot reach. Nothing shown to any rater. | p2_log/run2/ (items.json, near_misses.json, console.txt) |
| 19:45 | Deviation from the version 2 doc: chance-association decoys are matched to the effect floor (abs(rho) >= 0.10) only, not to the pool's range. Consequence: in Cars93 they will look weaker than the pool items, which may make them easier to spot (gate C5). | |
| 19:45 | Build run 3 started. | p2_out (to be preserved as run3/) |
| 19:50 | dictionary2.py: added practice-only entries (exercise collection notes and columns, flights date). Does not affect any pilot item. packet2.py written (not yet run). | |
| 19:53 | Build run 3 finished: 45 pool, 1 near-miss, 8 answer-key, 10 decoys (4 null, 4 shared trend, 2 chance), 63 items. The Cars93 null decoy differs from run 2 (Origin vs Weight instead of Origin vs Price) because adding the chance decoys shifted the random stream. | p2_log/run3/ |
| 21:15 | packet2.py run: 63 items; charts byte-identical across packets; no unreadable charts. No rater has seen anything. | p2_packets/ |
| about 21:15 | Pre-rater review of packet text (no rater has seen anything): (a) practice 3's caption and chart title said "month-long trend" though its window is 5 years; now "5-year trend". (b) Two Cars93 Manufacturer items showed a bootstrap epsilon-squared interval that excluded its own estimate (0.297 vs 0.310 to 0.672; upward bias with 32 small groups); such intervals are now withheld with a note. (c) Item codes changed between runs because a set's order depends on Python's hash seed; codes are now sorted before shuffling, so rebuilds give identical codes. | first build kept as p2_log/packets_build1/ |
| about 21:15 | packet2.py rebuilt twice: identical codes and text both times; every item chart is pixel-identical to build 1 (only practice_3.png changed). | p2_packets/ |
| 21:20 | score_pilot2.py aligned with the frozen gate table (C4 set of 15; AC1 and per-system shares; robust file reading) and tested on synthetic labels only. Freeze written. | |
