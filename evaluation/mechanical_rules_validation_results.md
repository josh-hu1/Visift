# Validation results: mechanical-relationship rules and caveats

Status: **development gates and synthetic suites complete. The external
corpus has been run and sealed. The blind review is paused on a protocol
decision** (see "Blocker" below). No production code exists. Every result
here comes from the frozen evaluation harness.

## Revisions

| What | SHA |
|---|---|
| Freeze (pre-registration, reference detectors, generators, runner, development values) | `f99a2e0cd3da41f5ffdd727e8de205e248f2d856` |
| Freeze merged to main (PR 67) | `b2d077edbc6a81af26f9d64fc0b0ac5c609b2379` |
| Harness and amendments, committed before the external run | `caea2f2` |
| Runner path fix, committed before the full external run | `1975767` |
| Sealed external outputs (branch `claude/mechanical-validation-sealed`; do not open before judging) | `e2fe7ea` |
| `SEALED.sha256` on that branch (SHA-256 of the file listing every sealed file's hash) | `8f9b8bd0cee1e05ef1656ef3b314b1832aa6d0e2262afdb4a1c3710278ff1525` |
| seaborn-data | `71e2436a092d714350de0fc409ca8a8714e7e78f` |
| Rdatasets | `1dcc2bf5f955cc1224a3e1307256e1fe86b68dae` |

Synthetic seeds are `crc32(scenario name), n, replicate`; the control
sampling seed is 20261214. Python 3.13 with the repository's
requirements.

## Commands

```
PYTHONPATH=src:. python -m evaluation.mechanical_rules.gates_development \
    evaluation/results/mechanical_rules_v1/development.json \
    evaluation/results/mechanical_rules_v1/gates_development.json
OMP_NUM_THREADS=1 PYTHONPATH=src:. python -m evaluation.mechanical_rules.run_synthetic_parallel \
    evaluation/results/mechanical_rules_v1/synthetic.json 4
PYTHONPATH=src:. python -m evaluation.mechanical_rules.run_external <sealed>/external
PYTHONPATH=src:. python -m evaluation.mechanical_rules.blind_sheet \
    <sealed>/external/external.json <public_dir> <sealed>/blind
PYTHONPATH=src:. python -m evaluation.mechanical_rules.score_judgments \
    <sealed>/external/external.json <sealed>/blind/key.json <sealed>/blind/stage2_lines.json \
    stage1_judgments.csv stage2_judgments.csv scores.json
```

## Development regression gates (development estimates, not evidence)

All 12 datasets, both modes. Output: `gates_development.json`.

| Gate | Result | Measured |
|---|---|---|
| 1 Exact reproduction of `development.json` | PASS | 24 of 24 table-modes identical, metrics identical |
| 2a Scores and candidates unchanged by the detectors | PASS | 0 table-modes changed |
| 2b Unsuppressed charts keep their relative order | PASS | 0 breaks |
| 3 Every suppressed chart has a reason and evidence | PASS | 0 without |
| 4a Pre-registered metrics met exactly | PASS | No outcome 14 / 24 / 33, MRR 0.2964; outcome 24 / 31 / 44, MRR 0.4123 |
| 4b R@k and CR@k not lower than main | PASS | Main: 12 / 22 / 32 and 24 / 31 / 44 |
| 5a No expected insight suppressed | PASS | none |
| 5b NYC dew point vs temperature not suppressed | PASS | |
| 5c Trees get no R6 note | PASS | |
| 5d Auto MPG cylinders vs origin not flagged by R3 | PASS | |
| 5e Pima Pregnancies not flagged by R3 | PASS | |
| 5f US Economics uempmed vs unemploy gets no R4 caveat | PASS | |
| 5g Bike workingday, holiday, weathersit not flagged by R2/R5 | PASS | |
| 5h Tips day charts get no K2 caveat (known miss) | PASS | |
| 5i Bike weekday × workingday, Bank month × default: no K2 | PASS | |
| 6 `src`, `tests` and frozen files unchanged since the freeze | PASS | 0 files |
| 7 Runtime | Not evaluated | This gate is for a production `analyze()`. The reference detectors add a median 0.14× and a maximum 4.8× of `analyze()` time. The maximum is NYC, where R6 takes about 17 s, so a production R6 would fail the 2× limit as written. |

## Synthetic suites (external evidence)

Output: `synthetic.json`. A rule passes only if every gated cell passes.

| Rule | Verdict | Failing gated cells (fired / replicates) |
|---|---|---|
| R1 | **FAIL** | noisy readings, 200 rows: 62/100 (needs ≥ 95) |
| R2 | **FAIL** | hourly local time, 200 rows: 88/100; noisy-hour negative, 200 rows: 15/100 (needs ≤ 1) |
| R3 | **FAIL** | shared not-measured zeros, 200 rows: 92/100; never-contacted code, 200 rows: 78/100 |
| R4 | **FAIL** | independent walks: 35/100, 25/100, 29/100 and 4/20 at 21, 40, 80 and 160 years |
| R5 | pass | all gated cells: positives 100%, negatives 0% |
| R6 | **FAIL** | share formula, 50,000 rows: 0/20. The Magnus formula passes 20/20 |
| K1 | pass | |
| K2 | pass | gap-unrelated negative fires 1/100 at 1,000 rows, at the limit |
| K3 | pass | |
| Pure noise | pass | 0 at every size |

Every hard negative passes, except the R2 noisy hour at 200 rows. Under
the pre-registration a failed criterion fails its rule. R1, R2, R3, R4 and
R6 therefore fail this round, whatever the external review finds. No
threshold was changed.

## External corpus (sealed)

188 of 189 tables ran. `datasets/co2` returned 404 at the pinned revision,
as in the row-number check. Rule-level external results are sealed until
the blind judgements are in.

## Deviations, in order

1. **Parallel synthetic runner** (amendment A1), with `OMP_NUM_THREADS=1`.
2. **Development gates restarted.** The first gates run had a 50-minute
   timeout. CPU contention with the synthetic jobs made its rerun step very
   slow, and I stopped it before the timeout. The second run, with no
   timeout and no contention, is the one reported.
3. **External runner path fix.** The first external attempt could not fetch
   Rdatasets items whose index name has a suffix, such as
   "beaver1 (beavers)". I stopped it without reading any output, and its
   log is sealed. The fix in `1975767` takes the file path from the index's
   CSV column. It touches the runner only and was committed before the full
   run.
4. **Blind sheet rendering fixes, made after the external run and before
   any judging.**
   - Documentation links drop the item suffix.
   - Time axes are drawn as decimal years, because matplotlib could not
     draw one table's dates.

   Both are presentation only. Item selection and controls did not change.

## Blocker: the blind sheet as built cannot be judged blind

Amendment A3 builds one item per flagged unit plus one control each. The
first build has 900 items. The flagged half is concentrated in a few
tables, so most of those tables' items are flagged while their controls
mostly come from other tables. That is a cue to flagged status, and 900
items is far more than one person can judge with care. The build is sealed
(`blind_stage1_build1`) and has not been shown.

The judging procedure cannot be fixed silently, so the choice goes to
Josh. Until then no stage-1 sheet is released.
