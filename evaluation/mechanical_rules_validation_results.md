# Validation results: mechanical-relationship rules and caveats

Status: **round closed as failed/inconclusive (Josh, 2026-12-14).**

- R1, R2, R3, R4 and R6 failed.
- R5, K1, K2 and K3 are inconclusive.
- No rule is validated on external data, and none may be described as
  externally validated.
- There is no production rule and no score change, and no threshold was
  tuned.
- Revising a failed rule needs a new version and a fresh pre-registration.

Every result here comes from the frozen evaluation harness.

## Revisions

| What | SHA |
|---|---|
| Freeze (pre-registration, reference detectors, generators, runner, development values) | `f99a2e0cd3da41f5ffdd727e8de205e248f2d856` |
| Freeze merged to main (PR 67) | `b2d077edbc6a81af26f9d64fc0b0ac5c609b2379` |
| Harness and amendments, committed before the external run | `caea2f2` |
| Runner path fix, committed before the full external run | `1975767` |
| Sealed external outputs (branch `claude/mechanical-validation-sealed`; do not open before judging) | `e2fe7ea` |
| `SEALED.sha256` on that branch (SHA-256 of the file listing every sealed file's hash) | `8f9b8bd0cee1e05ef1656ef3b314b1832aa6d0e2262afdb4a1c3710278ff1525` |
| Amendment A6 with its builder and scorer, committed before either ran | `64e5eb69cb226d96287355ad259b39c4d863df07` |
| Sealed A6 batches, key and stage B (same sealed branch) | `1b8f88d`, manifest `32f08f0` |
| `SEALED_v2.sha256` on that branch (A6 files only; the original manifest is unchanged) | `293a0204a377b54d93fe52d3fdda1f1d495893b9615591f16c9799f979ec9207` |
| seaborn-data | `71e2436a092d714350de0fc409ca8a8714e7e78f` |
| Rdatasets | `1dcc2bf5f955cc1224a3e1307256e1fe86b68dae` |

Synthetic seeds are `crc32(scenario name), n, replicate`; the control
sampling seed is 20261214 for A3 and 202612142 for A6. Python 3.13 with the repository's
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
# A6 (the review actually used)
PYTHONPATH=src:. python -m evaluation.mechanical_rules.blind_review_v2 \
    <sealed>/external/external.json evaluation/results/mechanical_rules_v1/review_v2 <sealed>/blind_v2
PYTHONPATH=src:. python -m evaluation.mechanical_rules.score_review_v2 \
    <sealed>/external/external.json <sealed>/blind_v2/key_v2.json <sealed>/blind_v2/stageB_lines.json \
    <judgments_dir> review_v2_scores.json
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

## External corpus (unsealed after judging)

188 of 189 tables ran. **`datasets/co2` is missing:** it returned 404 at
the pinned Rdatasets revision, as in the row-number check. No other
dataset was substituted. Rule-level external results are sealed until the
blind judgements are in.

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
5. **A3 sheet withdrawn; review redesigned after the external run
   (amendment A6).** The A3 build had 900 items, with the flagged half
   concentrated in a few tables and its controls mostly from other tables.
   That was a cue to flagged status and far too much work for one judge.
   The build is sealed (`blind_stage1_build1`) and was never shown. Josh
   chose to review only R5 and K1–K3 under a revised, disclosed procedure.
   A6 was written after the external run and after the imbalance was
   found, by Claude, who has seen the sealed outputs. It is not untouched
   pre-registration. Its sampling, seed, batch size, rubric and analysis
   were committed in `64e5eb6` before the builder ran and before any
   judgement.
6. **Sealed-branch manifest.** The first A6 sealing commit (`1b8f88d`)
   added a second manifest that also re-hashed the original files. The
   next commit (`32f08f0`) replaced it with `SEALED_v2.sha256`, covering the
   A6 files only, so the original `SEALED.sha256` stays as published.

## Blind review (amendment A6)

- **Scope:** R5 (suppression, question A) and K1–K3 (annotation, stage B).
  Usefulness (C) and the need for a caveat (B) are recorded separately from
  suppression.
- **Size:** 6 stage-A items in 1 batch (`review_v2/review_plan.json`,
  with batch hashes), then a short stage B released only after stage A is
  submitted. Control shortfalls, if any, are recorded in the sealed key and
  will be reported with the results.
- **Verdicts:** original limits. A rule with no external firings, or with
  too few to test a limit, is reported as inconclusive, never as a pass.
- **No interim results.** Nothing is scored until stage A and stage B are
  both in.



## Blind review results (scored at `review_v2/review_v2_scores.json`)

Josh's answers were committed before stage B was released (stage A,
`86785b9`) and before scoring (stage B, `ddeee4a`). Hashes are in
`review_v2/judgments/SUBMITTED.sha256`. Scorer: `score_review_v2` at
`64e5eb6`, unchanged.

| Rule | External firings | Verdict | Why |
|---|---|---|---|
| R5 | 0 | **Inconclusive** | No external firings, so the false-positive limit could not be tested. |
| K1 | 0 | **Inconclusive** | No external firings. |
| K2 | 0 | **Inconclusive** | No external firings. |
| K3 | 3 lines, 1 table (seaborn/planets) | **Inconclusive** | 3 of 3 judged true and relevant, 0 misleading, and all 3 facts reproduced byte for byte. Fewer than 5 fired, so the relevance limit cannot be tested. |

None of these is a pass. Zero or too few firings never count as one.

**Unsealed key.** Items 2, 3 and 4 were the K3 charts (orbital period ×
mass, number × mass, mass × distance). Items 1, 5 and 6 were controls.
**Control shortfall:** the table had only 3 eligible untouched scatter
pairs. All 3 went to the first flagged unit, and the other two units got
none. The flagged-versus-control comparison is therefore 3 against 3 in
one table, and is descriptive only.

**Descriptive (not evidence; one table, so inconclusive by the frozen
rule):**

- A (set aside): no on all 6 items.
- B (caveat needed): yes on all 6, flagged and control alike. For the
  controls, Josh gave reasons of detection selection and missing values,
  so the need for a caveat was not specific to the flagged charts.
- C (useful): yes on all 3 flagged items and on 1 of 3 controls. The two
  "no" answers cite axis compression and recommend log axes, not anything
  a detector measures.

**External firings of the failed rules (descriptive only; R1, R2, R3, R4
and R6 stay failed and ineligible):** R1 suppressed 447 charts across 4
tables (MASS/crabs, datasets/EuStockMarkets, datasets/USJudgeRatings,
datasets/volcano). R2, R3, R4 and R6 had no external firings. These were
not judged. Full counts are in `review_v2/unsealed_summary.json`, and the
sealed branch may now be opened.

**Missing:** `datasets/co2` (404, not substituted).

**Outcome:** no rule is validated for production this round. Under the
pre-registration the next step is a decision, not a fix:

- R1, R2, R3, R4 and R6 failed.
- R5 and K1–K3 need a corpus where they fire often enough to test their
  limits.

## Limitations

- **A6 is post-hoc.** It was written after the external run, by Claude,
  who had seen the sealed outputs. Its code was committed before the
  build and before any judgement, but that does not make it untouched
  pre-registration.
- **One judge, one table.** All flagged items come from seaborn/planets.
  Three K3 firings in one table are not three independent replications.
- **Residual cues.** Every item came from the one flagged table. The share
  of rows recorded (mass 49.6%) was shown because a judge needs it, and
  the K3 detector uses that same fact.
- **Controls.** 3 controls against the 9 planned. All 3 were matched to
  one flagged unit.
- **Coverage.** `datasets/co2` is missing. The corpus was chosen before
  these rules existed, not for the data characteristics they target, so
  low prevalence there says little about detection validity.
- **Runtime.** Gate 7 was not evaluated. A production R6 would breach
  the 2× limit as written.

## Unresolved risk: R1 suppressions

R1 suppressed 447 charts across 4 external tables: MASS/crabs,
datasets/EuStockMarkets, datasets/USJudgeRatings and datasets/volcano.
These were never judged. They are an unresolved risk of over-suppression,
not evidence that R1 is correct. R1 is failed and must not ship in this
form.
