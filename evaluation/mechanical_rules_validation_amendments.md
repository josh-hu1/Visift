# Validation amendments to the mechanical-rules pre-registration

Freeze: `f99a2e0cd3da41f5ffdd727e8de205e248f2d856` (PR 67, merged as
`b2d077e`). Nothing frozen changes. `reference.py`, every threshold,
`synthetic.py`, `run_external.py`, `development.json` and the
pre-registration are byte-identical to the freeze; the gates script checks
this.

This file was committed before the external corpus was run. Every item below
is an addition or a stricter procedure. None loosens a limit or changes what
counts as a pass.

## A1. Parallel execution of the synthetic suite

`run_synthetic_parallel.py` runs one process per scenario. It calls the
frozen generators, the frozen `_fires` and the frozen pass rates, with the
same seeds (`crc32(scenario name), n, replicate`), sizes and replicate
counts. It writes the same records as `synthetic.main`. It sets
`OMP_NUM_THREADS=1` so the four processes do not compete for cores. This can
change the last floating-point digits of gradient-boosting fits in R6
scenarios.

## A2. Development regression gates in the frozen harness

There is no production implementation, so `gates_development.py` checks the
pre-registered gates in the evaluation harness:

- **Gate 1:** rerun and compare with `development.json`.
- **Gate 2:** scores, candidates and relative order are unchanged by the
  detectors.
- **Gate 3:** every suppressed chart has a reason and evidence.
- **Gate 4:** metrics.
- **Gate 5:** every development hard negative.
- **Gate 6:** `src`, `tests` and the frozen files are unchanged since the
  freeze, so the synthetic benchmark suites and tests are unchanged. CI on
  the freeze commit is cited.
- **Gate 7 (runtime):** this gate applies to a production `analyze()`. The
  reference harness's time is measured and reported, but it is not
  pass/fail.

## A3. Blind two-stage judging

The frozen runner's `judging_sheet.md` lists only flagged items, with the
detector's own reason text and a "set aside" or "note or caveat" tag. That
reveals flagged status, and Josh asked for a sheet without such cues. So:

- **The frozen runner still writes its sheet and key**, unchanged. They are
  sealed and not shown.
- **Stage 1 (shown).** `blind_sheet.py` makes one item per detector-touched
  unit:
  - a column pair flagged by R1, R2, R3, R5 or R4;
  - an R6 triple;
  - a chart with a K1, K2 or K3 caveat.

  Each item gets one control, drawn with seed 20261214 from untouched
  top-10 charts of the same table (same chart family for caveat items;
  another table when none is left), or an untouched numeric triple for an
  R6 item. Items are shuffled. Each shows the dataset and its
  documentation link, a neutral chart, summaries of the columns, five
  sample rows and the same two questions:
  - **Q1:** mechanical, informative or unsure.
  - **Q2:** does the chart need a warning about scheduling, selection,
    recording or a shared trend? No, yes (what) or unsure.

  The item shows no rule name, detector decision, note, caveat or evidence
  text.
- **Stage 2 (sealed until stage 1 is submitted and committed).** Every note
  and caveat text, without rule names, against its stage-1 item number. The
  judgement is the pre-registered one: true and relevant, true but
  irrelevant, or misleading.
- **Mapping to the frozen limits (unchanged).**
  - R1, R2, R3, R5: stage-1 Q1 on their flagged items. Informative or
    unsure is a false positive. Limits: 0 for R1 and R2, ≤ 1 for R3 and R5.
  - R4, R6: stage-2 misleading ≤ 1 each.
  - K1–K3: stage-2 misleading 0, and irrelevant ≤ 1 in 5 where ≥ 5 fire.
  - Every note and caveat text must be reproduced byte for byte by a rerun
    of the frozen detectors on the same table. A mismatch fails that rule.
  - Q2, and Q1 on controls, are reported and not gated.
- **Known residual cues, reported.**
  - The item count is about twice the number of flagged units.
  - Controls are always top-10 charts, while a flagged pair may have no
    Visift chart (for example a folded column); such pairs get a neutral
    chart picked by column types.

`score_judgments.py` applies this mapping.

## A4. Sealing

External outputs that reveal flags go on branch
`claude/mechanical-validation-sealed`:

- `external.json`;
- the frozen runner's sheet and key;
- `key.json`, `stage2.html`, `stage2_judgments.csv`, `stage2_lines.json`.

Their SHA-256 hashes are committed in the results PR. The stage-1 sheet and
the blank judgement form go to the results PR and to the project files.
Rule-level external results are not reported until the blind judgements are
in.

## A5. Stop rule

The pre-registration says a failed criterion fails its rule. It does not
stop the other rules or the external run. The development gates are a
precondition. If one of gates 1 to 6 had failed, the harness would not
reproduce the frozen values, and the external run would have stopped there.
