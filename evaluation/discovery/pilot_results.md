# Discovery-labelling pilot: results

**Recommendation: revise.** These are exploratory agreement figures between two AI raters, not human validation. Neither stop condition was triggered. The criteria on decoys, answer-key items and blinding were met. Agreement on "valid finding" (κ = 0.48) fell short of the 0.50 go threshold, and the packet lacked information a rater needed. Eight of the nine disagreements came from two gaps in the rubric: series that only share a time trend, and what counts as trivial.

Scored with the frozen [`score_pilot.py`](score_pilot.py) and the rules in [`pilot_freeze.md`](pilot_freeze.md). Nothing was relabelled.

## Raters and what that limits

- **Rater 1 was ChatGPT, not Josh.** It had prior context about this project. Josh relayed its labels and blinding guesses as plain lists, without reasons or timestamps. The rater 1 CSVs in `pilot_results/` were rebuilt from that list: "?" marks unsure, or a pure guess on the blinding check.
- **Rater 2 was Claude (Opus 5.5).** It saw only the packet ([prompt](pilot_materials/rater2_prompt.txt)).
- **These are AI-to-AI agreement figures.** They say nothing about how a human rater would agree.
- **Blinding was compromised in four ways:**
    - Rater 1 had prior project context and may know how Visift and the baseline behave.
    - Fetching the files on Josh's Mac downloaded the sealed branch. Its files were listed but not opened.
    - The builder saw the automatic results while fixing the tools.
    - Every decoy showed an effect size of about zero, which gives it away (see Decoys).
- **Timing is excluded at Josh's request.** Rater 1 was not a person, so the human-timing criterion does not apply.

## Frozen criteria

| Criterion | Rater 1 | Rater 2 | Go if | Result |
|---|---|---|---|---|
| Decoys rejected | 5 of 5 | 5 of 5 | ≥ 4 of 5 | Met, but uninformative (see Decoys) |
| Answer-key items labelled valid | 4 of 5 | 5 of 5 | ≥ 4 of 5 | Met |
| κ, "valid finding" against the rest (33 items) | 0.476 (95% CI 0.22 to 0.75) | | ≥ 0.50 | **Not met** |
| Blinding: rater 1's system guesses correct | 9 of 15 (60%, p = 0.61 against chance; 5 marked as pure guesses) | n/a | ≤ 65% | Met, but contaminated (see above) |
| Items needing information the packet lacked | none reported (no reasons given) | Packet-level gaps: collection order and campaign timing for Bank's `month`; overplotting at n = 45,211; skewed box-plot axes | 0 after the packet is fixed | **Not met** |
| Median time per item | not applicable | not applicable | ≤ 90 s | Excluded |

**Stop conditions.** None was triggered: each rater rejected all 5 decoys, accepted at least 4 of 5 answer-key items, κ was at least 0.20, and blinding was at most 80%.

**Reported without thresholds:**

- κ on all four labels: 0.60 (0.38 to 0.80).
- Raw agreement on all four labels: 24 of 33 (73%).
- Gwet's AC1 on "valid finding" against the rest: 0.46 (0.16 to 0.76).
- Labels marked unsure: 24% for rater 1, 42% for rater 2.

## Agreement

| Rater 1 \ Rater 2 | artifact | no real relationship | valid but trivial | valid finding |
|---|---|---|---|---|
| artifact | 7 | 0 | 0 | 0 |
| no real relationship | 0 | 6 | 0 | 1 |
| valid finding | 0 | 4 | 4 | 11 |

Rater 1 never used "valid but trivial". In all nine disagreements, rater 1 gave the more favourable label.

## Disagreements

| Item | Chart | Rater 1 | Rater 2 (reason) | Automatic |
|---|---|---|---|---|
| HP93 | US Economics: pce vs pop | valid finding? | no real relationship? (both rise with time) | trivial (near-duplicate) |
| PX68 | US Economics: pce vs psavert | valid finding | no real relationship? (pce acts as a time index) | none, replicated |
| UY73 | US Economics: pce vs uempmed | valid finding? | no real relationship? (replays the series over time) | not supported (fails on differences) |
| JS28 | US Economics: pce vs unemploy | valid finding? | no real relationship? (replays the series over time) | none, replicated |
| QV70 | US Economics: pop vs unemploy | valid finding? | valid but trivial? (a subset of a growing total) | none, replicated |
| TG81 | US Economics: population over time | valid finding | valid but trivial? (expected) | none |
| AD24 | US Economics: spending over time (answer key) | valid finding | valid but trivial? (nominal growth) | none |
| JZ78 | Pima: pregnancies vs age | valid finding | valid but trivial? (cumulative count grows with age) | none |
| PY85 | Bank: balance by subscription (answer key) | no real relationship? | valid finding? (real but tiny) | not supported (below floor) |

Seven of the nine are US Economics charts of series that trend with time. Two more turn on whether "expected by construction" counts as trivial.

## Decoys

Both raters rejected all 5 decoys, but this says little about calibration. Every decoy showed an effect size of about zero (ε² = 0.000, or |ρ| < 0.08), and rater 2's reasons cite that number directly. A decoy with no effect tests whether a rater reads the number, not whether they can judge a chart.

## Automatic checks against the raters

- **Hard "artifact" (4 items):** both raters agree on all 4.
- **Artifacts the checks missed:** both raters also called 3 more items artifacts, and the checks flagged none of them:
    - Pima insulin vs skin thickness;
    - Bank `pdays` by `poutcome`, as a bar and as a box.

  In all three, the missing-value codes drive most of the pattern, but the effect stays above the floor once the coded rows are dropped, so H2 did not fire.
- **"Not supported" (5 items, excluding decoys):**
    - each rater called 2 of them "no real relationship";
    - both called Pima pedigree-score by outcome and Bank education by subscription valid findings.
  The replication rule (both halves significant in 80% of 200 splits) is stricter than either rater.
- **"Valid but trivial" by near-duplicate (1 item, pce vs pop):** neither rater called it trivial.

## Rubric ambiguities

1. **Shared time trends.** The rubric has no rule for two series that move with time. Rater 2 said so explicitly. This drove 4 of the 9 disagreements: one rater read the chart as a finding, the other as no relationship.
2. **"Trivial" is too narrow.** Relationships that hold by construction or accounting, but not by definition, have no clear home. Examples are a cumulative count against age, a nominal total over time, and a subset against its total. They caused 4 of the 9 disagreements.
3. **Partly code-driven patterns.** It is unclear whether a pattern that missing-value codes only partly drive counts as an artifact. Both raters said yes in three cases where H2 said no.
4. **Real but tiny effects.** The rubric doesn't say whether these are findings (PY85).

## What to revise before a main run

Each change goes into a new written version and is tested on new items. The pilot items are not relabelled.

- **Rubric:**
    - Add a shared-trend rule with a practice example. A relationship between two trending series counts only if it survives detrending, and is otherwise "no real relationship".
    - Widen "trivial" to "expected by definition, units, accounting or construction", with examples.
    - State that a pattern largely produced by coded values is an artifact.
- **Checks:** pre-register a stronger H2 that fires when dropping the coded rows removes at least half the effect, not only when it falls below the floor.
- **Decoys:** stop showing effect sizes, or use decoys with a small effect that clears the floor but fails replication. Either way, the decoys test judgment, not number-reading.
- **Packet:**
    - Use density plots for large n and log axes for skewed values.
    - Add record order and collection timing to the data dictionary.
- **Raters:** blinding needs at least one rater with no project context, ideally a person, plus a fresh model run. A rater with prior project context cannot test blinding.
- **Replication rule:** decide before any new labels whether the 80%-of-splits rule is too strict for n of about 800. Do not tune it on these items.
