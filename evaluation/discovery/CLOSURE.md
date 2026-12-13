# Discovery labelling: closed as exploratory

Closed by Josh on 2026-12-13 (22:12 UTC) after pilot 3 halted under stopping rule 2. There will be no
further pilots and no main run. No discovery metric (Valid@k, Artifact@k, Novel-valid@k,
Useful-valid@k) may be cited as a result of Visift; every figure in this folder is exploratory,
AI-rated, and descriptive only. The answer-key benchmarks are unaffected.

## What was run

| Pilot | Raters | Items | Outcome | Records |
|---|---|---|---|---|
| 1 | ChatGPT with prior project context; fresh Claude | 33 (Bank, Pima, US Economics) | Revise. Kappa 0.476 on "valid finding"; decoys 5/5 rejected; blinding 9/15. Rater 1 was contaminated. | `pilot_freeze.md`, `pilot_results.md`, `pilot_results/` |
| 2 | Two fresh Claude instances (same model) | 63 (Bike, NYC Weather, Diamonds, Cars93) | Revise. 10 of 13 gates met; P3, K1 and K2 failed. Kappa 0.955 is one model agreeing with itself. | `pilot2_freeze.md`, `pilot2_results.md`, `pilot2_addendum.md`, `pilot2_results/` |
| 3 | Planned: fresh Claude and ChatGPT (relayed) | Planned 65 | Halted before freezing: four feasibility checks failed. Nothing rated. | `pilot3_halted/` |

## Lessons

1. **Check feasibility before fixing a design.** Pilot 3's sources were named in the proposal without
   checking that each control group could be built from them. Four groups failed on contact with the
   data (`pilot3_halted/FEASIBILITY.md`). A future protocol should run its builders on the real tables
   before it asks for approval, and the approval should name what was checked.
2. **Constructed decoys leak.** In pilot 2 both raters caught both chance decoys from domain knowledge
   (heavier cars should use more fuel). Decoys built by shuffling public tables are judged against what
   a rater already knows about those tables. Small public datasets leave few pairs that are both
   unrelated and unremarkable.
3. **The pipeline and the gates must agree on precedence.** P2 assumed the pipeline would label a
   shared-trend decoy "shared trend only", but the pipeline checks replication first. The gate and the
   pipeline were written separately and never run together on a decoy before a freeze.
4. **Two copies of one model measure consistency, not reliability.** Pilot 2's kappa of 0.955 shows the
   rubric is applied consistently by one model. It says nothing about how people would apply it.
5. **Zero-tolerance gates need large margins.** With 65 items and two raters, K2 (no unreadable chart)
   passes about a quarter of the time even at a 1% per-chart flag rate. Rendering must be checked by an
   independent viewer before freezing, and the gate should be judged with that arithmetic in view.
6. **Disclose timing, not just changes.** Pilot 2's C4 correction was listed, but not that the builder
   already knew the added item's pipeline verdict. Every pre-rater change needs the time it was made
   and what was visible then.
7. **Intervals shown to raters are part of the stimulus.** Pilot 2 showed i.i.d. bootstrap intervals for
   time-ordered data, 1.1 to 22 times too narrow. Raters read those numbers as evidence.

## Requirements for any future human validation

Any claim about valid discoveries needs human raters. A future study should meet all of these before it
starts:

- **Raters.** At least two people who have not seen Visift's output, its code or these pilots, with
  data-analysis experience and no stake in the result. One AI rater may be added for comparison, never
  as a replacement.
- **Feasibility first.** Every item group and control is built and checked on the real data before the
  protocol is frozen; the freeze records the build that the raters will see.
- **Controls with known truth that a rater cannot look up.** Prefer synthetic or private tables for
  decoys and code controls, or real tables a rater is unlikely to know. Screen every decoy against
  siblings shown elsewhere in the packet.
- **One pipeline, one definition.** Each gate that uses the pipeline's verdict is tested on its own
  decoys before the freeze, and the precedence of checks is written into the protocol.
- **Size.** At least 60 rated items for agreement (95% interval on kappa about plus or minus 0.12 to
  0.18), and at least 8 items per calibration gate, so a gate is not decided by one item.
- **Correct intervals.** Block bootstrap for time-ordered data, within-group bootstrap for grouped
  statistics, withheld and logged when an interval excludes its estimate.
- **Blinding check.** Raters are asked, after rating, which system they think produced each chart; a
  rate above chance is reported as a limitation.
- **Pre-registration.** Gates, thresholds, the decision rule, missing-rating handling and stopping rules
  are frozen with hashes before any rater sees material. Every change after the freeze is logged with
  its time and what was visible then.
- **Reporting.** Discovery metrics are reported apart from the answer-key metrics, never merged into the
  answer key, and labelled with the rater population.
