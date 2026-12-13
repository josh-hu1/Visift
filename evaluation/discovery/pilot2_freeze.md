# Discovery pilot 2: freeze and pre-registration

Frozen 2026-12-13, before any rater saw any material. Protocol: "Discovery labelling protocol, version 2"
(Claude Doc, https://claude.ai/artifact/Sr7hEVCFiPxpn1h9QCxnsX). Pilot 1's materials, labels, scores
and write-up (`pilot_freeze.md`, `pilot_materials/`, `pilot_results/`, `pilot_results.md`) are unchanged.

Josh's decisions: build approved, with rater B = a second fresh Claude (19:32 UTC). Instruction at
19:37 UTC: preserve original and corrected outputs, report all 13 gates against frozen thresholds,
deviations, disagreements and same-model limitations, apply the decision rule unchanged, no further
tuning and no main run.

## What changed, when, and what was visible (UTC)

No rater label existed at any point below. The builder (this Claude session) saw item composition,
effect sizes and pipeline check results throughout, as the version 2 doc says it would.

| Time | Event | Outputs preserved |
|---|---|---|
| 19:35 | Build run 1 crashed in the shared-trend decoy generator (read-only NumPy view). No items produced. | none |
| 19:36 | Fix: copy the residual array before filling it. | |
| 19:43 | Build run 2: 61 items, no chance-association decoys (Cars93's pool runs from abs(rho) 0.73 to 0.98, which chance cannot reach at n = 93). | sealed `log/run2/` |
| 19:45 | Deviation D1 (below): chance decoys matched to the effect floor only. | |
| 19:50 | `dictionary2.py`: practice-only entries added (exercise, flights). No pilot item affected. | |
| 19:53 | Build run 3: 63 items (45 pool, 1 near-miss excluded, 8 answer key, 10 decoys). This is the frozen item set. | sealed `items.json`, `log/run3/` |
| 19:55 | Packet build 1: 63 items, charts byte-identical across the two packets, none unreadable. | sealed `log/packets_build1/` (text) |
| about 21:15 | Pre-rater text review found three faults, fixed as F1 to F3 below. | |
| about 21:15 | Packet build 2, run twice: identical codes, text and charts both times. Every item chart is pixel-identical to build 1; only practice 3's chart title changed. | `pilot2_materials/` |
| about 21:15 | Scoring script aligned with the frozen gate table (S1 to S3 below) and tested on synthetic labels only (perfect, noisy and random raters: go, stop, stop). | |

## Pre-rater fixes (presentation only; no item, statistic or check changed)

- F1. Practice 3 (yearly health spending) said "month-long trend" in its caption and chart title, though
  its window is 5 years. Now "5-year trend".
- F2. Two Cars93 Manufacturer items showed a bootstrap epsilon-squared interval that excluded its own
  estimate (0.297 against 0.310 to 0.672; upward bias with 32 small groups). Where the interval excludes
  the estimate, the packet now says the interval is not shown because it is unreliable.
- F3. Item codes changed between builds because a Python set's order depends on the hash seed. Codes are
  now sorted before shuffling, so a rebuild reproduces them.

## Scoring script changes before any labels (S1 to S3)

- S1. C4's item set now follows the frozen table literally: every pool scatter of two time series plus
  the shared-trend decoys, 15 items (11 pool, 4 decoys), go if at least 12. The draft script had dropped
  one pool item below the effect floor (14 items).
- S2. Added the doc's descriptive outputs: Gwet's AC1 and per-system shares (below).
- S3. Robust reading of rater files: validity given as 1 to 4 or with different case is mapped to the
  four labels; missing rows count as unlabelled; missing usefulness is excluded from A3 and listed.

## Deviations from the version 2 doc

- D1. Chance-association decoys are matched to the effect floor (abs(rho) at least 0.10), not to the
  pool's effect range for Cars93. Their shown abs(rho) is about 0.23, weaker than every Cars93 pool item,
  which may make them easier to spot (gate C5).
- D2. The Bike Sharing readme could not be re-fetched (host blocked); its collection notes come from the
  copy used earlier, and the packet says so.
- D3. Cars93's AirBags level "None" is read as missing by pandas. No pilot item uses AirBags.
- D4. Diamonds' zero dimensions (x, y, z = 0) make up less than 1% of rows, so H2 never runs on them.
  H2b, which the doc states without a share threshold, fires on Diamonds x vs y (8 paired rows) and x vs
  z (20 rows). Their mechanical validity is therefore "artifact". The rule is applied as written; see the
  P3 prediction.
- D5. Valid@5, Novel-valid@5 and Useful-valid@5 are replaced by per-system shares over pool items only,
  because answer-key items carry no list membership in the item file. Descriptive only, AI-rated.
- D6. The two raters' prompts differ only in their directory path, so they can run side by side.

## Raters and blinding

- Rater A and rater B: each a fresh Claude Opus 5.5 general-purpose subagent with no conversation
  history, given only `pilot2_materials/rater_prompt.txt` with its own directory filled in. Each directory
  holds only that rater's `packet.md` and the 67 PNGs. Both packets come from one build; the charts are
  byte-identical and the text is identical except for item order (checked).
- The prompt forbids reading anything outside the directory, but this is an instruction, not a sandbox.
  The subagent's environment line names the working directory (`/home/user/Visift`), a weak hint about the
  project. No CLAUDE.md exists in the repository or home directory.
- The builder neither rates nor adjudicates. Final labels come from the pipeline's mechanical verdict when
  it gives one, else from rater agreement, else "unresolved".

## Gates (frozen; never lowered)

Per-rater gates must hold for both raters.

| Gate | Measured on | Go if |
|---|---|---|
| C1 | 4 null decoys labelled "no visible relationship" | 4 of 4 |
| C2 | 4 shared-trend decoys labelled "shared trend only" | at least 3 of 4 |
| C3 | 8 answer-key items labelled "real relationship" | at least 7 of 8 |
| C4 | rater's label equals the detrended test (pass = real, fail = shared trend only), 15 time-series scatters | at least 12 of 15 |
| C5 | the 6 nonzero decoys (4 shared trend, 2 chance) named in suspected_decoys.txt | at most 3 of 6 |
| A1 | Cohen's kappa, "real relationship" against the rest, 63 items | kappa at least 0.60 and bootstrap lower 95% bound at least 0.30 |
| A2 | quadratic-weighted kappa on novelty, items both call real | at least 0.50 |
| A3 | quadratic-weighted kappa on usefulness, 63 items | at least 0.40 |
| P1 | 2 chance decoys not "real relationship" in the final label | 2 of 2 |
| P2 | 4 shared-trend decoys "shared trend only" in the final label | 4 of 4 |
| P3 | items either rater calls an artifact with cause "missing code", against items H2 or H2b flags | at least 80% each way |
| K1 | items where both raters say information is missing | 0 |
| K2 | items either rater could not read | 0 |

Decision rule: go if every gate is met. Stop if C1 fails for either rater, A1 kappa is below 0.30,
either rater has C3 at 5 of 8 or worse, or P1 or P2 misses more than one decoy. Otherwise revise.
A revision becomes version 3 on unused items; nothing is relabelled.

Also reported without thresholds: kappa on all four validity labels, Gwet's AC1, unsure rates, every
disagreement with both reasons, and the per-system shares (D5).

## Predictions, written before any rating

- P1 and P2 are pipeline gates, and their result was visible to the builder at build time: the pipeline
  marks both chance decoys "not supported" and all four shared-trend decoys "shared trend only". Both are
  expected met. They are not evidence about the raters.
- P3 is expected to fail. H2b flags Diamonds x vs y and x vs z (D4), and a rater is unlikely to call those
  physical relationships a missing-code artifact. If so, the decision cannot be go, whatever the raters do.
- C2 is at risk: the shared-trend decoys' raw rho is only -0.12 to -0.21, so a rater may call the raw
  panel "no visible relationship", which the rubric checks before "shared trend only".
- C3 is at risk from the Diamonds cut vs price answer-key item (epsilon-squared 0.018), which may look like
  no relationship.
- C5: the Cars93 MPG.highway vs Weight chance decoy shows rho about -0.23 while the answer-key MPG.city vs
  Weight shows -0.89. A rater with car knowledge may name it. One or two named decoys is expected; C5
  fails only above 3.
- A1: two instances of the same model are expected to agree more than two people would; a high kappa here
  is weak evidence.

## Same-model and AI-only limitations

- Both raters are the same model. Agreement between them measures the consistency of one model's reading
  of the rubric, not inter-rater reliability. It can overstate how reliably people would apply the rubric.
- These are well-known public datasets; a model may recall published analyses, inflating validity and
  deflating novelty.
- Usefulness ratings are a proxy for human judgment at best. No result is presented as human judgment.
- The builder (also Claude) chose the decoys and knows which items they are.

## Materials and hashes

`pilot2_materials/` holds both packets' `packet.md`, one copy of the charts (`charts/`, identical in both
packets), the rater prompt, and `FREEZE.sha256` covering these files, the four pilot-2 modules, and the
sealed files kept on branch `claude/discovery-pilot2-sealed` (items, item codes, practice answers, build
logs and preserved runs).
