# Discovery-labelling pilot: freeze record and scoring rules

Frozen on 2026-12-13 at about 19:10 UTC. At that point rater 2 (blinded Claude) had finished and rater 1 (Josh) had not started. No file listed in [`pilot_materials/FREEZE.sha256`](pilot_materials/FREEZE.sha256) changes after this point. Scoring follows the rules below, fixed before rater 1's labels arrived, and is done by [`score_pilot.py`](score_pilot.py), committed before those labels arrived and tested only on synthetic labels. Nothing is relabelled after the fact.

The protocol is the "Discovery labelling protocol" doc; this file covers the pilot only.

## What is frozen

| Material | Where |
|---|---|
| Pilot code (pool, checks, replication, packets, data dictionary) | `pilot.py`, `packet.py`, `dictionary.py` at this commit |
| Rater 1 packet (HTML) and post-rating blinding check | `pilot_materials/packet_rater1.html`, `pilot_materials/blinding_check_rater1.html` |
| Rater 2 packet (text and PNGs) and the prompt it was given | `pilot_materials/packet_rater2_text/`, `pilot_materials/rater2_prompt.txt` |
| Rubric | Inside both packets (identical text) |
| Sealed results: item keys and hidden fields, automatic checks, replication, item-code map, rater 2 labels and report | Branch `claude/discovery-pilot-sealed`, folder `sealed/`, hashes in the manifest |

The data used are the benchmark files. The full 45,211-row Bank file was rebuilt from a public copy of UCI `bank-full.csv`, and its SHA-256 matches the Mac's file (`a78d2754…`).

## Pre-pilot fixes

All of these were made while building the packet, before either rater saw anything. Each fixes a bug in the pilot tooling. None changes a threshold or a rubric rule from the protocol.

1. **Missing-code check (H2) fired with no pattern to begin with.** H2 fired whenever the effect without the coded rows was below the floor, even when the full effect was below the floor too. That labelled a decoy and an answer-key item (Bank education by subscription) as artifacts. Fix: H2 fires only when the full effect clears the floor and the effect without the codes does not, or changes sign. This follows the protocol's wording, "missing codes driving the pattern".
2. **Determined and near-duplicate checks (H4, H5) read the unshuffled data for decoys.** That made a decoy of pce against pop "valid but trivial". Fix: the checks use the data as drawn.
3. **Time-series decoys were recognisable.** Shifting one of two trending series circularly drew a visibly broken scatter, with two separated strands. Fix: decoys come only from datasets that are not time-ordered (Pima and Bank). This departs from the protocol's circular-shift rule, which should be revised for the main run.
4. **Decoys repeated pairs already in the packet.** A rater who sees the same pair twice, once without a pattern, can spot the decoy. Fix: decoys are column pairs that appear nowhere else in the packet (pool, answer-key items or near-misses).
5. **Binned-rate bins overlapped.** Bins cut on ranks split tied values across bins, which gave labels such as "0–1, 1–2". Fix: bins are cut on values, and duplicate edges are dropped. Effects change slightly, for example Pima pregnancies 0.249 → 0.246.
6. **Axis orientation for pool items.** Pool charts were reoriented by a rule that put a two-level column on x (housing by job). Fix: pool charts and decoys keep the axes the system drew. Answer-key items use the key's required x and y where given.

**What the builder saw.** The builder (Claude, this session) saw the automatic-check and replication output while debugging the fixes above, and the identities of items, decoys and answer-key items. The builder has not opened rater 2's labels. Rater 1 has seen none of it.

## Both raters saw the same materials

Checked by script ([`pilot_materials/materials_check.txt`](pilot_materials/materials_check.txt)). Both packets hold the same 36 item codes: 33 items and 3 practice items. For every item the chart image is byte-identical. The dataset line, column descriptions, n and effect text are identical apart from whitespace, and the rubric text is identical. Rater 2's working copy matches the generated text packet file for file. Josh's copy in project files matches the generated HTML.

Differences between the raters, by design or by format:

- **Order.** Each rater has their own random order (seeds 101 and 202).
- **Format.** Rater 1 has an HTML page; rater 2 has Markdown plus PNG files.
- **Practice reference labels.** In rater 1's packet they sit behind a click, to open after choosing. In rater 2's they are printed in full.
- **Timing and blinding check.** Only rater 1 is timed (from the page's timestamps) and does the blinding check. Rater 2 cannot guess between systems it was never told about.
- **Instructions.** Rater 2 received the prompt in `rater2_prompt.txt`.

## Scoring rules (fixed before rater 1's labels)

Over the 33 items. "Valid" means valid but trivial or valid finding. "Rejected" means artifact or no real relationship.

| Criterion (from the protocol) | Computed as | Go if |
|---|---|---|
| Median time per item | Rater 1's first-label timestamps in presentation order; gaps between consecutive items, ignoring gaps over 10 minutes (breaks); also Josh's own estimate | ≤ 90 s |
| Decoys rejected, per rater | Rejected labels on the 5 decoys | ≥ 4 of 5 |
| Answer-key items labelled valid, per rater | Valid labels on the 5 answer-key items | ≥ 4 of 5 |
| Agreement | Cohen's κ, "valid finding" against every other label, over all 33 items, before any discussion | ≥ 0.50 |
| Blinding | Share of answered blinding items where rater 1 picked the system that listed it | ≤ 65% |
| Missing information | Items where either rater's reason, or rater 2's report, says the packet lacked something needed | 0 after the packet is fixed |

Also reported, without a threshold:

- κ on all four labels, and Gwet's AC1 on the binary split, each with a bootstrap 95% interval (2,000 resamples over items, seed 20261213);
- every disagreement, with both labels, both reasons and the automatic label;
- how the automatic checks line up with each rater:
    - items a hard check made "artifact": share each rater called artifact;
    - items a hard check made "valid but trivial": share each rater called trivial;
    - items made "not supported": share each rater called "no real relationship";
- the share of each rater's labels marked unsure;
- rubric ambiguities, from the reasons, the unsure marks and rater 2's report.

**Decision rule.**

- **Go:** every criterion in the table is met.
- **Stop:** either rater rejects 2 or fewer of the 5 decoys, or labels 2 or fewer of the 5 answer-key items valid, or κ < 0.20, or blinding is above 80%. Any of these means the rubric or the packet does not measure what it should.
- **Revise:** anything in between. The rubric or packet is changed under a new written version and tested on new items. The pilot items are not relabelled to improve these numbers. They are labelled again only as the main run's planned test–retest, at least a week later.

Pilot labels are not results. Valid@k is not computed from them.
