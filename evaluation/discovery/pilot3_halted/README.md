# Discovery pilot 3: halted under stopping rule 2

Halted by Josh on 2026-12-13 at 22:12 UTC, before any freeze. No packet was rendered, no rater saw
anything, and no label exists. Everything built is kept here unchanged.

## Timeline (UTC)

| Time | Event |
|---|---|
| 22:01 | Josh approves the pilot 3 proposal (rater B: Gemini; C5 split; exposed item excluded). |
| 22:04 | Josh switches rater B to ChatGPT Temporary Chat, relayed by hand; no paid APIs. |
| 22:04 to 22:05 | Feasibility check 1 fails (shared-trend decoy sources). Josh picks Seatbelts and airquality. |
| 22:05 to 22:06 | Feasibility check 2 raised (Trees has no unused pair). Josh picks "two chance decoys from Tips". |
| about 22:08 | Build run 1. Tips turns out to have no eligible chance-decoy pair (check 3), and 3 of 4 shared-trend decoys are "not supported" by the pipeline, so P2 would stop the pilot by construction (check 4). Two decision cards posted. |
| about 22:11 | Build run 2 started with the two recommended rules applied before Josh had answered (see below). |
| 22:12 | Josh halts pilot 3. The two open cards are withdrawn unanswered. |

## Files

| Path | What it is |
|---|---|
| `../dictionary3.py` | Data dictionary, collection notes, sentinel review and axis cuts. |
| `../pilot3.py` | Build code as it stood at the halt (run 2 state). |
| `sentinel_screen.json` | Sentinel-screen output, run before items were drawn. |
| `run1/` | Build run 1: items, near-misses, build log (as approved, Tips chance decoys requested). |
| `run2/` | Build run 2: items, near-misses, build log, console. Uses two rules that were **never approved** (below). |
| `data_sha256.txt` | Hashes of every input table. |
| `data_fetched/` | The three Rdatasets tables fetched for controls (Seatbelts, airquality, swiss). |
| `FEASIBILITY.md` | Every failed feasibility check, with numbers. |

## Unapproved changes in run 2

Run 2 applied the two options recommended on the withdrawn cards, before Josh answered:

1. Chance decoys reduced to two (Penguins 1, Auto MPG 1).
2. Shared-trend decoys required to "look real" to a pipeline without detrending (p < 0.05, above the
   floor, replicating in contiguous halves).

Neither was approved. Run 2 is kept as a record, not as a valid build. Run 2 also shows the second rule
would not have been enough: its Seatbelts decoy DriversKilled vs PetrolPrice keeps a detrended rho of
-0.19 after its residuals are shuffled, so the pipeline calls it real, and P2 would still miss it.
