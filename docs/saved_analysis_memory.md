# Saved analyses: memory limits

Reopening a `.visift` file has to fit in a small hosted app. This note records
how much memory reopening takes, what the limits are, and what they cost.

## Budget

- Streamlit Community Cloud lists **690 MB minimum and 2.7 GB maximum** memory
  per app ("as of February 2024", and subject to change without notice:
  [Manage your app](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app)).
  The memory the hosted Visift app actually gets isn't visible from outside,
  so the limits assume the minimum.
- Visift idles at about **270 MB** (Streamlit, pandas, Plotly, scikit-learn
  and the default sample's analysis).
- Uploading the largest tables Visift already accepts peaks at **605 MB**
  (100,000 × 50 numbers, 42 MB CSV) and **688 MB** (100,000 rows of long text,
  48.5 MB CSV).

So the target is: **no saved analysis, accepted or refused, takes more memory
to reopen than uploading the largest table does**, and a file over the limits
is refused before it costs anything.

## Limits

Reading happens in two passes over the gzip data. The first keeps nothing: it
counts, chunk by chunk, the unpacked size B, the separators S (`,` and `:`)
and the opening brackets C (`{` and `[`). It stops the file as soon as either
limit is crossed:

| Limit | Value | Why |
|---|---|---|
| Packed file | 50 MB | The upload limit (unchanged). |
| Unpacked JSON (B) | 64 MiB | Text columns cost about 2–3 × B in the app (text, parsed strings, the table and its cached copy). |
| Parse estimate, 2·B + 40·S + 72·C | 300 MiB | Each separator can be a float with its list slot (about 40 bytes), and each bracket an empty dict (72 bytes). |

Only then is the file unpacked into a buffer of exactly B bytes and parsed. The
text is freed once parsed, and each column's parsed values are freed once that
column is decoded. **Save** checks the same limits, so it never writes a file
that reopening would refuse. Reopening a refused file leaves the analysis on
screen unchanged.

A saved analysis has about one separator per cell and almost no brackets, so
in practice:

- **100,000 × 50 numbers** with up to about 10 characters each (for example
  `101.2345` or `1234.56789`) save and reopen (estimate 280 MiB for the first).
- **Full-precision random floats** (17 significant digits) fit up to about
  3.4 million cells, for example 100,000 × 34. The full 100,000 × 50 table
  (103 MB of JSON) is refused at Save: "This analysis is too large to save:
  reopening it would need more memory than Visift allows. Choose fewer
  columns, then save again."
- **Text** fits up to 64 MiB of JSON, about the text of a 64 MB CSV.

Files written before these limits (PR #89 allowed 300 MB unpacked and 4
separators and 2 brackets per cell) can be over them. They are refused with
the reason and "Reopen the original data and save the analysis again".

## Measurements

Peak resident memory (VmHWM) of the Streamlit server process, in MiB. Each
case used a freshly started server. A browser loaded the app (the default
sample), then reopened the file and waited for the analysis to finish or the
file to be refused. Python 3.13, pandas 3.0, Streamlit 1.68, Linux.

| File | Before (main `732a68d`) | After |
|---|---|---|
| Idle with the default sample | 270 | 270 |
| `messy_customers` (600 × 9) | 273 | 273 |
| 100,000 × 31, text and numbers (7 MB file) | 596 | 571 |
| 100,000 × 50 numbers, 4 decimals (18 MB file) | | 538 |
| 100,000 rows of long text, 47 MiB JSON | | 538 |
| 100,000 rows of long text, 63 MiB JSON (the most accepted) | | 623 |
| 100,000 rows of long text, 95 MiB JSON | 911 | refused, 274 |
| 100,000 × 50 full-precision floats (46 MB file) | 727 | refused, 402 * |
| Crafted, 20 M numbers in one list (78 KB file) | refused, 1,134 | refused, 272 |
| Crafted, 10 M empty dicts (29 KB file) | refused, 1,019 | |
| Crafted, a 300 MB string (305 KB file) | refused, 870 | |
| Crafted, numbers just under the new estimate (39 KB file) | | refused, 582 |
| Crafted, empty dicts just under the new estimate (11 KB file) | | refused, 469 |
| Upload: 100,000 × 50 numbers, 42 MB CSV | 605 | (unchanged path) |
| Upload: 100,000 rows of long text, 48.5 MB CSV | 688 | (unchanged path) |

\* The 46 MB upload itself (held by Streamlit and hashed for the cache) costs
about 130 MB before Visift reads it; any 46 MB upload does.

"Refused" files show "This saved analysis is too large to reopen: reading it
would need more memory than Visift allows", or for crafted files that pass the
limits but not the schema, "damaged or incomplete". The most any file now
takes is 623 MiB, below the 688 MiB of the largest text upload. Before, a 78 KB
file took 1,134 MiB.

## What is left

- The worst accepted reopen (623 MiB) and the largest uploads (605–688 MiB)
  sit close to the 690 MB minimum. If the hosted app gets only the minimum,
  the largest tables can exceed it whichever way they arrive; that is a
  property of the upload limits, not of saved analyses.
- The estimate was measured on CPython 3.13 with pandas 3.0. Other versions
  allocate somewhat differently.
- Two people reopening at once each take their own share.
