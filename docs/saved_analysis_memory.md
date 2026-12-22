# Saved analyses: memory limits

Reopening a `.visift` file on a small hosted app can run it out of memory. This
note records the limits that lower that risk, what was measured, and what the
measurements don't show.

**In short**, measured on the merged commit `368b8cd`:

- **Reopening:** the highest peak was **634 MiB (664 MB)**, for a 100,000 × 50
  table of short text. That is the highest of a handful of files, each reopened
  on a freshly started app. It is not an upper bound for every file the limits
  accept.
- **Uploading:** a 48.5 MB CSV of long text, which Visift accepts, peaked at
  **689 MiB (722 MB)**. That is **over the 690 MB** planning figure below.

## Budget

- Streamlit Community Cloud lists **690 MB minimum and 2.7 GB maximum** memory
  per app ("as of February 2024", and subject to change without notice:
  [Manage your app](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app)).
  **How much the hosted Visift app gets is unknown.** The minimum was used as
  the planning figure.
- 690 MB is 658 MiB. Peaks below are given in both units (1 MiB = 1.048576 MB).
- Visift idles at about 270 MiB (283 MB) with the default sample.
- Two large uploads peaked at 608 MiB (637 MB), for 100,000 × 50 numbers in a
  42 MB CSV, and 689 MiB (722 MB), for 100,000 rows of long text in a 48.5 MB
  CSV. The second is over 690 MB with no saved analysis involved.

The limits were chosen so that the reopens tested stay below the larger of
those two uploads.

## Limits

Reading happens in two passes over the gzip data. The first keeps nothing: it
counts, chunk by chunk, the unpacked size B, the separators S (`,` and `:`)
and the opening brackets C (`{` and `[`). It stops the file as soon as either
limit is crossed:

| Limit | Value | Why |
|---|---|---|
| Packed file | 50 MB | The upload limit (unchanged). |
| Unpacked JSON (B) | 64 MiB | Text costs more than the estimate once in the app (the table and its cached copy). |
| Parse estimate, 2·B + 40·S + 72·C | 300 MiB | Each separator can be a float with its list slot (about 40 bytes), and each bracket an empty dict (72 bytes). |

Only then is the file unpacked into a buffer of exactly B bytes and parsed. The
text is freed once parsed, and each column's parsed values are freed once that
column is decoded. **Save** checks the same limits, so it never writes a file
that these limits would refuse. Reopening a refused file leaves the analysis on
screen unchanged.

**The estimate covers parsing only. It is not a memory guarantee for the whole
app:** it leaves out the app itself, the uploaded file, cached copies of the
table, the analysis and the charts.

A saved analysis has about one separator per cell and almost no brackets, so
in practice:

- **100,000 × 50 numbers** with up to about 10 characters each (for example
  `101.2345` or `1234.56789`) save and reopen (estimate 280 MiB for the first).
- **Full-precision random floats** (17 significant digits) save up to about
  100,000 × 33. There the 64 MiB limit applies first: 34 columns are refused at
  Save. (An earlier version of this note said 34.) The message is "This analysis
  is too large to save: reopening it would need more memory than Visift allows.
  Choose fewer columns, then save again."
- **Text** fits up to 64 MiB of JSON, about the text of a 64 MB CSV.

**Older files:** a file saved between PR #89 (which allowed 300 MiB unpacked)
and these limits (PR #90) can be over them, even though Visift wrote it. It is
refused with the reason, and the original data has to be loaded and saved
again. There is no conversion.

## Measurements on the merged code

**Commit:** `368b8cdae6bd372a68d15e04d1ee474e85730e75`, 2026-12-22, from a clean
checkout. **Environment:** Linux x86-64 (Ubuntu 24.04, glibc 2.39), 4 cores,
16 GB RAM, CPython 3.13.18, Streamlit 1.68.0, pandas 3.0.5, NumPy 2.5.3,
PyArrow 26.0.1, SciPy 1.18.1, scikit-learn 1.10.0, Plotly 7.2.0, default
allocator settings, serial scoring. This is a development container, not the
hosted app.

**Method:** each run started its own Streamlit server and used one browser
session. The browser loaded the default sample, reopened (or uploaded) the
file, and waited until the recomputed analysis was on screen and no script was
running, or until the file was refused. The peak is the server process's own
high-water mark (VmHWM). It had no child processes, and the browser isn't
counted. Up to three independent servers ran side by side on the machine.

Peaks are **measured**, the highest of the runs listed. Repeat runs of a file
differed by at most 3 MiB. Idle with the default sample, before any file, was at
most 270 MiB (283 MB) over the 37 runs. Uploads and reopens take different paths
through the app, so they are listed separately.

### Reopening a saved analysis

The last two columns are **not memory measurements**: they are the JSON size and
the parse estimate that the limits check, and the estimate leaves out the app's
own 270 MiB and everything after parsing. The 33-column floats and the
half-missing text weren't in earlier versions of this note.

| Case | Result | Peak, MiB | Peak, MB | Runs | JSON, MiB | Parse estimate, MiB |
|---|---|---|---|---|---|---|
| `messy_customers` (600 × 9) | accepted | 274 | 287 | 3 | <1 | <1 |
| 100,000 × 33 full-precision floats (29 MB file) | accepted | 516 | 541 | 3 | 64 | 254 |
| 100,000 rows of long text, 47 MiB JSON | accepted | 539 | 565 | 3 | 47 | 106 |
| 100,000 × 50 numbers, 4 decimals (18 MB file) | accepted | 540 | 567 | 3 | 45 | 280 |
| 100,000 × 31, text and numbers (7 MB file) | accepted | 572 | 600 | 3 | 40 | 198 |
| 100,000 × 50 short text, half missing (0.3 MB file) | accepted | 583 | 611 | 3 | 32 | 256 |
| 100,000 rows of long text, 63 MiB JSON (close to the 64 MiB limit) | accepted | 620 | 650 | 3 | 63 | 138 |
| 100,000 × 50 short text (2 MB file) | accepted | 634 | 664 | 3 | 38 | 267 |
| 100,000 rows of long text, 98 MiB JSON | refused | 274 | 287 | 1 | 98 | 206 |
| 100,000 × 50 full-precision floats (46 MB file) | refused * | 403 | 422 | 1 | 98 | 388 |
| Crafted, 20 M numbers in one list (78 KB file) | refused | 271 | 284 | 1 | 76 | 916 |
| Crafted, 10 M empty dicts (29 KB file) | refused | 272 | 285 | 1 | 29 | 1,125 |
| Crafted, a 300 MB string (305 KB file) | refused | 272 | 286 | 1 | 300 | 599 |
| Crafted, numbers just under the estimate (25 KB file) | refused † | 581 | 609 | 1 | 25 | 298 |
| Crafted, empty dicts just under the estimate (8 KB file) | refused † | 469 | 492 | 1 | 8 | 298 |

\* Refused while unpacking, so most of the rise is probably the 46 MB upload
itself.

† Passes the size limits, then is refused because it isn't a valid saved
analysis.

"Refused" files show "This saved analysis is too large to reopen: reading it
would need more memory than Visift allows", or for the two marked †, "damaged
or incomplete".

### Uploading a data file

These involve no `.visift` file, and the limits above don't apply to them.

| Upload | Result | Peak, MiB | Peak, MB | Runs |
|---|---|---|---|---|
| 100,000 × 50 numbers, 42 MB CSV | accepted | 608 | 637 | 3 |
| 100,000 rows of long text, 48.5 MB CSV | accepted | **689** | **722**, **over 690 MB** | 3 |

## Open issue: large text uploads

The 48.5 MB text upload went 32 MB over the planning figure. If the hosted app
gets only the 690 MB minimum, an upload like it can run the app out of memory.
Limits are unchanged, and nothing has been fixed yet.

**Proposed fix, not merged:** `_read_text` in `src/visift/io.py` decodes the
whole file, then hands pandas an `io.StringIO`, which stores 4 bytes per
character. For UTF-8 files, pandas can read the original bytes instead. Other
encodings would keep today's path. In a scratch copy with only that change
(three runs of the first file, one of the second):

| Upload | Merged code | With the proposed fix |
|---|---|---|
| Long text, 48.5 MB CSV | 689 MiB (722 MB) | 631 MiB (661 MB) |
| 100,000 × 50 numbers, 42 MB CSV | 608 MiB (637 MB) | 511 MiB (536 MB) |

Both files loaded exactly the same table as before. The fix would put the text
upload 29 MB under 690 MB, but it doesn't guarantee that every upload fits: with
it, the peak comes later, once the app also holds a cached copy of the table.
Files between 48.5 MB and the upload limit (50 MiB, or 52.4 MB) weren't tested.

## Target for the upload fix

Set on 2026-12-22, before tuning. The scratch result above (631 MiB, 661 MB) was
already known, and it misses this target.

- **Target:** each of the two upload files above peaks at **621 MB (592 MiB)** or
  less, as the highest of three fresh-process runs of the full
  upload-to-analysis path, in the environment and with the method above.
- **Headroom:** that is 10% (69 MB) under the 690 MB planning figure. Of it, about
  27 MB is for a file at the 52.4 MB upload limit, 8% larger than the 48.5 MB one
  (an estimate: the peak above idle, scaled by 8%), and 16 MB is for the spread
  seen between runs of the scratch copy. The rest is for differences in the
  hosted environment.
- **Unchanged:** the loaded table, the notices and the analysis results.

## What this doesn't show

- **No upper bound.** 634 MiB is the highest reopen peak among the files tested.
  Another accepted file, with a different mix of columns, could go higher. That
  peak is only 26 MB under the 690 MB planning figure.
- **Repeated and concurrent use wasn't tested.** Each run was one reopen or one
  upload in one session on a fresh process. These measurements don't establish
  that several files in a row, or several people at once, are safe. The cache is shared by
  all sessions, and memory isn't always returned after a reopen.
- **The hosted app wasn't measured.** Its allocation is unknown, and its Python
  version, libraries and memory allocator may differ from the ones above.
- **Other versions may differ.** The estimate was set from measurements on
  CPython 3.13 with pandas 3.0.

## Historical measurements (2026-12-15)

Kept for the record. **These are not results for the merged code**; use the
tables above for that. Peaks in MiB, one run per case (two for the 4-decimal
numbers). "Before" is main at `732a68d`. "After" used builds of PR #90 made
while its limits were being set.

Reopening:

| File | Before (main `732a68d`) | After |
|---|---|---|
| Idle with the default sample | 270 | 270 |
| `messy_customers` (600 × 9) | 273 | 273 |
| 100,000 × 31, text and numbers (7 MB file) | 596 | 571 |
| 100,000 × 50 numbers, 4 decimals (18 MB file) | | 538 |
| 100,000 rows of long text, 47 MiB JSON | | 538 |
| 100,000 × 50 short text (2 MB file) | 633 | accepted, not measured then |
| 100,000 rows of long text, 63 MiB JSON (close to the 64 MiB limit) | | 623 |
| 100,000 rows of long text, 98 MiB JSON | 911 † | refused, 274 |
| 100,000 × 50 full-precision floats (46 MB file) | 727 | refused, 402 * |
| Crafted, 20 M numbers in one list (78 KB file) | refused, 1,134 | refused, 272 |
| Crafted, 10 M empty dicts (29 KB file) | refused, 1,019 | |
| Crafted, a 300 MB string (305 KB file) | refused, 870 | |
| Crafted, numbers just under the new estimate (25 KB file) | | refused, 582 |
| Crafted, empty dicts just under the new estimate (8 KB file) | | refused, 469 |

\* This file is refused while unpacking, so most of the rise is probably the
46 MB upload itself.

† Measured on a build of PR #90 that still allowed 100 MiB of text, not on
`732a68d`. It is why the text limit was lowered to 64 MiB.

Uploading (main at `732a68d`; PR #90 didn't change this path):

| Upload | Peak |
|---|---|
| 100,000 × 50 numbers, 42 MB CSV | 605 |
| 100,000 rows of long text, 48.5 MB CSV | 688 |
