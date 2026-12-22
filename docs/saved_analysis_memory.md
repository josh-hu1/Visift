# Saved analyses: memory limits

Reopening a `.visift` file on a small hosted app can run it out of memory. This
note records the limits that lower that risk, what was measured, and what the
measurements don't show.

**In short:** the highest peak observed after the limits were added was
**623 MiB (653 MB)**. That is the highest of a handful of files, each reopened
once on a freshly started app. It is not an upper bound for every file the
limits accept.

## Budget

- Streamlit Community Cloud lists **690 MB minimum and 2.7 GB maximum** memory
  per app ("as of February 2024", and subject to change without notice:
  [Manage your app](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app)).
  **How much the hosted Visift app gets is unknown.** The minimum was used as
  the planning figure.
- Visift idles at about 270 MiB with the default sample.
- Two large uploads peaked at 605 MiB (100,000 × 50 numbers, 42 MB CSV) and
  688 MiB (100,000 rows of long text, 48.5 MB CSV). The second is 721 MB, so
  it is already over 690 MB.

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
- **Full-precision random floats** (17 significant digits) fit up to about
  3.4 million cells, for example 100,000 × 34. The full 100,000 × 50 table
  (103 MB of JSON) is refused at Save: "This analysis is too large to save:
  reopening it would need more memory than Visift allows. Choose fewer
  columns, then save again."
- **Text** fits up to 64 MiB of JSON, about the text of a 64 MB CSV.

**Older files:** a file saved between PR #89 (which allowed 300 MiB unpacked)
and these limits (PR #90) can be over them, even though Visift wrote it. It is
refused with the reason, and the original data has to be loaded and saved
again. There is no conversion.

## Measurements

Peak resident memory (VmHWM) of the Streamlit server process, in MiB. Each
case used a freshly started server. A browser loaded the app (the default
sample), then reopened the file and waited for the analysis to finish or the
file to be refused. One run per case. Python 3.13, pandas 3.0, Streamlit 1.68,
Linux. The "after" runs used builds of PR #90 made while its limits were being
set, not the merged commit. The merged version unpacks and parses these files
the same way, with one extra size check. It also keeps up to two saved analyses
in its cache, where those builds kept one.

| File | Before (main `732a68d`) | After |
|---|---|---|
| Idle with the default sample | 270 | 270 |
| `messy_customers` (600 × 9) | 273 | 273 |
| 100,000 × 31, text and numbers (7 MB file) | 596 | 571 |
| 100,000 × 50 numbers, 4 decimals (18 MB file) | | 538 |
| 100,000 rows of long text, 47 MiB JSON | | 538 |
| 100,000 × 50 short text (2 MB file) | 633 | accepted, not measured again |
| 100,000 rows of long text, 63 MiB JSON (close to the 64 MiB limit) | | 623 |
| 100,000 rows of long text, 95 MiB JSON | 911 † | refused, 274 |
| 100,000 × 50 full-precision floats (46 MB file) | 727 | refused, 402 * |
| Crafted, 20 M numbers in one list (78 KB file) | refused, 1,134 | refused, 272 |
| Crafted, 10 M empty dicts (29 KB file) | refused, 1,019 | |
| Crafted, a 300 MB string (305 KB file) | refused, 870 | |
| Crafted, numbers just under the new estimate (39 KB file) | | refused, 582 |
| Crafted, empty dicts just under the new estimate (11 KB file) | | refused, 469 |
| Upload: 100,000 × 50 numbers, 42 MB CSV | 605 | (unchanged path) |
| Upload: 100,000 rows of long text, 48.5 MB CSV | 688 | (unchanged path) |

\* This file is refused while unpacking, so most of the rise is probably the
46 MB upload itself.

† Measured on a build of PR #90 that still allowed 100 MiB of text, not on
`732a68d`. It is why the text limit was lowered to 64 MiB. An earlier version
of this table listed it as a measurement of `732a68d`.

"Refused" files show "This saved analysis is too large to reopen: reading it
would need more memory than Visift allows", or for crafted files that pass the
limits but not the schema, "damaged or incomplete".

## What this doesn't show

- **No upper bound.** 623 MiB is the highest peak observed among the files
  tested after the change. Another accepted file, with a different mix of
  columns, could go higher. The 100,000 × 50 short-text file reached 633 MiB
  before the change, is still accepted, and wasn't measured again.
- **Repeated and concurrent use wasn't tested.** Each case was one reopen in one
  session on a fresh process. These measurements don't establish that several
  reopens in a row, or several people at once, are safe. The cache is shared by
  all sessions, and memory isn't always returned after a reopen.
- **Large uploads are still a risk.** The two uploads above peaked at 605 and
  688 MiB. If the hosted app gets only the minimum, a large upload can run it
  out of memory without any saved analysis. PR #90 didn't change the upload
  limits.
- **Other versions may differ.** The estimate was set from measurements on
  CPython 3.13 with pandas 3.0.
