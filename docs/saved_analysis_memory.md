# Saved analyses: memory limits

Reopening a `.visift` file on a small hosted app can run it out of memory. This
note records the limits that lower that risk, what was measured, and what the
measurements don't show.

**In short:**

- **Reopening** (measured on `368b8cd`): the highest peak was **634 MiB
  (664 MB)**, for a 100,000 × 50 table of short text. That is the highest of a
  handful of files, each reopened on a freshly started app. It is not an upper
  bound for every file the limits accept. On `b6a54d9` the same file peaks at
  524 MiB (549 MB), and on `937fc6e` at 419 MiB (439 MB).
- **Uploading** (measured on `86b1333`): a 48.5 MB CSV of long text peaked at
  **460 MiB (482 MB)** on pandas 3.0 and 433 MiB (454 MB) on pandas 2.3. Before the
  upload fix it was 689 MiB (722 MB) on pandas 3.0, over the 690 MB planning
  figure below. This isn't an upper bound for every upload either.
- **Uploading over an analysis that is on screen** (measured on `b6a54d9`): both
  tables are in memory until the new analysis replaces the current one. The
  highest peak was **580 MiB (608 MB)**, with a reopened 100,000 × 50 table of
  short text and four pinned charts on screen, and a 48.5 MB CSV of long text
  uploaded over it. Before (`054b077`) it was 812 MiB (851 MB), with a 42 MB CSV of
  numbers. This isn't an upper bound for every pair of files either
  ([details](#uploading-over-an-analysis-that-is-on-screen)).
- **Saving** (measured on `8df1851`): the file is written in pieces, so that saving
  adds little to what is already in memory. The highest peak was **520 MiB
  (545 MB)**, while a second large table was open in **Check your data**. Before
  that, on `b6a54d9`, it was 764 MiB (801 MB), over the planning figure
  ([details](#saving)).
- **Several large files in a row** (measured on `256e3a6`): a session keeps the
  analysis on screen and the file being checked, not the files it had open before. Six
  uploads after three reopened analyses peaked at **568 MiB (596 MB)** instead of
  926 MiB (971 MB). The third of the reopened analyses still peaked at 699 MiB (733 MB),
  over the planning figure ([details](#several-large-files-in-a-row)).
- **Reopening several large analyses in a row** (measured on `937fc6e`): five in a row
  peaked at **546 MiB (572 MB)** instead of 713 MiB (748 MB). A file's values are no
  longer all in memory as Python objects
  ([details](#reopening-several-large-analyses-in-a-row)).
- **Long text with an emoji in every row** (measured on `6739a60`): 62 MiB of it in a
  saved analysis peaked at **436 MiB (457 MB)** when that was reopened, and at **524 MiB
  (549 MB)** as the third one in a row. A 48.5 MB CSV of it peaked at **436 MiB (457
  MB)** on pandas 3.0 and 565 MiB (592 MB) on pandas 2.3. Before, on `248a15a`, all of
  these were over the target and the planning figure: 850, 931, 805 and 753 MiB. **Two
  such tables at once can still go over both**: up to **773 MiB (811 MB)** if pandas 2
  loaded or saved them ([details](#long-text-with-an-emoji-in-every-row)).

## Current figures

Peaks of the whole app on `6739a60aa0bf84fc122812a15931df0aa514a0da`, which has all of the
changes above: the highest of three runs, each on a fresh server and in one session. The
environment and the method are those of [Uploading over an analysis that is on
screen](#uploading-over-an-analysis-that-is-on-screen), with pandas 3.0.5. All of them are
under the target of 592 MiB (621 MB). That says something about these files only. Two large
files with an emoji in every row still go over it with pandas 2
([below](#long-text-with-an-emoji-in-every-row)), and others may as well
([below](#what-this-doesnt-show)).

| Steps | Highest, MiB (MB) | All runs |
|---|---|---|
| Reopen a saved analysis (100,000 × 50 short text), pin four charts, upload 42 MB of numbers, **Analyze**, replace | 509 (534) | 505, 506, 509 |
| The same with 48.5 MB of long text | 513 (538) | 510, 511, 513 |
| Save the 42 MB of numbers | 415 (435) | 413, 414, 415 |
| Save them with the long text open in **Check your data** | 519 (544) | 519, 519, 519 |
| Save the 48.5 MB of long text | 420 (440) | 419, 420, 420 |
| Save it with the numbers open in **Check your data** | 455 (478) | 454, 455, 455 |
| Reopen five saved analyses in a row, each over the one before, the first with four pinned charts | 500 (524) | 497, 498, 500 |
| Reopen a saved analysis with 62 MiB of long text that has an emoji in every row | 436 (457) | 434, 434, 436 |
| Reopen it after two other analyses of long text | 524 (549) | 521, 521, 524 |
| Upload a 48.5 MB CSV of such text, **Analyze**, pin | 436 (457) | 434, 435, 436 |

The rows about long text with an emoji were also measured on pandas 2.3.3 and 3.1.2
([below](#long-text-with-an-emoji-in-every-row)): the highest is 565 MiB (592 MB), for the
upload on pandas 2.3.3.

On Python 3.12.3 with the same library versions, the first two rows peaked at 544
(571) and 555 (582) on `256e3a6`, one run each.

Using the app meanwhile added little on `256e3a6`, one run each. Three clicks while the
numbers were analyzed, with the long text on screen, gave 473 (496) for that step, against
463 to 473 without clicks. Three clicks while the long text was read as the first file gave
457 (479), against 443 at most.

## Budget

- Streamlit Community Cloud lists **690 MB minimum and 2.7 GB maximum** memory
  per app ("as of February 2024", and subject to change without notice:
  [Manage your app](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app)).
  **How much the hosted Visift app gets is unknown.** The minimum was used as
  the planning figure.
- 690 MB is 658 MiB. Peaks below are given in both units (1 MiB = 1.048576 MB).
- Visift idles at about 270 MiB (283 MB) with the default sample.

The limits below were chosen before the upload fix, so that the reopens tested
stayed under the larger of two uploads: 608 MiB (637 MB) for a 42 MB CSV of
numbers and 689 MiB (722 MB) for a 48.5 MB CSV of long text.

## Limits

Reading happens in two passes over the gzip data. The first keeps nothing: it
counts, chunk by chunk, the unpacked size B, the separators S (`,` and `:`)
and the opening brackets C (`{` and `[`). It stops the file as soon as either
limit is crossed:

| Limit | Value | Why |
|---|---|---|
| Packed file | 50 MB | The upload limit (unchanged). |
| Unpacked JSON (B) | 64 MiB | Text costs more than the estimate once in the app (when this was set, the table and a cached copy). |
| Parse estimate, 2·B + 40·S + 72·C | 300 MiB | Each separator can be a float with its list slot (about 40 bytes), and each bracket an empty dict (72 bytes). |

Only then is the file unpacked into a buffer of exactly B bytes and parsed. A
column is decoded as soon as the parser has read it, and its parsed values are
freed. That is done for at most 50 columns of at most 100,000 rows. Long text and
nested values wait until the text of the file is freed, because decoding copies
them. Everything in the file is checked after the parsing, and nothing is kept
unless all of it is valid. **Save** checks the same limits, so it never writes a
file that these limits would refuse. Reopening a refused file leaves the analysis
on screen unchanged.

**The estimate covers parsing only. It is not a memory guarantee for the whole
app:** it leaves out the app itself, the uploaded file, other tables in memory,
the analysis and the charts.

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

## Measurements before the upload fix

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

These involve no `.visift` file, and the limits above don't apply to them. The
next section has the results after the fix.

| Upload | Result | Peak, MiB | Peak, MB | Runs |
|---|---|---|---|---|
| 100,000 × 50 numbers, 42 MB CSV | accepted | 608 | 637 | 3 |
| 100,000 rows of long text, 48.5 MB CSV | accepted | **689** | **722**, **over 690 MB** | 3 |

## The upload fix

The 48.5 MB text upload went 32 MB over the 690 MB planning figure. No upload
limit was lowered; three allocations in the upload path were removed instead:

1. **Reading the text.** The file was decoded whole and handed to pandas as an
   `io.StringIO`, which stores 4 bytes per character. pandas now reads the
   uploaded bytes through a wrapper that decodes as it goes.
2. **Caching the table.** `st.cache_data` serialized the table, which briefly took
   several times its size. The cached table was then shared through
   `st.cache_resource` instead. Since #99 its session keeps it
   ([below](#what-the-app-keeps-in-memory-and-who-shares-it)).
3. **Checking for amounts such as "$1,200".** The check kept every value it
   couldn't read, though it only needs their count and the first one.

**Target**, set on 2026-12-22 before tuning, when a scratch version of step 1 alone
was known to reach 631 MiB (661 MB):

- Each of the two upload files peaks at **621 MB (592 MiB)** or less, as the
  highest of three fresh-process runs of the full upload-to-analysis path, in the
  environment and with the method above.
- That leaves 10% (69 MB) of headroom under 690 MB. About 27 MB of it is for a
  file at the 52.4 MB upload limit, 8% larger than the 48.5 MB one (an estimate:
  the peak above idle, scaled by 8%), and 16 MB is for the spread seen between
  runs of the scratch version. The rest is for differences in the hosted
  environment.

**Result**, measured on commit `86b1333861b4207600fcc1964d84386a6924635d` with the
same files and method, on both supported pandas lines. Each number is the highest
of three runs, and runs of a file differed by at most 5 MiB:

| Upload | Before (`368b8cd`), pandas 3.0.5 | After, pandas 3.0.5 | After, pandas 2.3.3 | Target: 592 MiB (621 MB) |
|---|---|---|---|---|
| 100,000 rows of long text, 48.5 MB CSV | 689 MiB (722 MB) | **460 MiB (482 MB)** | **433 MiB (454 MB)** | met on both |
| 100,000 × 50 numbers, 42 MB CSV | 608 MiB (637 MB) | **507 MiB (531 MB)** | **512 MiB (536 MB)** | met on both |

The pandas 2.3.3 runs used the same Python, Streamlit, NumPy and PyArrow versions
as the others. The code before the fix wasn't measured on pandas 2, and no other
pandas 2 version was measured.

The loaded tables, notices and analysis results are the same as before. Reopening
a saved analysis takes a different path, which this didn't change.

## Uploading over an analysis that is on screen

An uploaded table is checked before it is analyzed, and the current analysis
stays on screen until the new one is ready ([design](upload_preview.md)). So the
table on screen, the uploaded table and, while it is being computed, the new
analysis are in memory together. Two tables were already kept before that,
because a cache held the last four uploads.

**Commit:** `b6a54d9193a11a3d10d113f8fa5afd86bf000bc5`, 2026-12-23, and
`main` at `054b077d5b2811bc264825658b5a5fe8b3c2b30e`, from clean checkouts.
**Environment:** the one listed under "Measurements before the upload fix", with no
memory limit set on the server.

**Method:** each run started its own server and used one browser session. It
loaded the first table and analyzed it, pinned charts until the board was full
(four) or had every chart there was (long text gives one), uploaded the second
table, clicked **Analyze**, waited until its analysis had replaced the first, and
pinned its charts. On `main`, the second table was analyzed as soon as it was
uploaded. The server's high-water mark (VmHWM) was reset after each step, so each
step has its own peak. Up to four servers ran side by side on the machine.

**Target**, set before tuning and the same as for the upload fix: 592 MiB (621 MB)
or less, as the highest of three runs. That is 10% under the planning figure,
658 MiB (690 MB).

Peaks in MiB, with MB in brackets, on pandas 3.0.5, the highest of three runs.
"Highest" is over all steps, with the first table's own load and the pinning.

| Uploaded over the reopened table | Draft open | **Analyze** | Highest (all three runs) | Highest on `main`, one run |
|---|---|---|---|---|
| 42 MB of numbers | 528 (554) | 546 (573) | 558 (585) (550, 551, 558) | **812 (851)**, over |
| 48.5 MB of long text | 562 (589) | 570 (598) | 580 (608) (557, 559, 580) | **782 (820)**, over |

The uploads are the two above, and the reopened table is the 100,000 × 50 short text
that gave the highest reopen peak. Reopening it by itself now peaks at 524 (549)
instead of 634 (664). The other saved files weren't measured again. An upload over
another upload peaked lower: at most 587 (616) before copies 2 to 5 below were
removed, and it wasn't measured again.

Both tables are still kept until the new analysis is complete. What went away are
copies that the result doesn't need:

1. **More than one reopened table.** `st.cache_data` stored a serialized copy
   (55 MiB for this file) and built another table (about 71 MiB) for every rerun, and
   with charts pinned several were in memory at once. The table is now kept once,
   and each rerun gets a shallow copy.
2. **Two copies of the uploaded file at every rerun**: the uploader returns a copy,
   and Streamlit made another to work out the cache's key. The app now reads the
   file in the session's state.
3. **Copies of a loaded table while it is cleaned.** Loading the numbers now adds
   59 MiB instead of 160.
4. **Copies of all numeric columns** in the check for columns that two others
   determine. For the numbers it now adds 45 MiB instead of 121.
5. **The correlation overview** was worked out again at every rerun, from copies of
   all numeric columns: 83 MiB for the numbers, and 124 on pandas 2.3. It is now
   worked out once per analysis, from one set of ranks, which takes about 26 MiB.
6. **Converted copies of text columns**, on pandas 2 only (see below).

Loaded tables, notices, analysis results and correlation overviews are the same as
on `main` for 309 files and generated tables, on pandas 3.0.5 and 2.3.3.

**On pandas 2.3.3** (what pip installs on Python 3.10; pandas 3 needs 3.11),
reopening the short text peaked at 842 MiB (883 MB) by itself on `main`. pandas 2 keeps
the `.str` accessor on a Series, which makes a reference cycle, so a converted copy of
every text column stayed in memory until Python's garbage collector ran. The copies
are now freed at once: profiling 50 text columns adds 14 MiB instead of 216. All the
steps above now peak at 563 MiB (591 MB) with the numbers and 524 MiB (549 MB) with
the long text, one run each.

### Saving

**Save analysis** isn't one of the steps above. It used to build the whole file in
memory: every value as a Python object, then the text, then the packed file. Now it
encodes, checks and packs 10,000 rows of a column at a time. The saved text is the
same as before, byte for byte.

Memory that writing the file adds, in MiB (MB), the highest of at least three fresh
processes without the app:

| Table | Before | Now |
|---|---|---|
| 42 MB of numbers | 293 (307) | 20 (21) |
| 48.5 MB of long text | 220 (231) | 14 (15) |

Peaks of the whole app while saving, in MiB (MB), with the board full (four pinned
charts, or the only one that the long text has). The method and the environment are
the ones above. Before is `b6a54d9`, one run. Now is
`8df1851b4be8eb581063815bc9b567b7b3b08e5b`, the highest of three runs. They differed
by at most 8 MiB.

| Saved | Also in memory | Before | Now |
|---|---|---|---|
| 42 MB of numbers | nothing else | 662 (694), over | 415 (435) |
| 42 MB of numbers | the long text, open in **Check your data** | 764 (801), over | 520 (545) |
| 48.5 MB of long text | nothing else | 586 (615) | 428 (448) |
| 48.5 MB of long text | the numbers, open in **Check your data** | 646 (677) | 469 (492) |

## What the app keeps in memory, and who shares it

| What | Shared by | Kept |
|---|---|---|
| What was read from the file in the uploader: a table or a saved analysis | one session | while the file is in the uploader; of a workbook, the sheet that Visift picked and the one chosen last |
| The uploaded table in **Check your data**, with its choices | one session | while its file is in the uploader |
| The analysis on screen, with its settings and pins | one session | until another replaces it, or the session ends |
| Analysis results | one session | the last 4 |
| Column profiles, for the outcome picker: names, counts, ranges, averages and most frequent values | all sessions | the 16 used most recently |

- **Separate data.** No session can get another's table, or push it out of memory.
  Two sessions that load the same file have a table each. A column profile is found
  only by every row of the table, its column names and types (of a categorical column,
  also its categories), and the types that were set. Analysis results are found the same
  way, and by the outcome.
- **One table per file.** The first three rows above hold the same table, not copies
  of it, unless columns were left out. App code must not change its values in place.
- **Read once.** When the app is used while a file is still read, Streamlit starts the
  next run beside the one that reads it. That run waits for the file, instead of
  reading it as well.
- **Not freed at once.** The table that was replaced goes at the session's next
  rerun. Streamlit keeps a session that ended for at least two minutes, in case the
  browser comes back, and then until another session ends (`MemorySessionStorage` in
  Streamlit 1.57 and 1.68). Its tables go at Python's next garbage collection after
  that. Freed memory isn't always returned to the system. The app doesn't write any of
  this to disk.

### Several large files in a row

Up to #98, a cache shared by all sessions kept the four uploads and two reopened
analyses used most recently. That had two costs:

- **Memory** for tables that nobody was using, also after their sessions had ended.
- **Time**, with more sessions than places in the cache: each session's click pushed
  another's file out, so every click read a file again. With six sessions that each
  had a small upload open, that happened on 18 of 18 reruns. Now it never does.

One session loaded nine large files, one after another, and then a sample: on
`8df1851b4be8eb581063815bc9b567b7b3b08e5b` (before) and on
`256e3a63d5447eaaa70b77c0bae22d190e328047` (now), 2026-12-23, one run each, with the
environment and the method of [Uploading over an analysis that is on
screen](#uploading-over-an-analysis-that-is-on-screen). "Tables" are those of 50,000
rows or more that were in the server's memory once the file was on screen, in MiB.
Peaks are in MiB (MB).

| In this order | Peak before | Tables | Peak now | Tables |
|---|---|---|---|---|
| Reopened: short text, then four pins | 524 (549) | 55 | 521 (547) | 55 |
| Reopened: another | 627 (658) | 111 | 627 (657) | 111 |
| Reopened: another | 710 (744), over | 111 | 699 (733), over | 111 |
| Uploaded: 42 MB of numbers | 663 (695), over | 149 | 562 (590) | 94 |
| Uploaded: 48.5 MB of long text | 759 (795), over | 197 | 540 (567) | 86 |
| Uploaded: other numbers | 774 (812), over | 235 | 554 (581) | 86 |
| Uploaded: other long text | 867 (909), over | 284 | 568 (596) | 86 |
| Uploaded: other numbers, then four pins | 865 (907), over | 284 | 533 (559) | 86 |
| Uploaded: other long text | 926 (971), over | 284 | 563 (590) | 86 |
| The Titanic sample | 853 (895), over | 284 | 500 (524) | 48 |

- **The uploads** peaked at 568 MiB (596 MB) instead of 926 MiB (971 MB). What is
  left is the table on screen and, until the next rerun, the one it replaced.
- **Reopening** a second large analysis in a row went over the target, and a third one
  over the planning figure, before and after this change. The cache wasn't the reason.
  [The next section](#reopening-several-large-analyses-in-a-row) has what was, and what
  has changed since.
- **Nothing had changed the cached tables.** After all steps, the last four uploads and
  two reopened analyses in the cache had the same contents as the files when they are
  read on their own. So has the session's table now.
- **Four visitors, one after another**: each loaded one of the uploads in a new tab,
  which was closed 130 s before the next one came. The app peaked at 719 MiB (754 MB)
  before and 645 MiB (677 MB) now, under the planning figure but over the target
  for one session. After the last visitor had left, the cache still held all four
  tables (173 MiB). Now one was left (48 MiB), until Python's next garbage collection.
- **Single runs vary.** The same steps on an earlier commit of #99 (`9877ddd`) peaked at
  562 MiB for the uploads, 716 for the third reopened analysis and 624 for the four
  visitors.

### Reopening several large analyses in a row

The parser used to build every value of a file as a Python object before the first column
was decoded, which took several times the memory of the table. That came on top of the
analysis on screen, and of memory that was freed but not returned to the system. Two
things changed. The parser is still Python's own `json`.

- **A column is decoded as soon as the parser has read it**, and its values are freed
  before the next column is read. `json` calls a function with every object that it has
  finished (`object_hook`).
- **A few wide characters no longer make all of the text larger.** Python holds a text at
  one byte per character, but at two if it has one curly quote or €, and at four if it has
  one emoji. The text of the whole file is in memory while it is parsed, and Visift's own
  notes about a file have curly quotes. If a file had few such characters, at most one for
  every 32 bytes, they were written as JSON's escapes before the parsing (`\u201c` for a
  curly quote). Since then, the parser gets the UTF-8 of the file instead, which also helps
  if there are many ([below](#long-text-with-an-emoji-in-every-row)).

One session reopened five saved analyses of 100,000 × 50 in a row, each over the one
before: on `256e3a63d5447eaaa70b77c0bae22d190e328047`, the code of `main` until this
change (before), and on `937fc6e5ba8174b39ecace43772ba575d940e8b3` (now), 2026-12-23, with
the environment and the method of [Uploading over an analysis that is on
screen](#uploading-over-an-analysis-that-is-on-screen). Peaks are in MiB (MB), the highest
of three runs.

| In this order | Before | All three | Now | All three |
|---|---|---|---|---|
| Short text, then four pinned charts | 525 (550) | 524, 525, 525 | 419 (439) | 413, 414, 419 |
| Other short text | 635 (666), over the target | 623, 630, 635 | 506 (530) | 496, 503, 506 |
| Other short text | 713 (748), over 690 MB | 699, 700, 713 | 545 (571) | 534, 540, 545 |
| Other short text | 713 (747), over 690 MB | 700, 702, 713 | 546 (572) | 527, 542, 546 |
| Numbers | 643 (674), over the target | 636, 642, 643 | 520 (545) | 500, 500, 520 |

All of them now stay under the target, 592 MiB (621 MB).

Other files, one run each before and now:

| Reopened | Before | Now |
|---|---|---|
| Four of the short texts in a row, each with one of Visift's notes with curly quotes | 782 (820), over 690 MB | 547 (573) |
| The same, each with one emoji | 826 (866), over 690 MB | 543 (569) |
| Long text, 63 MiB JSON | 454 (476) | 451 (472) |
| Then the same with one emoji in it | 803 (842), over 690 MB | 515 (540) |
| Then other long text, 62 MiB JSON, with an emoji in every row | 1512 (1586), over 690 MB | 1516 (1590), over 690 MB |

- **The same tables.** After every run, the table on screen had the same contents as its
  file when it is read on its own. The old and the new reader gave the same table and
  settings, or the same reason for refusing the file, for 91 saved and broken files from
  earlier work, 1,200 random tables of up to 25 column types and 10,000 damaged or crafted
  files. The escapes gave the same as the text without them for 3.9 million short texts.
- **Refused files.** A file that is damaged or unusual is read again as a whole, so the
  reasons are the same as before. Nothing is kept until its text is known to be valid
  JSON. With one of the tables above and four pinned charts on screen, three damaged
  versions of a file were refused: one cut in half, one whose text ends after the table,
  and one with a wrong last value. The table on screen and its pins stayed the same. That
  peaked at 528 MiB (554 MB), instead of 639 MiB (670 MB).
- **Time.** Reading the short text took 1.3 s of processor time, as before. With
  characters to write as escapes, it took up to 0.9 s longer than before. Refusing a file
  that is read twice took 1.7 s instead of 0.5.
- **Some files gain little.** Long text (more than 50 characters per value on average) and
  lists in cells wait until the text of the file is freed, as all columns did before.
- **Long text with an emoji in every row was still far over the target**, and over the
  planning figure. Python holds each of those values at 4 bytes per character. Reading the
  file alone, without the app, peaked at 684 MiB (717 MB). The rest came from the app's
  fingerprint of a table, which takes far less now ([next
  section](#the-fingerprint-of-a-table)).
- **Crafted files** can still take more than any of these. For 13 that are as hard to read
  as the limits allow, reading took about the same as before: up to 794 MiB (833 MB) in a
  process without the app.
- **What it would take to read a file in pieces.** The text of the file is still in memory
  as a whole while it is parsed, up to 64 MiB. Python's parser needs that. Without it, it
  would take another parser, or a new version of the format with one JSON document per
  column.

### The fingerprint of a table

Visift tells tables apart by a fingerprint of their contents (`table_key` in
`web_app.py`). It decides which column profile and analysis results belong to a table, and
whether pins and filters carry over to it. It is worked out for every uploaded and
reopened table, and isn't saved.

pandas used to work it out for the whole table at once. For that, it makes a Python string
of every text, which takes 4 bytes per character if there is one emoji in it. In a column
that mixes text with other values, it also makes room in every row for the longest text.
Now every column is hashed by itself, and its texts as UTF-8, which is how pandas 3 holds
them, in parts of about 1 MiB.

What one fingerprint adds to the memory of the process at its peak, and the time it takes,
on pandas 3.0.5 and in a process without the app. The highest memory of three runs, and
the median time:

| Table | Before | Now |
|---|---|---|
| 62 MiB of long text with an emoji in every row | 970 MiB, 0.82 s | 3 MiB, 0.07 s |
| 48.5 MB of long text without emoji | 37 MiB, 0.10 s | 3 MiB, 0.05 s |
| 5 million short texts (100,000 × 50) | 17 MiB, 0.38 s | 5 MiB, 0.10 s |
| 42 MB of numbers | 16 MiB, 0.04 s | 3 MiB, 0.06 s |
| 12.5 million numbers in 2,500 columns | 24 MiB, 0.18 s | 2 MiB, 0.39 s |
| 20,000 rows, with a column of numbers and one text of 32,767 characters | 2,502 MiB, 1.05 s | 3 MiB, 0.01 s |

The whole app with long text that has an emoji in every row, on
`937fc6e5ba8174b39ecace43772ba575d940e8b3` (before) and on
`248a15aa18e1d396bbb6c56ee5a169cc36b1fa61` (now), 2026-12-24, with the environment and the
method of [Uploading over an analysis that is on
screen](#uploading-over-an-analysis-that-is-on-screen). Peaks are in MiB (MB), the highest
of three or six runs, each on a fresh server.

| Steps | Before | All runs | Now | All runs |
|---|---|---|---|---|
| Reopen a saved analysis with 62 MiB of such text | 1498 (1571), over 690 MB | 1466, 1494, 1495, 1495, 1495, 1498 | 850 (891), over 690 MB | 846, 846, 847, 848, 848, 850 |
| Reopen it after two other analyses of long text, the 1,516 MiB case of #100 | 1523 (1597), over 690 MB | 1505, 1516, 1523 | 931 (976), over 690 MB | 929, 930, 931 |
| Upload 48.5 MB of such text, **Analyze**, pin | 1248 (1309), over 690 MB | 1232, 1235, 1236, 1244, 1247, 1248 | 805 (844), over 690 MB | 774, 774, 774, 804, 804, 805 |

- **All three were still over the target**, 592 MiB (621 MB), and over the 690 MB planning
  figure. The fingerprint itself takes about 3 MiB for such a table now. What was left was
  in reading the file and in the analysis. Without the app, pandas' CSV reader added 407
  MiB for the 48.5 MB file, and reading the saved analysis added 483 MiB, because pandas
  and Python's JSON parser made a Python string of every text as well. So did the checks
  that look for the type of a column in its distinct texts (347 MiB). The [next
  section](#long-text-with-an-emoji-in-every-row) is about those.
- **What it tells apart** is the same as before: the names and the order of the columns,
  their types, every value in its row, the type of each value in a mixed column, and which
  cells are empty. The hash is still SHA-256. Two gaps are closed. The categories of a
  categorical column count now, with their order, because the analysis uses them: before,
  a second Parquet file with the same values but other categories was shown with the
  analysis of the first. And pandas took some texts for the same that differ only in what
  follows a NUL character.
- **Unchanged data keeps its fingerprint**, also after saving and reopening, for each of
  the 22 column types that a file can give and that can be saved.
- **Time.** The emoji files take slightly less time than before: 26 to 28 s until the
  uploaded one is open as a draft (27 to 29 s before), 32 to 33 s for **Analyze** (34 to
  36 s), and 46 to 47 s to reopen the saved one (47 to 48 s). These are three runs each
  and include the 3 to 4 s for which the script waits until the page stays idle. The
  fingerprint takes longer than before for numbers, and most of all for many short texts
  on pandas 2. That version holds texts from a CSV file as Python objects, which have to
  be converted first: 0.97 s instead of 0.36 s for 5 million of them. The app works it out
  twice for each click.

### Long text with an emoji in every row

Even with the smaller fingerprint, such text took the app over the target. Three more
steps made Python strings of whole columns, at 4 bytes per character. Now they do that
for a part of a column at a time, or not at all.

- **Finding the type of a text column.** Whether it holds yes and no, names of months,
  times or dates was each decided from a copy of all its distinct texts. These checks
  now read about 1 MiB at a time and stop at the first part that settles the answer.
  Distinct long texts are counted by their hashes, and only those whose hash comes up
  again are compared with each other, so the count is exact.
- **Reading a CSV file.** pandas reads it in chunks of rows. Before version 3.1, it
  holds the texts of a whole chunk as Python strings, which are 65,536 rows of a table
  with three columns. If the long texts of a chunk would take more than 64 MiB, the file
  is now read twice: first the other columns, then the long texts in smaller chunks.
  pandas 3.1 holds texts as UTF-8 from the start, and nothing changes there.
- **Reading a saved analysis.** The parser, still Python's own `json`, gets the UTF-8 of
  the file with one character for each byte, if that is smaller than the decoded text.
  JSON's syntax is ASCII, so it finds the same in it. A text column goes to PyArrow as
  it is, because PyArrow holds texts as UTF-8 as well. Every other text is decoded when
  its object has been parsed.

What each step adds to the memory at its peak, and the time that it takes, in a process
without the app. The highest memory of three runs, and the median time:

| Step | pandas | Before | Now |
|---|---|---|---|
| Read the 48.5 MB CSV file | 3.0.5 | 408 MiB, 0.68 s | 116 MiB, 0.79 s |
|  | 2.3.3 | 245 MiB, 0.51 s | 201 MiB, 0.72 s |
|  | 3.1.2 | 106 MiB, 0.30 s | 106 MiB, 0.31 s |
| Read the saved analysis | 3.0.5 | 484 MiB, 1.41 s | 144 MiB, 0.53 s |
|  | 2.3.3 | 485 MiB, 1.41 s | 145 MiB, 0.54 s |
|  | 3.1.2 | 484 MiB, 1.48 s | 144 MiB, 0.53 s |
| Analyze the table | 3.0.5 | 382 MiB, 12.1 s | 23 MiB, 1.45 s |
|  | 2.3.3 | 248 MiB, 12.3 s | 14 MiB, 1.25 s |
|  | 3.1.2 | 381 MiB, 12.3 s | 23 MiB, 1.43 s |

On pandas 2.3, the table itself takes 191 MiB after the CSV file has been read, because
that version holds its texts as Python objects.

The whole app, on `248a15aa18e1d396bbb6c56ee5a169cc36b1fa61` (before) and on
`6739a60aa0bf84fc122812a15931df0aa514a0da` (now), 2026-12-24, with the environment and
the method of [Uploading over an analysis that is on
screen](#uploading-over-an-analysis-that-is-on-screen), and with pandas 2.3.3 and 3.1.2
(the last one with Streamlit 1.69.0 and NumPy 2.5.5) in the same way. Peaks are in MiB
(MB), the highest of three or six runs, each on a fresh server. All of those before were
over 690 MB.

| Steps | pandas | Before | All runs | Now | All runs |
|---|---|---|---|---|---|
| Upload the CSV file, **Analyze**, pin | 3.0.5 | 805 (844) | 774, 774, 774, 804, 804, 805 | 436 (457) | 434, 435, 436 |
|  | 2.3.3 | 753 (790) | 753, 753, 753 | 565 (592) | 565, 565, 565 |
|  | 3.1.2 | 796 (835) | 795, 796, 796 | 430 (451) | 430, 430, 430 |
| Reopen the saved analysis | 3.0.5 | 850 (891) | 846, 846, 847, 848, 848, 850 | 436 (457) | 434, 434, 436 |
|  | 2.3.3 | 1071 (1123) | 1068, 1069, 1071 | 434 (455) | 432, 433, 434 |
|  | 3.1.2 | 853 (894) | 851, 851, 853 | 438 (460) | 437, 438, 438 |
| Reopen it after two other analyses of long text | 3.0.5 | 931 (976) | 929, 930, 931 | 524 (549) | 521, 521, 524 |
|  | 2.3.3 | 1176 (1233) | 1168, 1171, 1176 | 528 (554) | 524, 526, 528 |
|  | 3.1.2 | 943 (989) | 935, 935, 943 | 528 (554) | 521, 523, 528 |

- **All of these are under the target now**, 592 MiB (621 MB). The closest is the upload
  on pandas 2.3.3, 27 MiB under it, because that version holds the texts of a CSV file
  as Python objects. A larger or different file can still go over it
  ([below](#what-this-doesnt-show)).
- **Two such tables at once are still over the target with pandas 2.** It holds the
  texts of a CSV file as Python objects, 191 MiB for each table here, and the table on
  screen stays until the new one has replaced it. A second CSV file uploaded over the
  analysis of the first peaks at **772 MiB (810 MB)** on pandas 2.3.3 (994 MiB before),
  but at 525 MiB (550 MB) on 3.0.5 and 485 MiB (509 MB) on 3.1.2.
- **So are two analyses that pandas 2 saved**, wherever they are reopened, because the
  file keeps the type of a column. On pandas 3.0.5, one of them peaks at 530 MiB (556
  MB), instead of 941 MiB, and a second one over it at **773 MiB (811 MB)**, instead of
  1151 MiB. On 2.3.3, it is 525 and 766 MiB. Reading such a file alone takes about
  as much memory as before (247 MiB, before 238), in half of the time.
- **What would change that.** Arrow strings, which pandas 3 uses, take about a third of
  the memory, but on pandas 2 the columns would get another data type. On Python 3.11
  and later, pip installs pandas 3. All peaks with two such tables are the highest of
  three runs now, and of one run before.
- **The same results.** The old and the new checks gave the same types for 4,400 random
  columns, `pd.read_csv` and Visift gave the same tables for 65,000 random files, and
  the old and the new reader gave the same analysis, or the same reason for refusing the
  file, for 133,000 random and damaged files, on pandas 2.1.0, 2.3.3, 3.0.5 and 3.1.2.
  There are two exceptions, both bugs in older versions of pandas that no longer show in
  long text columns: an empty text counted as a date next to times with and without a
  time zone (pandas 2), and texts that differ only after a NUL character, or that are
  halves of an emoji, counted as one distinct text (before pandas 3.1).
- **Time.** On pandas 3.0.5, it takes 15 to 19 s until the uploaded file is open as a
  draft (26 to 28 s before), 9 to 11 s for **Analyze** (32 to 33 s) and 14 to 16 s to
  reopen the saved analysis (46 to 47 s). These include the 3 to 4 s for which the
  script waits until the page stays idle. Reading the CSV file itself takes 0.1 to 0.2 s
  longer before pandas 3.1, because it is read twice.
- **What still takes more.** Columns that mix text with other values are decoded, so a
  saved one takes longer to read if it has such characters: 1.6 s instead of 1.0 for 20
  columns of 100,000 rows. A saved analysis that is damaged after its table is only
  refused once that has been read, and is then read again as a whole: that adds up to
  364 MiB instead of 486. Files crafted to be hard to read can take up to twice as long
  to refuse, at most 5.4 s for those tried.

## What this doesn't show

- **No upper bound.** Only a few files were measured, and another accepted file can go
  higher. Two large files with an emoji in every row, loaded or saved with pandas 2, are
  known to ([above](#long-text-with-an-emoji-in-every-row)). Uploads between 48.5 MB and the
  limit (50 MiB, or 52.4 MB), and Excel, JSON and Parquet files, weren't measured.
- **Several people at once weren't measured.** In every run, one person at a time used
  the app. These measurements don't establish that several large analyses at the same
  time are safe. Every session has tables of its own, one that ended is kept for a
  while, and memory isn't always returned after a file is loaded.
- **Longer use was measured once**: nine files in a row, and four visitors.
- **The hosted app wasn't measured.** Its allocation is unknown, and its Python
  version, libraries and memory allocator may differ from the ones above.
- **Other versions may differ.** All of this was measured on CPython 3.13. The
  reopen limits were set on pandas 3.0 only, and on pandas 2.3.3 only one saved file
  was tried.

## Historical measurements (2026-12-15)

Kept for the record. **These are not results for the current code**; use the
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
