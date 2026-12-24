# Checking an upload before it is analyzed

An uploaded table is shown for checking first. Nothing is analyzed, and nothing
on screen changes, until **Analyze** is clicked and the analysis succeeds. The
bundled samples and reopened analyses are still analyzed at once.

![Check your data with every column picked, and with the outcome's column left out](../assets/upload-preview.png)

At 390 px:

![The preview, the column table swiped to Treat as, the outcome's column left out, and the new analysis](../assets/upload-preview-narrow.png)

## Two separate states

| | What it holds | Who changes it |
|---|---|---|
| **Current analysis** (`current_analysis`) | the table, outcome, filters, column types, pins and source of what is on screen | the sidebar, the Dataset tab and the board, as before; or a successful **Analyze** |
| **Draft** (`upload_draft`) | an uploaded table, and the columns, types and outcome chosen for it | only the preview |

**Save analysis**, the report and the exported code read the current analysis
only, so a draft can't reach a saved file.

## Transitions

| From | Event | To |
|---|---|---|
| Any | **Upload your own file** chosen, no file yet | Current analysis stays (issue 95) |
| Any | A file is refused, by the uploader or by Visift | Error by the uploader; the draft is dropped; current analysis stays |
| Any | A file is read, or another sheet is chosen | A new draft opens above the current analysis |
| Draft | A column, type or outcome is edited | The draft is checked again. Problems are listed and **Analyze** is off until they are solved |
| Draft | **Cancel**, or the file is removed | The draft is dropped; current analysis stays |
| Draft | A sample or a saved analysis is chosen | The draft is dropped, with a message |
| Draft | The current analysis is edited (outcome, filters, types, pins) | Only the current analysis changes; the draft keeps its choices |
| Draft | **Analyze** | Analyzing: the draft is locked and the current analysis stays on screen |
| Analyzing | It succeeds | Table, types, outcome, filters and pins are replaced in one step |
| Analyzing | It fails | Error next to **Analyze**; the draft's choices and the current analysis stay |
| Analyzing | **Cancel**, or another file is chosen | As from the draft; nothing was replaced |
| Analyzed | **Change columns, types or outcome** | A draft that starts from the current settings |

## Rules

- **Types** are the existing overrides, with the same check
  (`check_type_override`). "As inferred" sets none.
- **An invalid choice stays visible.** A type that doesn't fit is named with the
  reason. If the outcome's column is cleared, or its type can't be an outcome,
  the outcome stays selected and the preview asks for a decision.
- **Types set for a column that is left out** aren't used, and the preview says so.
- **The outcome and types** that are committed are the ones shown in the preview,
  also when the current analysis is of the same table and was changed since.
- **Columns** keep the file's order, so the same choice always gives the same
  analysis. The limit of 50 columns, and the first 50 as the default, are
  unchanged.
- **"The same table"** means the same data and schema: every value in every row,
  which cells are empty, the column names and their order, each value's type (1
  and "1" differ), and the categories of a categorical column. File name, shape
  and column names don't decide it, so a renamed copy is the same table and an
  edited file with the same name isn't. The current analysis can be an upload, a
  sample or a reopened analysis. A saved file holds only the analyzed columns,
  so if some were left out, its table isn't the same as the full upload.
- **Pins and filters** carry over only from an analysis of the same table, and are
  checked against the columns and types being committed. A pin is kept if the new
  analysis still generates that chart, with its new score. Every pin, filter or
  type that can't be kept is named after **Analyze**, with the reason. For another
  table, the preview also says before **Analyze** how many pins will be cleared.
- **The current analysis that is kept is the latest one**, including edits made
  after the draft was opened or while it is being analyzed. A draft never holds a
  copy of it to go back to. Such an edit restarts a running analysis.
- **The replacement is one step.** Streamlit can interrupt a run whenever the
  session is used, so the new record is stored with a single assignment. An
  interrupted analysis starts again or, if it was cancelled, changes nothing.
  Until then both tables are in memory
  ([what that takes](saved_analysis_memory.md#uploading-over-an-analysis-that-is-on-screen)).

## Acceptance criteria

1. A readable upload shows its load notices, at most 100 rows, and every column
   with its inferred type, before any analysis runs.
2. Until **Analyze** succeeds, the current analysis has the same results, outcome,
   filters, types and pins, still responds, and saves the same file. This holds
   for edits, invalid edits, cancel, refused or removed files, and a failed or
   cancelled analysis, and includes changes made to it after the draft opened.
3. **Analyze** can't run with an invalid type, an outcome that isn't available, or
   fewer than two columns (one, if the file has only one).
4. The result equals `analyze(table[columns], target, types)` on the same table,
   and a file uploaded with no edits gives the results it gave before.
5. A saved analysis reopens with the committed columns, types, outcome, filters
   and pins.
6. The samples run without an extra step.
7. The preview can be used at desktop width and at 390 px.

No cleaning, inference or scoring rule changes.
