# Checking an upload before it is analyzed

An uploaded table is shown for checking first. Nothing is analyzed, and nothing
on screen changes, until **Analyze** is clicked and the analysis succeeds. The
bundled samples and reopened analyses are still analyzed at once.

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
| Draft | **Analyze** | Analyzing: the draft is locked and the current analysis stays on screen |
| Analyzing | It succeeds | Table, types, outcome, filters and pins are replaced in one step |
| Analyzing | It fails | Error in the preview; the draft and the current analysis stay |
| Analyzing | **Cancel**, or another file is chosen | As from the draft; nothing was replaced |
| Analyzed | **Change columns, types or outcome** | A draft that starts from the current settings |

## Rules

- **Types** are the existing overrides, with the same check
  (`check_type_override`). "As inferred" sets none.
- **An invalid choice stays visible.** A type that doesn't fit is named with the
  reason. If the outcome's column is cleared, or its type can't be an outcome,
  the outcome stays selected and the preview asks for a decision.
- **Types set for a column that is left out** aren't used, and the preview says so.
- **Columns** keep the file's order, so the same choice always gives the same
  analysis. The limit of 50 columns, and the first 50 as the default, are
  unchanged.
- **Pins and filters** carry over only if the table is the same (every row, the
  column names and the types as loaded). A pin is kept if the new analysis still
  generates that chart, with its new score; the others are named. For another
  table, the preview says before **Analyze** how many pins will be cleared.

## Acceptance criteria

1. A readable upload shows its load notices, at most 100 rows, and every column
   with its inferred type, before any analysis runs.
2. Until **Analyze** succeeds, the current analysis has the same results, outcome,
   filters, types and pins, still responds, and saves the same file. This holds
   for edits, invalid edits, cancel, refused files and a failed analysis.
3. **Analyze** can't run with an invalid type, an outcome that isn't available, or
   fewer than two columns (one, if the file has only one).
4. The result equals `analyze(table[columns], target, types)` on the same table,
   and a file uploaded with no edits gives the results it gave before.
5. A saved analysis reopens with the committed columns, types, outcome, filters
   and pins.
6. The samples run without an extra step.
7. The preview can be used at desktop width and at 390 px.

No cleaning, inference or scoring rule changes.
