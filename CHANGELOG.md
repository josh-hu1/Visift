# Changelog

All notable changes to Visift. Numbers in brackets are pull requests on
[josh-hu1/Visift](https://github.com/josh-hu1/Visift/pulls?q=is%3Apr+is%3Amerged).

## 0.1.0 (unreleased)

The first packaged version. Install it with
`pip install "git+https://github.com/josh-hu1/Visift"`.

### Ranking and explanations

- Distributions are listed, not ranked: every numeric column's histogram and every category column's count bar appears after the ranked relationships, in the order of the file, as a compact grid (the first six, then **Show all**), with a factual takeaway (range, median, mean, middle half, missing share, and the most common value when at least 10% of rows hold it). They are no longer scored or folded into near-duplicates, and two-column scores and order are unchanged. The notebook API returns them as `recs.distributions`, a list of the new `visift.Distribution` (no score, band or breakdown); `recs` and `top` now cover two-column charts only, so code that read histograms or count bars from `recs` must use `recs.distributions`. The CLI prints a Distributions list and its JSON has a `distributions` key; the HTML report has a Distributions grid. The old histogram scorer rated uniform columns, row indexes and skewed amounts Strong and 93% zeros as ordinary; two replacements failed their pre-registered checks ([research notes](docs/research/histogram_scoring/README.md)).
- Real-world evaluation: a folded near-duplicate's alternative view now counts as a match, single-column insights are reported as listed, and ranking metrics cover relationship insights for every system. The Cars93 / US economics / black cherry trees / NYC weather suite is included as development data.
- Row-number columns (`rownames`, `Unnamed: 0`, `...1`, and `index` or `X` equal to the row positions) are profiled as identifiers and left out of the charts; previously they were charted, took top slots in 4 of the 12 benchmark datasets, and real columns sorted the same way were folded under them. Pre-registered ([rule and gates](evaluation/row_number_preregistration.md)); no scorer changes.
- Capacity-adjusted recall (CR@k = hits in the top k / min(k, n expected insights)) is reported next to R@k, so datasets with more expected insights than k are not counted as misses they could not avoid.
- Benchmark refresh on the full Bank file: the report now separates ranking gains (what the list holds) from scorer gains (two-column charts only) and adds the engine before unscored distributions as a comparison system. Earlier result files and README tables are kept under `evaluation/results/history/` and `docs/benchmark_history.md`.

- Target-aware ranking: pick an outcome column to get a "Drivers of <outcome>" section first [#7].
- Dataset notes for redundant columns: near-duplicates and near-deterministic pairs [#8], and columns determined by two others together, such as `workingday` from `weekday` and `holiday` [#22].
- Simpson's paradox detection, shown under "Worth a closer look" [#10].
- Box-plot signals are gated on significance tests, which cuts false positives on noise [#12].
- Each score shows how it was built: a breakdown bar and the formula [#15].
- Correlation overview: a clustered Spearman heatmap of the numeric columns on the Dataset tab. It is context only and changes no ranking [#24].
- Heatmaps for pairs of category columns, scored by bias-corrected Cramér's V through the significance ramp: on Penguins, "100% of rows with Species Chinstrap have Island Dream, against 36% of all rows". Pre-registered; it passed four of five criteria and failed the real-world gate by one insight (with an outcome, R@5 70% → 65%, as the Penguins scatter moves from rank 5 to 7), which was accepted [#34].
- Binned-rate bars: a yes/no column's rate in each quintile of a numeric column, for effects a box plot misses because they are high at both ends: "Y is highest for Age 18–31 (14%) and lowest for Age 43–50 (10%), against 12% overall; it is higher at both ends." Pre-registered; it failed its noise criterion on the old rate-bar scorer and passed all four criteria on fresh seeds once outcome-rate bars were chance-corrected [#21].
- Column type overrides: fix a misread column in the app, the notebook API (`types=`) or the command line (`--type col=type`) [#27].
- Key findings: a few plain sentences (strongest drivers, Simpson's paradoxes, redundant columns) at the top of the HTML report, in the CLI output, in the app sidebar and as `recs.summary`. They come from the computed evidence through fixed templates, so the same data always gives the same summary [#40].
- Takeaways for charts of a value by group give the numbers and name numeric groups: "Average Fare is highest for Pclass 1 (87.5) and lowest for Pclass 3 (13.3)", and for a yes/no outcome the rates, "Survived is 73% for female against 19% for male (38% overall)" [#42].
- Seasonal takeaways over dates speak in calendar terms: "recurring roughly yearly (every 366 days, autocorrelation 0.84)" instead of "every 366 observations" [#43].
- Takeaway numbers read at their own scale: values under 1 keep two significant digits ("Average Temp is highest for Season 3 (0.71) and lowest for Season 1 (0.30)", not 0.7 and 0.3), close values get the decimals that tell them apart, groups with the same median or average are said to be the same rather than ranked, and count bars give shares ("Holiday 0 is the most common (97% of rows), while Holiday 1 is the least common (3%)") [#44].
- Box-plot takeaways about spread and outliers name the groups and match their wording to the size of the gap: "Across Pclass groups, Fare is much more spread out for Pclass 1 than for Pclass 3: the middle half of values covers a range about 10.3× as wide", where it used to say "varies much more" even for a 1.2× gap [#45].
- Histogram takeaways describe two groups by where they sit: "Flipper Length (mm) looks like a mix of two groups, centered around 191.0 and 216.1 (noticeable evidence); about 61% of values are in the lower group", instead of "fitted components separated by about 3.7 standard deviations". The histogram scorer records the two centers; no score changes [#47].
- Line takeaways for a step or a change in variability say when and which way: "Hum shows a noticeable step down over Dteday around 2012-01-02, once its overall trend is allowed for (average 0.64 before, 0.61 after)" instead of "near 50% of the way through the series (standardized effect 1.04)". The line scorer records where each shift starts; no score changes [#48].
- Trend takeaways give where a straight-line fit starts and ends: "Flipper Length (mm) shows a strong upward trend over Year, from about 197.9 (Year 2007) to about 203.8 (Year 2009) on a straight-line fit (correlation 1.00)" instead of "with a temporal correlation of approximately 1.00"; no score changes [#49].
- Simpson's paradox sentences use readable column names ("Bill Depth (mm) and Body Mass (g) … within each Species group") instead of "bill_depth_mm and body_mass_g", and one-letter groups get their column's name in takeaways ("Embarked C", not "C") [#50].
- With two groups, value takeaways compare them instead of ranking: "Average Parch is 0.48 for Survived 1 against 0.33 for Survived 0", not "highest for … and lowest for …" [#51].
- Shares and rates that would round to the same percentage get a decimal: "Weekday 6 is the most common (14.4% of rows), while Weekday 5 is the least common (14.2%)", not "(14% of rows) … (14%)"; equal rates in every group are said plainly [#53].
- Straight-line scatter takeaways give the correlation they describe: "… with a moderate positive relationship (correlation 0.63)", or "rank correlation" when the scorer picked Spearman [#54].
- Scatter takeaways for a curve give the direction and correlation too: "Higher Temp tends to be associated with higher Atemp (rank correlation 0.99), and a curve fits the pattern better than a straight line", instead of "a strong nonlinear relationship, which is more informative than their linear correlation alone" [#56].
- Yes/no rates across three or more groups name the highest and lowest, as value takeaways do: "Housing is highest for unknown (71%) and lowest for telephone (38%), against 55% overall"; two groups keep "71% for a against 38% for b" [#55].
- Outcome-rate bars are chance-corrected: each group's gap from the overall rate is shrunk by the bias-corrected Cramér's V factor and the significance ramp applies in full, so pure noise scores "Moderate" in at most 1.0% of measured settings (up to 2.8% before). Pre-registered; it missed two of five criteria narrowly (3 of 24,000 noise charts still reach "Strong", and one MRR moved by 0.00007), and was accepted with that disclosed [#37].
- Seasonality is checked on unevenly spaced time steps: from 100 points up, the detrended series is interpolated onto an even grid before the FFT and autocorrelation checks (a strong cycle at jitter 0.30 went from a median seasonality of 0 to 79.5). Pre-registered; the first run failed on white noise at 50 points, and a disclosed amendment passed on fresh seeds [#26].
- Random walks no longer look seasonal: a seasonal peak must stand out from a red-noise (AR(1)) background fitted with the cycle removed, and the autocorrelation at the period must be positive. Random walks flagged as seasonal fall from 36–41% to 3–9%. Pre-registered; it missed 1 of 27 detection cells (two cycles on a drifting line at 50 points lost 6.3 points of median signal, limit 5), which was accepted [#33].

### App

- Leads with the answer, with a one-click gallery of sample datasets [#13].
- Export: Python code for each chart, a self-contained HTML report and PNG downloads [#14].
- Robust uploads: encodings, delimiters, Excel, size limits and plain error messages [#16]; JSON, JSON Lines and Parquet as well [#29, #30].
- "My board": pin up to 4 charts and compare them side by side [#17].
- Save and reopen: **Save analysis** downloads a `.visift` file (gzip-compressed JSON, never pickle) with the analyzed data, outcome, column types, filters and pinned charts, saying first that it contains the data as analyzed (a sample or a column subset if that is what was analyzed); **Reopen a saved analysis** validates the file, recomputes the analysis and restores the rest, listing anything this version can't restore [#89].
- Saved analyses have tighter size limits: a file is measured while unpacking and refused before it is parsed if it holds over 64 MB of data or parsing it is estimated to take over 300 MB; Save checks the same limits. A 78 KB crafted file took the app to 1,134 MiB before and is now refused at 271 MiB. The highest reopen peak measured on the merged code is 634 MiB (664 MB), in single reopens on a freshly started app; that is not an upper bound for every accepted file ([measurements and what they don't cover](docs/saved_analysis_memory.md)) [#90].
- **Save analysis** needs less memory: the file is written one column at a time, instead of being built whole as Python objects and as text. For a 42 MB table of numbers that adds up to 27 MiB (28 MB) to the app's memory instead of up to 293 MiB (307 MB). The files are the same, byte for byte [#98].
- Large CSV uploads need less memory: a 48.5 MB file of long text peaks at 460 MiB (482 MB) instead of 689 MiB (722 MB), and a 42 MB file of numbers at 507 MiB (531 MB) instead of 608 MiB (637 MB), on pandas 3.0; on pandas 2.3 they peak at 433 MiB (454 MB) and 512 MiB (536 MB). The text is decoded as it is read, and the cached table is shared instead of serialized. Tables, notices and upload limits are unchanged ([measurements, and what the app keeps in memory](docs/saved_analysis_memory.md#the-upload-fix)) [#93].
- A file that can't be read leaves the current analysis on screen, with its outcome, filters, column types and pins, and the error appears next to the uploader; before, the results disappeared until you went back to them. UTF-16 text that is cut off gets a plain error instead of a traceback [#93].
- A saved analysis that can't be reopened (damaged, too large, or not supported by this version) also leaves the current analysis on screen, with its outcome, filters, column types and pins, and the error appears next to the uploader. A saved analysis replaces the current one only once it has passed every check [#94].
- The app and the README now say where data is processed (on the server running Visift, not in the browser) and how long it stays: up to four uploaded tables and two reopened analyses remain in the server's memory until newer ones replace them or the server restarts, even after the session ends. The caches themselves are unchanged [#94].
- Two large files (50,000 rows or more) with the same columns no longer share a cached column profile, which could give the outcome picker another file's column types and suggestion [#93].
- An upload opens in **Check your data** before it is analyzed: its load notices, the first 100 rows, and every column with its inferred type. Correct types, choose columns and optionally an outcome, then click **Analyze** to apply them together. Until that succeeds the current analysis stays on screen and usable, also while no file has been chosen, and only it is saved. Choices that don't fit are explained and block **Analyze**. Pins and filters carry over only from an analysis of the same data and schema, and any that can't be kept are named. The same table, types and outcome give the same results as before ([design](docs/upload_preview.md)) [#96].
- A click on **Save analysis** no longer sometimes leaves the button disabled without a download [#96].
- Less memory while an upload replaces an analysis on screen, which keeps both tables until the new analysis is complete. A reopened table is shared, as uploaded tables are, instead of copied for every rerun, and several copies of large tables and files are gone, with the same results. With the largest reopened table measured, four pinned charts and a 42 to 49 MB upload over it, the app peaks at up to 580 MiB (608 MB) instead of 812 MiB (851 MB) ([measurements and limits](docs/saved_analysis_memory.md#uploading-over-an-analysis-that-is-on-screen)) [#96].
- The correlation overview is worked out once per analysis instead of again at every click, which took about 2 s for a table of 100,000 rows and 50 numeric columns [#96].
- 👍 / 👎 feedback on recommendations, stored locally without any data values [#18].
- Presentation: demo GIF, design notes, Streamlit badge and unit labels such as "Bill Depth (mm)" [#19].
- Shareable links: `?dataset=titanic&target=survived` opens that view [#28].
- A dataset that yields a single recommendation no longer crashes the sidebar [#39].
- An empty chart list says why: no chart of the selected types, or the strongest score below the minimum (with that score), instead of "No recommendations match the current filters" [#46].
- Every chart states its row usage in one muted line: rows available, rows used, rows excluded with the reason ("264 excluded: 263 no Age value, 1 no Fare value"), and, kept apart, histogram tails left off the display, a scatter's 5,000-point display sample and how rows were averaged, counted, binned or cross-tabulated. Counts come from the frame the chart is drawn from. Infinite values are now excluded from every numeric chart input with the reason "{Column} infinite" (before, a scatter's trend line broke and a binned-rate bin read "…–inf"); scores, rankings and eligibility are unchanged. The line replaces the scatter's "Showing 5,000 of N observations" and the histogram's trimming note, which no longer says "Scoring uses the full dataset". The HTML report repeats the loader's notices, such as a sampled upload.

### Command line and notebook

- Installable package with the `visift analyze` command and `visift.recommend(df)` / `visift.report(df, path)` in notebooks [#20].
- `visift samples` lists the bundled datasets, and `visift analyze -` reads a table from stdin [#29].
- Row usage on every surface: `Recommendation.row_usage` and `Distribution.row_usage` (a `visift.row_usage.RowUsage`), a `row_usage` key in `to_dict()` and the CLI JSON (which also gains `notices`), a bracketed line under each takeaway in the CLI, and a `# Rows:` comment in exported code, whose cleaning now drops infinite values as the chart does.

### Fixes

- Infinite values (±inf in a numeric column) are treated as missing everywhere: type inference, scores, rankings, binning and takeaways, not only the chart inputs. Text labels such as "inf" in a category column are kept [#73].
- A distribution takeaway says which values were missing, not numbers, or infinite, instead of one "no value" count [#72].
- Tables whose column names are numbers (`0, 1, 2`, or years) no longer crash; repeated names are refused with a message naming them [#74].
- The CLI checks that the `--json` and `--html` paths can be written before the analysis, and reports a failed write without a traceback [#75].
- A constant column no longer prints SciPy runtime warnings in the CLI or a notebook [#76].
- Month names and other dates without a year ("Jan", "Jan 5") are read as categories whatever the column is called, instead of dates in the year 0001 [#77].
- `visift analyze ... | head` no longer ends in a traceback, and still writes its `--json` and `--html` files [#78].
- A takeaway never rounds a share to 100% or 0% unless it is exactly that (the Bank sample said "100% of rows with Contact unknown" for 99.5%) [#79].
- A chart downloaded with the camera button names its chart: cards that show the title as a heading leave it out of the figure on the page, but the PNG has the full title and row-usage line, from the app (recommendation, distribution, board and paradox cards) and the HTML report. PNGs are 900 px wide (2× scale) whatever the screen, so the title fits, and report PNGs are named after their chart.
- The same yes/no rate bars are titled as rates, "Churned rate by Region" and "Churned rate by Tenure (binned)", instead of "Average Churned by …", in app headings, figures, the board, the HTML report, notebook titles and exported code. Averages of other columns keep "Average … by …".
- A bar of a yes/no outcome's average ("Average Churned by Region", and the binned-rate bars) is drawn as a rate: percent ticks and a "Churned rate" axis and hover, in the app, the report, notebook figures and the exported code, matching the takeaway's percentages. A yes/no outcome is one whose values all read as 1 or 0 (yes/no, true/false, 1/0), the same test the takeaways use; averages of other numbers between 0 and 1 keep their own axis. Bar heights, scores and takeaways are unchanged.
- Chart headers no longer overlap or clip at phone width, in board columns or in the HTML report: the row-usage line wraps (long exclusion reasons break between words) under the title, Plotly sizes the top margin to fit it, and legends sit under the plot, where they can wrap to more rows. Cards that already show the chart title as a heading (recommendations, alternative views, the board, distributions, the report) no longer repeat it inside the figure; long titles and axis titles wrap. The report's distribution grid is one column on phones. Chart data, scores and rankings are unchanged.
- Uploaded amounts written as text, such as "$1,234.50", "(1,000.00)" or "1.234,50 €", are read as numbers when the whole column uses one currency sign and one unambiguous separator style; before, the column was typed as Text and left out of every chart. Blanks and "N/A" stay missing, and the app, CLI and report say which columns were converted and how many values count as missing. Columns that mix currencies or styles, start with 0 like codes, contain a value that isn't a number, or read two ways ("1,234" alone could be 1234 or 1.234) are kept as text, with a notice saying why. `visift.recommend(df)` takes the DataFrame as given.

### Speed

All of these leave every score unchanged.

- An exact mutual-information shortcut makes scoring about 3x faster, with a progress bar and a performance benchmark [#9].
- Scorers compute shared work once per chart [#23], redundancy checks use integer codes [#22], and the box scorer works on NumPy arrays [#25]. Together they take a 50-column, 2,000-row table from 25.5 s to about 13.7 s.
- On pandas 3, selecting two columns and dropping missing rows is slow on wide tables; exact shortcuts for it in the bar, box, scatter and redundancy code make 50-column tables about 9 to 16% faster, with every score and analysis unchanged [#41].

### Project

- Test suite with coverage [#3], CI for ruff and pytest [#4], typed pipeline checked by mypy [#6], MIT license and repository cleanup [#5].
- The README leads its evaluation with real-world results against an effect-size baseline [#11].
- Outcome-rate bars measured on pure noise, with the small-table tail documented as a known limitation [#36].
- `scripts/fuzz_pipeline.py` runs odd tables through the whole pipeline. It found three crashes, now fixed: infinite values in a histogram, category columns that mix numbers and text, and box plots whose two columns never overlap [#38].
