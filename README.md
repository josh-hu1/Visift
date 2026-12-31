# Visift

[![CI](https://github.com/josh-hu1/Visift/actions/workflows/ci.yml/badge.svg)](https://github.com/josh-hu1/Visift/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://visift.streamlit.app/)

**Visualization recommendations, ranked by insight.**

Give Visift a table (CSV, Excel, JSON or Parquet) and it tells you which charts to look at first. It builds the charts that make sense for your columns, scores how informative each one is likely to be, and ranks a short list with the evidence behind each chart.

It is for anyone exploring an unfamiliar dataset. It suggests where to look; it does not replace checking the data or knowing the domain.

**[Live demo](https://visift.streamlit.app/)** · **[Full guide](docs/guide.md)** · [Design doc](docs/design.md) · [Changelog](CHANGELOG.md)

![Visift demo](assets/demo.gif)

## Quick Start

Open the [live demo](https://visift.streamlit.app/), or install it (Python 3.10+):

```bash
pip install "git+https://github.com/josh-hu1/Visift"
visift analyze --sample titanic --top 5
visift analyze data.csv --target churned --html report.html
```

In a notebook:

```python
import pandas as pd
import visift

df = pd.read_csv("data.csv")
recs = visift.recommend(df, target="churned", top=5)
recs[0].figure()
```

To run the app on your own machine:

```bash
git clone https://github.com/josh-hu1/Visift.git
cd Visift
pip install -r requirements.txt
streamlit run web_app.py
```

The app analyzes data on the server it runs on, not in your browser. If your data shouldn't be on a shared server, run it yourself instead of using the live demo ([details](docs/guide.md#where-your-data-is-processed-and-how-long-it-stays)).

## What It Does

- **Ranks charts from 0 to 100** across scatterplots, line charts, bar charts, box plots and heatmaps, each with a plain-English takeaway and a score breakdown. Histograms and count bars are listed too, unscored.
- **Explains an outcome:** pick a column such as `churned` to see its strongest drivers first.
- **Flags Simpson's paradoxes,** where a relationship reverses once the data is split into groups.
- **Cuts repetition** by folding redundant charts together and setting trivially related columns aside.
- **Lets you keep the results:** pin charts to a board, export an HTML report or Python code, or save the analysis and reopen it later.

## How It Works

1. **Profile** each column and infer its type.
2. **Generate** every chart that makes sense for those types.
3. **Score** each relationship chart as chart suitability × a pattern factor, using statistics specific to the chart type.
4. **Rank** all of them on one scale and fold redundant views together.

The [guide](docs/guide.md#how-it-works) covers each step and the [score formula](docs/guide.md#recommendation-scale).

## Results So Far

Share of expected relationships that rank in the top 10, on 12 public datasets with 48 relationships written down before Visift was run on each:

| | Visift | Sorting by effect size |
|---|---:|---:|
| With an outcome chosen | **92%** | 71% |
| Without an outcome | **67%** | 46% |

In the top 3 without an outcome, the two are level (25% each). This is a small development benchmark: Visift's author wrote the expectations, and every dataset has since been used during development. Visift has not been tested with users. See the [full evaluation](docs/guide.md#evaluation) and [current limitations](docs/guide.md#current-limitations).

## Learn More

| | |
|---|---|
| [Using Visift](docs/guide.md#using-visift) | The app step by step, file formats and limits, saving and reopening |
| [Command line and notebook](docs/guide.md#install-and-use) | More commands and API examples |
| [Evaluation](docs/guide.md#evaluation) | Benchmark method, full results and false-positive checks |
| [Development](docs/guide.md#run-locally) | Local setup, tests and [project structure](docs/guide.md#project-structure) |
| [Design doc](docs/design.md) | Why Visift is built this way and where it fails |

## Author

Built by **Josh Hu**, a Data Science student at the University of California, San Diego. Released under the [MIT License](LICENSE).
