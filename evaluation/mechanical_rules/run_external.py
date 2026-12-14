"""
External false-positive check for the mechanical-relationship rules and
caveats, on a corpus fixed by the pre-registration at pinned revisions.

Frozen with the pre-registration and NOT run before it was committed.

Writes, under the output directory:

- external.json: every flag, annotation and caveat with its evidence;
- judging_sheet.md: one numbered item per flag, in a shuffled order, with
  the dataset, the columns or chart and the evidence text, but not the rule;
- judging_key.json: item number -> rule (opened only after judging).

    PYTHONPATH=src:. python -m evaluation.mechanical_rules.run_external \
        evaluation/results/mechanical_rules_v1/external
"""

from __future__ import annotations

import io
import json
import random
import sys
import time
import urllib.request
import warnings
from pathlib import Path

import pandas as pd

from evaluation.mechanical_rules.reference import detect_all
from visift.pipeline import analyze

warnings.filterwarnings("ignore")

SEABORN_SHA = "71e2436a092d714350de0fc409ca8a8714e7e78f"
RDATASETS_SHA = "1dcc2bf5f955cc1224a3e1307256e1fe86b68dae"
SEABORN = f"https://raw.githubusercontent.com/mwaskom/seaborn-data/{SEABORN_SHA}/"
RDATASETS = (
    f"https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/{RDATASETS_SHA}/"
)

SEABORN_TABLES = (
    "anscombe", "attention", "brain_networks", "car_crashes", "diamonds", "dots", "dowjones", "exercise",
    "flights", "fmri", "geyser", "glue", "healthexp", "iris", "mpg", "penguins", "planets", "seaice",
    "taxis", "tips", "titanic",
)  # fmt: skip
RDATASETS_PACKAGES = ("datasets", "ggplot2", "MASS")
MIN_ROWS, MAX_ROWS = 20, 50_000

# The same data as one of the 12 development datasets (whole, a subset or an
# aggregate), so not external.
EXCLUDED_SEABORN = {"diamonds", "mpg", "penguins", "tips", "titanic"}
EXCLUDED_RDATASETS = {
    ("MASS", "Cars93"), ("ggplot2", "economics"), ("ggplot2", "economics_long"), ("datasets", "trees"),
    ("ggplot2", "diamonds"), ("MASS", "Pima.tr"), ("MASS", "Pima.tr2"), ("MASS", "Pima.te"),
    ("datasets", "Titanic"),
}  # fmt: skip


def fetch(url: str) -> bytes:
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                return response.read()
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2**attempt)
    raise RuntimeError(url)


def corpus() -> list[tuple[str, str]]:
    tables = [
        (f"seaborn/{name}", SEABORN + f"{name}.csv")
        for name in SEABORN_TABLES
        if name not in EXCLUDED_SEABORN
    ]
    index = pd.read_csv(io.BytesIO(fetch(RDATASETS + "datasets.csv")))
    for _, row in index.iterrows():
        package, item = str(row["Package"]), str(row["Item"])
        if package not in RDATASETS_PACKAGES or (package, item) in EXCLUDED_RDATASETS:
            continue
        if not (MIN_ROWS <= int(row["Rows"]) <= MAX_ROWS):
            continue
        # The index's CSV column holds the file path; an Item can carry a
        # suffix such as "beaver1 (beavers)" that is not part of the file name.
        path = str(row["CSV"]).split("/csv/", 1)[1]
        tables.append((f"{package}/{item}", RDATASETS + f"csv/{path}"))
    return tables


def main(out_dir: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    results: dict[str, object] = {
        "seaborn_sha": SEABORN_SHA,
        "rdatasets_sha": RDATASETS_SHA,
        "tables": {},
        "failed": {},
    }
    items = []
    for name, url in corpus():
        try:
            df = pd.read_csv(io.BytesIO(fetch(url)))
            start = time.perf_counter()
            analysis = analyze(df)
            found = detect_all(df, analysis)
            elapsed = time.perf_counter() - start
        except Exception as err:  # reported, never skipped silently
            results["failed"][name] = repr(err)
            print("FAILED", name, err, flush=True)
            continue
        results["tables"][name] = {"rows": len(df), "columns": len(df.columns), "seconds": round(elapsed, 2), **{
            k: found[k] for k in ("suppress", "annotate", "caveats")}}  # fmt: skip
        for group in ("suppress", "annotate", "caveats"):
            for f in found[group]:
                what = f.get("chart") or ", ".join(f["columns"])
                tag = "set aside" if group == "suppress" else "note or caveat"
                items.append(
                    {
                        "dataset": name,
                        "what": what,
                        "tag": tag,
                        "text": f.get("reason") or f.get("text"),
                        "rule": f["rule"],
                    }
                )
        print(
            name,
            len(found["suppress"]),
            len(found["annotate"]),
            len(found["caveats"]),
            flush=True,
        )
    random.Random(20261214).shuffle(items)
    key = {}
    lines = ["# Judging sheet", "", "For each item: mechanical / informative / unsure for a chart that would be",
             "set aside, or true and relevant / true but irrelevant / misleading for a note or caveat.", ""]  # fmt: skip
    for i, it in enumerate(items, start=1):
        key[i] = it["rule"]
        lines.append(
            f"{i}. [{it['tag']}] **{it['dataset']}**: {it['what']}. {it['text']}"
        )
    (out / "external.json").write_text(json.dumps(results, indent=1, default=str))
    (out / "judging_sheet.md").write_text("\n".join(lines) + "\n")
    (out / "judging_key.json").write_text(json.dumps(key, indent=1))
    print(
        len(results["tables"]),
        "tables,",
        len(results["failed"]),
        "failed,",
        len(items),
        "items",
    )


if __name__ == "__main__":
    main(sys.argv[1])
