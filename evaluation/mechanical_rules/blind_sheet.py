"""
Blind two-stage review sheets for the external check (amendment A3 in
evaluation/mechanical_rules_validation_amendments.md).

Added after the freeze and committed before the external corpus was run.
It reads the frozen runner's external.json, re-fetches the same pinned
tables and reruns Visift's own analysis (both deterministic), then builds:

- stage1.html and stage1_judgments.csv (shown to the judge): one item per
  detector-touched unit plus one control per item drawn from untouched
  top-10 charts with a fixed seed, shuffled, each with a chart and data
  context and the same two neutral questions. No rule names, detector
  decisions, notes, caveats or evidence text.
- stage2.html and stage2_judgments.csv (sealed until stage 1 is submitted):
  the note and caveat texts, without rule names, for the pre-registered
  "true and relevant / true but irrelevant / misleading" judgement.
- key.json (sealed): item -> flagged or control, rules, unit and texts.

    PYTHONPATH=src:. python -m evaluation.mechanical_rules.blind_sheet \
        <external.json> <public_dir> <sealed_dir>
"""

from __future__ import annotations

import base64
import html
import io
import itertools
import json
import random
import sys
import warnings
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from evaluation.mechanical_rules.run_external import (
    RDATASETS_SHA,
    SEABORN_SHA,
    corpus,
    fetch,
)  # noqa: E402
from visift.pipeline import analyze  # noqa: E402

warnings.filterwarnings("ignore")

SEED = 20261214
NUMERIC = {"numeric_continuous", "numeric_discrete"}
Q1 = (
    "Q1. Does this chart's pattern follow from how a column was built, coded or timed "
    "(mechanical), or does it show a relationship in the world (informative)? "
    "Answer mechanical, informative or unsure."
)
Q2 = (
    "Q2. Would a reader need a warning about how these rows were scheduled, selected or "
    "recorded, or about two series sharing a trend? Answer no, yes (say what) or unsure."
)


def ckey(c: dict) -> str:
    return "|".join(str(c.get(k) or "") for k in ("chart", "x", "y", "aggregation"))


def doc_link(name: str) -> str:
    if name.startswith("seaborn/"):
        return f"https://github.com/mwaskom/seaborn-data/tree/{SEABORN_SHA}"
    package, item = name.split("/", 1)
    item = item.split(" (", 1)[0]
    return f"https://github.com/vincentarelbundock/Rdatasets/blob/{RDATASETS_SHA}/doc/{package}/{item}.html"


def _png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=90, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def render(
    df: pd.DataFrame, chart: dict | None, cols: tuple[str, ...], types: dict[str, str]
) -> str:
    if len(cols) == 3:
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
        for ax, (a, b) in zip(axes, itertools.combinations(cols, 2)):  # noqa: B905
            d = df[[a, b]].apply(_num).dropna()
            d = d.sample(min(len(d), 3000), random_state=0)
            ax.scatter(d[a], d[b], s=6, alpha=0.5, color="#4a6fa5")
            ax.set_xlabel(a)
            ax.set_ylabel(b)
        return _png(fig)
    kind = (chart or {}).get("chart")
    x, y = (chart["x"], chart["y"]) if chart else cols
    if kind is None:
        tx, ty = types.get(x), types.get(y)
        if tx == "datetime" or ty == "datetime":
            kind = "line"
            if ty == "datetime":
                x, y = y, x
        elif tx in NUMERIC and ty in NUMERIC:
            kind = "scatter"
        elif tx in NUMERIC or ty in NUMERIC:
            kind = "box"
            if tx in NUMERIC:
                x, y = y, x
        else:
            kind = "heatmap"
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    if kind == "scatter":
        d = df[[x, y]].apply(_num).dropna()
        d = d.sample(min(len(d), 5000), random_state=0)
        ax.scatter(d[x], d[y], s=6, alpha=0.5, color="#4a6fa5")
    elif kind == "line":
        if pd.api.types.is_numeric_dtype(df[x]):
            t = _num(df[x])
        else:
            parsed = pd.to_datetime(df[x], errors="coerce", format="mixed", utc=True)
            t = (
                parsed.dt.year + (parsed.dt.dayofyear - 1) / 366
            )  # decimal year, no date axis
        d = pd.DataFrame({"t": t, "v": _num(df[y])}).dropna().sort_values("t")
        ax.plot(d["t"], d["v"], lw=1, color="#4a6fa5")
    elif kind in ("box", "bar"):
        d = df[[x, y]].dropna()
        levels = list(pd.unique(d[x]))
        try:
            levels = sorted(levels)
        except TypeError:
            levels = sorted(levels, key=str)
        levels = levels[:40]
        groups = [_num(d.loc[d[x] == lv, y]).dropna() for lv in levels]
        if kind == "box":
            ax.boxplot(groups, showfliers=False)
        else:
            ax.bar(
                range(1, len(levels) + 1),
                [g.mean() if len(g) else np.nan for g in groups],
                color="#4a6fa5",
            )
        ax.set_xticks(range(1, len(levels) + 1))
        ax.set_xticklabels([str(lv) for lv in levels], rotation=60, fontsize=7)
    else:
        table = pd.crosstab(df[x], df[y])
        table = table.iloc[:40, :40]
        ax.imshow(table.values, aspect="auto", cmap="Blues")
        ax.set_yticks(range(len(table.index)))
        ax.set_yticklabels([str(v) for v in table.index], fontsize=7)
        ax.set_xticks(range(len(table.columns)))
        ax.set_xticklabels([str(v) for v in table.columns], rotation=60, fontsize=7)
    ax.set_xlabel(x)
    ax.set_ylabel(y if kind != "bar" else f"mean of {y}")
    ax.set_title(f"{kind}: {x} and {y}", fontsize=9)
    return _png(fig)


def describe(df: pd.DataFrame, cols: tuple[str, ...]) -> str:
    rows = []
    for c in cols:
        s = df[c]
        top = s.value_counts(dropna=True)
        line = (
            f"<b>{html.escape(str(c))}</b>: {s.notna().mean():.1%} recorded, {s.nunique()} distinct"
            + (
                f"; most common {html.escape(str(top.index[0]))} ({top.iloc[0] / max(1, s.notna().sum()):.1%})"
                if len(top)
                else ""
            )
        )
        v = _num(s)
        if v.notna().mean() > 0.9 and s.nunique() > 2:
            line += f"; min {v.min():.4g}, median {v.median():.4g}, max {v.max():.4g}"
        rows.append(f"<li>{line}</li>")
    sample = (
        df[list(cols)]
        .dropna()
        .sample(min(5, len(df[list(cols)].dropna())), random_state=SEED)
    )
    return "<ul>" + "".join(rows) + "</ul>" + sample.to_html(index=False, border=0)


def main(external_path: str, public_dir: str, sealed_dir: str) -> None:
    ext = json.load(open(external_path))
    pub, sealed = Path(public_dir), Path(sealed_dir)
    pub.mkdir(parents=True, exist_ok=True)
    sealed.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    urls = dict(corpus())
    data: dict[str, tuple[pd.DataFrame, dict]] = {}
    units: list[dict[str, Any]] = []
    for name, found in ext["tables"].items():
        merged: dict[tuple, dict] = {}
        for f in found["suppress"] + found["annotate"]:
            cols = tuple(sorted(f["columns"]))
            u = merged.setdefault(
                ("cols", cols),
                {"table": name, "cols": cols, "chart": None, "rules": [], "texts": []},
            )
            u["rules"].append(f["rule"])
            if f["rule"] in ("R4", "R6"):
                u["texts"].append([f["rule"], f["text"]])
        for f in found["caveats"]:
            u = merged.setdefault(
                ("chart", f["chart"]),
                {
                    "table": name,
                    "cols": None,
                    "chart": f["chart"],
                    "rules": [],
                    "texts": [],
                },
            )
            u["rules"].append(f["rule"])
            u["texts"].append([f["rule"], f["text"]])
        units.extend(merged.values())
    # Load every table once (needed for controls drawn from any table).
    for name in ext["tables"]:
        df = pd.read_csv(io.BytesIO(fetch(urls[name])))
        data[name] = (df, analyze(df))
    used: set[tuple[str, str]] = set()
    for u in units:
        df, a = data[u["table"]]
        if u["chart"]:
            used.add((u["table"], u["chart"]))
            c = next((c for c in a["recommendations"] if ckey(c) == u["chart"]), None)
            if c:
                used.add((u["table"], "|".join(sorted((c["x"], c["y"])))))
        else:
            used.add((u["table"], "|".join(u["cols"])))

    def control_for(u: dict) -> dict | None:
        order = [u["table"]] + rng.sample(sorted(data), len(data))
        for name in order:
            df, a = data[name]
            types = {
                p["name"]: p["semantic_type"] for p in a["profile"]["column_profiles"]
            }
            if u["cols"] is not None and len(u["cols"]) == 3:
                nums = [c for c in df.columns if types.get(c) in NUMERIC]
                triples = [
                    t
                    for t in itertools.combinations(sorted(nums), 3)
                    if (name, "|".join(t)) not in used
                ]
                if triples:
                    t = rng.choice(triples)
                    used.add((name, "|".join(t)))
                    return {"table": name, "cols": t, "chart": None}
                continue
            top = [c for c in a["recommendations"][:10] if c.get("y") is not None]
            if u["chart"]:
                family = u["chart"].split("|")[0]
                same = [c for c in top if c["chart"] == family]
                top = same or top
            pool = [
                c for c in top
                if (name, ckey(c)) not in used and (name, "|".join(sorted((c["x"], c["y"])))) not in used
            ]  # fmt: skip
            if pool:
                c = rng.choice(pool)
                used.add((name, ckey(c)))
                used.add((name, "|".join(sorted((c["x"], c["y"])))))
                if u["chart"]:
                    return {"table": name, "cols": None, "chart": ckey(c)}
                return {
                    "table": name,
                    "cols": tuple(sorted((c["x"], c["y"]))),
                    "chart": None,
                }
        return None

    items = [dict(u, status="flagged") for u in units]
    for u in units:
        c = control_for(u)
        if c is not None:
            items.append(dict(c, status="control", rules=[], texts=[]))
    rng.shuffle(items)

    blocks, key = [], {}
    for i, it in enumerate(items, start=1):
        df, a = data[it["table"]]
        types = {p["name"]: p["semantic_type"] for p in a["profile"]["column_profiles"]}
        if it["chart"]:
            chart = next((c for c in a["candidates"] if ckey(c) == it["chart"]), None)
            if chart is None:
                x, y = it["chart"].split("|")[1:3]
                chart = {"chart": it["chart"].split("|")[0], "x": x, "y": y}
            cols = (chart["x"], chart["y"])
        else:
            cols = it["cols"]
            chart = None
            if len(cols) == 2:
                chart = next(
                    (
                        c
                        for c in a["candidates"]
                        if c.get("y") is not None and {c["x"], c["y"]} == set(cols)
                    ),
                    None,
                )
        img = render(df, chart, cols, types)
        blocks.append(
            f"<section><h2>Item {i}</h2><p><b>{html.escape(it['table'])}</b> ({len(df):,} rows, "
            f"{len(df.columns)} columns). <a href='{doc_link(it['table'])}'>Documentation</a></p>"
            f"<img src='data:image/png;base64,{img}'/>{describe(df, tuple(cols))}"
            f"<p>{html.escape(Q1)}<br>{html.escape(Q2)}</p></section>"
        )
        key[i] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in it.items()}
    page = (
        "<!doctype html><meta charset='utf-8'><title>Blind review, stage 1</title>"
        "<style>body{font-family:system-ui;max-width:900px;margin:auto}section{border-top:1px solid #ccc;padding:8px 0}"
        "table{font-size:12px}img{max-width:100%}</style>"
        f"<h1>Blind review, stage 1</h1><p>{len(items)} items in random order. Answer both questions for every "
        "item in stage1_judgments.csv. Judge from the chart, the columns and the dataset's documentation.</p>"
        + "".join(blocks)
    )
    (pub / "stage1.html").write_text(page)
    (pub / "stage1_judgments.csv").write_text(
        "item,q1_mechanical_informative_unsure,q2_no_yes_unsure,q2_what,comment\n"
        + "".join(f"{i},,,,\n" for i in range(1, len(items) + 1))
    )
    # Stage 2: note and caveat texts (sealed until stage 1 is submitted)
    stage2 = [(i, t) for i, it in key.items() for _, t in it["texts"]]
    rng.shuffle(stage2)
    s2 = ["<!doctype html><meta charset='utf-8'><title>Blind review, stage 2</title><h1>Blind review, stage 2</h1>",
          "<p>Each line is a note or caveat that would be attached to the stage-1 item named. Judge each as true and "
          "relevant, true but irrelevant, or misleading.</p><ol>"]  # fmt: skip
    rows = ["line,item,judgement_true_relevant_irrelevant_misleading,comment"]
    for n, (i, t) in enumerate(stage2, start=1):
        s2.append(f"<li>Item {i}: {html.escape(t)}</li>")
        rows.append(f"{n},{i},,")
    (sealed / "stage2.html").write_text("".join(s2) + "</ol>")
    (sealed / "stage2_judgments.csv").write_text("\n".join(rows) + "\n")
    (sealed / "stage2_lines.json").write_text(
        json.dumps([[n, i, t] for n, (i, t) in enumerate(stage2, start=1)], indent=1)
    )
    (sealed / "key.json").write_text(json.dumps(key, indent=1))
    print(len(items), "stage-1 items;", len(stage2), "stage-2 lines")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
