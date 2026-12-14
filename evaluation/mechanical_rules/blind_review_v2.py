"""
Revised blind review (amendment A6 in
evaluation/mechanical_rules_validation_amendments.md).

Written AFTER the external corpus was run and after the first sheet showed a
sampling imbalance; committed before this script was run. It covers only the
rules still eligible after the synthetic suites: R5 (suppression) and K1-K3
(annotation).

- Flagged units: every external R5 pair and every K1-K3 caveated chart
  (a census, inclusion probability 1).
- Controls: for each flagged unit, up to CONTROLS_PER_UNIT charts from the
  SAME table and the SAME chart family, from the table's full ranked list,
  never a detector-touched chart or pair (any rule), preferring charts that
  share a column with the flagged unit, then the rest; drawn without
  replacement with seed SEED. Each control's inclusion probability within
  its stratum is recorded. Shortfalls are recorded, never filled from other
  tables or other chart families.
- Items are shuffled with SEED and split into batches of BATCH_SIZE.
  Every item asks the same three questions; nothing shows a rule name, a
  detector decision, a note, a caveat or evidence text.
- Stage B (sealed until every stage-A batch is submitted): the caveat texts
  of flagged K items, for the pre-registered true and relevant / true but
  irrelevant / misleading judgement.

    PYTHONPATH=src:. python -m evaluation.mechanical_rules.blind_review_v2 \
        <external.json> <out_public> <out_sealed>
"""

from __future__ import annotations

import hashlib
import html
import io
import json
import random
import sys
import warnings
from pathlib import Path

import pandas as pd

from evaluation.mechanical_rules.blind_sheet import ckey, describe, doc_link, render
from evaluation.mechanical_rules.run_external import corpus, fetch
from visift.pipeline import analyze

warnings.filterwarnings("ignore")

SEED = 20261214_2
ELIGIBLE = ("R5", "K1", "K2", "K3")
CONTROLS_PER_UNIT = 3
BATCH_SIZE = 10
QA = (
    "A. Set aside? Should this chart be left out of the ranking because its pattern only "
    "reflects how a column was built, coded or timed? Answer yes, no or unsure."
)
QB = (
    "B. Caveat? Does a reader need a factual warning about how these rows were scheduled, "
    "selected or recorded? Answer no, yes (say what) or unsure."
)
QC = "C. Useful? Is this chart worth keeping among the recommendations? Answer yes, no or unsure."


def pair(c: dict) -> str:
    return "|".join(sorted((str(c["x"]), str(c["y"]))))


def main(external_path: str, public_dir: str, sealed_dir: str) -> None:
    ext = json.load(open(external_path))
    pub, sealed = Path(public_dir), Path(sealed_dir)
    pub.mkdir(parents=True, exist_ok=True)
    sealed.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    urls = dict(corpus())

    flagged, touched = [], {}
    for name, found in sorted(ext["tables"].items()):
        t = touched.setdefault(name, {"pairs": set(), "charts": set()})
        for f in found["suppress"] + found["annotate"]:
            cols = sorted(map(str, f["columns"]))
            for a in cols:
                for b in cols:
                    if a < b:
                        t["pairs"].add(f"{a}|{b}")
            if f["rule"] == "R5":
                flagged.append(
                    {
                        "table": name,
                        "unit": "pair",
                        "pair": "|".join(cols),
                        "rules": ["R5"],
                        "texts": [],
                    }
                )
        for f in found["caveats"]:
            t["charts"].add(f["chart"])
            t["pairs"].add("|".join(sorted(f["chart"].split("|")[1:3])))
            if f["rule"] in ("K1", "K2", "K3"):
                same = next(
                    (
                        u
                        for u in flagged
                        if u["table"] == name and u.get("chart") == f["chart"]
                    ),
                    None,
                )
                if same:
                    same["rules"].append(f["rule"])
                    same["texts"].append([f["rule"], f["text"]])
                else:
                    flagged.append({"table": name, "unit": "chart", "chart": f["chart"], "rules": [f["rule"]],
                                    "texts": [[f["rule"], f["text"]]]})  # fmt: skip

    data = {}
    for name in sorted({u["table"] for u in flagged}):
        df = pd.read_csv(io.BytesIO(fetch(urls[name])))
        data[name] = (df, analyze(df))

    items = [dict(u, status="flagged", inclusion_probability=1.0) for u in flagged]
    shortfalls = []
    used: dict[str, set[str]] = {}
    for u in flagged:
        df, a = data[u["table"]]
        ranked = [c for c in a["recommendations"] if c.get("y") is not None]
        if u["unit"] == "chart":
            family = u["chart"].split("|")[0]
            cols = set(u["chart"].split("|")[1:3])
        else:
            c0 = next((c for c in ranked if pair(c) == u["pair"]), None)
            family = c0["chart"] if c0 else None
            cols = set(u["pair"].split("|"))
        t = touched[u["table"]]
        taken = used.setdefault(u["table"], set())
        pool = [
            c for c in ranked
            if (family is None or c["chart"] == family) and ckey(c) not in t["charts"]
            and pair(c) not in t["pairs"] and pair(c) not in taken
        ]  # fmt: skip
        sharing = [c for c in pool if {str(c["x"]), str(c["y"])} & cols]
        rest = [c for c in pool if c not in sharing]
        chosen = []
        for stratum in (sharing, rest):
            need = CONTROLS_PER_UNIT - len(chosen)
            if need <= 0:
                break
            pick = rng.sample(stratum, min(need, len(stratum)))
            for c in pick:
                chosen.append((c, len(pick) / len(stratum)))
        for c, p in chosen:
            taken.add(pair(c))
            items.append({"table": u["table"], "unit": "chart", "chart": ckey(c), "rules": [], "texts": [],
                          "status": "control", "inclusion_probability": round(p, 4)})  # fmt: skip
        if len(chosen) < CONTROLS_PER_UNIT:
            shortfalls.append(
                {"table": u["table"], "wanted": CONTROLS_PER_UNIT, "found": len(chosen)}
            )
    rng.shuffle(items)

    batches = [items[i : i + BATCH_SIZE] for i in range(0, len(items), BATCH_SIZE)]
    key, hashes = {}, {}
    for b, batch in enumerate(batches, start=1):
        blocks = []
        for it in batch:
            n = len(key) + 1
            df, a = data[it["table"]]
            types = {
                p["name"]: p["semantic_type"] for p in a["profile"]["column_profiles"]
            }
            if it["unit"] == "chart":
                ch = next((c for c in a["candidates"] if ckey(c) == it["chart"]), None)
                kind, x, y = it["chart"].split("|")[:3]
                chart = ch or {"chart": kind, "x": x, "y": y}
                cols = (chart["x"], chart["y"])
            else:
                cols = tuple(it["pair"].split("|"))
                chart = next(
                    (
                        c
                        for c in a["candidates"]
                        if c.get("y") is not None and pair(c) == it["pair"]
                    ),
                    None,
                )
            img = render(df, chart, cols, types)
            blocks.append(
                f"<section><h2>Item {n}</h2><p><b>{html.escape(it['table'])}</b> ({len(df):,} rows, "
                f"{len(df.columns)} columns). <a href='{doc_link(it['table'])}'>Documentation</a></p>"
                f"<img src='data:image/png;base64,{img}'/>{describe(df, tuple(cols))}"
                f"<p>{html.escape(QA)}<br>{html.escape(QB)}<br>{html.escape(QC)}</p></section>"
            )
            key[n] = dict(it, batch=b)
        page = (
            f"<!doctype html><meta charset='utf-8'><title>Blind review, batch {b} of {len(batches)}</title>"
            "<style>body{font-family:system-ui;max-width:900px;margin:auto}section{border-top:1px solid #ccc;"
            "padding:8px 0}table{font-size:12px}img{max-width:100%}</style>"
            f"<h1>Blind review, batch {b} of {len(batches)}</h1><p>Answer A, B and C for every item in "
            f"batch{b}_judgments.csv, from the chart, the columns and the dataset's documentation.</p>"
            + "".join(blocks)
        )
        first = len(key) - len(batch) + 1
        form = "item,a_set_aside_yes_no_unsure,b_caveat_no_yes_unsure,b_what,c_useful_yes_no_unsure,comment\n"
        form += "".join(f"{i},,,,,\n" for i in range(first, len(key) + 1))
        for fname, content in (
            (f"batch{b}.html", page),
            (f"batch{b}_judgments.csv", form),
        ):
            (sealed / fname).write_text(content)
            hashes[fname] = hashlib.sha256(content.encode()).hexdigest()
    stage_b = [(i, r, t) for i, it in key.items() for r, t in it["texts"]]
    rng.shuffle(stage_b)
    lines = [[n, i, t] for n, (i, _, t) in enumerate(stage_b, start=1)]
    sb = ["<!doctype html><meta charset='utf-8'><title>Blind review, stage B</title><h1>Stage B</h1><p>Each line is "
          "a caveat that would be added to the review item named. Judge each as true and relevant, true but "
          "irrelevant, or misleading.</p><ol>"]  # fmt: skip
    sb += [f"<li>Item {i}: {html.escape(t)}</li>" for _, i, t in lines]
    sb_form = (
        "line,item,judgement_true_relevant_irrelevant_misleading,comment\n"
        + "".join(f"{n},{i},,\n" for n, i, _ in lines)
    )
    (sealed / "stageB.html").write_text("".join(sb) + "</ol>")
    (sealed / "stageB_judgments.csv").write_text(sb_form)
    (sealed / "stageB_lines.json").write_text(json.dumps(lines, indent=1))
    (sealed / "key_v2.json").write_text(
        json.dumps({"items": key, "shortfalls": shortfalls}, indent=1)
    )
    burden = {
        "batches": len(batches),
        "items": len(items),
        "batch_size": BATCH_SIZE,
        "batch_sha256": hashes,
    }
    (pub / "review_plan.json").write_text(json.dumps(burden, indent=1))
    (sealed / "stageB_size.json").write_text(json.dumps({"stage_b_lines": len(lines)}))
    print(json.dumps({k: v for k, v in burden.items() if k != "batch_sha256"}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
