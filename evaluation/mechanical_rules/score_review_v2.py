"""
Frozen analysis for the revised blind review (amendment A6). Committed
before any judgement was collected; run only after every stage-A batch and
stage B are submitted.

Acceptance criteria are the pre-registered ones, unchanged:

- R5: false positives (answer A on an R5 item is "no" or "unsure") <= 1.
- K1-K3: no stage-B line judged misleading; true but irrelevant <= 1 in 5
  where >= 5 lines fired for that caveat, otherwise "inconclusive".
- Every caveat text must be reproduced byte for byte by a rerun of the
  frozen detectors on the same table; a mismatch fails that caveat.

A rule's verdict is "fail" if any limit fails. Otherwise it is
"inconclusive" if any criterion cannot be checked: no external firings, or
fewer than 5 firings for the relevance limit. Only a rule whose every
criterion is checked and met is "pass". Zero firings never count as a pass.
Flagged-versus-control comparisons
(answers B and C) are descriptive, weighted by 1 / inclusion probability.
They are reported per table, and as "inconclusive" when the flagged items
come from fewer than 5 tables, because items within a table are not
independent.

    PYTHONPATH=src:. python -m evaluation.mechanical_rules.score_review_v2 \
        <external.json> <key_v2.json> <stageB_lines.json> <judgments_dir> <out.json>
"""

from __future__ import annotations

import io
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from evaluation.mechanical_rules.reference import detect_all
from evaluation.mechanical_rules.run_external import corpus, fetch
from visift.pipeline import analyze


def _n(v: object) -> str:
    return str(v).strip().lower() if pd.notna(v) else ""


def main(external_path, key_path, lines_path, judgments_dir, out_path) -> None:
    ext = json.load(open(external_path))
    key = {int(k): v for k, v in json.load(open(key_path))["items"].items()}
    lines = json.load(open(lines_path))
    jd = Path(judgments_dir)
    stage_a = pd.concat(
        [pd.read_csv(p) for p in sorted(jd.glob("batch*_judgments.csv"))]
    ).set_index("item")
    stage_b = (
        pd.read_csv(jd / "stageB_judgments.csv").set_index("line")
        if lines
        else pd.DataFrame()
    )
    out: dict = {
        "incomplete": [
            i for i in key if i not in stage_a.index or _n(stage_a.loc[i].iloc[0]) == ""
        ],
        "rules": {},
        "descriptive": {},
    }

    flagged = {r: [i for i, it in key.items() if it["status"] == "flagged" and r in it["rules"]] for r in ("R5", "K1", "K2", "K3")}  # fmt: skip
    # R5
    labels = Counter(_n(stage_a.loc[i].iloc[0]) for i in flagged["R5"])
    fp = labels["no"] + labels["unsure"]
    out["rules"]["R5"] = {
        "flagged_items": len(flagged["R5"]),
        "tables": len({key[i]["table"] for i in flagged["R5"]}),
        "answer_a": dict(labels),
        "false_positives": fp,
        "limit": 1,
        "verdict": "fail"
        if fp > 1
        else ("inconclusive (no external firings)" if not flagged["R5"] else "pass"),
    }
    # Facts
    urls = dict(corpus())
    mismatched = set()
    for name, found in ext["tables"].items():
        texts = [f["text"] for f in found["caveats"] if f["rule"] in ("K1", "K2", "K3")]
        if texts:
            df = pd.read_csv(io.BytesIO(fetch(urls[name])))
            again = {f["text"] for f in detect_all(df, analyze(df))["caveats"]}
            mismatched |= {t for t in texts if t not in again}
    # K1-K3
    text_rule = {(i, t): r for i, it in key.items() for r, t in it["texts"]}
    by_rule: dict[str, Counter] = defaultdict(Counter)
    for n, i, t in lines:
        lab = _n(stage_b.loc[n].iloc[1])
        lab = lab.replace("_", " ")
        if "misleading" in lab:
            lab = "misleading"
        elif "irrelevant" in lab:
            lab = "true but irrelevant"
        elif "relevant" in lab:
            lab = "true and relevant"
        by_rule[text_rule[(i, t)]][lab] += 1
    for r in ("K1", "K2", "K3"):
        c = by_rule[r]
        total = sum(c.values())
        facts_ok = not any(
            text_rule.get((i, t)) == r and t in mismatched for _, i, t in lines
        )
        misleading_ok = c["misleading"] == 0
        if total >= 5:
            relevance = "pass" if c["true but irrelevant"] <= total / 5 else "fail"
        else:
            relevance = (
                "inconclusive (fewer than 5 fired)"
                if total
                else "inconclusive (no external firings)"
            )
        out["rules"][r] = {
            "lines": total,
            "tables": len({key[i]["table"] for i in flagged[r]}),
            "labels": dict(c),
            "facts_reproduced": facts_ok,
            "misleading_limit": "pass" if misleading_ok else "fail",
            "relevance_limit": relevance,
            "verdict": "fail"
            if not (facts_ok and misleading_ok) or relevance == "fail"
            else ("inconclusive" if relevance.startswith("inconclusive") else "pass"),
        }
    # Descriptive: answers B and C, flagged vs control, inverse-probability weighted, per table
    rows = []
    for i, it in key.items():
        if i in stage_a.index:
            a = stage_a.loc[i]
            rows.append({"table": it["table"], "status": it["status"], "w": 1 / it["inclusion_probability"],
                         "b": _n(a.iloc[1]), "c": _n(a.iloc[3])})  # fmt: skip
    d = pd.DataFrame(rows)
    if not d.empty:
        for col in ("b", "c"):
            out["descriptive"][col] = (
                d.groupby(["table", "status", col])["w"]
                .sum()
                .round(3)
                .reset_index()
                .to_dict("records")
            )
        n_tables = d[d["status"] == "flagged"]["table"].nunique()
        out["descriptive"]["inference"] = (
            "inconclusive (flagged items from fewer than 5 tables)"
            if n_tables < 5
            else "descriptive only"
        )
    out["missing_tables"] = ext.get("failed", {})
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=1, default=str)
    print(json.dumps(out["rules"], indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:6])
