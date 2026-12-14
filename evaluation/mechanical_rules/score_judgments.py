"""
Score the blind judgements against the pre-registered external limits
(amendment A3 maps the two-stage sheets onto them; the limits do not change).

Added after the freeze and committed before the external corpus was run.

    PYTHONPATH=src:. python -m evaluation.mechanical_rules.score_judgments \
        <external.json> <key.json> <stage2_lines.json> \
        <stage1_judgments.csv> <stage2_judgments.csv> <out.json>
"""

from __future__ import annotations

import io
import json
import sys
from collections import Counter

import pandas as pd

from evaluation.mechanical_rules.reference import detect_all
from evaluation.mechanical_rules.run_external import corpus, fetch
from visift.pipeline import analyze

SUPPRESS_LIMITS = {"R1": 0, "R2": 0, "R3": 1, "R5": 1}
ANNOTATE_LIMITS = {"R4": 1, "R6": 1}
CAVEATS = ("K1", "K2", "K3")


def _norm(v: object) -> str:
    return str(v).strip().lower() if pd.notna(v) else ""


def main(
    external_path, key_path, lines_path, stage1_path, stage2_path, out_path
) -> None:
    ext = json.load(open(external_path))
    key = {int(k): v for k, v in json.load(open(key_path)).items()}
    lines = json.load(open(lines_path))
    s1 = pd.read_csv(stage1_path).set_index("item")
    s2 = pd.read_csv(stage2_path).set_index("line")
    missing1 = [
        i
        for i in key
        if _norm(s1.loc[i].iloc[0]) not in ("mechanical", "informative", "unsure")
    ]
    missing2 = [
        n
        for n, _, _ in lines
        if _norm(s2.loc[n].iloc[1])
        not in (
            "true and relevant",
            "true but irrelevant",
            "misleading",
            "relevant",
            "irrelevant",
        )
    ]
    result: dict = {
        "incomplete_stage1": missing1,
        "incomplete_stage2": missing2,
        "rules": {},
        "reported": {},
    }

    # Facts: every note and caveat must be reproduced byte for byte by a rerun.
    urls = dict(corpus())
    mismatched = []
    for name, found in ext["tables"].items():
        texts = [f["text"] for f in found["annotate"] + found["caveats"]]
        if not texts:
            continue
        df = pd.read_csv(io.BytesIO(fetch(urls[name])))
        again = detect_all(df, analyze(df))
        rerun = {f["text"] for f in again["annotate"] + again["caveats"]}
        mismatched += [[name, t] for t in texts if t not in rerun]
    result["facts_mismatched"] = mismatched

    for rule, limit in SUPPRESS_LIMITS.items():
        items = [
            i
            for i, it in key.items()
            if it["status"] == "flagged" and rule in it["rules"]
        ]
        labels = Counter(_norm(s1.loc[i].iloc[0]) for i in items)
        fp = labels["informative"] + labels["unsure"]
        result["rules"][rule] = {"flagged_items": len(items), "labels": dict(labels), "false_positives": fp,
                                 "limit": limit, "pass": fp <= limit}  # fmt: skip
    text_rule = {(i, t): r for i, it in key.items() for r, t in it["texts"]}
    by_rule: dict[str, Counter] = {}
    for n, i, t in lines:
        label = _norm(s2.loc[n].iloc[1])
        label = {
            "relevant": "true and relevant",
            "irrelevant": "true but irrelevant",
        }.get(label, label)
        by_rule.setdefault(text_rule[(i, t)], Counter())[label] += 1
    for rule, limit in ANNOTATE_LIMITS.items():
        c = by_rule.get(rule, Counter())
        result["rules"][rule] = {"lines": sum(c.values()), "labels": dict(c), "limit_misleading": limit,
                                 "pass": c["misleading"] <= limit}  # fmt: skip
    for rule in CAVEATS:
        c = by_rule.get(rule, Counter())
        total = sum(c.values())
        irrelevant_ok = (c["true but irrelevant"] <= total / 5) if total >= 5 else None
        result["rules"][rule] = {"lines": total, "labels": dict(c), "misleading": c["misleading"],
                                 "irrelevant_share": (c["true but irrelevant"] / total) if total else None,
                                 "pass": c["misleading"] == 0 and irrelevant_ok is not False,
                                 "irrelevant_gate": "evaluated" if total >= 5 else "reported only (fewer than 5)"}  # fmt: skip
    # Any fact mismatch fails the rule that produced the text.
    for name, t in mismatched:
        for it in key.values():
            for r, tt in it["texts"]:
                if tt == t and it["table"] == name:
                    result["rules"][r]["pass"] = False
                    result["rules"][r]["facts_mismatched"] = True
    # Reported, not gated
    controls = [i for i, it in key.items() if it["status"] == "control"]
    flagged = [i for i, it in key.items() if it["status"] == "flagged"]
    result["reported"]["q1_controls"] = dict(
        Counter(_norm(s1.loc[i].iloc[0]) for i in controls)
    )
    result["reported"]["q1_flagged"] = dict(
        Counter(_norm(s1.loc[i].iloc[0]) for i in flagged)
    )
    result["reported"]["q2_controls"] = dict(
        Counter(_norm(s1.loc[i].iloc[1]) for i in controls)
    )
    result["reported"]["q2_flagged"] = dict(
        Counter(_norm(s1.loc[i].iloc[1]) for i in flagged)
    )
    result["failed_tables"] = ext.get("failed", {})
    with open(out_path, "w") as fh:
        json.dump(result, fh, indent=1)
    print(json.dumps(result["rules"], indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:7])
