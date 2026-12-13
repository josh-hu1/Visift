"""Score the discovery pilot against the rules in pilot_freeze.md.

Usage:
    python -m evaluation.discovery.score_pilot --sealed DIR \
        --rater1 labels_rater1.csv --blinding labels_rater1-blinding.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 20261213
BOOT = 2000
BREAK_S = 600
VALID = {"valid but trivial", "valid finding"}
REJECT = {"artifact", "no real relationship"}
LABELS = ["artifact", "no real relationship", "valid but trivial", "valid finding"]


def cohen_kappa(a: list[str], b: list[str]) -> float:
    cats = sorted(set(a) | set(b))
    n = len(a)
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def gwet_ac1(a: list[bool], b: list[bool]) -> float:
    n = len(a)
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pi = (sum(a) + sum(b)) / (2 * n)
    pe = 2 * pi * (1 - pi)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def boot_ci(fn, a: list, b: list) -> list[float]:
    rng = np.random.default_rng(SEED)
    n = len(a)
    vals = []
    for _ in range(BOOT):
        idx = rng.integers(0, n, n)
        aa, bb = [a[i] for i in idx], [b[i] for i in idx]
        try:
            vals.append(fn(aa, bb))
        except ZeroDivisionError:
            continue
    return [round(float(v), 3) for v in np.percentile(vals, [2.5, 97.5])]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sealed", type=Path, required=True)
    parser.add_argument("--rater1", type=Path, required=True)
    parser.add_argument("--blinding", type=Path)
    parser.add_argument(
        "--packet-order",
        type=Path,
        required=True,
        help="rater 1 packet HTML, for presentation order",
    )
    args = parser.parse_args()

    items = json.loads((args.sealed / "items.json").read_text())
    ids = json.loads((args.sealed / "sealed_ids.json").read_text())
    code = ids["ids"]
    by_code = {code[i["key"]]: i for i in items}

    r1 = pd.read_csv(args.rater1, dtype=str).fillna("")
    r1 = r1[r1.practice == "0"].set_index("item")
    r2 = (
        pd.read_csv(args.sealed / "labels_rater2.csv", dtype=str)
        .fillna("")
        .set_index("item")
    )
    codes = sorted(by_code)
    missing1 = [c for c in codes if c not in r1.index or not r1.loc[c, "label"]]
    missing2 = [c for c in codes if c not in r2.index or not r2.loc[c, "label"]]
    print("unlabelled:", {"rater1": missing1, "rater2": missing2})
    codes = [c for c in codes if c not in missing1 and c not in missing2]
    l1 = [r1.loc[c, "label"].strip().lower() for c in codes]
    l2 = [r2.loc[c, "label"].strip().lower() for c in codes]

    out: dict = {"n_items": len(codes)}

    # Time per item (rater 1)
    import re

    order = re.findall(
        r'<div class="card" id="card-(\w+)">', args.packet_order.read_text()
    )
    order = [c for c in order if not c.startswith("PR")]
    stamps = pd.to_datetime(
        r1.reindex(order)["first_labelled_at"].replace("", np.nan), utc=True
    )
    gaps = stamps.diff().dt.total_seconds().dropna()
    kept = gaps[(gaps > 0) & (gaps <= BREAK_S)]
    out["median_seconds_per_item"] = (
        round(float(kept.median()), 1) if len(kept) else None
    )
    out["gaps_used"] = int(len(kept))

    # Calibration items
    for kind, good, name in (
        ("decoy", REJECT, "decoys_rejected"),
        ("answer_key", VALID, "answer_key_valid"),
    ):
        cs = [c for c in codes if by_code[c]["kind"] == kind]
        out[name] = {
            "rater1": f"{sum(r1.loc[c, 'label'] in good for c in cs)} of {len(cs)}",
            "rater2": f"{sum(r2.loc[c, 'label'] in good for c in cs)} of {len(cs)}",
        }

    # Agreement
    b1 = [x == "valid finding" for x in l1]
    b2 = [x == "valid finding" for x in l2]
    out["kappa_valid_finding"] = round(
        cohen_kappa([str(x) for x in b1], [str(x) for x in b2]), 3
    )
    out["kappa_valid_finding_ci"] = boot_ci(
        lambda a, b: cohen_kappa([str(x) for x in a], [str(x) for x in b]), b1, b2
    )
    out["kappa_four_labels"] = round(cohen_kappa(l1, l2), 3)
    out["kappa_four_labels_ci"] = boot_ci(cohen_kappa, l1, l2)
    out["ac1_valid_finding"] = round(gwet_ac1(b1, b2), 3)
    out["ac1_valid_finding_ci"] = boot_ci(gwet_ac1, b1, b2)
    out["raw_agreement_four_labels"] = round(
        float(np.mean([a == b for a, b in zip(l1, l2, strict=True)])), 3
    )
    out["confusion"] = pd.crosstab(
        pd.Series(l1, name="rater1"), pd.Series(l2, name="rater2")
    ).to_dict()
    out["unsure_share"] = {
        "rater1": round(
            float(np.mean([r1.loc[c, "unsure"] in ("1", "true") for c in codes])), 3
        ),
        "rater2": round(
            float(np.mean([r2.loc[c, "unsure"] in ("1", "true") for c in codes])), 3
        ),
    }

    # Automatic checks against raters
    audit = {}
    for auto, expect in (
        ("artifact", {"artifact"}),
        ("valid but trivial", {"valid but trivial"}),
        ("not supported", {"no real relationship"}),
    ):
        cs = [
            c
            for c in codes
            if by_code[c]["auto_label"] == auto and by_code[c]["kind"] != "decoy"
        ]
        audit[auto] = {
            "items": len(cs),
            "rater1_matches": sum(r1.loc[c, "label"] in expect for c in cs),
            "rater2_matches": sum(r2.loc[c, "label"] in expect for c in cs),
        }
    out["auto_check_audit"] = audit

    # Disagreements
    rows = []
    for c, a, b in zip(codes, l1, l2, strict=True):
        it = by_code[c]
        if a != b:
            rows.append(
                {
                    "item": c,
                    "kind": it["kind"],
                    "chart": f"{it['dataset']}: {it['chart']} {it['draw_x']} vs {it['draw_y']} {it['aggregation']}".strip(),
                    "rater1": a,
                    "rater1_reason": r1.loc[c, "reason"],
                    "rater2": b,
                    "rater2_reason": r2.loc[c, "reason"],
                    "auto": it["auto_label"],
                }
            )
    out["disagreements"] = rows

    # Blinding
    if args.blinding:
        g = pd.read_csv(args.blinding, dtype=str).fillna("").set_index("item")
        truth = {a["item"]: a["system"] for a in ids["blinding_answers"]}
        answered = [c for c in truth if c in g.index and g.loc[c, "label"]]
        correct = sum(g.loc[c, "label"] == truth[c] for c in answered)
        from scipy.stats import binomtest

        out["blinding"] = {
            "answered": len(answered),
            "of": len(truth),
            "correct": correct,
            "share": round(correct / len(answered), 3) if answered else None,
            "p_vs_chance": round(binomtest(correct, len(answered), 0.5).pvalue, 3)
            if answered
            else None,
            "pure_guess_marked": int(
                sum(g.loc[c, "unsure"] in ("1", "true") for c in answered)
            ),
            "clues": {c: g.loc[c, "reason"] for c in answered if g.loc[c, "reason"]},
        }

    # Missing-information mentions
    words = (
        "missing",
        "need",
        "unclear",
        "not told",
        "no info",
        "don't know",
        "can't tell",
        "cannot tell",
        "would need",
    )
    out["missing_info_mentions"] = {
        "rater1": [
            c for c in codes if any(w in r1.loc[c, "reason"].lower() for w in words)
        ],
        "rater2": [
            c for c in codes if any(w in r2.loc[c, "reason"].lower() for w in words)
        ],
    }
    out["labels"] = [
        {
            "item": c,
            "kind": by_code[c]["kind"],
            "key": by_code[c]["key"],
            "auto": by_code[c]["auto_label"],
            "rater1": a,
            "rater2": b,
        }
        for c, a, b in zip(codes, l1, l2, strict=True)
    ]
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
