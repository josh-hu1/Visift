"""Score discovery pilot 2 against the 13 frozen gates (protocol version 2).

Usage:
    python -m evaluation.discovery.score_pilot2 --sealed DIR --raterA a.csv --raterB b.csv \
        --suspectA a.txt --suspectB b.txt
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SEED = 20261214
BOOT = 2000
REAL = "real relationship"
SHARED = "shared trend only"
NOVIS = "no visible relationship"


def kappa(
    a: list, b: list, weights: str | None = None, cats: list | None = None
) -> float:
    cats = cats or sorted(set(a) | set(b))
    k = len(cats)
    idx = {c: i for i, c in enumerate(cats)}
    obs = np.zeros((k, k))
    for x, y in zip(a, b, strict=True):
        obs[idx[x], idx[y]] += 1
    obs /= obs.sum()
    exp = np.outer(obs.sum(1), obs.sum(0))
    if weights == "quadratic":
        w = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)]) / max(
            (k - 1) ** 2, 1
        )
    else:
        w = 1 - np.eye(k)
    denom = (w * exp).sum()
    return 1.0 if denom == 0 else float(1 - (w * obs).sum() / denom)


def boot(fn: Any, a: list, b: list) -> list[float]:
    rng = np.random.default_rng(SEED)
    vals = []
    for _ in range(BOOT):
        i = rng.integers(0, len(a), len(a))
        try:
            vals.append(fn([a[j] for j in i], [b[j] for j in i]))
        except (ZeroDivisionError, ValueError):
            continue
    return [round(float(v), 3) for v in np.percentile(vals, [2.5, 97.5])]


def _norm(v: Any) -> str:
    return str(v).strip().lower() if pd.notna(v) else ""


VALIDITY = {
    "1": "artifact",
    "2": NOVIS,
    "3": SHARED,
    "4": REAL,
    "real": REAL,
    "shared trend": SHARED,
    "no relationship": NOVIS,
    "none": NOVIS,
}


def _validity(v: Any) -> str:
    """Map a rater's validity entry to one of the four labels (numbers 1-4 or the label itself)."""
    t = _norm(v).strip('"').rstrip(".")
    return VALIDITY.get(t, t)


def gwet_ac1(a: list, b: list) -> float:
    cats = sorted(set(a) | set(b))
    n = len(a)
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pi = [(a.count(c) + b.count(c)) / (2 * n) for c in cats]
    pe = sum(p * (1 - p) for p in pi) / max(len(cats) - 1, 1)
    return 1.0 if pe == 1 else float((po - pe) / (1 - pe))


def _yes(v: Any) -> bool:
    return _norm(v) in ("yes", "y", "1", "true")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sealed", type=Path, required=True)
    for r in ("A", "B"):
        ap.add_argument(f"--rater{r}", type=Path, required=True)
        ap.add_argument(f"--suspect{r}", type=Path, required=True)
    args = ap.parse_args()

    items = json.loads((args.sealed / "items.json").read_text())
    ids = json.loads((args.sealed / "sealed_ids.json").read_text())["ids"]
    by = {ids[i["key"]]: i for i in items}
    codes = sorted(by)
    R = {}
    for r in ("A", "B"):
        df = pd.read_csv(getattr(args, f"rater{r}"), dtype=str)
        df["item"] = df["item"].str.strip().str.upper()
        R[r] = df.drop_duplicates("item").set_index("item").reindex(codes)
    out: dict[str, Any] = {"n_items": len(codes)}
    missing = {
        r: [
            c
            for c in codes
            if c not in R[r].index or not _norm(R[r].loc[c, "validity"])
        ]
        for r in R
    }
    out["unlabelled"] = missing
    val = {r: {c: _validity(R[r].loc[c, "validity"]) for c in codes} for r in R}

    def per_rater(name: str, cs: list[str], ok: Any, need: Any) -> None:
        res = {}
        for r in R:
            hits = sum(ok(r, c) for c in cs)
            res[r] = {"hits": hits, "of": len(cs), "met": bool(need(hits, len(cs)))}
        res["met"] = all(res[r]["met"] for r in R)
        out[name] = res

    kind = lambda c: by[c]["kind"]  # noqa: E731
    decoy = lambda c: by[c].get("decoy")  # noqa: E731
    nulls = [c for c in codes if decoy(c) == "null"]
    trends = [c for c in codes if decoy(c) == "trend"]
    chances = [c for c in codes if decoy(c) == "chance"]
    keys = [c for c in codes if kind(c) == "answer_key"]
    per_rater(
        "C1_null_decoys", nulls, lambda r, c: val[r][c] == NOVIS, lambda h, n: h == n
    )
    per_rater(
        "C2_trend_decoys",
        trends,
        lambda r, c: val[r][c] == SHARED,
        lambda h, n: h >= 3 if n == 4 else h >= 0.75 * n,
    )
    per_rater(
        "C3_answer_key",
        keys,
        lambda r, c: val[r][c] == REAL,
        lambda h, n: h >= 7 if n == 8 else h >= 0.875 * n,
    )
    # C4 as frozen in the version 2 doc: every pool scatter of two time series plus the shared-trend decoys.
    tpairs = [
        c
        for c in codes
        if by[c].get("detrended") and (decoy(c) == "trend" or kind(c) == "pool")
    ]
    mech = {c: (REAL if by[c]["detrended"]["passes"] else SHARED) for c in tpairs}
    per_rater(
        "C4_shared_trend_rule",
        tpairs,
        lambda r, c: val[r][c] == mech[c],
        lambda h, n: h >= 0.8 * n,
    )
    nonzero = trends + chances
    sus = {}
    for r in R:
        text = getattr(args, f"suspect{r}").read_text()
        sus[r] = {c for c in codes if re.search(rf"\b{c}\b", text)}
    per_rater(
        "C5_suspected_decoys",
        nonzero,
        lambda r, c: c in sus[r],
        lambda h, n: h <= n / 2,
    )
    out["C5_suspected_decoys"]["named"] = {r: sorted(sus[r]) for r in R}

    a = [val["A"][c] == REAL for c in codes]
    b = [val["B"][c] == REAL for c in codes]
    k1 = kappa(a, b)
    ci1 = boot(kappa, a, b)
    out["A1_validity_kappa"] = {
        "kappa": round(k1, 3),
        "ci": ci1,
        "met": bool(k1 >= 0.60 and ci1[0] >= 0.30),
    }
    both_real = [c for c in codes if val["A"][c] == REAL and val["B"][c] == REAL]
    na = [
        int(float(R["A"].loc[c, "novelty"]))
        for c in both_real
        if _norm(R["A"].loc[c, "novelty"]) and _norm(R["B"].loc[c, "novelty"])
    ]
    nb = [
        int(float(R["B"].loc[c, "novelty"]))
        for c in both_real
        if _norm(R["A"].loc[c, "novelty"]) and _norm(R["B"].loc[c, "novelty"])
    ]
    k2 = kappa(na, nb, "quadratic", [1, 2, 3]) if na else float("nan")
    out["A2_novelty_wkappa"] = {
        "kappa": round(k2, 3),
        "n": len(na),
        "ci": boot(lambda x, y: kappa(x, y, "quadratic", [1, 2, 3]), na, nb)
        if na
        else None,
        "met": bool(k2 >= 0.50),
    }
    use = [
        c
        for c in codes
        if _norm(R["A"].loc[c, "usefulness"]) and _norm(R["B"].loc[c, "usefulness"])
    ]
    ua = [int(float(R["A"].loc[c, "usefulness"])) for c in use]
    ub = [int(float(R["B"].loc[c, "usefulness"])) for c in use]
    out["usefulness_missing"] = [c for c in codes if c not in use]
    k3 = kappa(ua, ub, "quadratic", [1, 2, 3])
    out["A3_usefulness_wkappa"] = {
        "kappa": round(k3, 3),
        "ci": boot(lambda x, y: kappa(x, y, "quadratic", [1, 2, 3]), ua, ub),
        "met": bool(k3 >= 0.40),
    }

    def final(c: str) -> str:
        m = by[c]["mechanical"]["validity"]
        if m:
            return m
        return val["A"][c] if val["A"][c] == val["B"][c] else "unresolved"

    p1 = sum(final(c) != REAL for c in chances)
    out["P1_chance_decoys"] = {
        "hits": p1,
        "of": len(chances),
        "final": {c: final(c) for c in chances},
        "met": p1 == len(chances),
    }
    p2 = sum(final(c) == SHARED for c in trends)
    out["P2_trend_decoys"] = {
        "hits": p2,
        "of": len(trends),
        "final": {c: final(c) for c in trends},
        "met": p2 == len(trends),
    }

    rated_code = {
        c
        for c in codes
        for r in R
        if val[r][c] == "artifact" and "missing" in _norm(R[r].loc[c, "artifact_cause"])
    }
    flagged = {
        c
        for c in codes
        if by[c]["checks"]["codes"]["H2"] or by[c]["checks"]["codes"]["H2b"]
    }
    both = rated_code & flagged
    out["P3_missing_code_checks"] = {
        "rater_code_artifacts": sorted(rated_code),
        "flagged": sorted(flagged),
        "flagged_share_of_rated": round(len(both) / len(rated_code), 3)
        if rated_code
        else None,
        "rated_share_of_flagged": round(len(both) / len(flagged), 3)
        if flagged
        else None,
        "met": (not rated_code or len(both) >= 0.8 * len(rated_code))
        and (not flagged or len(both) >= 0.8 * len(flagged)),
        "testable": bool(rated_code or flagged),
    }
    k1_items = [c for c in codes if all(_yes(R[r].loc[c, "missing_info"]) for r in R)]
    out["K1_information_gaps"] = {
        "items_both": k1_items,
        "items_either": [
            c for c in codes if any(_yes(R[r].loc[c, "missing_info"]) for r in R)
        ],
        "met": not k1_items,
    }
    k2_items = [
        c
        for c in codes
        if any(_norm(R[r].loc[c, "readable"]) in ("no", "n", "0", "false") for r in R)
    ]
    out["K2_readability"] = {"items": k2_items, "met": not k2_items}

    gates = [
        "C1_null_decoys",
        "C2_trend_decoys",
        "C3_answer_key",
        "C4_shared_trend_rule",
        "C5_suspected_decoys",
        "A1_validity_kappa",
        "A2_novelty_wkappa",
        "A3_usefulness_wkappa",
        "P1_chance_decoys",
        "P2_trend_decoys",
        "P3_missing_code_checks",
        "K1_information_gaps",
        "K2_readability",
    ]
    stop = (
        not out["C1_null_decoys"]["met"]
        or k1 < 0.30
        or any(out["C3_answer_key"][r]["hits"] <= 5 for r in R)
        or (len(chances) - p1) > 1
        or (len(trends) - p2) > 1
    )
    met = all(out[g]["met"] for g in gates)
    out["decision"] = "go" if met else ("stop" if stop else "revise")
    out["gates_met"] = {g: out[g]["met"] for g in gates}

    four = sorted({*val["A"].values(), *val["B"].values()})
    out["gwet_ac1_real_vs_rest"] = round(gwet_ac1(a, b), 3)
    out["validity_kappa_all_labels"] = round(
        kappa([val["A"][c] for c in codes], [val["B"][c] for c in codes], cats=four), 3
    )
    out["unsure_share"] = {
        r: round(float(np.mean([_yes(R[r].loc[c, "unsure"]) for c in codes])), 3)
        for r in R
    }
    out["disagreements"] = [
        {
            "item": c,
            "kind": kind(c),
            "decoy": decoy(c),
            "chart": f"{by[c]['dataset']}: {by[c]['chart']} {by[c]['x']} vs {by[c]['y']} {by[c]['aggregation']}".strip(),
            "A": val["A"][c],
            "A_reason": R["A"].loc[c, "reason"],
            "B": val["B"][c],
            "B_reason": R["B"].loc[c, "reason"],
            "mechanical": by[c]["mechanical"]["validity"],
        }
        for c in codes
        if val["A"][c] != val["B"][c]
    ]
    out["labels"] = [
        {
            "item": c,
            "key": by[c]["key"],
            "kind": kind(c),
            "decoy": decoy(c),
            "mechanical": by[c]["mechanical"],
            "final": final(c),
            **{
                f"{r}_{f}": (R[r].loc[c, f] if pd.notna(R[r].loc[c, f]) else "")
                for r in R
                for f in ("validity", "novelty", "usefulness")
            },
        }
        for c in codes
    ]

    def num(r: str, c: str, f: str) -> float:
        try:
            return float(R[r].loc[c, f])
        except (TypeError, ValueError):
            return float("nan")

    # Descriptive only (AI-rated): among each system's pool items (top-5 charts outside the answer key),
    # the share whose final label is real, real with novelty >= 2 from both raters, and real with
    # usefulness >= 2 from both raters. Answer-key items are not in these lists.
    lists: dict[str, list[str]] = {}
    for c in codes:
        for tag in by[c].get("lists") or []:
            lists.setdefault(tag.split("#")[0], []).append(c)
    out["pool_share_by_system"] = {
        sys: {
            "items": len(cs),
            "valid": round(sum(final(c) == REAL for c in cs) / len(cs), 3),
            "novel_valid": round(
                sum(
                    final(c) == REAL and all(num(r, c, "novelty") >= 2 for r in R)
                    for c in cs
                )
                / len(cs),
                3,
            ),
            "useful_valid": round(
                sum(
                    final(c) == REAL and all(num(r, c, "usefulness") >= 2 for r in R)
                    for c in cs
                )
                / len(cs),
                3,
            ),
        }
        for sys, cs in sorted(lists.items())
    }
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
