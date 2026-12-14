"""
Run the frozen reference detectors on the 12 development datasets (all three
real-world suites, both modes) and write every flag, annotation and caveat,
plus the benchmark metrics with R1/R2/R3/R5 suppressed.

Development data only. Its output fixes the exact values the regression
gates in evaluation/mechanical_rules_preregistration.md require.

    PYTHONPATH=src:. python -m evaluation.mechanical_rules.run_development \
        evaluation/results/mechanical_rules_v1/development.json
"""

from __future__ import annotations

import json
import sys
import warnings

import pandas as pd

from evaluation.mechanical_rules.reference import detect_all
from evaluation.real_world.benchmark import DATASET_DIR, SUITES, find_expectation_rank
from visift.pipeline import analyze

warnings.filterwarnings("ignore")


def key(c: dict) -> str:
    return "|".join(str(c.get(k) or "") for k in ("chart", "x", "y", "aggregation"))


def metrics(ranks: list[tuple[str, int | None]]) -> dict[str, float]:
    df = pd.DataFrame(ranks, columns=["dataset", "rank"])
    out: dict[str, float] = {}
    for k in (3, 5, 10):
        hits = int((df["rank"].notna() & (df["rank"] <= k)).sum())
        cap = int(df.groupby("dataset").size().clip(upper=k).sum())
        out[f"R@{k}"] = hits
        out[f"CR@{k}"] = round(100 * hits / cap, 1)
    out["MRR"] = round(float((1 / df["rank"].astype(float)).fillna(0).mean()), 4)
    out["n"] = len(df)
    return out


def main(path: str) -> None:
    result: dict[str, object] = {"tables": {}}
    pooled: dict[str, dict[str, list[tuple[str, int | None]]]] = {
        m: {"main": [], "suppressed": []} for m in ("no_outcome", "outcome")
    }
    for suite, (build, _) in SUITES.items():
        for spec in build():
            df = pd.read_csv(DATASET_DIR / spec.filename)
            for target in (None, spec.target):
                mode = "outcome" if target else "no_outcome"
                analysis = analyze(df, target=target)
                found = detect_all(df, analysis, target)
                pairs = {frozenset(f["columns"]) for f in found["suppress"]}
                recs = analysis["recommendations"]
                kept = [
                    c for c in recs if frozenset((c.get("x"), c.get("y"))) not in pairs
                ]
                moved, lost = [], []
                for e in spec.expected_insights:
                    if len(e.variables) < 2:
                        continue
                    before = find_expectation_rank(recs, e)[0]
                    after = find_expectation_rank(kept, e)[0]
                    pooled[mode]["main"].append((spec.name, before))
                    pooled[mode]["suppressed"].append((spec.name, after))
                    if before != after:
                        moved.append([e.name, before, after])
                    if before is not None and after is None:
                        lost.append(e.name)
                result["tables"][f"{suite}|{spec.name}|{target}"] = {
                    "suppress": found["suppress"],
                    "annotate": found["annotate"],
                    "caveats": found["caveats"],
                    "suppressed_charts": [
                        [i + 1, key(c)]
                        for i, c in enumerate(recs)
                        if frozenset((c.get("x"), c.get("y"))) in pairs
                    ],
                    "top10_before": [key(c) for c in recs[:10]],
                    "top10_after": [key(c) for c in kept[:10]],
                    "expected_moves": moved,
                    "expected_lost": lost,
                }
                print(
                    suite,
                    spec.name,
                    target,
                    len(found["suppress"]),
                    len(found["annotate"]),
                    len(found["caveats"]),
                    flush=True,
                )
    result["metrics"] = {
        m: {k: metrics(v) for k, v in d.items()} for m, d in pooled.items()
    }
    with open(path, "w") as fh:
        json.dump(result, fh, indent=1, default=str)
    print(json.dumps(result["metrics"], indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
