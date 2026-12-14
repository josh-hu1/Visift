"""
Development regression gates for the frozen mechanical-relationship rules,
evaluated in the frozen evaluation harness (no production code exists).

Added after the freeze. It reruns the frozen detectors exactly as
run_development.py does and checks the gates of
evaluation/mechanical_rules_preregistration.md that the harness can check:

1. exact reproduction of development.json;
2. scores preserved, unsuppressed order preserved, candidates unchanged;
3. every suppressed chart has a flag with a reason (accessible with an
   explanation);
4. the pre-registered metrics, met exactly, and R@k / CR@k not lower;
5. every development hard negative;
6. no source change since the freeze (synthetic benchmark suites and tests
   therefore unchanged; CI on the freeze commit is cited, not rerun here);
7. runtime, measured for information: the gate applies to a production
   analyze(), which does not exist yet.

    PYTHONPATH=src:. python -m evaluation.mechanical_rules.gates_development \
        evaluation/results/mechanical_rules_v1/development.json \
        evaluation/results/mechanical_rules_v1/gates_development.json
"""

from __future__ import annotations

import copy
import json
import subprocess
import sys
import tempfile
import time
import warnings

import pandas as pd

from evaluation.mechanical_rules.reference import detect_all
from evaluation.real_world.benchmark import DATASET_DIR, SUITES
from visift.pipeline import analyze

warnings.filterwarnings("ignore")

FREEZE_SHA = "f99a2e0cd3da41f5ffdd727e8de205e248f2d856"
EXPECTED = {
    "no_outcome": {"R@3": 14, "CR@3": 40.0, "R@5": 24, "CR@5": 51.1, "R@10": 33, "CR@10": 68.8, "MRR": 0.2964},
    "outcome": {"R@3": 24, "CR@3": 68.6, "R@5": 31, "CR@5": 66.0, "R@10": 44, "CR@10": 91.7, "MRR": 0.4123},
}  # fmt: skip


def key(c: dict) -> str:
    return "|".join(str(c.get(k) or "") for k in ("chart", "x", "y", "aggregation"))


def main(committed_path: str, out_path: str) -> None:
    gates: list[dict] = []

    def gate(name: str, ok: bool, measured: object) -> None:
        gates.append({"gate": name, "pass": bool(ok), "measured": measured})
        print("PASS" if ok else "FAIL", name, measured, flush=True)

    # 1. Exact reproduction
    with tempfile.NamedTemporaryFile(suffix=".json") as tmp:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "evaluation.mechanical_rules.run_development",
                tmp.name,
            ],
            check=True,
            capture_output=True,
        )
        rerun = json.load(open(tmp.name))
    committed = json.load(open(committed_path))
    diffs = [
        k
        for k in committed["tables"]
        if committed["tables"][k] != rerun["tables"].get(k)
    ]
    gate(
        "1 exact reproduction of development.json",
        not diffs and committed["metrics"] == rerun["metrics"],
        {"tables_compared": len(committed["tables"]), "tables_differing": diffs},
    )

    # 2-3 and 7, table by table
    score_breaks, order_breaks, unexplained, timings = [], [], [], []
    for build, _ in SUITES.values():
        for spec in build():
            df = pd.read_csv(DATASET_DIR / spec.filename)
            for target in (None, spec.target):
                start = time.perf_counter()
                analysis = analyze(df, target=target)
                t_analyze = time.perf_counter() - start
                before = copy.deepcopy(
                    {key(c): c.get("score") for c in analysis["recommendations"]}
                )
                cands_before = sorted(key(c) for c in analysis["candidates"])
                start = time.perf_counter()
                found = detect_all(df, analysis, target)
                t_detect = time.perf_counter() - start
                timings.append(
                    [f"{spec.name}|{target}", round(t_analyze, 2), round(t_detect, 2)]
                )
                after = {key(c): c.get("score") for c in analysis["recommendations"]}
                if before != after or cands_before != sorted(
                    key(c) for c in analysis["candidates"]
                ):
                    score_breaks.append(f"{spec.name}|{target}")
                pairs = {frozenset(f["columns"]): f for f in found["suppress"]}
                original = [key(c) for c in analysis["recommendations"]]
                kept = found["ranked_after"]
                if kept != [k for k in original if k in set(kept)]:
                    order_breaks.append(f"{spec.name}|{target}")
                for c in analysis["recommendations"]:
                    f = pairs.get(frozenset((c.get("x"), c.get("y"))))
                    if f is not None and not (f.get("reason") and f.get("evidence")):
                        unexplained.append(key(c))
    gate(
        "2a scores and candidates unchanged by the detectors",
        not score_breaks,
        score_breaks,
    )
    gate(
        "2b unsuppressed charts keep their relative order",
        not order_breaks,
        order_breaks,
    )
    gate(
        "3 every suppressed chart has a reason and evidence",
        not unexplained,
        unexplained,
    )

    # 4. Metrics
    m = committed["metrics"]
    exact = all(
        m[mode]["suppressed"][k] == v
        for mode, d in EXPECTED.items()
        for k, v in d.items()
    )
    gate(
        "4a pre-registered metrics met exactly",
        exact,
        {mode: m[mode]["suppressed"] for mode in m},
    )
    not_lower = all(
        m[mode]["suppressed"][k] >= m[mode]["main"][k]
        for mode in m
        for k in ("R@3", "R@5", "R@10", "CR@3", "CR@5", "CR@10")
    )
    gate(
        "4b R@k and CR@k not lower than main",
        not_lower,
        {mode: m[mode]["main"] for mode in m},
    )

    # 5. Hard negatives
    T = committed["tables"]

    def flags(table: str, group: str, rule: str | None = None) -> list:
        return [f for f in T[table][group] if rule is None or f["rule"] == rule]

    lost = {k: v["expected_lost"] for k, v in T.items() if v["expected_lost"]}
    gate("5a no expected insight suppressed (both modes)", not lost, lost)
    nyc = [k for k in T if "nyc_weather" in k]
    dew = [
        k
        for k in nyc
        for _, ch in T[k]["suppressed_charts"]
        if {"temp", "dewp"} <= set(ch.split("|"))
    ]
    gate("5b NYC dew point vs temperature not suppressed", not dew, dew)
    trees = [f for k in T if "black_cherry" in k for f in flags(k, "annotate", "R6")]
    gate("5c Trees get no R6 note", not trees, trees)
    auto = [
        f["columns"] for k in T if "auto_mpg" in k for f in flags(k, "suppress", "R3")
    ]
    gate("5d Auto MPG cylinders vs origin not flagged by R3", not auto, auto)
    preg = [
        f["columns"]
        for k in T
        if "pima" in k
        for f in flags(k, "suppress", "R3")
        if "Pregnancies" in f["columns"]
    ]
    gate("5e Pima Pregnancies not flagged by R3", not preg, preg)
    econ = [f["columns"] for k in T if "us_economics" in k for f in flags(k, "annotate", "R4") if set(f["columns"]) == {"uempmed", "unemploy"}]  # fmt: skip
    gate("5f US Economics uempmed vs unemploy gets no R4 caveat", not econ, econ)
    bike = [f["columns"] for k in T if "bike" in k for f in T[k]["suppress"] if f["rule"] in ("R2", "R5") and set(f["columns"]) & {"workingday", "holiday", "weathersit"}]  # fmt: skip
    gate(
        "5g Bike workingday, holiday, weathersit not flagged by R2 or R5",
        not bike,
        bike,
    )
    tips = [f["chart"] for k in T if "tips" in k for f in flags(k, "caveats", "K2")]
    gate("5h Tips day charts get no K2 caveat (known miss)", not tips, tips)
    other_k2 = [
        f["chart"]
        for k in T
        if ("bike" in k or "bank" in k)
        for f in flags(k, "caveats", "K2")
    ]
    gate(
        "5i Bike weekday x workingday and Bank month x default get no K2",
        not other_k2,
        other_k2,
    )

    # 6. No source change since the freeze
    changed = subprocess.run(
        ["git", "diff", "--name-only", FREEZE_SHA, "HEAD", "--", "src", "tests", "evaluation/mechanical_rules/reference.py",
         "evaluation/mechanical_rules/synthetic.py", "evaluation/mechanical_rules_preregistration.md"],
        capture_output=True, text=True, check=True,
    ).stdout.split()  # fmt: skip
    gate(
        "6 src, tests and frozen files unchanged since the freeze", not changed, changed
    )

    # 7. Runtime, for information
    ratio = sorted((d / a if a else float("inf")) for _, a, d in timings)
    gates.append(
        {
            "gate": "7 runtime (production gate; reference harness measured for information only)",
            "pass": None,
            "measured": {
                "median_detect_over_analyze": round(ratio[len(ratio) // 2], 3),
                "max_detect_over_analyze": round(ratio[-1], 3),
                "per_table_seconds_analyze_detect": timings,
            },
        }
    )
    print(
        "INFO 7 runtime",
        gates[-1]["measured"]["median_detect_over_analyze"],
        gates[-1]["measured"]["max_detect_over_analyze"],
    )
    with open(out_path, "w") as fh:
        json.dump({"freeze_sha": FREEZE_SHA, "gates": gates}, fh, indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
