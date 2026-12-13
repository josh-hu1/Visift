"""Simulate the cyclical-field rule on current main with type overrides (development only, no code change)."""
import json, sys, warnings
warnings.filterwarnings("ignore")
import pandas as pd
from visift.pipeline import analyze
from visift.datasets import SAMPLES, load_sample
from evaluation.real_world.benchmark import SUITES, DATASET_DIR, find_expectation_rank

CYC = {"mnth": "ordinal", "month": "ordinal", "day": "ordinal"}

def key(c): return "|".join(str(c.get(k) or "") for k in ("chart", "x", "y", "aggregation"))

def overrides(df):
    return {c: v for c, v in CYC.items() if c in df.columns and str(df[c].dtype).startswith("int")}

frames = [(suite, s, pd.read_csv(DATASET_DIR / s.filename)) for suite, (b, _) in SUITES.items() for s in b()]
frames += [("sample", type("S", (), {"name": "sample_" + n, "target": None, "expected_insights": []}), load_sample(n)) for n in SAMPLES]
out = {}
for suite, spec, df in frames:
    ov = overrides(df)
    for t in (None, spec.target) if spec.target else (None,):
        for which in ("base", "C"):
            if which == "C" and not ov:
                continue
            a = analyze(df, target=t, types=ov if which == "C" else None)
            recs = a["recommendations"]
            ranks = {e.name: find_expectation_rank(recs, e)[0] for e in spec.expected_insights if len(e.variables) > 1}
            out[f"{suite}|{spec.name}|{t}|{which}"] = {
                "overrides": ov if which == "C" else {}, "n_rows": len(df),
                "types": None,
                "n_candidates": len([c for c in a["candidates"] if c.get("y") is not None]),
                "scored": {key(c): c["score"] for c in a["scored"]},
                "order": [key(c) for c in recs],
                "distributions": [d["x"] for d in a["distributions"]],
                "ranks": ranks,
                "top": [(key(c), c["score"]) for c in recs[:10]],
            }
    print(suite, spec.name, ov, flush=True)
json.dump(out, open(sys.argv[1], "w"), default=str)
