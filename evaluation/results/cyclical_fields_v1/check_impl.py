"""Run the implementation (no overrides) the same way as the simulation and
compare it chart for chart with sim_main.json, plus type detection vs main."""
import json, sys, warnings
warnings.filterwarnings("ignore")
import pandas as pd
from visift.pipeline import analyze
from visift.datasets import SAMPLES, load_sample
from visift.semantic_types import classify_column
from evaluation.real_world.benchmark import SUITES, DATASET_DIR, find_expectation_rank

def key(c): return "|".join(str(c.get(k) or "") for k in ("chart", "x", "y", "aggregation"))

mode = sys.argv[1]  # "types" or "run"
frames = [(suite, s, pd.read_csv(DATASET_DIR / s.filename)) for suite, (b, _) in SUITES.items() for s in b()]
frames += [("sample", type("S", (), {"name": "sample_" + n, "target": None, "expected_insights": []}), load_sample(n)) for n in SAMPLES]
out = {}
for suite, spec, df in frames:
    if mode == "types":
        out[f"{suite}|{spec.name}"] = {c: classify_column(df[c]) for c in df.columns}
        continue
    for t in (None, spec.target) if spec.target else (None,):
        a = analyze(df, target=t)
        recs = a["recommendations"]
        ranks = {e.name: find_expectation_rank(recs, e)[0] for e in spec.expected_insights if len(e.variables) > 1}
        out[f"{suite}|{spec.name}|{t}"] = {
            "n_candidates": len([c for c in a["candidates"] if c.get("y") is not None]),
            "scored": {key(c): c["score"] for c in a["scored"]},
            "order": [key(c) for c in recs],
            "distributions": [d["x"] for d in a["distributions"]],
            "ranks": ranks,
            "types": {c: p.get("semantic_type") for c, p in a["profile"]["column_profiles"].items()} if isinstance(a["profile"].get("column_profiles"), dict) else None,
        }
    print(suite, spec.name, flush=True)
json.dump(out, open(sys.argv[2], "w"), default=str)
