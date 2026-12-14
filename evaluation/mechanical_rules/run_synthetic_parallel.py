"""
Run the frozen synthetic suite (evaluation/mechanical_rules/synthetic.py)
with one process per scenario.

Execution wrapper only, added after the freeze: it calls the frozen
generators, the frozen ``_fires`` and the frozen pass rates with the same
seeds, sizes and replicate counts as ``synthetic.main``, and writes the same
records in the same order. Nothing in synthetic.py or reference.py changes.

    PYTHONPATH=src:. python -m evaluation.mechanical_rules.run_synthetic_parallel \
        evaluation/results/mechanical_rules_v1/synthetic.json 4
"""

from __future__ import annotations

import json
import sys
import zlib
from multiprocessing import Pool

import numpy as np

from evaluation.mechanical_rules import synthetic as syn


def run_scenario(index: int) -> list[dict]:
    s = syn.SCENARIOS[index]
    out = []
    for n in syn.SIZES:
        reps = syn.REPLICATES[n]
        fired = 0
        for r in range(reps):
            rng = np.random.default_rng([zlib.crc32(s.name.encode()), n, r])
            df, planted = s.make(rng, n)
            fired += syn._fires(s, df, planted)
        rate = fired / reps
        gated = n in s.gated_sizes
        if s.kind == "positive":
            ok = rate >= syn.POSITIVE_RATE_MIN
        else:
            limit = syn.NEGATIVE_RATE_MAX.get(s.name, syn.NEGATIVE_RATE_MAX["default"])
            ok = rate <= limit
        out.append(
            {
                "scenario": s.name,
                "rule": s.rule,
                "kind": s.kind,
                "n": n,
                "replicates": reps,
                "fired": fired,
                "rate": rate,
                "gated": gated,
                "pass": ok if gated else None,
            }
        )
        print(out[-1], flush=True)
    return out


def main(path: str, workers: int) -> None:
    with Pool(workers) as pool:
        parts = pool.map(run_scenario, range(len(syn.SCENARIOS)), chunksize=1)
    records = [r for part in parts for r in part]
    with open(path, "w") as fh:
        json.dump(records, fh, indent=1)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
