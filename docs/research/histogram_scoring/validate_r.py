# ruff: noqa: E402, E731, B905
# Archived development prototype from the histogram-scoring audit (December 2026).
# Not part of Visift; kept as research history. See README.md here.
import sys

import numpy as np
import pandas as pd
from method_r import score_r, stability

sys.path.insert(0, "/tmp/claude-0/hist_audit")
from validate import plain, structured

NS = (30, 100, 300, 1000, 5000, 20000)
SEEDS = range(9500, 9520)


def grids(r, n):
    c = np.round(r.normal(12, 8, n) * 2) / 2
    g = np.round(r.normal(50, 5, n))
    half = r.random(n) < 0.03
    g[half] += 0.5
    ln = r.lognormal(3, 0.8, n)
    ln = np.array([float(f"{v:.2g}") for v in ln])
    return {
        "celsius_to_f": np.round(c * 9 / 5 + 32, 2),
        "grid_with_halfsteps": g,
        "lognormal_2sig": ln,
    }


def mixtures(r, n):
    z = r.normal(size=n)
    u = r.random(n)
    return {
        "mix_80_20_5sd": np.where(u < 0.8, z, z + 5),
        "mix_90_10_6sd": np.where(u < 0.9, z, z + 6),
    }


rows = []
for n in NS:
    for seed in SEEDS:
        r = np.random.default_rng(seed * 100 + n % 97)
        for group, fn in (
            ("plain", plain),
            ("structured", structured),
            ("grid", grids),
            ("mixture", mixtures),
        ):
            for name, x in fn(r, n).items():
                res = score_r(x)
                st = (
                    stability(x)
                    if (n >= 300 and group in ("plain", "structured"))
                    else np.nan
                )
                rows.append((group, name, n, seed, res["flag"], res["mass"], st))
pd.DataFrame(
    rows, columns=["group", "shape", "n", "seed", "flag", "mass", "stable"]
).to_csv("/tmp/claude-0/hist_audit/validation_r.csv", index=False)
print("done", len(rows))
