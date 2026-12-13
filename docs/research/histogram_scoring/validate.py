# ruff: noqa: E402, E731, B905
# Archived development prototype from the histogram-scoring audit (December 2026).
# Not part of Visift; kept as research history. See README.md here.

import numpy as np
import pandas as pd
from methods import score_b, score_baseline, score_current

NS = (30, 100, 300, 1000, 5000, 20000)
SEEDS = range(9000, 9020)


def plain(r, n):
    return {
        "normal": r.normal(size=n),
        "uniform": r.uniform(size=n),
        "exponential": r.exponential(size=n),
        "lognormal": r.lognormal(0, 1, n),
        "gamma2": r.gamma(2, 1, n),
        "beta25": r.beta(2, 5, n),
        "t5": r.standard_t(5, n),
        "poisson3": r.poisson(3, n).astype(float),
        "poisson30": r.poisson(30, n).astype(float),
        "rounded_normal": np.round(r.normal(50, 3, n)),
        "geometric": r.geometric(0.3, n).astype(float),
    }


def structured(r, n):
    z = r.normal(size=n)
    u = r.random(n)
    gap = r.normal(size=3 * n)
    gap = gap[np.abs(gap) >= 0.5][:n]
    return {
        "bimodal_50_4sd": np.where(u < 0.5, z - 2, z + 2),
        "bimodal_80_5sd": np.where(u < 0.8, z, z + 5),
        "trimodal_5sd": z + 5 * r.integers(0, 3, n),
        "zero_30": np.where(u < 0.3, 0, r.exponential(size=n)),
        "zero_60": np.where(u < 0.6, 0, r.exponential(size=n)),
        "zero_92": np.where(u < 0.92, 0, r.exponential(size=n)),
        "heaping_5": np.where(
            u < 0.5,
            np.round(r.normal(50, 10, n) / 5) * 5,
            np.round(r.normal(50, 10, n)),
        ),
        "topcoded_25": np.minimum(z, np.quantile(z, 0.75)),
        "far_value_3": np.where(u < 0.03, 99.0, z),
        "gap_z05": gap,
    }


rows = []
for n in NS:
    for seed in SEEDS:
        r = np.random.default_rng(seed * 100 + n % 97)
        for group, fn in (("plain", plain), ("structured", structured)):
            for name, x in fn(r, n).items():
                b = score_b(x, seed)
                bl = score_baseline(x)
                cu = score_current(x)
                rows.append(
                    (
                        group,
                        name,
                        n,
                        seed,
                        b["flag"],
                        b["mass"],
                        bl["flag"],
                        cu["flag"],
                        cu["score"],
                    )
                )
d = pd.DataFrame(
    rows,
    columns=[
        "group",
        "shape",
        "n",
        "seed",
        "b_flag",
        "b_mass",
        "base_flag",
        "cur_flag",
        "cur_score",
    ],
)
d.to_csv("/tmp/claude-0/hist_audit/validation.csv", index=False)
print("done", len(d))
