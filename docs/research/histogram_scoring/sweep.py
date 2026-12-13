# ruff: noqa: E402, E731, B905
# Archived development prototype from the histogram-scoring audit (December 2026).
# Not part of Visift; kept as research history. See README.md here.
"""Development sweep: histogram and count-bar scores by shape, n, scale, outliers."""

import warnings

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

from visift.profiler import profile_dataset
from visift.scoring.bar import score_bar_chart
from visift.scoring.histogram import score_histogram


def hist(x):
    df = pd.DataFrame({"v": x})
    p = profile_dataset(df)
    r = score_histogram(df, {"chart": "histogram", "x": "v"}, p)
    s = r["statistics"]
    return (
        r["score"],
        r["components"]["signal"],
        s["tail_asymmetry"],
        s["outlier_rate"],
        s["multimodality_score"],
        p["column_profiles"][0]["semantic_type"],
    )


def shapes(rng, n):
    z = rng.normal(size=n)
    return {
        "normal": z,
        "normal_rounded_int": np.round(z * 3 + 50),
        "uniform": rng.uniform(0, 1, n),
        "beta(0.5,0.5)_U": rng.beta(0.5, 0.5, n),
        "bounded_beta(8,2)": rng.beta(8, 2, n),
        "t3_symmetric_heavy": rng.standard_t(3, n),
        "cauchy": rng.standard_cauchy(n),
        "lognormal(0,1)": rng.lognormal(0, 1, n),
        "exponential": rng.exponential(1, n),
        "log_of_lognormal": np.log(rng.lognormal(0, 1, n)),
        "zero_inflated_40%": np.where(rng.random(n) < 0.4, 0, rng.exponential(1, n)),
        "zero_inflated_60%": np.where(rng.random(n) < 0.6, 0, rng.exponential(1, n)),
        "zero_inflated_85%": np.where(rng.random(n) < 0.85, 0, rng.exponential(1, n)),
        "bimodal_sep4_50/50": np.where(rng.random(n) < 0.5, z - 2, z + 2),
        "bimodal_sep4_85/15": np.where(rng.random(n) < 0.85, z - 2, z + 2),
        "trimodal_sep4": rng.choice([-4, 0, 4], n) + z,
        "poisson(3)": rng.poisson(3, n).astype(float),
        "poisson(30)": rng.poisson(30, n).astype(float),
        "geometric(0.3)": rng.geometric(0.3, n).astype(float),
        "spike_heaping_5s": np.round(rng.normal(50, 10, n) / 5)
        * 5
        * (rng.random(n) < 0.5)
        + np.round(rng.normal(50, 10, n)) * (rng.random(n) >= 0.5),
        "normal+1%_gross_errors": np.where(rng.random(n) < 0.01, 1e3, z),
        "normal+5%_gross_errors": np.where(rng.random(n) < 0.05, 1e3, z),
        "row_index_uniform_ints": np.arange(n).astype(float),
    }


if __name__ == "__main__":
    rows = []
    for n in (50, 200, 1000, 10000):
        for seed in range(5):
            rng = np.random.default_rng(1000 + seed)
            for name, x in shapes(rng, n).items():
                rows.append((name, n, seed, *hist(x)))
    h = pd.DataFrame(
        rows,
        columns=[
            "shape",
            "n",
            "seed",
            "score",
            "signal",
            "asym",
            "out_rate",
            "multi",
            "type",
        ],
    )
    t = h.groupby(["shape", "n"])["score"].median().unstack()
    t["signal@1000"] = h[h.n == 1000].groupby("shape")["signal"].median()
    print(t.round(1).sort_values(1000).to_string())
    print(
        "\nsemantic types:",
        h.groupby("shape")["type"].agg(lambda s: s.mode()[0]).to_dict(),
    )

    # Scale: affine and monotone transforms of one lognormal sample
    rng = np.random.default_rng(7)
    x = rng.lognormal(0, 1, 1000)
    print(
        "\nscale (lognormal n=1000):",
        {
            k: hist(v)[0]
            for k, v in {
                "raw": x,
                "x*1000+5": x * 1000 + 5,
                "log": np.log(x),
                "sqrt": np.sqrt(x),
                "rank": pd.Series(x).rank().to_numpy(),
            }.items()
        },
    )

    # Count bars
    def bar(cats):
        df = pd.DataFrame({"c": pd.Series(cats, dtype="object")})
        p = profile_dataset(df)
        r = score_bar_chart(df, {"chart": "bar", "x": "c", "aggregation": "count"}, p)
        return r["score"], r["components"].get("signal")

    crows = []
    for n in (50, 200, 1000, 10000):
        for seed in range(5):
            rng = np.random.default_rng(2000 + seed)
            k = list("ABCDEFGH")
            sets = {
                "uniform_k4": rng.choice(k[:4], n),
                "binary_50/50": rng.choice(["yes", "no"], n),
                "binary_60/40": rng.choice(["yes", "no"], n, p=[0.6, 0.4]),
                "binary_90/10": rng.choice(["yes", "no"], n, p=[0.9, 0.1]),
                "mild_k4_.3/.3/.2/.2": rng.choice(k[:4], n, p=[0.3, 0.3, 0.2, 0.2]),
                "zipf_k8": rng.choice(
                    k, n, p=(lambda w: w / w.sum())(1 / np.arange(1, 9))
                ),
                "dominant_k5_.8": rng.choice(k[:5], n, p=[0.8, 0.05, 0.05, 0.05, 0.05]),
            }
            for name, c in sets.items():
                crows.append((name, n, *bar(c)))
    c = pd.DataFrame(crows, columns=["shape", "n", "score", "signal"])
    print(
        "\ncount bars (median score):\n",
        c.groupby(["shape", "n"])["score"].median().unstack().round(1).to_string(),
    )
    h.to_csv("/tmp/claude-0/hist_audit/hist_sweep.csv", index=False)
    c.to_csv("/tmp/claude-0/hist_audit/bar_sweep.csv", index=False)
