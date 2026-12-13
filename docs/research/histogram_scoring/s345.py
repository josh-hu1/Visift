# ruff: noqa: E402, E731, B905
# Archived development prototype from the histogram-scoring audit (December 2026).
# Not part of Visift; kept as research history. See README.md here.
import numpy as np
from methods import score_b

SEEDS = range(9100, 9120)


def med(gen, n):
    return float(
        np.median([score_b(gen(np.random.default_rng(s), n), s)["mass"] for s in SEEDS])
    )


zi = lambda f: lambda r, n: np.where(r.random(n) < f, 0, r.exponential(size=n))
bim = lambda sep: lambda r, n: r.normal(size=n) + sep * (r.random(n) < 0.5)
s3z = {f: med(zi(f), 1000) for f in (0.1, 0.3, 0.5, 0.7, 0.9, 0.97)}
s3b = {s: med(bim(s), 1000) for s in (1, 2, 3, 4, 6)}
s4 = {
    f: med(zi(f), 5000)
    for f in np.round(np.arange(0.20, 0.971, 0.05), 2).tolist() + [0.97]
}


def drops(d, tol):
    v = list(d.values())
    return [
        (list(d)[i], list(d)[i + 1]) for i in range(len(v) - 1) if v[i + 1] < v[i] - tol
    ]


print(
    "S3 zero share:",
    {k: round(v, 3) for k, v in s3z.items()},
    "drops:",
    drops(s3z, 0.01),
)
print(
    "S3 separation:",
    {k: round(v, 3) for k, v in s3b.items()},
    "drops:",
    drops(s3b, 0.01),
)
print("S4:", {k: round(v, 3) for k, v in s4.items()}, "drops>0.05:", drops(s4, 0.05))
bad = 0
total = 0
for s in range(9200, 9300):
    r = np.random.default_rng(s)
    n = int(r.choice([50, 300, 2000]))
    x = [
        r.normal(size=n),
        np.where(r.random(n) < 0.4, 0, r.exponential(size=n)),
        np.round(r.normal(50, 5, n)),
        r.normal(size=n) + 4 * (r.random(n) < 0.5),
    ][s % 4]
    b0 = score_b(x, s)
    for a in (-3, 0.001, 1000):
        b1 = score_b(a * x + 7, s)
        total += 1
        if b1["flag"] != b0["flag"] or abs(b1["mass"] - b0["mass"]) > 1e-9:
            bad += 1
print(f"S5 affine: {bad} of {total} transformed cases differ")
