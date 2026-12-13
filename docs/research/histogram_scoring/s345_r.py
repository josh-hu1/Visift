# ruff: noqa: E402, E731, B905
# Archived development prototype from the histogram-scoring audit (December 2026).
# Not part of Visift; kept as research history. See README.md here.
import numpy as np
from method_r import score_r

SEEDS = range(9600, 9620)


def med(gen, n):
    return float(
        np.median([score_r(gen(np.random.default_rng(s), n))["mass"] for s in SEEDS])
    )


zi = lambda f: lambda r, n: np.where(r.random(n) < f, 0, r.exponential(size=n))
mid = lambda f: lambda r, n: np.where(r.random(n) < f, 0, r.normal(size=n))
bim = lambda sep: lambda r, n: r.normal(size=n) + sep * (r.random(n) < 0.5)


def drops(d, tol):
    k = list(d)
    v = list(d.values())
    return [(k[i], k[i + 1]) for i in range(len(v) - 1) if v[i + 1] < v[i] - tol]


s3z = {f: med(zi(f), 1000) for f in (0.1, 0.3, 0.5, 0.7, 0.9, 0.97)}
s3b = {s: med(bim(s), 1000) for s in (1, 2, 3, 4, 6)}
shares = [round(v, 2) for v in np.arange(0.20, 0.951, 0.05)] + [0.97]
s4a = {f: med(zi(f), 5000) for f in shares}
s4b = {f: med(mid(f), 5000) for f in shares}
for name, d, tol in (
    ("S3 zero share", s3z, 0.01),
    ("S3 separation", s3b, 0.01),
    ("S4a zeros below exponential", s4a, 0.05),
    ("S4b point mass at normal centre", s4b, 0.05),
):
    print(name, {k: round(v, 3) for k, v in d.items()}, "drops:", drops(d, tol))
bad = total = 0
for s in range(9700, 9800):
    r = np.random.default_rng(s)
    n = int(r.choice([50, 300, 2000]))
    x = [
        r.normal(size=n),
        np.where(r.random(n) < 0.4, 0, r.exponential(size=n)),
        np.round(r.normal(50, 5, n)),
        r.normal(size=n) + 4 * (r.random(n) < 0.5),
    ][s % 4]
    b0 = score_r(x)
    for a in (-3, 0.001, 1000):
        b1 = score_r(a * x + 7)
        total += 1
        bad += (b1["flag"] != b0["flag"]) or abs(b1["mass"] - b0["mass"]) > 1e-9
print(f"S5 affine: {bad} of {total} differ")
