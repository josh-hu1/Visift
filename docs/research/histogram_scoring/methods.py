# ruff: noqa: E402, E731, B905
# Archived development prototype from the histogram-scoring audit (December 2026).
# Not part of Visift; kept as research history. See README.md here.
"""Development prototypes: B (structure beyond a smooth unimodal shape), baseline, current."""

import math
import warnings

import diptest
import numpy as np
import pandas as pd
from scipy.stats import norm

warnings.filterwarnings("ignore")

ALPHA = 0.01


def _logconcave_fit(counts):
    """Discrete log-concave MLE of a pmf over the ordered distinct values.

    phi = log p is concave: slopes s_i = s0 - cumsum(d), d >= 0. Maximises
    sum c_i phi_i - n log sum exp(phi_i) (normalisation profiled out).
    """
    from scipy.optimize import minimize

    c = counts.astype(float)
    n = c.sum()
    u = len(c)

    def unpack(t):
        s = t[0] - np.concatenate([[0.0], np.cumsum(t[1:])])[: u - 1]
        phi = np.concatenate([[0.0], np.cumsum(s)])
        return phi

    def f(t):
        phi = unpack(t)
        m = phi.max()
        lse = m + np.log(np.exp(phi - m).sum())
        val = -(c @ phi - n * lse)
        p = np.exp(phi - lse)
        g_phi = -(c - n * p)  # d(-ll)/d phi
        g_s = np.cumsum(g_phi[::-1])[::-1][1:]  # phi_k = sum_{i<k} s_i
        g0 = g_s.sum()
        g_d = -np.cumsum(g_s[::-1])[::-1][
            1:
        ]  # s_i = s0 - sum_{j<=i} d_j (d_j affects s_j..)
        return val, np.concatenate([[g0], g_d, [0.0] * (len(t) - 1 - len(g_d))])

    # start from a straight line in log counts between the ends
    lc = np.log(c + 0.5)
    slopes = np.diff(lc)
    # Start from the least concave-violating version of the log counts.
    d0 = np.maximum(-np.diff(slopes), 0.0)
    t0 = np.concatenate([[slopes[0]], d0])
    res = minimize(
        f,
        t0,
        jac=True,
        method="L-BFGS-B",
        bounds=[(None, None)] + [(0, None)] * (u - 2),
        options={"maxiter": 20000, "maxfun": 40000, "ftol": 1e-15, "gtol": 1e-10},
    )
    phi = unpack(res.x)
    p = np.exp(phi - phi.max())
    return p / p.sum()


MAX_DISTINCT = 3000


def spikes(x):
    vals, counts = np.unique(x, return_counts=True)
    n = len(x)
    u = len(vals)
    if u < 3 or counts.max() < 5:
        return [], 0.0
    if (
        u > MAX_DISTINCT
    ):  # nearly continuous: compare repeated values with the typical count
        p = np.full(u, 1.0 / u)
    else:
        p = _logconcave_fit(counts)
    e = n * p
    zcrit = norm.ppf(1 - ALPHA / u)
    z = (counts - e) / np.sqrt(e + 1)
    hit = (z > zcrit) & (counts >= 5)
    found = [
        (float(v), float((c - ee) / n))
        for v, c, ee in zip(vals[hit], counts[hit], e[hit])
    ]
    return found, float(sum(m for _, m in found))


def modes(x, seed=0):
    """Dip test on x with ties spread within half the local resolution."""
    if len(x) < 10:
        return 0.0, 1.0
    vals = np.unique(x)
    if len(vals) < 3:
        return 0.0, 1.0
    gaps = np.diff(vals)
    res = float(np.median(gaps))
    rng = np.random.default_rng(seed)
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    tied = cnt[inv] > 1
    y = x.astype(float).copy()
    y[tied] = y[tied] + rng.uniform(-res / 2, res / 2, tied.sum())
    if len(y) > 20000:
        y = rng.choice(y, 20000, replace=False)
    dip, p = diptest.diptest(y)
    return float(dip), float(p)


def score_b(x, seed=0):
    x = np.asarray(pd.to_numeric(pd.Series(x), errors="coerce").dropna(), float)
    n = len(x)
    if n < 10 or np.ptp(x) == 0:
        return {
            "flag": False,
            "mass": 0.0,
            "spike_mass": 0.0,
            "dip": 0.0,
            "dip_p": 1.0,
            "features": "",
        }
    sp, spike_mass = spikes(x)
    spike_vals = {v for v, _ in sp}
    rest = x[~np.isin(x, list(spike_vals))] if spike_vals else x
    dip, p = modes(rest, seed)
    multi = p < ALPHA
    mass = spike_mass + (2 * dip * len(rest) / n if multi else 0.0)
    feats = []
    if sp:
        top = sorted(sp, key=lambda t: -t[1])[:3]
        feats.append(
            "spikes at "
            + ", ".join(f"{v:g} ({m:.0%})" for v, m in top)
            + (f" +{len(sp) - 3} more" if len(sp) > 3 else "")
        )
    if multi:
        feats.append(f"not unimodal (dip {dip:.3f}, p={p:.2g})")
    return {
        "flag": bool(sp) or multi,
        "mass": float(mass),
        "spike_mass": spike_mass,
        "dip": dip,
        "dip_p": p,
        "features": "; ".join(feats),
    }


def score_baseline(x):
    x = np.asarray(pd.to_numeric(pd.Series(x), errors="coerce").dropna(), float)
    n = len(x)
    s = x.std()
    if n < 5 or s == 0:
        return {"flag": False, "d": 0.0}
    z = np.sort((x - x.mean()) / s)
    cdf = norm.cdf(z)
    i = np.arange(1, n + 1)
    d = float(max((i / n - cdf).max(), (cdf - (i - 1) / n).max()))
    return {"flag": d > 1.031 / math.sqrt(n), "d": d}


def score_current(x):
    from visift.profiler import profile_dataset
    from visift.scoring.histogram import score_histogram

    df = pd.DataFrame({"v": x})
    p = profile_dataset(df)
    r = score_histogram(df, {"chart": "histogram", "x": "v"}, p)
    return {"flag": r["score"] >= 50, "score": r["score"]}
