# ruff: noqa: E402, E731, B905
# Archived development prototype from the histogram-scoring audit (December 2026).
# Not part of Visift; kept as research history. See README.md here.
"""Development prototype R: structure in the drawn bins against a log-concave reference."""

import math
import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm

from visift.visualization.renderer import (
    histogram_bin_count,
    prepare_histogram_display_data,
)

warnings.filterwarnings("ignore")
ALPHA = 0.01


def logconcave_fit(counts, use):
    """Poisson log-concave MLE over bins; bins with use=False are left out of the likelihood."""
    from scipy.optimize import minimize

    c = np.where(use, counts, 0.0).astype(float)
    u = len(c)
    w = use.astype(float)

    def unpack(t):
        s = t[1] - np.concatenate([[0.0], np.cumsum(t[2:])])[: u - 1]
        return t[0] + np.concatenate([[0.0], np.cumsum(s)])

    def f(t):
        phi = unpack(t)
        mu = np.exp(np.minimum(phi, 700))
        val = -(c @ phi - w @ mu)
        g_phi = -(c - w * mu)
        g_a = g_phi.sum()
        g_s = np.cumsum(g_phi[::-1])[::-1][1:]
        g0 = g_s.sum()
        g_d = -np.cumsum(g_s[::-1])[::-1][1:]
        return val, np.concatenate([[g_a, g0], g_d])

    lc = np.log(np.where(use, counts, np.nan) + 0.5)
    idx = np.where(use)[0]
    lc = np.interp(np.arange(u), idx, lc[idx])
    sl = np.diff(lc)
    d0 = np.maximum(-np.diff(sl), 0.0)
    t0 = np.concatenate([[lc[0], sl[0]], d0])
    res = minimize(
        f,
        t0,
        jac=True,
        method="L-BFGS-B",
        bounds=[(None, None), (None, None)] + [(0, None)] * (u - 2),
        options={"maxiter": 20000, "maxfun": 40000, "ftol": 1e-15, "gtol": 1e-10},
    )
    return np.exp(np.minimum(unpack(res.x), 700))


def drawn_bins(x, width_factor=1.0, origin_shift=0.0):
    disp, _ = prepare_histogram_display_data(pd.Series(x))
    d = disp.to_numpy(float)
    k = histogram_bin_count(disp)
    lo, hi = d.min(), d.max()
    w = (hi - lo) / k * width_factor
    start = lo - origin_shift * w if origin_shift else lo
    nb = int(math.ceil((hi - start) / w)) + (1 if origin_shift else 0)
    nb = max(nb, 1)
    edges = start + w * np.arange(nb + 1)
    edges[-1] = max(edges[-1], hi)
    b = np.clip(np.searchsorted(edges, d, side="right") - 1, 0, nb - 1)
    return d, edges, b


def score_r(x, width_factor=1.0, origin_shift=0.0):
    x = np.asarray(pd.to_numeric(pd.Series(x), errors="coerce").dropna(), float)
    x = x[np.isfinite(x)]
    out = {"flag": False, "mass": 0.0, "features": ""}
    if len(x) < 10 or np.ptp(x) == 0:
        return out
    d, edges, b = drawn_bins(x, width_factor, origin_shift)
    nb = len(edges) - 1
    n = len(d)
    counts = np.bincount(b, minlength=nb).astype(float)
    if nb < 3:
        return out
    frame = pd.DataFrame({"b": b, "v": d})
    distinct = frame.groupby("b")["v"].nunique().reindex(range(nb), fill_value=0)
    top = (
        frame.groupby(["b", "v"])
        .size()
        .groupby(level=0)
        .max()
        .reindex(range(nb), fill_value=0)
    )
    occupied = counts > 0
    multi_valued = np.median(distinct[occupied]) >= 2
    if not multi_valued:
        # Discrete display: each bar is a value; the reference runs over the
        # bars in order (empty bins between values are not bars).
        keep = occupied
        counts, top = counts[keep], top.to_numpy()[keep]
        lefts, rights = edges[:-1][keep], edges[1:][keep]
        remap = -np.ones(nb, int)
        remap[np.where(keep)[0]] = np.arange(keep.sum())
        frame["b"] = remap[frame["b"]]
        nb = len(counts)
        occupied = np.ones(nb, bool)
        edges = np.concatenate([lefts, rights[-1:]])  # labels only
    point_bins = (np.asarray(top) > counts / 2) & multi_valued & occupied
    use = ~point_bins
    if use.sum() < 3:
        return out
    mu = logconcave_fit(counts, use)
    z = (counts - mu) / np.sqrt(mu + 1)
    sig = z > norm.ppf(1 - ALPHA / nb)
    if not sig.any():
        return out
    excess = np.where(sig, counts - mu, 0.0)
    feats = []
    for i in np.argsort(-excess)[:3]:
        if excess[i] <= 0:
            continue
        if point_bins[i]:
            v = frame[frame.b == i]["v"].mode().iloc[0]
            feats.append(f"point mass at {v:g} ({counts[i] / n:.0%} of rows)")
        else:
            feats.append(
                f"excess at [{edges[i]:.4g}, {edges[i + 1]:.4g}) ({excess[i] / n:.0%})"
            )
    return {"flag": True, "mass": float(excess.sum() / n), "features": "; ".join(feats)}


def stability(x):
    flags = [
        score_r(x, wf, os)["flag"]
        for wf in (0.75, 1.0, 1.33)
        for os in (0.0, 1 / 3, 2 / 3)
    ]
    return all(flags) or not any(flags)
