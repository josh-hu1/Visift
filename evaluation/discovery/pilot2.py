"""Discovery-labelling pilot 2 (protocol version 2): pool, checks, decoys.

Reuses the frozen pilot-1 helpers for effects and replication; adds the
version-2 rules: revised missing-code checks (H2, H2b), detrending with a
block-permutation test for pairs of time series, and three decoy types.
Nothing here changes Visift's scoring.

Usage:
    python -m evaluation.discovery.pilot2 --data DIR --practice DIR --out DIR
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from evaluation.discovery.dictionary2 import DICTIONARY, TIME_ORDERED
from evaluation.discovery.pilot import (
    ALPHA,
    FDR_Q,
    FLOOR,
    MODES,
    NEAR_DUP_RHO,
    SMALL_N,
    SPLIT_PASS,
    SPLITS,
    SYSTEMS,
    _datasets,
    _key_sets,
    benjamini_hochberg,
    clears_floor,
    effect,
    item_key,
    statistic_name,
)
from visift.profiler import profile_dataset
from visift.redundancy import NEAR_DUPLICATE_KINDS, find_redundancies
from visift.semantic_types import is_row_number

PILOT_DATASETS = ("uci_bike_sharing_day", "nyc_weather_2013", "diamonds", "cars93")
RESULTS = Path(__file__).resolve().parents[1] / "results"
SUITE_PREFIX = {
    "uci_bike_sharing_day": "real_world",
    "diamonds": "real_world_holdout",
    "cars93": "real_world_confirmation",
    "nyc_weather_2013": "real_world_confirmation",
}
DATA_FILES = {
    "uci_bike_sharing_day": "bike_sharing_day.csv",
    "nyc_weather_2013": "nyc_weather.csv",
    "diamonds": "diamonds.csv",
    "cars93": "cars93.csv",
}
TOP_K = 5
SEED = 20261214
N_KEY = 2
NULL_DECOYS = {
    "uci_bike_sharing_day": 1,
    "nyc_weather_2013": 1,
    "diamonds": 1,
    "cars93": 1,
}
CHANCE_DECOYS = {"cars93": 2}
TREND_DECOYS = {"uci_bike_sharing_day": 2, "nyc_weather_2013": 2}
CHANCE_PERMS = 1000
CHANCE_QUANTILE = 97.5
DETREND_PERMS = 999
CODE_MIN_SHARE = 0.01
CODE_EFFECT_DROP = 0.5
PAIRED_CODE_OVERLAP = 0.8


# --------------------------------------------------
# Loading and framing
# --------------------------------------------------


def load_data(data_dir: Path) -> dict[str, pd.DataFrame]:
    frames = {name: pd.read_csv(data_dir / file) for name, file in DATA_FILES.items()}
    for name, cfg in TIME_ORDERED.items():
        if name in frames:
            df = frames[name]
            df[cfg["time"]] = pd.to_datetime(df[cfg["time"]])
            keys = [cfg["group"], cfg["time"]] if cfg["group"] else [cfg["time"]]
            frames[name] = df.sort_values(keys).reset_index(drop=True)
    return frames


def is_time_pair(item: dict[str, Any]) -> bool:
    cfg = TIME_ORDERED.get(item["dataset"])
    return (
        bool(cfg)
        and item["chart"] == "scatter"
        and cfg["time"] not in (item["x"], item["y"])
    )


def frame(item: dict[str, Any], df: pd.DataFrame) -> pd.DataFrame:
    """Rows for the item's two columns (plus time and group for time-ordered data)."""

    x, y = item["x"], item["y"]
    cfg = TIME_ORDERED.get(item["dataset"])
    cols = [x, y]
    if cfg:
        cols += [c for c in (cfg["time"], cfg["group"]) if c and c not in cols]
    part = df[cols].dropna(subset=[x, y]).copy()
    if item.get("decoy"):
        part = apply_decoy(item, part)
    return part


# --------------------------------------------------
# Detrending
# --------------------------------------------------


def detrend(part: pd.DataFrame, column: str, cfg: dict[str, Any]) -> pd.Series:
    """Remove hour-of-day means (hourly data) and a centered rolling mean, per group."""

    def one(g: pd.DataFrame) -> pd.Series:
        s = g[column].astype(float)
        if cfg["hourly"]:
            s = s - s.groupby(g[cfg["time"]].dt.hour).transform("mean")
        trend = s.rolling(
            cfg["window"], center=True, min_periods=cfg["window"] // 2
        ).mean()
        return s - trend

    if cfg["group"]:
        return pd.concat(
            [one(g) for _, g in part.groupby(cfg["group"], sort=False)]
        ).reindex(part.index)
    return one(part)


def _block_perm(
    values: np.ndarray, groups: np.ndarray | None, block: int, rng: np.random.Generator
) -> np.ndarray:
    out = values.copy()
    ids = (
        [np.arange(len(values))]
        if groups is None
        else [np.flatnonzero(groups == g) for g in np.unique(groups)]
    )
    for idx in ids:
        blocks = [idx[i : i + block] for i in range(0, len(idx), block)]
        order = rng.permutation(len(blocks))
        out[idx] = values[np.concatenate([blocks[o] for o in order])]
    return out


def detrended_test(
    item: dict[str, Any], part: pd.DataFrame, raw_sign: float, rng: np.random.Generator
) -> dict[str, Any]:
    cfg = TIME_ORDERED[item["dataset"]]
    rx, ry = detrend(part, item["x"], cfg), detrend(part, item["y"], cfg)
    ok = rx.notna() & ry.notna()
    a, b = rx[ok].to_numpy(), ry[ok].to_numpy()
    groups = part.loc[ok, cfg["group"]].to_numpy() if cfg["group"] else None
    rho = float(stats.spearmanr(a, b)[0])
    ra, rb = stats.rankdata(a), stats.rankdata(b)
    null = []
    for _ in range(DETREND_PERMS):
        null.append(np.corrcoef(ra, _block_perm(rb, groups, cfg["window"], rng))[0, 1])
    p = float((1 + np.sum(np.abs(null) >= abs(rho))) / (DETREND_PERMS + 1))
    n = len(a)
    halves = []
    for sl in (slice(0, n // 2), slice(n // 2, n)):
        r = float(stats.spearmanr(a[sl], b[sl])[0])
        halves.append(round(r, 4))
    holds = all(np.sign(h) == np.sign(rho) and abs(h) >= FLOOR["rho"] for h in halves)
    passes = bool(
        abs(rho) >= FLOOR["rho"] and np.sign(rho) == raw_sign and p < ALPHA and holds
    )
    return {
        "rho": round(rho, 4),
        "p_block": p,
        "halves": halves,
        "passes": passes,
        "_resid": (rx, ry),
    }


# --------------------------------------------------
# Decoys
# --------------------------------------------------


def apply_decoy(item: dict[str, Any], part: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(item["decoy_seed"])
    y = item["y"]
    cfg = TIME_ORDERED.get(item["dataset"])
    groups = part[cfg["group"]].to_numpy() if cfg and cfg["group"] else None
    values = (
        part[y].to_numpy(dtype=float)
        if pd.api.types.is_numeric_dtype(part[y])
        else part[y].to_numpy()
    )
    kind = item["decoy"]
    if kind == "null":
        if cfg:
            part[y] = _block_perm(values, groups, cfg["window"], rng)
        else:
            part[y] = rng.permutation(values)
    elif kind == "chance":
        best, target = None, item["chance_perm"]
        for i in range(CHANCE_PERMS):
            perm = rng.permutation(values)
            if i == target:
                best = perm
                break
        part[y] = best
    elif kind == "trend":
        resid = detrend(part, y, cfg)
        trend = part[y].astype(float) - resid
        r = resid.to_numpy(dtype=float, copy=True)
        fill = np.isnan(r)
        r[fill] = 0.0
        shuffled = _block_perm(r, groups, cfg["window"], rng)
        part[y] = trend.to_numpy() + shuffled
        part = part[~np.isnan(part[y].to_numpy(dtype=float))]
    return part


def _unused_pairs(name: str, df: pd.DataFrame, used: set) -> list[tuple[str, str, str]]:
    cfg = TIME_ORDERED.get(name)
    skip = {cfg["time"], cfg["group"]} if cfg else set()
    cols = [
        c
        for c in df.columns
        if c not in skip
        and not is_row_number(df[c])
        and c not in ("Model", "Make", "rownames")
    ]
    out = []
    for i, a in enumerate(cols):
        for b in cols[i + 1 :]:
            if (name, frozenset([a, b])) in used:
                continue
            num_a = pd.api.types.is_numeric_dtype(df[a]) and df[a].nunique() > 10
            num_b = pd.api.types.is_numeric_dtype(df[b]) and df[b].nunique() > 10
            if num_a and num_b:
                out.append((a, b, "scatter"))
            elif num_a != num_b and 2 <= min(df[a].nunique(), df[b].nunique()) <= 12:
                cat, num = (b, a) if num_a else (a, b)
                out.append((cat, num, "box"))
    return out


def make_decoys(
    taken: list[dict[str, Any]],
    frames: dict[str, pd.DataFrame],
    pool_effects: dict[str, list[float]],
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    used = {(t["dataset"], frozenset([t["x"], t["y"]])) for t in taken}
    out: list[dict[str, Any]] = []

    def add(name: str, x: str, y: str, chart: str, kind: str, **extra: Any) -> None:
        used.add((name, frozenset([x, y])))
        out.append(
            {
                "key": f"decoy-{kind}|{item_key(name, x, y, chart, '')}",
                "dataset": name,
                "x": x,
                "y": y,
                "chart": chart,
                "aggregation": "",
                "kind": "decoy",
                "decoy": kind,
                "decoy_seed": int(rng.integers(1_000_000)),
                "lists": [],
                **extra,
            }
        )

    for name in PILOT_DATASETS:
        df = frames[name]
        lo, hi = min(map(abs, pool_effects[name])), max(map(abs, pool_effects[name]))
        # shared-trend decoys: pairs whose smooth trends move together
        for _ in range(TREND_DECOYS.get(name, 0)):
            cands = [c for c in _unused_pairs(name, df, used) if c[2] == "scatter"]
            rng.shuffle(cands)
            for x, y, chart in cands:
                probe = {
                    "dataset": name,
                    "x": x,
                    "y": y,
                    "chart": chart,
                    "aggregation": "",
                    "kind": "decoy",
                    "decoy": "trend",
                    "decoy_seed": int(rng.integers(1_000_000)),
                }
                part = frame(probe, df)
                raw = abs(effect(probe, part, x, y)[0])
                cfg = TIME_ORDERED[name]
                tx = part[x] - detrend(part, x, cfg)
                ty = part[y] - detrend(part, y, cfg)
                ok = tx.notna() & ty.notna()
                shared = abs(stats.spearmanr(tx[ok], ty[ok])[0])
                if shared >= 0.5 and max(lo, FLOOR["rho"]) <= raw <= hi:
                    used.add((name, frozenset([x, y])))
                    out.append(
                        {
                            **probe,
                            "key": f"decoy-trend|{item_key(name, x, y, chart, '')}",
                            "lists": [],
                        }
                    )
                    break
        # chance-association decoys: the 97.5th-percentile shuffle of an unused pair
        for _ in range(CHANCE_DECOYS.get(name, 0)):
            cands = [c for c in _unused_pairs(name, df, used) if c[2] == "scatter"]
            rng.shuffle(cands)
            for x, y, chart in cands:
                seed = int(rng.integers(1_000_000))
                sub = df[[x, y]].dropna()
                r = np.random.default_rng(seed)
                vals = sub[y].to_numpy(dtype=float)
                rhos = [
                    abs(stats.spearmanr(sub[x], r.permutation(vals))[0])
                    for _ in range(CHANCE_PERMS)
                ]
                target = int(np.argsort(rhos)[int(len(rhos) * CHANCE_QUANTILE / 100)])
                # Matched to the effect floor only: at n = 93 chance cannot reach
                # the pool's effects (Cars93 pool |rho| 0.73 to 0.98). Logged deviation.
                if rhos[target] >= FLOOR["rho"]:
                    add(name, x, y, chart, "chance", chance_perm=target)
                    out[-1]["decoy_seed"] = seed
                    break
        # null decoys
        for _ in range(NULL_DECOYS.get(name, 0)):
            cands = _unused_pairs(name, df, used)
            x, y, chart = cands[int(rng.integers(len(cands)))]
            add(name, x, y, chart, "null")
    return out


# --------------------------------------------------
# Pool and answer key
# --------------------------------------------------


def build_pool() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    datasets = _datasets()
    seen: dict[str, dict[str, Any]] = {}
    near: dict[str, dict[str, Any]] = {}
    for system, s in SYSTEMS.items():
        for mode, m in MODES.items():
            for name in PILOT_DATASETS:
                df = pd.read_csv(
                    RESULTS
                    / f"{SUITE_PREFIX[name]}{s}{m}_v1"
                    / "unmatched_top_recommendations.csv"
                )
                df = df[(df.dataset == name) & (df["rank"] <= TOP_K)]
                keys = _key_sets(datasets[name])
                for row in df.itertuples():
                    agg = "" if pd.isna(row.aggregation) else str(row.aggregation)
                    key = item_key(name, str(row.x), str(row.y), str(row.chart), agg)
                    target = (
                        near if frozenset([str(row.x), str(row.y)]) in keys else seen
                    )
                    entry = target.setdefault(
                        key,
                        {
                            "key": key,
                            "dataset": name,
                            "x": str(row.x),
                            "y": str(row.y),
                            "chart": str(row.chart),
                            "aggregation": agg,
                            "kind": "pool",
                            "lists": [],
                        },
                    )
                    entry["lists"].append(f"{system}/{mode}#{int(row.rank)}")
    return sorted(seen.values(), key=lambda e: e["key"]), sorted(
        near.values(), key=lambda e: e["key"]
    )


def answer_key_items(
    frames: dict[str, pd.DataFrame], rng: np.random.Generator
) -> list[dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    for m in MODES.values():
        for name in PILOT_DATASETS:
            df = pd.read_csv(
                RESULTS / f"{SUITE_PREFIX[name]}{m}_v1" / "expected_insight_ranks.csv"
            )
            df = df[
                (df.dataset == name) & (df.kind == "relationship") & (df["rank"] <= 10)
            ]
            for row in df.itertuples():
                a, b = [v.strip() for v in str(row.variables).split("|")]
                if isinstance(row.required_x, str) and isinstance(row.required_y, str):
                    a, b = row.required_x, row.required_y
                agg = (
                    ""
                    if pd.isna(row.matched_aggregation)
                    else str(row.matched_aggregation)
                )
                chart = str(row.matched_chart)
                if chart in ("box", "bar") and not isinstance(row.required_x, str):
                    if frames[name][a].nunique() > frames[name][b].nunique():
                        a, b = b, a
                if chart == "line":
                    t = TIME_ORDERED.get(name, {}).get("time")
                    if b == t:
                        a, b = b, a
                key = item_key(name, a, b, chart, agg)
                found.setdefault(
                    key,
                    {
                        "key": key,
                        "dataset": name,
                        "x": a,
                        "y": b,
                        "chart": chart,
                        "aggregation": agg,
                        "kind": "answer_key",
                        "expected_insight": row.expected_insight,
                        "lists": [],
                    },
                )
    chosen = []
    for name in PILOT_DATASETS:
        options = sorted(
            (v for v in found.values() if v["dataset"] == name), key=lambda v: v["key"]
        )
        idx = rng.choice(len(options), size=min(N_KEY, len(options)), replace=False)
        chosen += [options[i] for i in sorted(idx)]
    return chosen


# --------------------------------------------------
# Checks
# --------------------------------------------------


def _code_mask(name: str, part: pd.DataFrame, col: str) -> pd.Series:
    meta = DICTIONARY.get(name, {}).get(col, {})
    codes = meta.get("missing_codes", [])
    if not codes:
        return pd.Series(False, index=part.index)
    mask = part[col].isin(codes)
    if meta.get("code_condition") == "wind_speed == 0":
        # direction 0 is a code only when the wind is calm; the speed column may not be in the frame
        mask &= DATA_CACHE[name].loc[part.index, "wind_speed"].eq(0)
    return mask


DATA_CACHE: dict[str, pd.DataFrame] = {}


def code_checks(
    item: dict[str, Any], part: pd.DataFrame, full: float
) -> dict[str, Any]:
    name, x, y = item["dataset"], item["x"], item["y"]
    mx, my = _code_mask(name, part, x), _code_mask(name, part, y)
    mask = mx | my
    out: dict[str, Any] = {
        "coded_rows": int(mask.sum()),
        "share": round(float(mask.mean()), 4),
    }
    h2 = False
    if mask.mean() >= CODE_MIN_SHARE and clears_floor(item, full):
        rest = part[~mask]
        value = effect(item, rest, x, y)[0] if len(rest) > 10 else 0.0
        flipped = statistic_name(item) == "rho" and np.sign(value) != np.sign(full)
        dropped = abs(value) <= (1 - CODE_EFFECT_DROP) * abs(full)
        h2 = bool(not clears_floor(item, value) or flipped or dropped)
        out["effect_without"] = round(float(value), 4)
    out["H2"] = h2
    h2b = False
    if mx.any() and my.any():
        small, large = sorted([mx, my], key=lambda m: m.sum())
        h2b = bool((small & large).sum() >= PAIRED_CODE_OVERLAP * small.sum())
    out["H2b"] = h2b
    return out


def checks(
    item: dict[str, Any], df: pd.DataFrame, part: pd.DataFrame, full: float
) -> dict[str, Any]:
    x, y = item["x"], item["y"]
    out: dict[str, Any] = {}
    out["H1"] = [
        f"{c} is a row number" for c in (x, y) if c in df and is_row_number(df[c])
    ]
    out["codes"] = code_checks(item, part, full)
    sub = part[[x, y]]
    found = find_redundancies(sub, profile_dataset(sub))
    out["H4"] = [r["kind"] for r in found if r["kind"] not in NEAR_DUPLICATE_KINDS]
    h5 = False
    if pd.api.types.is_numeric_dtype(sub[x]) and pd.api.types.is_numeric_dtype(sub[y]):
        h5 = abs(stats.spearmanr(sub[x], sub[y])[0]) >= NEAR_DUP_RHO
    out["H5"] = bool(h5)
    return out


def replicate(
    item: dict[str, Any], part: pd.DataFrame, full: float, rng: np.random.Generator
) -> dict[str, Any]:
    x, y = item["x"], item["y"]
    n = len(part)
    sign = np.sign(full)

    def half_ok(h: pd.DataFrame) -> bool:
        v, p = effect(item, h, x, y)
        same = statistic_name(item) != "rho" or np.sign(v) == sign
        return bool(same and p < ALPHA and clears_floor(item, v))

    if item["dataset"] in TIME_ORDERED:
        cfg = TIME_ORDERED[item["dataset"]]
        t = part[cfg["time"]]
        cut = t.sort_values().iloc[n // 2]
        ok = half_ok(part[t < cut]) and half_ok(part[t >= cut])
        return {"method": "contiguous halves", "replicates": bool(ok)}
    if n < SMALL_N:
        vals = [
            effect(item, part.iloc[rng.integers(0, n, n)], x, y)[0] for _ in range(2000)
        ]
        lo, hi = np.percentile(vals, [2.5, 97.5])
        ok = (lo > 0 or hi < 0) and min(abs(lo), abs(hi)) >= FLOOR[statistic_name(item)]
        return {"method": "bootstrap", "replicates": bool(ok)}
    passes = 0
    for _ in range(SPLITS):
        order = rng.permutation(n)
        passes += half_ok(part.iloc[order[: n // 2]]) and half_ok(
            part.iloc[order[n // 2 :]]
        )
    return {
        "method": f"{SPLITS} random halves",
        "share": passes / SPLITS,
        "replicates": bool(passes / SPLITS >= SPLIT_PASS),
    }


def mechanical(item: dict[str, Any]) -> dict[str, Any]:
    c = item["checks"]
    validity = None
    if c["H1"] or c["codes"]["H2"] or c["codes"]["H2b"]:
        validity = "artifact"
    elif not item["supported"]:
        validity = "not supported"
    elif item.get("detrended") and not item["detrended"]["passes"]:
        validity = "shared trend only"
    novelty = 1 if (c["H4"] or c["H5"]) else None
    return {"validity": validity, "novelty": novelty}


def analyse(
    items: list[dict[str, Any]],
    frames: dict[str, pd.DataFrame],
    rng: np.random.Generator,
) -> None:
    for item in items:
        df = frames[item["dataset"]]
        part = frame(item, df)
        value, p = effect(item, part, item["x"], item["y"])
        item.update(
            {
                "n": int(len(part)),
                "statistic": statistic_name(item),
                "effect": round(float(value), 4),
                "p": float(p),
            }
        )
        vals = []
        for _ in range(400):
            vals.append(
                effect(
                    item,
                    part.iloc[rng.integers(0, len(part), len(part))],
                    item["x"],
                    item["y"],
                )[0]
            )
        item["ci"] = [round(float(v), 4) for v in np.percentile(vals, [2.5, 97.5])]
        item["checks"] = checks(item, df, part, value)
        item["replication"] = replicate(item, part, value, rng)
        if is_time_pair(item):
            d = detrended_test(item, part, np.sign(value), rng)
            d.pop("_resid")
            item["detrended"] = d
    keep = benjamini_hochberg([i["p"] for i in items], FDR_Q)
    for item, ok in zip(items, keep, strict=True):
        item["fdr_pass"] = bool(ok)
        item["supported"] = bool(
            ok
            and clears_floor(item, item["effect"])
            and item["replication"]["replicates"]
        )
        item["mechanical"] = mechanical(item)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    rng = np.random.default_rng(SEED)
    frames = load_data(args.data)
    DATA_CACHE.update(frames)
    pool, near = build_pool()
    key = answer_key_items(frames, rng)
    pool_effects: dict[str, list[float]] = {}
    for it in pool:
        part = frame(it, frames[it["dataset"]])
        if statistic_name(it) == "rho":
            pool_effects.setdefault(it["dataset"], []).append(
                effect(it, part, it["x"], it["y"])[0]
            )
    decoys = make_decoys(pool + key + near, frames, pool_effects, rng)
    items = pool + key + decoys
    analyse(items, frames, rng)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "items.json").write_text(json.dumps(items, indent=1, default=str))
    (args.out / "near_misses.json").write_text(json.dumps(near, indent=1))
    print(
        f"pool {len(pool)}, near-misses {len(near)}, key {len(key)}, decoys {len(decoys)}, total {len(items)}"
    )
    for d in decoys:
        print(
            "decoy",
            d["decoy"],
            d["key"],
            d["effect"],
            d.get("detrended", {}).get("rho"),
            d["mechanical"],
        )


if __name__ == "__main__":
    main()
