"""Discovery-labelling pilot 3 (protocol version 3): HALTED under stopping rule 2 before freezing.

Starts from pilot2.py (frozen, unchanged) with the version 3 changes:

- items: the 28 reserved pool items (five datasets), 8 answer-key items, and fresh controls:
  null, chance and shared-trend decoys, time-series controls (Seatbelts, airquality) and
  missing-code controls (swiss_coded);
- H2b is effect-sensitive: paired codes flag an artifact only when dropping the coded rows
  changes the effect under H2's tests (no row-share minimum);
- chance decoys pass a sibling screen; effect intervals use a block bootstrap for time-ordered
  data and a within-group bootstrap for grouped statistics, and are withheld (and logged) only
  if they still exclude their estimate;
- a sentinel screen also lists single values standing apart from the rest.

Nothing here changes Visift's scoring.

Usage:
    python -m evaluation.discovery.pilot3 --data DIR --out DIR
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from evaluation.discovery.dictionary3 import DICTIONARY, TIME_ORDERED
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

PILOT_DATASETS = (
    "auto_mpg",
    "black_cherry_trees",
    "palmer_penguins",
    "restaurant_tips",
    "titanic3",
)
CONTROL_DATASETS = ("seatbelts", "airquality", "swiss_coded")
RESULTS = Path(__file__).resolve().parents[1] / "results"
SUITE_PREFIX = {
    "auto_mpg": "real_world_holdout",
    "black_cherry_trees": "real_world_confirmation",
    "palmer_penguins": "real_world",
    "restaurant_tips": "real_world_holdout",
    "titanic3": "real_world",
}
DATA_FILES = {
    "auto_mpg": "auto_mpg.csv",
    "black_cherry_trees": "trees.csv",
    "palmer_penguins": "penguins.csv",
    "restaurant_tips": "tips.csv",
    "titanic3": "titanic3_benchmark.csv",
    "seatbelts": "Seatbelts.csv",
    "airquality": "airquality.csv",
    "swiss_coded": "swiss.csv",
}
TOP_K = 5
SEED = 20261215
N_KEY = 8  # at least one per dataset, the rest drawn at random
NULL_DECOYS = {"titanic3": 1, "restaurant_tips": 1, "palmer_penguins": 1, "auto_mpg": 1}
CHANCE_DECOYS = {
    "palmer_penguins": 1,
    "auto_mpg": 1,
}  # Tips has no eligible pair (build run 1)
TREND_DECOYS = {"seatbelts": 3, "airquality": 1}
TS_CONTROLS = {"seatbelts": 8, "airquality": 3}
SIBLING_RHO = 0.8
CHANCE_MAX_ORIGINAL = 0.3
SWISS_CODED_COLUMNS = ("Examination", "Education", "Catholic", "Infant.Mortality")
SWISS_CODED_ROWS = 5
CODE_VALUE = 999
# missing-code controls: (x, y, truth). Positive: the pair is unrelated (|rho| < 0.1 before coding)
# and both columns are coded in the same rows. Negative: a real relationship with codes present.
CODE_CONTROLS = (
    ("Examination", "Infant.Mortality", "positive"),
    ("Education", "Infant.Mortality", "positive"),
    ("Catholic", "Infant.Mortality", "positive"),
    ("Examination", "Education", "negative"),
    ("Fertility", "Examination", "negative"),
    ("Agriculture", "Education", "negative"),
)
EXPOSED = {"auto_mpg|cylinders|displacement|scatter|"}  # pilot 2 practice item 4
BOOT_REPS = 1000
STANDS_APART_IQR = 3.0
CHANCE_PERMS = 1000
CHANCE_QUANTILE = 97.5
DETREND_PERMS = 999
CODE_MIN_SHARE = 0.01
CODE_EFFECT_DROP = 0.5
PAIRED_CODE_OVERLAP = 0.8


# --------------------------------------------------
# Loading and framing
# --------------------------------------------------


def build_swiss_coded(df: pd.DataFrame) -> pd.DataFrame:
    """Write the missing-value code into fixed rows of four columns (constructed control)."""

    df = df.drop(columns=["rownames"]).copy()
    rows = np.random.default_rng(SEED + 7).choice(
        len(df), SWISS_CODED_ROWS, replace=False
    )
    for col in SWISS_CODED_COLUMNS:
        df[col] = df[col].astype(float)
        df.loc[sorted(rows), col] = float(CODE_VALUE)
    return df


def load_data(data_dir: Path) -> dict[str, pd.DataFrame]:
    frames = {name: pd.read_csv(data_dir / file) for name, file in DATA_FILES.items()}
    sb = frames["seatbelts"]
    sb["date"] = pd.date_range("1969-01-01", periods=len(sb), freq="MS")
    frames["seatbelts"] = sb.drop(columns=["rownames"])
    aq = frames["airquality"]
    aq["date"] = pd.to_datetime({"year": 1973, "month": aq["Month"], "day": aq["Day"]})
    frames["airquality"] = aq.drop(columns=["rownames", "Month", "Day"])
    frames["black_cherry_trees"] = frames["black_cherry_trees"].drop(
        columns=["rownames"]
    )
    frames["swiss_coded"] = build_swiss_coded(frames["swiss_coded"])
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
        and c not in ("Model", "Make", "rownames", "name")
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


def _decoy_entry(
    name: str, x: str, y: str, chart: str, kind: str, seed: int, **extra: Any
) -> dict[str, Any]:
    return {
        "key": f"decoy-{kind}|{item_key(name, x, y, chart, '')}",
        "dataset": name,
        "x": x,
        "y": y,
        "chart": chart,
        "aggregation": "",
        "kind": "decoy",
        "decoy": kind,
        "decoy_seed": seed,
        "lists": [],
        **extra,
    }


def sibling_screen(
    name: str, df: pd.DataFrame, x: str, y: str, taken: list[dict[str, Any]]
) -> str | None:
    """Reason to reject (x, y) as a chance decoy, or None.

    Rejected if the original pair has |rho| >= CHANCE_MAX_ORIGINAL, or if a column c with
    |rho(c, x)| >= SIBLING_RHO appears beside y elsewhere in the packet (or the same with x
    and y swapped): a rater could then compare the decoy with its real sibling.
    """

    num = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    rho = df[num].corr(method="spearman")
    if abs(rho.loc[x, y]) >= CHANCE_MAX_ORIGINAL:
        return f"original |rho| {abs(rho.loc[x, y]):.2f} >= {CHANCE_MAX_ORIGINAL}"
    pairs = {frozenset([t["x"], t["y"]]) for t in taken if t["dataset"] == name}
    for a, b in ((x, y), (y, x)):
        for c in num:
            if c in (a, b) or abs(rho.loc[c, a]) < SIBLING_RHO:
                continue
            if frozenset([c, b]) in pairs:
                return (
                    f"{c} (|rho| {abs(rho.loc[c, a]):.2f} with {a}) appears beside {b}"
                )
    return None


def make_decoys(
    taken: list[dict[str, Any]],
    frames: dict[str, pd.DataFrame],
    rng: np.random.Generator,
    log: list[str],
) -> list[dict[str, Any]]:
    """Null and chance decoys from the reserved datasets (never reusing a pair in the packet)."""

    used = {(t["dataset"], frozenset([t["x"], t["y"]])) for t in taken}
    out: list[dict[str, Any]] = []
    for name in PILOT_DATASETS:
        df = frames[name]
        for _ in range(CHANCE_DECOYS.get(name, 0)):
            cands = [c for c in _unused_pairs(name, df, used) if c[2] == "scatter"]
            rng.shuffle(cands)
            for x, y, chart in cands:
                reason = sibling_screen(name, df, x, y, taken + out)
                if reason:
                    log.append(f"chance decoy rejected: {name} {x} vs {y}: {reason}")
                    continue
                seed = int(rng.integers(1_000_000))
                sub = df[[x, y]].dropna()
                r = np.random.default_rng(seed)
                vals = sub[y].to_numpy(dtype=float)
                rhos = [
                    abs(stats.spearmanr(sub[x], r.permutation(vals))[0])
                    for _ in range(CHANCE_PERMS)
                ]
                target = int(np.argsort(rhos)[int(len(rhos) * CHANCE_QUANTILE / 100)])
                if rhos[target] >= FLOOR["rho"]:
                    used.add((name, frozenset([x, y])))
                    out.append(
                        _decoy_entry(
                            name, x, y, chart, "chance", seed, chance_perm=target
                        )
                    )
                    break
                log.append(
                    f"chance decoy rejected: {name} {x} vs {y}: 97.5th-percentile shuffle below the floor"
                )
            else:
                log.append(f"chance decoy NOT FILLED for {name}")
        for _ in range(NULL_DECOYS.get(name, 0)):
            cands = _unused_pairs(name, df, used)
            x, y, chart = cands[int(rng.integers(len(cands)))]
            used.add((name, frozenset([x, y])))
            out.append(
                _decoy_entry(name, x, y, chart, "null", int(rng.integers(1_000_000)))
            )
    return out


def time_series_items(
    frames: dict[str, pd.DataFrame], rng: np.random.Generator, log: list[str]
) -> list[dict[str, Any]]:
    """Shared-trend decoys first, then unshuffled time-series controls from the remaining pairs."""

    out: list[dict[str, Any]] = []
    for name in ("seatbelts", "airquality"):
        df = frames[name]
        cfg = TIME_ORDERED[name]
        used: set = set()
        cands = [c for c in _unused_pairs(name, df, used) if c[2] == "scatter"]
        cands = [c for c in cands if "law" not in c[:2]]
        rng.shuffle(cands)
        decoys = []
        for x, y, chart in cands:
            if len(decoys) >= TREND_DECOYS[name]:
                break
            probe = _decoy_entry(
                name, x, y, chart, "trend", int(rng.integers(1_000_000))
            )
            part = frame(probe, df)
            raw = abs(effect(probe, part, x, y)[0])
            base = df[[x, y, cfg["time"]]].dropna()
            tx = base[x] - detrend(base, x, cfg)
            ty = base[y] - detrend(base, y, cfg)
            ok = tx.notna() & ty.notna()
            shared = abs(stats.spearmanr(tx[ok], ty[ok])[0])
            # Version 3 rule (added after build run 1, before rating): the decoy must look real
            # to a pipeline that does not detrend: p < ALPHA, above the floor, and replicating.
            value, pval = effect(probe, part, x, y)
            looks_real = bool(
                pval < ALPHA
                and clears_floor(probe, value)
                and replicate(probe, part, value, rng)["replicates"]
            )
            if shared >= 0.5 and raw >= FLOOR["rho"] and looks_real:
                decoys.append(probe)
                used.add((name, frozenset([x, y])))
            else:
                log.append(
                    f"trend decoy rejected: {name} {x} vs {y}: shared trend {shared:.2f}, decoy raw {raw:.2f}, looks real {looks_real}"
                )
        if len(decoys) < TREND_DECOYS[name]:
            log.append(f"trend decoys NOT FILLED for {name}")
        rest = [c for c in cands if (name, frozenset(c[:2])) not in used]
        controls = []
        for x, y, chart in rest[: TS_CONTROLS[name]]:
            key = item_key(name, x, y, chart, "")
            controls.append(
                {
                    "key": key,
                    "dataset": name,
                    "x": x,
                    "y": y,
                    "chart": chart,
                    "aggregation": "",
                    "kind": "ts_control",
                    "lists": [],
                }
            )
        if len(controls) < TS_CONTROLS[name]:
            log.append(f"time-series controls NOT FILLED for {name}")
        out += decoys + controls
    return out


def code_control_items() -> list[dict[str, Any]]:
    return [
        {
            "key": item_key("swiss_coded", x, y, "scatter", ""),
            "dataset": "swiss_coded",
            "x": x,
            "y": y,
            "chart": "scatter",
            "aggregation": "",
            "kind": "code_control",
            "code_truth": truth,
            "lists": [],
        }
        for x, y, truth in CODE_CONTROLS
    ]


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
    rest = []
    for name in PILOT_DATASETS:
        options = sorted(
            (v for v in found.values() if v["dataset"] == name), key=lambda v: v["key"]
        )
        i = int(rng.integers(len(options)))
        chosen.append(options[i])
        rest += [o for j, o in enumerate(options) if j != i]
    extra = rng.choice(len(rest), size=N_KEY - len(chosen), replace=False)
    chosen += [rest[i] for i in sorted(extra)]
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
    # H2b (version 3): paired codes count only when they carry the effect. No row-share minimum.
    h2b = False
    paired = False
    if mx.any() and my.any():
        small, large = sorted([mx, my], key=lambda m: m.sum())
        paired = bool((small & large).sum() >= PAIRED_CODE_OVERLAP * small.sum())
    if paired and clears_floor(item, full):
        rest = part[~mask]
        value = effect(item, rest, x, y)[0] if len(rest) > 10 else 0.0
        flipped = statistic_name(item) == "rho" and np.sign(value) != np.sign(full)
        dropped = abs(value) <= (1 - CODE_EFFECT_DROP) * abs(full)
        h2b = bool(not clears_floor(item, value) or flipped or dropped)
        out["effect_without_paired"] = round(float(value), 4)
    out["paired_codes"] = paired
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


def interval(
    item: dict[str, Any], part: pd.DataFrame, rng: np.random.Generator
) -> tuple[list[float] | None, str]:
    """95% percentile interval: block bootstrap for time-ordered data, within-group bootstrap
    for grouped statistics, plain bootstrap otherwise. None (withheld) if it excludes the estimate."""

    x, y = item["x"], item["y"]
    n = len(part)
    cfg = TIME_ORDERED.get(item["dataset"])
    value = effect(item, part, x, y)[0]
    vals = []
    if cfg:
        method = f"block bootstrap ({cfg['window']}-row blocks)"
        block = cfg["window"]
        for _ in range(BOOT_REPS):
            starts = rng.integers(
                0, max(n - block + 1, 1), size=int(np.ceil(n / block))
            )
            idx = np.concatenate([np.arange(s, min(s + block, n)) for s in starts])[:n]
            vals.append(effect(item, part.iloc[idx], x, y)[0])
    elif statistic_name(item) in ("epsilon2", "V"):
        method = "within-group bootstrap"
        groups = [
            np.flatnonzero((part[x] == g).to_numpy()) for g in part[x].dropna().unique()
        ]
        for _ in range(BOOT_REPS):
            idx = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups])
            vals.append(effect(item, part.iloc[idx], x, y)[0])
    else:
        method = "bootstrap"
        for _ in range(BOOT_REPS):
            vals.append(effect(item, part.iloc[rng.integers(0, n, n)], x, y)[0])
    lo, hi = (float(v) for v in np.percentile(vals, [2.5, 97.5]))
    if not lo <= value <= hi:
        return None, f"{method}; withheld: [{lo:.4f}, {hi:.4f}] excludes {value:.4f}"
    return [round(lo, 4), round(hi, 4)], method


def analyse(
    items: list[dict[str, Any]],
    frames: dict[str, pd.DataFrame],
    rng: np.random.Generator,
) -> None:
    for item in items:
        df = frames[item["dataset"]]
        if item["chart"] == "histogram" or item["y"] in ("", "nan", None):
            col = item["x"]
            item.update(
                {
                    "n": int(df[col].notna().sum()),
                    "statistic": None,
                    "effect": None,
                    "p": 1.0,
                    "ci": None,
                    "univariate": True,
                    "checks": {
                        "H1": [],
                        "codes": {"H2": False, "H2b": False},
                        "H4": [],
                        "H5": False,
                    },
                    "replication": {"method": "not applicable", "replicates": False},
                }
            )
            continue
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
        item["ci"], item["ci_method"] = interval(item, part, rng)
        item["checks"] = checks(item, df, part, value)
        item["replication"] = replicate(item, part, value, rng)
        if is_time_pair(item):
            d = detrended_test(item, part, np.sign(value), rng)
            d.pop("_resid")
            item["detrended"] = d
    rated = [i for i in items if not i.get("univariate")]
    keep = benjamini_hochberg([i["p"] for i in rated], FDR_Q)
    for item in items:
        if item.get("univariate"):
            item.update(
                {
                    "fdr_pass": False,
                    "supported": False,
                    "mechanical": {"validity": "not applicable", "novelty": None},
                }
            )
    for item, ok in zip(rated, keep, strict=True):
        item["fdr_pass"] = bool(ok)
        item["supported"] = bool(
            ok
            and clears_floor(item, item["effect"])
            and item["replication"]["replicates"]
        )
        item["mechanical"] = mechanical(item)


def sentinel_screen(frames: dict[str, pd.DataFrame]) -> dict[str, list[str]]:
    """Candidate codes per dataset, for review against the documentation before items are drawn.

    Numeric: a value taking at least 1% of rows that is zero where zero is impossible, one of
    -1, 9, 99, 999, 9999, or stands apart; and (version 3) any single value standing apart,
    whatever its share. "Stands apart": a gap from the next value of more than 3 IQRs.
    Text: values such as 'unknown', '?', 'none', 'na', 'missing'.
    """

    out: dict[str, list[str]] = {}
    for name, df in frames.items():
        notes = []
        for c in df.columns:
            s = df[c].dropna()
            if pd.api.types.is_numeric_dtype(s) and s.nunique() > 2:
                iqr = float(s.quantile(0.75) - s.quantile(0.25)) or 1.0
                vals = np.sort(s.unique())
                gaps = np.diff(vals)
                for i, g in enumerate(gaps):
                    if g > STANDS_APART_IQR * iqr:
                        side = vals[i + 1] if i + 1 > len(vals) / 2 else vals[i]
                        notes.append(
                            f"{c}: {side} stands apart (gap {g:.3g}, IQR {iqr:.3g}, {int((s == side).sum())} rows)"
                        )
                counts = s.value_counts()
                for v, k in counts.items():
                    if k / len(df) >= 0.01 and (v in (-1, 9, 99, 999, 9999) or v == 0):
                        notes.append(f"{c}: {v} in {k} rows ({k / len(df):.1%})")
            elif not pd.api.types.is_numeric_dtype(s):
                for v in s.astype(str).str.strip().str.lower().unique():
                    if v in ("unknown", "?", "none", "na", "n/a", "missing", ""):
                        notes.append(f"{c}: text value {v!r}")
        out[name] = notes
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--screen-only", action="store_true")
    args = parser.parse_args()

    frames = load_data(args.data)
    DATA_CACHE.update(frames)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.screen_only:
        screen = sentinel_screen(frames)
        (args.out / "sentinel_screen.json").write_text(
            json.dumps(screen, indent=1, default=str)
        )
        print(json.dumps(screen, indent=1, default=str))
        return
    rng = np.random.default_rng(SEED)
    log: list[str] = []
    pool, near = build_pool()
    for it in pool:
        it["exposed"] = it["key"] in EXPOSED
    key = answer_key_items(frames, rng)
    decoys = make_decoys(pool + key + near, frames, rng, log)
    series = time_series_items(frames, rng, log)
    codes = code_control_items()
    items = pool + key + decoys + series + codes
    analyse(items, frames, rng)
    (args.out / "items.json").write_text(json.dumps(items, indent=1, default=str))
    (args.out / "near_misses.json").write_text(json.dumps(near, indent=1))
    (args.out / "build_log.txt").write_text("\n".join(log) + "\n")
    counts: dict[str, int] = {}
    for it in items:
        k = it.get("decoy") and f"decoy-{it['decoy']}" or it["kind"]
        counts[k] = counts.get(k, 0) + 1
    print(counts, "total", len(items), "near-misses", len(near))
    for line in log:
        print("log:", line)
    for it in items:
        if it["kind"] != "pool":
            print(
                it["kind"],
                it.get("decoy") or it.get("code_truth") or "",
                it["key"],
                it["effect"],
                (it.get("detrended") or {}).get("rho"),
                it["mechanical"],
                it.get("ci_method"),
            )


if __name__ == "__main__":
    main()
