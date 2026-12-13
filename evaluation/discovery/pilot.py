"""Discovery-labelling pilot: pool, automatic checks and replication.

Protocol: the "Discovery labelling protocol" doc (pilot section). Nothing here
changes Visift's scoring; it only reads benchmark results and the datasets.

Usage:
    python -m evaluation.discovery.pilot --data DIR --out DIR
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from evaluation.discovery.dictionary import DICTIONARY, TIME_ORDERED
from evaluation.real_world.confirmation_expectations import build_confirmation_suite
from evaluation.real_world.expectations import ExpectedInsight, build_real_world_suite
from evaluation.real_world.holdout_expectations import build_holdout_suite
from visift.profiler import profile_dataset
from visift.redundancy import NEAR_DUPLICATE_KINDS, find_redundancies
from visift.semantic_types import is_row_number

PILOT_DATASETS = ("us_economics", "pima_diabetes", "uci_bank_marketing")
RESULTS = Path(__file__).resolve().parents[1] / "results"
SUITE_PREFIX = {
    "uci_bank_marketing": "real_world",
    "pima_diabetes": "real_world_holdout",
    "us_economics": "real_world_confirmation",
}
SYSTEMS = {"visift": "", "baseline": "_baseline"}
MODES = {"none": "", "target": "_target"}
TOP_K = 5

SEED = 20261213
N_KEY = {"uci_bank_marketing": 2, "pima_diabetes": 1, "us_economics": 2}
N_DECOYS = 5

FLOOR = {"rho": 0.10, "epsilon2": 0.01, "V": 0.10}
ALPHA = 0.05
FDR_Q = 0.05
SPLITS = 200
SPLIT_PASS = 0.80
BOOTSTRAPS = 2000
SMALL_N = 60
ROW_ORDER_RHO = 0.98
NEAR_DUP_RHO = 0.98
TREND_RHO = 0.7
INFLUENCE_SHARE = 0.01
SMALL_GROUP = 10
LEAKAGE_PURITY = 0.99
LEAKAGE_SHARE = 0.05
BLOCK = 12  # months, for block bootstrap on time-ordered data

DATA_FILES = {
    "us_economics": "economics.csv",
    "pima_diabetes": "pima_diabetes.csv",
    "uci_bank_marketing": "bank_marketing_full.csv",
}
BANK_SHA256 = "a78d2754fdc337f204cd36a15f46d611ec33211f4e8ef90ece3798221954daab"


# --------------------------------------------------
# Pool
# --------------------------------------------------


def _datasets() -> dict[str, Any]:
    suites = (
        build_real_world_suite(),
        build_holdout_suite(),
        build_confirmation_suite(),
    )
    return {d.name: d for suite in suites for d in suite}


def _key_sets(dataset: Any) -> list[frozenset[str]]:
    return [
        frozenset(e.variables)
        for e in dataset.expected_insights
        if isinstance(e, ExpectedInsight) and len(e.variables) >= 2
    ]


def item_key(dataset: str, x: str, y: str, chart: str, aggregation: str) -> str:
    cols = "|".join(sorted([x, y]))
    return f"{dataset}|{cols}|{chart}|{aggregation}"


def build_pool() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Distinct unmatched top-5 charts, and near-misses kept apart."""

    datasets = _datasets()
    seen: dict[str, dict[str, Any]] = {}
    near: dict[str, dict[str, Any]] = {}
    for system, s in SYSTEMS.items():
        for mode, m in MODES.items():
            for name in PILOT_DATASETS:
                path = (
                    RESULTS
                    / f"{SUITE_PREFIX[name]}{s}{m}_v1"
                    / "unmatched_top_recommendations.csv"
                )
                df = pd.read_csv(path)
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
    return list(seen.values()), list(near.values())


def answer_key_items(rng: np.random.Generator) -> list[dict[str, Any]]:
    """Expected insights found in Visift's top 10 in either mode, sampled per dataset."""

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
                key = item_key(name, a, b, str(row.matched_chart), agg)
                found.setdefault(
                    key,
                    {
                        "key": key,
                        "dataset": name,
                        "x": a,
                        "y": b,
                        "chart": str(row.matched_chart),
                        "aggregation": agg,
                        "kind": "answer_key",
                        "axes_given": isinstance(row.required_x, str),
                        "expected_insight": row.expected_insight,
                        "lists": [],
                    },
                )
    chosen = []
    for name in PILOT_DATASETS:
        options = sorted(
            (v for v in found.values() if v["dataset"] == name), key=lambda v: v["key"]
        )
        idx = rng.choice(len(options), size=N_KEY[name], replace=False)
        chosen += [options[i] for i in sorted(idx)]
    return chosen


def decoy_items(
    taken: list[dict[str, Any]],
    frames: dict[str, pd.DataFrame],
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    """Column pairs not otherwise in the packet, with one column shuffled.

    Not from time-ordered datasets (shifting one of two trending series draws
    a visibly broken chart), and never a pair already in the packet (a rater
    who sees the same pair twice, once without a pattern, spots the decoy).
    """

    used = {(t["dataset"], frozenset([t["x"], t["y"]])) for t in taken}
    candidates = []
    for name in PILOT_DATASETS:
        if name in TIME_ORDERED:
            continue
        df = frames[name]
        cols = [c for c in df.columns if not is_row_number(df[c])]
        for i, a in enumerate(cols):
            for b in cols[i + 1 :]:
                if (name, frozenset([a, b])) in used:
                    continue
                num_a = pd.api.types.is_numeric_dtype(df[a]) and df[a].nunique() > 10
                num_b = pd.api.types.is_numeric_dtype(df[b]) and df[b].nunique() > 10
                if num_a and num_b:
                    candidates.append((name, a, b, "scatter"))
                elif num_a != num_b and min(df[a].nunique(), df[b].nunique()) <= 12:
                    cat, num = (b, a) if num_a else (a, b)
                    candidates.append((name, cat, num, "box"))
    idx = rng.choice(len(candidates), size=N_DECOYS, replace=False)
    out = []
    for i in sorted(idx):
        name, x, y, chart = candidates[i]
        out.append(
            {
                "key": f"decoy|{item_key(name, x, y, chart, '')}",
                "dataset": name,
                "x": x,
                "y": y,
                "chart": chart,
                "aggregation": "",
                "kind": "decoy",
                "decoy_seed": int(rng.integers(1_000_000)),
                "lists": [],
            }
        )
    return out


# --------------------------------------------------
# Data
# --------------------------------------------------


def load_data(data_dir: Path) -> dict[str, pd.DataFrame]:
    frames = {}
    for name, file in DATA_FILES.items():
        path = data_dir / file
        if name == "uci_bank_marketing":
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != BANK_SHA256:
                raise ValueError("Bank file is not the full 45,211-row benchmark file")
        frames[name] = pd.read_csv(path)
    return frames


def orient(item: dict[str, Any], df: pd.DataFrame) -> tuple[str, str]:
    """(x, y) as drawn: time on x for lines, the grouping column on x for box and bar."""

    a, b = item["x"], item["y"]
    if item["kind"] != "answer_key" or item.get("axes_given"):
        return a, b  # pool items and decoys keep the axes the system drew
    if item["chart"] == "line":
        t = TIME_ORDERED.get(item["dataset"])
        return (a, b) if a == t else (b, a)
    if item["chart"] == "bar" and item["aggregation"] == "binned_rate":
        # numeric column binned on x, binary outcome on y
        return (a, b) if df[a].nunique() > df[b].nunique() else (b, a)
    if item["chart"] in ("box", "bar"):
        return (a, b) if df[a].nunique() <= df[b].nunique() else (b, a)
    return a, b


def item_frame(item: dict[str, Any], df: pd.DataFrame) -> tuple[pd.DataFrame, str, str]:
    x, y = orient(item, df)
    cols = [x, y]
    t = TIME_ORDERED.get(item["dataset"])
    if t and t not in cols:
        cols.append(t)
    part = df[cols].dropna().copy()
    if t:
        part[t] = pd.to_datetime(part[t])
        part = part.sort_values(t).reset_index(drop=True)
    if item["kind"] == "decoy":
        rng = np.random.default_rng(item["decoy_seed"])
        values = part[y].to_numpy()
        if t:
            shift = int(rng.integers(int(0.2 * len(values)), int(0.8 * len(values))))
            part[y] = np.roll(values, shift)
        else:
            part[y] = rng.permutation(values)
    return part, x, y


# --------------------------------------------------
# Statistics
# --------------------------------------------------


def _binary(series: pd.Series) -> pd.Series:
    if not pd.api.types.is_numeric_dtype(series):
        return (series.astype(str).str.lower().isin(["yes", "1", "true"])).astype(int)
    return series.astype(int)


def statistic_name(item: dict[str, Any]) -> str:
    if item["chart"] in ("scatter", "line"):
        return "rho"
    if item["chart"] == "bar" and item["aggregation"] == "binned_rate":
        return "V"
    if item["chart"] == "heatmap":
        return "V"
    return "epsilon2"


def effect(
    item: dict[str, Any], part: pd.DataFrame, x: str, y: str
) -> tuple[float, float]:
    """(effect, p-value) for the chart's statistic."""

    name = statistic_name(item)
    if name == "rho":
        xs = part[x]
        if item["chart"] == "line":
            xs = pd.to_datetime(xs).map(pd.Timestamp.toordinal)
        if xs.nunique() < 2 or part[y].nunique() < 2:
            return 0.0, 1.0
        r, p = stats.spearmanr(xs, part[y])
        return float(r), float(p)
    if name == "V":
        xs = part[x]
        if item["aggregation"] == "binned_rate":
            xs = pd.qcut(xs, 5, labels=False, duplicates="drop")
        table = pd.crosstab(
            xs, _binary(part[y]) if item["aggregation"] == "binned_rate" else part[y]
        )
        if min(table.shape) < 2:
            return 0.0, 1.0
        chi2, p, _, _ = stats.chi2_contingency(table, correction=False)
        n = table.to_numpy().sum()
        v = np.sqrt(chi2 / (n * (min(table.shape) - 1)))
        return float(v), float(p)
    ys = part[y]
    if not pd.api.types.is_numeric_dtype(ys):
        ys = _binary(ys)
    groups = [g.to_numpy(dtype=float) for _, g in ys.groupby(part[x]) if len(g) > 0]
    groups = [g for g in groups if len(g) > 0]
    n = sum(len(g) for g in groups)
    k = len(groups)
    if k < 2 or len(np.unique(np.concatenate(groups))) < 2:
        return 0.0, 1.0
    h, p = stats.kruskal(*groups)
    eps2 = max(0.0, (h - k + 1) / (n - k))
    return float(eps2), float(p)


def clears_floor(item: dict[str, Any], value: float) -> bool:
    return abs(value) >= FLOOR[statistic_name(item)]


def _block_indices(n: int, rng: np.random.Generator) -> np.ndarray:
    starts = rng.integers(0, n - BLOCK + 1, size=int(np.ceil(n / BLOCK)))
    return np.concatenate([np.arange(s, s + BLOCK) for s in starts])[:n]


def bootstrap_ci(
    item: dict[str, Any], part: pd.DataFrame, x: str, y: str, rng: np.random.Generator
) -> tuple[float, float]:
    n = len(part)
    time_ordered = item["dataset"] in TIME_ORDERED
    reps = BOOTSTRAPS if n <= 5000 else 400
    values = []
    for _ in range(reps):
        idx = _block_indices(n, rng) if time_ordered else rng.integers(0, n, size=n)
        values.append(effect(item, part.iloc[idx], x, y)[0])
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(lo), float(hi)


# --------------------------------------------------
# Checks
# --------------------------------------------------


def _missing_mask(dataset: str, part: pd.DataFrame, cols: list[str]) -> pd.Series:
    mask = pd.Series(False, index=part.index)
    for c in cols:
        codes = DICTIONARY.get(dataset, {}).get(c, {}).get("missing_codes", [])
        if codes:
            mask |= part[c].isin(codes)
    return mask


def checks(
    item: dict[str, Any],
    df: pd.DataFrame,
    part: pd.DataFrame,
    x: str,
    y: str,
    full_effect: float,
) -> dict[str, Any]:
    dataset = item["dataset"]
    out: dict[str, Any] = {}
    time_ordered = dataset in TIME_ORDERED

    # H1 row number or row order
    h1 = []
    for c in (x, y):
        if is_row_number(df[c]):
            h1.append(f"{c} is a row number")
        elif (
            not time_ordered
            and pd.api.types.is_numeric_dtype(df[c])
            and df[c].nunique() > 10
        ):
            r = abs(stats.spearmanr(np.arange(len(df)), df[c], nan_policy="omit")[0])
            if r >= ROW_ORDER_RHO:
                h1.append(f"{c} follows row order (|rho| = {r:.3f})")
    out["H1"] = h1

    # H2 documented missing codes drive the effect
    mask = _missing_mask(dataset, part, [x, y])
    if mask.any():
        rest = part[~mask]
        value, _ = effect(item, rest, x, y) if len(rest) > 10 else (0.0, 1.0)
        flipped = statistic_name(item) == "rho" and np.sign(value) != np.sign(
            full_effect
        )
        # The codes drive the pattern only if there is a pattern to begin with.
        fires = clears_floor(item, full_effect) and (
            (not clears_floor(item, value)) or flipped
        )
        out["H2"] = {
            "rows_with_codes": int(mask.sum()),
            "effect_without": round(value, 4),
            "fires": bool(fires),
        }
    else:
        out["H2"] = {"rows_with_codes": 0, "fires": False}

    # H3 recorded after the outcome
    h3 = []
    target = _datasets()[dataset].target if dataset in PILOT_DATASETS else None
    for c in (x, y):
        if DICTIONARY.get(dataset, {}).get(c, {}).get("after_outcome"):
            h3.append(f"{c} is recorded after the outcome")
        elif target and c != target and df[c].isna().any():
            for _, grp in _binary(df[target]).groupby(df[c].isna()):
                share = len(grp) / len(df)
                purity = max(grp.mean(), 1 - grp.mean())
                if share >= LEAKAGE_SHARE and purity >= LEAKAGE_PURITY:
                    h3.append(f"missingness of {c} pins the outcome")
    out["H3"] = h3

    # H4 determined / H5 near-duplicate (Visift's own redundancy rules for H4)
    sub = part[[x, y]]  # the drawn data (shuffled for decoys)
    profile = profile_dataset(sub)
    found = find_redundancies(sub, profile)
    out["H4"] = [r["kind"] for r in found if r["kind"] not in NEAR_DUPLICATE_KINDS]
    h5 = False
    if pd.api.types.is_numeric_dtype(sub[x]) and pd.api.types.is_numeric_dtype(sub[y]):
        h5 = abs(stats.spearmanr(sub[x], sub[y])[0]) >= NEAR_DUP_RHO
    out["H5"] = bool(h5)

    # S1 influence: drop the 1% most extreme points
    n_drop = max(1, int(INFLUENCE_SHARE * len(part)))
    if statistic_name(item) == "rho" and item["chart"] == "scatter":
        zx = (part[x] - part[x].median()).abs() / (part[x].std() or 1)
        zy = (part[y] - part[y].median()).abs() / (part[y].std() or 1)
        extreme = (zx + zy).nlargest(n_drop).index
    elif statistic_name(item) == "epsilon2" and pd.api.types.is_numeric_dtype(part[y]):
        extreme = (part[y] - part[y].median()).abs().nlargest(n_drop).index
    else:
        extreme = pd.Index([])
    if len(extreme):
        value, _ = effect(item, part.drop(index=extreme), x, y)
        out["S1"] = {
            "effect_without": round(value, 4),
            "fires": bool(abs(value) < 0.5 * abs(full_effect)),
        }
    else:
        out["S1"] = {"fires": False}

    # S2 small groups
    if statistic_name(item) == "epsilon2":
        counts = part[x].value_counts()
        small = counts[counts < SMALL_GROUP].index
        if len(small):
            value, _ = effect(item, part[~part[x].isin(small)], x, y)
            out["S2"] = {
                "groups": [str(s) for s in small],
                "effect_without": round(value, 4),
                "fires": bool(abs(value) < 0.5 * abs(full_effect)),
            }
        else:
            out["S2"] = {"fires": False}
    else:
        out["S2"] = {"fires": False}

    # S3 shared trend
    out["S3"] = False
    if time_ordered and item["chart"] == "scatter":
        t = pd.to_datetime(part[TIME_ORDERED[dataset]]).map(pd.Timestamp.toordinal)
        rx = abs(stats.spearmanr(t, part[x])[0])
        ry = abs(stats.spearmanr(t, part[y])[0])
        out["S3"] = bool(rx >= TREND_RHO and ry >= TREND_RHO)
        out["S3_rho_time"] = [round(rx, 3), round(ry, 3)]
    return out


# --------------------------------------------------
# Replication
# --------------------------------------------------


def _half_passes(
    item: dict[str, Any], half: pd.DataFrame, x: str, y: str, sign: float
) -> bool:
    value, p = effect(item, half, x, y)
    same = statistic_name(item) != "rho" or np.sign(value) == sign
    return bool(same and p < ALPHA and clears_floor(item, value))


def replicate(
    item: dict[str, Any],
    part: pd.DataFrame,
    x: str,
    y: str,
    full_effect: float,
    trend: bool,
    rng: np.random.Generator,
) -> dict[str, Any]:
    n = len(part)
    sign = np.sign(full_effect)
    if item["dataset"] in TIME_ORDERED:
        first, second = part.iloc[: n // 2], part.iloc[n // 2 :]
        ok = _half_passes(item, first, x, y, sign) and _half_passes(
            item, second, x, y, sign
        )
        out: dict[str, Any] = {"method": "contiguous halves", "halves_pass": bool(ok)}
        if trend:
            r, p = stats.spearmanr(
                np.diff(part[x].to_numpy(float)), np.diff(part[y].to_numpy(float))
            )
            out["differenced_rho"] = round(float(r), 4)
            out["differenced_p"] = float(p)
            ok = ok and np.sign(r) == sign and p < ALPHA
        out["replicates"] = bool(ok)
        return out
    if n < SMALL_N:
        lo, hi = bootstrap_ci(item, part, x, y, rng)
        ok = (lo > 0 or hi < 0) and min(abs(lo), abs(hi)) >= FLOOR[statistic_name(item)]
        return {"method": "bootstrap (small n)", "ci": [lo, hi], "replicates": bool(ok)}
    passes = 0
    for _ in range(SPLITS):
        order = rng.permutation(n)
        a, b = part.iloc[order[: n // 2]], part.iloc[order[n // 2 :]]
        passes += _half_passes(item, a, x, y, sign) and _half_passes(
            item, b, x, y, sign
        )
    share = passes / SPLITS
    return {
        "method": f"{SPLITS} random halves",
        "share_passing": share,
        "replicates": bool(share >= SPLIT_PASS),
    }


def benjamini_hochberg(pvalues: list[float], q: float) -> list[bool]:
    p = np.asarray(pvalues)
    order = np.argsort(p)
    m = len(p)
    thresh = q * (np.arange(1, m + 1) / m)
    below = p[order] <= thresh
    k = np.max(np.nonzero(below)[0]) + 1 if below.any() else 0
    keep = np.zeros(m, dtype=bool)
    keep[order[:k]] = True
    return keep.tolist()


# --------------------------------------------------
# Final label
# --------------------------------------------------


def auto_label(item: dict[str, Any]) -> str | None:
    """Label fixed by the mechanical rules, or None when the raters decide."""

    c = item["checks"]
    if c["H1"] or c["H2"]["fires"] or c["H3"]:
        return "artifact"
    if c["H4"] or c["H5"]:
        return "valid but trivial"
    if not item["supported"]:
        return "not supported"
    return None


def analyse(
    items: list[dict[str, Any]],
    frames: dict[str, pd.DataFrame],
    rng: np.random.Generator,
) -> None:
    for item in items:
        df = frames[item["dataset"]]
        part, x, y = item_frame(item, df)
        value, p = effect(item, part, x, y)
        item.update(
            {
                "draw_x": x,
                "draw_y": y,
                "n": int(len(part)),
                "statistic": statistic_name(item),
                "effect": round(value, 4),
                "p": p,
                "ci": [round(v, 4) for v in bootstrap_ci(item, part, x, y, rng)],
            }
        )
        item["checks"] = checks(item, df, part, x, y, value)
        item["replication"] = replicate(
            item, part, x, y, value, item["checks"]["S3"], rng
        )
    fdr = benjamini_hochberg([i["p"] for i in items], FDR_Q)
    for item, ok in zip(items, fdr, strict=True):
        item["fdr_pass"] = bool(ok)
        item["floor_pass"] = clears_floor(item, item["effect"])
        item["supported"] = bool(
            ok and item["floor_pass"] and item["replication"]["replicates"]
        )
        item["auto_label"] = auto_label(item)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    rng = np.random.default_rng(SEED)
    pool, near = build_pool()
    pool.sort(key=lambda p: p["key"])
    frames = load_data(args.data)
    key = answer_key_items(rng)
    items = pool + key + decoy_items(pool + key + near, frames, rng)
    analyse(items, frames, rng)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "items.json").write_text(json.dumps(items, indent=1, default=str))
    (args.out / "near_misses.json").write_text(json.dumps(near, indent=1))
    print(f"pool {len(pool)}, near-misses {len(near)}, total items {len(items)}")
    for i in items:
        print(
            i["kind"][:6],
            i["key"],
            i["statistic"],
            i["effect"],
            i["ci"],
            "auto:",
            i["auto_label"],
            "rep:",
            i["replication"]["replicates"],
            {
                k: v
                for k, v in i["checks"].items()
                if v and (not isinstance(v, dict) or v.get("fires"))
            },
        )


if __name__ == "__main__":
    main()
