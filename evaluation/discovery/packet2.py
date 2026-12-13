"""Rating packets for discovery pilot 2 (protocol version 2).

Charts follow the version-2 chart rules; the packet shows the chart, the
dataset's collection notes, column descriptions, n and effect sizes (and,
for two time series, the detrended panel and its rho). It never shows the
system, rank, score, mode, check results or replication.

Usage:
    python -m evaluation.discovery.packet2 --items items.json --data DIR \
        --practice DIR --out DIR
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from evaluation.discovery.dictionary2 import (  # noqa: E402
    COLLECTION,
    DICTIONARY,
    TIME_ORDERED,
    TITLES,
)
from evaluation.discovery.pilot import _binary, effect, statistic_name  # noqa: E402
from evaluation.discovery.pilot2 import (  # noqa: E402
    DATA_CACHE,
    detrend,
    frame,
    is_time_pair,
    load_data,
)

RATER_SEEDS = {"raterA": 1101, "raterB": 2202}
ID_SEED = 3303
COLOR = "#4a6a8a"
HEX_MIN = 2000
SKEW_LOG = 2.0
MAX_LEVELS = 12
JITTER_MAX = 200

RUBRIC = """You rate each chart on three separate scales.

VALIDITY: is the relationship shown real? Pick the FIRST that applies.
  1. artifact: the pattern comes from how the file was built or coded. Also give the cause: "row order" (a row number or the order of rows), "missing code" (a value standing for missing, such as 0 or 'unknown'), "after outcome" (a column recorded after the outcome), "units" (a unit mix-up) or "other".
  2. no visible relationship: no relationship is visible (for two time series: not in the raw panel and not in the detrended panel).
  3. shared trend only: ONLY for two time series shown with two panels. The raw panel shows a relationship but the detrended panel (time trend, season and time of day removed) does not.
  4. real relationship: a relationship is visible (for two time series: it is still visible after detrending). One series plotted against time or a calendar field (season, month, hour) with a consistent trend or cycle is real: a temporal trend.

NOVELTY (only if validity is "real relationship"; otherwise leave blank): would a typical analyst expect it?
  1 = implied by definition, units, accounting or construction (e.g. minimum vs maximum price, carat vs length, a cumulative count vs age, a column defined from the other).
  2 = expected from common domain knowledge (e.g. heavier cars use more fuel; it is warmer in summer).
  3 = not obvious; a reader would probably learn something.

USEFULNESS (always): for someone exploring this dataset for the first time, with no outcome chosen, is this chart worth one of the top 5 slots?
  1 = not worth a slot; 2 = worth seeing; 3 = belongs near the top.

ALSO, per item: is any information missing that you need to judge it (yes/no, and what)? Could you read the chart (yes/no)? Mark unsure = 1 if you hesitated on any scale."""


# --------------------------------------------------
# Charts
# --------------------------------------------------


def _axis_scale(ax: Any, values: pd.Series, which: str) -> str:
    v = pd.to_numeric(values, errors="coerce").dropna()
    if len(v) < 3 or v.nunique() < 10:
        return ""
    if abs(stats.skew(v)) <= SKEW_LOG:
        return ""
    setter = ax.set_xscale if which == "x" else ax.set_yscale
    if (v > 0).all():
        setter("log")
        return " (log scale)"
    setter("symlog", linthresh=max(float(v.abs().quantile(0.1)), 1e-3))
    return " (symmetric log scale)"


def _scatter(
    ax: Any, xs: pd.Series, ys: pd.Series, rng: np.random.Generator
) -> tuple[str, str]:
    if len(xs) > HEX_MIN:
        ax.hexbin(xs, ys, gridsize=45, bins="log", cmap="Blues", mincnt=1)
        idx = rng.choice(len(xs), HEX_MIN, replace=False)
        ax.scatter(
            xs.iloc[idx], ys.iloc[idx], s=2, color="#222", alpha=0.25, linewidths=0
        )
    else:
        ax.scatter(xs, ys, s=10, alpha=0.6, color=COLOR, linewidths=0)
    return _axis_scale(ax, xs, "x"), _axis_scale(ax, ys, "y")


def _levels(part: pd.DataFrame, x: str) -> pd.Series:
    cats = part[x].astype(str)
    top = cats.value_counts().index[:MAX_LEVELS]
    return cats.where(cats.isin(top), "other")


def draw(item: dict[str, Any], part: pd.DataFrame, x: str, y: str) -> tuple[bytes, str]:
    rng = np.random.default_rng(0)
    chart, agg = item["chart"], item["aggregation"]
    note = ""
    if is_time_pair(item):
        cfg = TIME_ORDERED[item["dataset"]]
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=110)
        sx, sy = _scatter(axes[0], part[x], part[y], rng)
        axes[0].set_title(
            f"Raw: Spearman rho = {effect(item, part, x, y)[0]:.3f}", fontsize=10
        )
        axes[0].set_xlabel(x + sx)
        axes[0].set_ylabel(y + sy)
        rx, ry = detrend(part, x, cfg), detrend(part, y, cfg)
        ok = rx.notna() & ry.notna()
        _scatter(axes[1], rx[ok], ry[ok], rng)
        r = stats.spearmanr(rx[ok], ry[ok])[0]
        trend = cfg.get("trend_label", "month-long trend")
        what = f"hour-of-day and {trend}" if cfg["hourly"] else trend
        axes[1].set_title(f"Detrended ({what} removed): rho = {r:.3f}", fontsize=10)
        axes[1].set_xlabel(f"{x}, detrended")
        axes[1].set_ylabel(f"{y}, detrended")
        note = (
            f"Right panel: each series minus its {what}"
            + (", within each airport" if cfg["group"] else "")
            + "."
        )
        for a in axes:
            a.spines[["top", "right"]].set_visible(False)
    else:
        fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=110)
        axes = [ax]
        if chart == "scatter":
            sx, sy = _scatter(ax, part[x], part[y], rng)
            ax.set_xlabel(x + sx)
            ax.set_ylabel(y + sy)
        elif chart == "line":
            cfg = TIME_ORDERED.get(item["dataset"], {})
            g = cfg.get("group") if cfg else None
            if g and g in part:
                for k, sub in part.groupby(g):
                    ax.plot(sub[x], sub[y], linewidth=0.6, label=str(k), alpha=0.8)
                ax.legend(fontsize=8, title=g)
            else:
                ax.plot(part[x], part[y], color=COLOR, linewidth=1.2)
            ax.set_xlabel(x)
            ax.set_ylabel(y + _axis_scale(ax, part[y], "y"))
        elif chart == "box":
            lv = _levels(part, x)
            order = sorted(lv.unique(), key=lambda v: (v == "other", v))
            data = [part.loc[lv == k, y].to_numpy(float) for k in order]
            ax.boxplot(
                data,
                tick_labels=[
                    f"{k}\n(n={len(d)})" for k, d in zip(order, data, strict=True)
                ],
                flierprops={"markersize": 2, "alpha": 0.3},
            )
            for i, d in enumerate(data, 1):
                if len(d) < JITTER_MAX:
                    ax.scatter(
                        i + rng.uniform(-0.15, 0.15, len(d)),
                        d,
                        s=6,
                        alpha=0.5,
                        color=COLOR,
                        linewidths=0,
                    )
            ax.set_xlabel(x)
            ax.set_ylabel(y + _axis_scale(ax, part[y], "y"))
        elif chart == "bar" and agg == "binned_rate":
            bins = pd.qcut(part[x], 5, labels=False, duplicates="drop")
            yb = _binary(part[y])
            g = yb.groupby(bins)
            edges = part[x].groupby(bins).agg(["min", "max"])
            labels = [
                f"{a:g}–{b:g}\n(n={n})"
                for a, b, n in zip(edges["min"], edges["max"], g.count(), strict=True)
            ]
            se = np.sqrt(g.mean() * (1 - g.mean()) / g.count())
            ax.bar(
                labels,
                g.mean().to_numpy(),
                yerr=1.96 * se.to_numpy(),
                color=COLOR,
                capsize=3,
            )
            ax.set_xlabel(x)
            ax.set_ylabel(f"share with {y} = 1")
        else:
            ys = part[y] if pd.api.types.is_numeric_dtype(part[y]) else _binary(part[y])
            lv = _levels(part, x)
            g = ys.groupby(lv)
            means, se, n = g.mean(), g.std() / np.sqrt(g.count()), g.count()
            ax.bar(
                [f"{k}\n(n={c})" for k, c in n.items()],
                means.to_numpy(),
                yerr=1.96 * se.fillna(0).to_numpy(),
                color=COLOR,
                capsize=3,
            )
            ax.set_xlabel(x)
            ax.set_ylabel(f"mean of {y}")
        ax.spines[["top", "right"]].set_visible(False)
        if chart in ("box", "bar"):
            ax.tick_params(axis="x", labelsize=7, labelrotation=0)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue(), note


def readability(png: bytes) -> dict[str, Any]:
    """Coarse automatic check: the image must not be blank."""

    img = plt.imread(io.BytesIO(png))
    ink = float((img[..., :3].mean(axis=2) < 0.9).mean())
    return {"ink_share": round(ink, 4), "ok": ink > 0.01}


def effect_text(item: dict[str, Any]) -> str:
    name = {
        "rho": "Spearman rho",
        "epsilon2": "Kruskal-Wallis epsilon-squared (share of rank variance explained by the groups)",
        "V": "Cramer's V",
    }[item["statistic"]]
    lo, hi = item["ci"]
    if lo <= item["effect"] <= hi:
        text = f"{name} = {item['effect']:.3f} (95% interval {lo:.3f} to {hi:.3f})"
    else:
        # Bootstrap epsilon-squared is biased upward with many small groups; an interval
        # that excludes its own estimate would mislead, so it is withheld (pre-rater fix).
        text = f"{name} = {item['effect']:.3f} (95% interval not shown: unreliable with many small groups)"
    if item.get("detrended"):
        text += f"; after detrending: Spearman rho = {item['detrended']['rho']:.3f}"
    return text


# --------------------------------------------------
# Practice
# --------------------------------------------------


PRACTICE = [
    {
        "dataset": "exercise",
        "file": "exercise.csv",
        "x": "Unnamed: 0",
        "y": "pulse",
        "chart": "scatter",
        "answer": {"validity": "artifact", "novelty": "", "usefulness": 1},
        "why": "x is the saved row index; it tracks pulse only because rows are sorted by kind of exercise.",
    },
    {
        "dataset": "flights",
        "file": "flights.csv",
        "x": "date",
        "y": "passengers",
        "chart": "line",
        "answer": {"validity": "real relationship", "novelty": 2, "usefulness": 3},
        "why": "A temporal trend with a yearly cycle: real. Growth in air travel is expected, so novelty 2.",
    },
    {
        "dataset": "healthexp",
        "file": "healthexp.csv",
        "x": "Spending_USD",
        "y": "Life_Expectancy",
        "chart": "scatter",
        "answer": None,
        "why": None,
    },
    {
        "dataset": "mpg",
        "file": "mpg.csv",
        "x": "cylinders",
        "y": "displacement",
        "chart": "scatter",
        "answer": {"validity": "real relationship", "novelty": 1, "usefulness": 1},
        "why": "Displacement is the cylinders' combined volume, so more cylinders means more displacement by construction: novelty 1.",
    },
]
PRACTICE_TIME = {
    "healthexp": {
        "time": "Year",
        "window": 5,
        "group": None,
        "hourly": False,
        "trend_label": "5-year trend",
    }
}


def practice_items(practice_dir: Path) -> list[tuple[dict[str, Any], bytes, str]]:
    out = []
    for p in PRACTICE:
        df = pd.read_csv(practice_dir / p["file"])
        if p["dataset"] == "flights":
            df["date"] = pd.to_datetime(
                df["year"].astype(str) + "-" + df["month"].astype(str).str[:3],
                format="%Y-%b",
            )
            TIME_ORDERED["flights"] = {
                "time": "date",
                "window": 13,
                "group": None,
                "hourly": False,
            }
        if p["dataset"] == "healthexp":
            df = df[df["Country"] == "USA"].sort_values("Year").reset_index(drop=True)
            TIME_ORDERED["healthexp"] = PRACTICE_TIME["healthexp"]
        it = {**p, "aggregation": "", "kind": "practice"}
        cols = [p["x"], p["y"]] + (
            [TIME_ORDERED[p["dataset"]]["time"]] if p["dataset"] in TIME_ORDERED else []
        )
        part = df[list(dict.fromkeys(cols))].dropna().copy()
        value, _ = effect(it, part, p["x"], p["y"])
        rng = np.random.default_rng(0)
        vals = [
            effect(
                it, part.iloc[rng.integers(0, len(part), len(part))], p["x"], p["y"]
            )[0]
            for _ in range(400)
        ]
        it.update(
            {
                "n": len(part),
                "statistic": statistic_name(it),
                "effect": value,
                "ci": list(np.percentile(vals, [2.5, 97.5])),
            }
        )
        if is_time_pair(it):
            cfg = TIME_ORDERED[p["dataset"]]
            rx, ry = detrend(part, p["x"], cfg), detrend(part, p["y"], cfg)
            ok = rx.notna() & ry.notna()
            r = float(stats.spearmanr(rx[ok], ry[ok])[0])
            it["detrended"] = {"rho": r}
            if p["answer"] is None:
                real = abs(r) >= 0.10 and np.sign(r) == np.sign(value)
                it["answer"] = (
                    {"validity": "real relationship", "novelty": 2, "usefulness": 2}
                    if real
                    else {
                        "validity": "shared trend only",
                        "novelty": "",
                        "usefulness": 1,
                    }
                )
                it["why"] = (
                    f"Both series rise over the years. After the 5-year trend is removed, rho = {r:.2f}: "
                    + (
                        "the link survives, so it is real."
                        if real
                        else "the link is gone, so it is a shared trend only."
                    )
                )
        png, note = draw(it, part, p["x"], p["y"])
        out.append((it, png, note))
    return out


# --------------------------------------------------
# Packets
# --------------------------------------------------


def _ids(n: int) -> list[str]:
    rng = np.random.default_rng(ID_SEED)
    letters = np.array(list("ABCDEFGHJKLMNPQRSTUVWXYZ"))
    out: set[str] = set()
    while len(out) < n:
        out.add("".join(rng.choice(letters, 2)) + str(int(rng.integers(10, 99))))
    return sorted(
        sorted(out), key=lambda _: rng.random()
    )  # sort first: set order varies with PYTHONHASHSEED


def _desc(dataset: str, col: str) -> str:
    return DICTIONARY.get(dataset, {}).get(col, {}).get("description", "")


def write_packet(
    out: Path,
    items: list[dict[str, Any]],
    order: list[int],
    ids: dict[str, str],
    pngs: dict[str, bytes],
    notes: dict[str, str],
    practice: list,
) -> None:
    out.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Chart rating packet",
        "",
        "## Instructions",
        "",
        RUBRIC,
        "",
        "Some items in this packet are decoys made from shuffled data. Rate every item the same way; at the end you will be asked which items you suspect are decoys.",
        "",
        "## Datasets",
        "",
    ]
    for name in ("uci_bike_sharing_day", "nyc_weather_2013", "diamonds", "cars93"):
        c = COLLECTION[name]
        lines += [
            f"### {TITLES[name]}",
            f"- One row: {c['row']}",
            f"- Period: {c['period']}",
            f"- Row order: {c['order']}",
            f"- Selection: {c['selection']}",
            f"- Recorded after an outcome: {c['after_outcome']}",
            "",
        ]
    lines += ["## Practice (reference answers given)", ""]
    for i, (it, png, note) in enumerate(practice, 1):
        (out / f"practice_{i}.png").write_bytes(png)
        a = it["answer"]
        c = COLLECTION[it["dataset"]]
        lines += (
            [
                f"### Practice {i}",
                f"Chart: practice_{i}.png",
                f"Dataset: {TITLES[it['dataset']]} ({c['row']} {c['period']})",
                f"{it['x']}: {_desc(it['dataset'], it['x'])}",
                f"{it['y']}: {_desc(it['dataset'], it['y'])}",
                f"n = {it['n']:,}. {effect_text(it)}",
            ]
            + ([note] if note else [])
            + [
                f"Reference: validity = {a['validity']}; novelty = {a['novelty'] or 'blank'}; usefulness = {a['usefulness']}. {it['why']}",
                "",
            ]
        )
    lines += ["## Items", ""]
    for k, i in enumerate(order, 1):
        it = items[i]
        cid = ids[it["key"]]
        (out / f"item_{cid}.png").write_bytes(pngs[it["key"]])
        lines += (
            [
                f"### {k}. Item {cid}",
                f"Chart: item_{cid}.png",
                f"Dataset: {TITLES[it['dataset']]}",
                f"{it['x']}: {_desc(it['dataset'], it['x'])}",
                f"{it['y']}: {_desc(it['dataset'], it['y'])}",
                f"n = {it['n']:,}. {effect_text(it)}",
            ]
            + ([notes[it["key"]]] if notes[it["key"]] else [])
            + [""]
        )
    (out / "packet.md").write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--practice", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    items = json.loads(args.items.read_text())
    frames = load_data(args.data)
    DATA_CACHE.update(frames)
    ids = dict(zip([it["key"] for it in items], _ids(len(items)), strict=True))
    pngs, notes, read = {}, {}, {}
    for it in items:
        part = frame(it, frames[it["dataset"]])
        pngs[it["key"]], notes[it["key"]] = draw(it, part, it["x"], it["y"])
        read[ids[it["key"]]] = readability(pngs[it["key"]])
    practice = practice_items(args.practice)
    for rater, seed in RATER_SEEDS.items():
        order = list(np.random.default_rng(seed).permutation(len(items)))
        write_packet(
            args.out / f"packet_{rater}", items, order, ids, pngs, notes, practice
        )
    sealed = {
        "ids": ids,
        "readability": read,
        "practice_answers": [
            {"dataset": p["dataset"], **p["answer"], "why": p["why"]}
            for p, _, _ in practice
        ],
    }
    (args.out / "sealed_ids.json").write_text(json.dumps(sealed, indent=1))
    same = all(
        hashlib.sha256(
            (args.out / "packet_raterA" / f"item_{c}.png").read_bytes()
        ).digest()
        == hashlib.sha256(
            (args.out / "packet_raterB" / f"item_{c}.png").read_bytes()
        ).digest()
        for c in ids.values()
    )
    print(
        f"{len(items)} items; charts identical across packets: {same}; unreadable: {[c for c, r in read.items() if not r['ok']]}"
    )


if __name__ == "__main__":
    main()
