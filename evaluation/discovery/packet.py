"""Blinded rating packets for the discovery-labelling pilot.

Reads items.json from pilot.py and writes, per rater, a self-contained HTML
packet (charts embedded) and a plain-text packet with PNG files for a model
rater. Packets show the chart, the column descriptions, n and the effect
size; never the system, rank, score, mode, checks or replication.

Usage:
    python -m evaluation.discovery.packet --items items.json --data DIR \
        --practice DIR --out DIR
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from evaluation.discovery.dictionary import DATASET_TITLES, DICTIONARY  # noqa: E402
from evaluation.discovery.pilot import (  # noqa: E402
    _binary,
    effect,
    item_frame,
    load_data,
    statistic_name,
)

RATER_SEEDS = {"rater1": 101, "rater2": 202}
ID_SEED = 303
COLOR = "#4a6a8a"

LABELS = ("artifact", "no real relationship", "valid but trivial", "valid finding")

RUBRIC = """Label each chart with the FIRST of these that applies:

1. Artifact: the pattern comes from how the file was built or coded, not from the thing measured. Examples: a row number, a missing-value code, a column recorded after the outcome, a unit mix-up.
2. No real relationship: the chart shows no relationship a reader would act on.
3. Valid but trivial: the relationship is true by definition, by units or by physics (for example city vs highway MPG, carat vs the x dimension, minimum vs maximum price).
4. Valid finding: none of the above; the relationship is real and not implied by how the columns are defined.

Tick "unsure" if you hesitated, and give a one-line reason whenever you can. Judge from the chart, the column descriptions, n and the effect size. You are not told which system produced a chart, where it ranked, or how it was scored."""

PRACTICE = [
    {
        "dataset": "iris",
        "file": "iris.csv",
        "x": "petal_length",
        "y": "petal_width",
        "chart": "scatter",
        "aggregation": "",
        "reference": "valid finding",
        "why": "Longer petals are wider, and the three species form separate clusters; nothing in the definitions forces it.",
    },
    {
        "dataset": "exercise",
        "file": "exercise.csv",
        "x": "Unnamed: 0",
        "y": "pulse",
        "chart": "scatter",
        "aggregation": "",
        "reference": "artifact",
        "why": "The x column is the saved row index; it tracks pulse only because rows are sorted by kind of exercise.",
    },
    {
        "dataset": "mpg",
        "file": "mpg.csv",
        "x": "weight",
        "y": "mpg",
        "chart": "scatter",
        "aggregation": "",
        "reference": "valid finding",
        "why": "Heavier cars use more fuel. Physics makes it plausible but does not make it true by definition, so it is a finding, not trivial.",
    },
]


# --------------------------------------------------
# Charts
# --------------------------------------------------


def draw(item: dict[str, Any], part: pd.DataFrame, x: str, y: str) -> bytes:
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=110)
    chart, agg = item["chart"], item["aggregation"]
    if chart == "scatter":
        alpha = 0.6 if len(part) < 2000 else 0.08
        ax.scatter(part[x], part[y], s=8, alpha=alpha, color=COLOR, linewidths=0)
    elif chart == "line":
        ax.plot(pd.to_datetime(part[x]), part[y], color=COLOR, linewidth=1.4)
    elif chart == "box":
        groups = [(str(k), g[y].to_numpy(float)) for k, g in part.groupby(x, sort=True)]
        ax.boxplot(
            [g for _, g in groups],
            tick_labels=[k for k, _ in groups],
            flierprops={"markersize": 2, "alpha": 0.3},
        )
    elif chart == "bar" and agg == "binned_rate":
        bins = pd.qcut(part[x], 5, labels=False, duplicates="drop")
        rates = _binary(part[y]).groupby(bins).mean()
        edges = part[x].groupby(bins).agg(["min", "max"])
        labels = [
            f"{a:g}–{b:g}" for a, b in zip(edges["min"], edges["max"], strict=True)
        ]
        ax.bar(labels, rates.to_numpy(), color=COLOR)
        ax.set_ylabel(f"share with {y} = 1")
    else:  # bar of means
        ys = part[y] if pd.api.types.is_numeric_dtype(part[y]) else _binary(part[y])
        g = ys.groupby(part[x].astype(str))
        means, se = g.mean(), g.std() / np.sqrt(g.count())
        ax.bar(
            means.index,
            means.to_numpy(),
            yerr=1.96 * se.to_numpy(),
            color=COLOR,
            capsize=3,
        )
        ax.set_ylabel(
            f"mean of {y}"
            + ("" if pd.api.types.is_numeric_dtype(part[y]) else " (share 'yes')")
        )
    ax.set_xlabel(x)
    if not ax.get_ylabel():
        ax.set_ylabel(y)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(
        axis="x",
        labelrotation=30
        if part[x].astype(str).str.len().max() > 6 and chart in ("box", "bar")
        else 0,
    )
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


def effect_text(stat: str, value: float, ci: list[float]) -> str:
    name = {
        "rho": "Spearman ρ",
        "epsilon2": "Kruskal–Wallis ε² (share of rank variance explained by the groups)",
        "V": "Cramér's V",
    }[stat]
    return f"{name} = {value:.3f} (95% interval {ci[0]:.3f} to {ci[1]:.3f})"


# --------------------------------------------------
# Packets
# --------------------------------------------------


def _ids(n: int) -> list[str]:
    rng = np.random.default_rng(ID_SEED)
    letters = np.array(list("ABCDEFGHJKLMNPQRSTUVWXYZ"))
    out: set[str] = set()
    while len(out) < n:
        out.add("".join(rng.choice(letters, 2)) + str(int(rng.integers(10, 99))))
    return sorted(out, key=lambda _: rng.random())


def _shown(item: dict[str, Any], png: bytes) -> dict[str, Any]:
    d = DICTIONARY.get(item["dataset"], {})
    return {
        "dataset": DATASET_TITLES[item["dataset"]],
        "x": item["draw_x"],
        "y": item["draw_y"],
        "x_desc": d.get(item["draw_x"], {}).get("description", ""),
        "y_desc": d.get(item["draw_y"], {}).get("description", ""),
        "n": item["n"],
        "effect": effect_text(item["statistic"], item["effect"], item["ci"]),
        "png": png,
    }


def _card(
    i: int, cid: str, s: dict[str, Any], practice: dict[str, Any] | None = None
) -> str:
    img = base64.b64encode(s["png"]).decode()
    radios = "".join(
        f'<label><input type="radio" name="{cid}" value="{lab}"> {lab}</label> '
        for lab in LABELS
    )
    ref = ""
    if practice:
        ref = f"<details><summary>Reference label (open after choosing)</summary><p><b>{practice['reference']}</b>: {html.escape(practice['why'])}</p></details>"
    return f"""
<div class="card" id="card-{cid}">
<h3>{"Practice " if practice else ""}{i}. Item {cid}</h3>
<p class="ds">{html.escape(s["dataset"])}</p>
<img src="data:image/png;base64,{img}" alt="chart {cid}">
<p><b>{html.escape(s["x"])}</b>: {html.escape(s["x_desc"])}<br><b>{html.escape(s["y"])}</b>: {html.escape(s["y_desc"])}</p>
<p>n = {s["n"]:,}. {html.escape(s["effect"])}</p>
<div class="labels" data-id="{cid}" data-practice="{1 if practice else 0}">{radios}
<label><input type="checkbox" name="{cid}-unsure"> unsure</label><br>
<input type="text" name="{cid}-reason" placeholder="one-line reason" size="80"></div>
{ref}
</div>"""


SCRIPT = """
<script>
const KEY = "visift-discovery-" + document.body.dataset.rater;
const state = JSON.parse(localStorage.getItem(KEY) || "{}");
function save() { localStorage.setItem(KEY, JSON.stringify(state)); count(); }
function count() {
  const ids = [...document.querySelectorAll('.labels[data-practice="0"]')].map(d => d.dataset.id);
  const done = ids.filter(i => state[i] && state[i].label).length;
  document.getElementById("progress").textContent = done + " of " + ids.length + " labelled";
}
document.querySelectorAll(".labels").forEach(div => {
  const id = div.dataset.id; state[id] = state[id] || {};
  div.querySelectorAll('input[type=radio]').forEach(r => {
    if (state[id].label === r.value) r.checked = true;
    r.addEventListener("change", () => {
      if (!state[id].first_labelled_at) state[id].first_labelled_at = new Date().toISOString();
      state[id].label = r.value; state[id].last_changed_at = new Date().toISOString(); save();
    });
  });
  const u = div.querySelector('input[type=checkbox]'); u.checked = !!state[id].unsure;
  u.addEventListener("change", () => { state[id].unsure = u.checked; save(); });
  const t = div.querySelector('input[type=text]'); t.value = state[id].reason || "";
  t.addEventListener("input", () => { state[id].reason = t.value; save(); });
});
function csvCell(v) { v = (v === undefined || v === null) ? "" : String(v); return '"' + v.replace(/"/g, '""') + '"'; }
function download() {
  const rows = [["item","practice","label","unsure","reason","first_labelled_at","last_changed_at"]];
  document.querySelectorAll(".labels").forEach(div => {
    const s = state[div.dataset.id] || {};
    rows.push([div.dataset.id, div.dataset.practice, s.label, s.unsure ? 1 : 0, s.reason, s.first_labelled_at, s.last_changed_at]);
  });
  const blob = new Blob([rows.map(r => r.map(csvCell).join(",")).join("\\n")], {type: "text/csv"});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob);
  a.download = "labels_" + document.body.dataset.rater + ".csv"; a.click();
}
count();
</script>"""

STYLE = """<style>
body{font-family:system-ui,sans-serif;max-width:860px;margin:2em auto;padding:0 1em;color:#222}
.card{border:1px solid #ccc;border-radius:6px;padding:1em;margin:1.5em 0}
.card img{max-width:100%}.ds{color:#666;margin-top:-.5em}.labels label{margin-right:1em}
pre{white-space:pre-wrap;background:#f6f6f6;padding:1em;border-radius:6px}
#bar{position:sticky;top:0;background:#fff;padding:.5em 0;border-bottom:1px solid #ddd}
</style>"""


def html_packet(
    rater: str, practice: list[tuple[dict, dict]], cards: list[tuple[str, dict]]
) -> str:
    parts = [
        f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Discovery pilot, {rater}</title>{STYLE}</head>",
        f"<body data-rater='{rater}'>",
        "<div id='bar'><span id='progress'></span> &nbsp; <button onclick='download()'>Download labels (CSV)</button></div>",
        "<h1>Discovery-labelling pilot</h1>",
        "<p>Your answers are saved in this browser as you go. When you finish, press Download and send the CSV back. Note roughly how long the whole packet took.</p>",
        f"<h2>Rubric</h2><pre>{html.escape(RUBRIC)}</pre>",
        "<h2>Practice (not counted)</h2><p>Label each, then open the reference label.</p>",
    ]
    for i, (p, s) in enumerate(practice, 1):
        parts.append(_card(i, f"PR{i}", s, p))
    parts.append("<h2>Items</h2>")
    for i, (cid, s) in enumerate(cards, 1):
        parts.append(_card(i, cid, s))
    parts.append(SCRIPT + "</body></html>")
    return "\n".join(parts)


def text_packet(
    rater: str,
    practice: list[tuple[dict, dict]],
    cards: list[tuple[str, dict]],
    out: Path,
) -> None:
    out.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Discovery-labelling pilot: rating packet",
        "",
        "## Rubric",
        "",
        RUBRIC,
        "",
        "## Practice (reference labels given)",
        "",
    ]
    for i, (p, s) in enumerate(practice, 1):
        name = f"practice_{i}.png"
        (out / name).write_bytes(s["png"])
        lines += [
            f"### Practice {i}",
            f"Chart: {name}",
            f"Dataset: {s['dataset']}",
            f"{s['x']}: {s['x_desc']}",
            f"{s['y']}: {s['y_desc']}",
            f"n = {s['n']:,}. {s['effect']}",
            f"Reference label: {p['reference']}. {p['why']}",
            "",
        ]
    lines += ["## Items", ""]
    for i, (cid, s) in enumerate(cards, 1):
        name = f"item_{cid}.png"
        (out / name).write_bytes(s["png"])
        lines += [
            f"### {i}. Item {cid}",
            f"Chart: {name}",
            f"Dataset: {s['dataset']}",
            f"{s['x']}: {s['x_desc']}",
            f"{s['y']}: {s['y_desc']}",
            f"n = {s['n']:,}. {s['effect']}",
            "",
        ]
    (out / "packet.md").write_text("\n".join(lines))


def blinding_page(
    items: list[dict[str, Any]], ids: dict[str, str], pngs: dict[str, bytes]
) -> tuple[str, list[dict[str, str]]]:
    """Post-rating check for rater 1: guess which system listed each chart."""

    single = []
    for it in items:
        if it["kind"] != "pool":
            continue
        systems = {entry.split("/")[0] for entry in it["lists"]}
        if len(systems) == 1:
            single.append((it, systems.pop()))
    parts = [
        f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Blinding check</title>{STYLE}</head><body data-rater='rater1-blinding'>",
        "<div id='bar'><span id='progress'></span> &nbsp; <button onclick='download()'>Download guesses (CSV)</button></div>",
        "<h1>Blinding check (open only after you finish the packet)</h1>",
        "<p>Each chart below was listed by exactly one of the two systems. Guess which: Visift or the effect-size baseline.</p>",
    ]
    answers = []
    for it, system in single:
        cid = ids[it["key"]]
        img = base64.b64encode(pngs[it["key"]]).decode()
        parts.append(
            f"<div class='card'><h3>Item {cid}</h3><img src='data:image/png;base64,{img}'>"
            f"<div class='labels' data-id='{cid}' data-practice='0'>"
            f"<label><input type='radio' name='{cid}' value='visift'> Visift</label> "
            f"<label><input type='radio' name='{cid}' value='baseline'> baseline</label> "
            f"<label><input type='checkbox' name='{cid}-unsure'> pure guess</label><br>"
            f"<input type='text' name='{cid}-reason' placeholder='what gave it away, if anything' size='80'></div></div>"
        )
        answers.append({"item": cid, "system": system})
    parts.append(SCRIPT + "</body></html>")
    return "\n".join(parts), answers


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--practice", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    items = json.loads(args.items.read_text())
    frames = load_data(args.data)
    ids = dict(zip([it["key"] for it in items], _ids(len(items)), strict=True))

    pngs, shown = {}, {}
    for it in items:
        part, x, y = item_frame(it, frames[it["dataset"]])
        pngs[it["key"]] = draw(it, part, x, y)
        shown[it["key"]] = _shown(it, pngs[it["key"]])

    practice = []
    for p in PRACTICE:
        df = pd.read_csv(args.practice / p["file"])
        it = {**p, "kind": "practice"}
        part = df[[p["x"], p["y"]]].dropna()
        value, _ = effect(it, part, p["x"], p["y"])
        rng = np.random.default_rng(0)
        boots = [
            effect(
                it, part.iloc[rng.integers(0, len(part), len(part))], p["x"], p["y"]
            )[0]
            for _ in range(1000)
        ]
        it.update(
            {
                "draw_x": p["x"],
                "draw_y": p["y"],
                "n": len(part),
                "statistic": statistic_name(it),
                "effect": value,
                "ci": list(np.percentile(boots, [2.5, 97.5])),
            }
        )
        practice.append((p, _shown(it, draw(it, part, p["x"], p["y"]))))

    args.out.mkdir(parents=True, exist_ok=True)
    for rater, seed in RATER_SEEDS.items():
        order = np.random.default_rng(seed).permutation(len(items))
        cards = [(ids[items[i]["key"]], shown[items[i]["key"]]) for i in order]
        (args.out / f"packet_{rater}.html").write_text(
            html_packet(rater, practice, cards)
        )
        text_packet(rater, practice, cards, args.out / f"packet_{rater}_text")
    page, answers = blinding_page(items, ids, pngs)
    (args.out / "blinding_check_rater1.html").write_text(page)
    (args.out / "sealed_ids.json").write_text(
        json.dumps({"ids": ids, "blinding_answers": answers}, indent=1)
    )
    print(f"{len(items)} items, {len(answers)} blinding items; packets in {args.out}")


if __name__ == "__main__":
    main()
