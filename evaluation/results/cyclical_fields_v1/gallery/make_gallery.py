"""Render the six new top-5 charts and the charts they displaced, as PNGs,
plus a JSON index (rank today, rank with the rule, score, takeaway)."""
import json, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
import pandas as pd
from visift.api import recommend
from visift.visualization.renderer import render_candidate
from evaluation.real_world.benchmark import SUITES, DATASET_DIR

out_dir = Path(sys.argv[1]); out_dir.mkdir(parents=True, exist_ok=True)
sim = json.load(open(sys.argv[2]))
tmp = Path("/tmp/claude-0/cyc_impl/gallery_tmp")

PAIRS = [  # (suite|name, target, new chart, displaced chart)
    ("original|uci_bike_sharing_day", None, "heatmap|season|mnth|", "scatter|temp|cnt|"),
    ("original|uci_bike_sharing_day", None, "bar|mnth|temp|mean", "box|weathersit|hum|"),
    ("original|uci_bike_sharing_day", "cnt", "box|mnth|cnt|", "scatter|windspeed|cnt|"),
    ("original|uci_bank_marketing", "y", "bar|day|y|mean", "bar|contact|y|mean"),
    ("confirmation|nyc_weather_2013", None, "bar|month|temp|mean", "line|time_hour|hour|"),
    ("confirmation|nyc_weather_2013", "temp", "bar|month|temp|mean", "scatter|temp|pressure|"),
]
specs = {f"{suite}|{s.name}": s for suite, (b, _) in SUITES.items() for s in b()}

def key(r): return "|".join(str(v or "") for v in (r["chart"], r["x"], r.get("y"), r.get("aggregation")))

index = []
if True:
    shots = []
    cache = {}
    for n, (table, target, new, old) in enumerate(PAIRS, start=1):
        spec = specs[table]
        df = pd.read_csv(DATASET_DIR / spec.filename)
        if (table, target) not in cache:
            cache[(table, target)] = recommend(df, target=target, top=None)
        recs = cache[(table, target)]
        today = sim[f"{table}|{target}|base"]["order"]
        rule = sim[f"{table}|{target}|C"]["order"]
        entry = {"pair": n, "dataset": spec.name, "outcome": target, "charts": []}
        for role, k in (("new", new), ("displaced", old)):
            (rec,) = [r for r in recs if key(r.raw) == k]
            fig = render_candidate(df, rec.raw)
            fig.update_layout(width=760, height=max(460, fig.layout.height or 0))
            name = f"{n}_{role}_{k.strip('|').replace('|', '_')}.png"
            html = tmp / (name + ".html")
            fig.write_html(html, include_plotlyjs=True, full_html=True, config={"displayModeBar": False})
            shots.append({"html": str(html), "png": str((out_dir / name).resolve()), "height": int(fig.layout.height)})
            entry["charts"].append({
                "role": role, "chart": k, "file": name, "score": rec.score,
                "rank_today": today.index(k) + 1 if k in today else None,
                "rank_with_rule": rule.index(k) + 1 if k in rule else None,
                "title": rec.title, "takeaway": rec.takeaway,
            })
        index.append(entry)
        print(entry, flush=True)
json.dump(shots, open(tmp / "shots.json", "w"))
json.dump(index, open(out_dir / "index.json", "w"), indent=1, default=str)
