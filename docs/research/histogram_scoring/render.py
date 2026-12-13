# ruff: noqa: E402, E731, B905
# Archived development prototype from the histogram-scoring audit (December 2026).
# Not part of Visift; kept as research history. See README.md here.
import warnings

warnings.filterwarnings("ignore")
import json
from pathlib import Path

import pandas as pd
import plotly

from evaluation.real_world.confirmation_expectations import CONFIRMATION_DATASETS
from evaluation.real_world.expectations import DATASET_DIR, REAL_WORLD_DATASETS
from evaluation.real_world.holdout_expectations import HOLDOUT_DATASETS
from visift.visualization.renderer import render_candidate

t = pd.read_csv("/tmp/claude-0/hist_audit/real_hist.csv")
frames = {
    d.name: pd.read_csv(DATASET_DIR / d.filename)
    for d in (*REAL_WORLD_DATASETS, *HOLDOUT_DATASETS, *CONFIRMATION_DATASETS)
}
js = Path(plotly.__file__).parent / "package_data" / "plotly.min.js"
figs = []
for i, r in t.reset_index(drop=True).iterrows():
    fig = render_candidate(frames[r.dataset], {"chart": "histogram", "x": r.col})
    fig.update_layout(
        title=f"#{i} {r.dataset} / {r.col}",
        width=430,
        height=260,
        margin=dict(l=40, r=10, t=36, b=30),
        showlegend=False,
        title_font_size=12,
    )
    figs.append(json.loads(fig.to_json()))
per = 20
for s in range(0, len(figs), per):
    chunk = figs[s : s + per]
    html = (
        "<html><head><script>"
        + js.read_text()
        + "</script><style>body{margin:0;display:grid;grid-template-columns:repeat(4,430px);gap:4px;background:#fff}</style></head><body>"
    )
    html += "".join(f"<div id=f{k}></div>" for k in range(len(chunk)))
    html += (
        "<script>"
        + "".join(
            f"Plotly.newPlot('f{k}',{json.dumps(f['data'])},{json.dumps(f['layout'])},{{staticPlot:true}});"
            for k, f in enumerate(chunk)
        )
        + "</script></body></html>"
    )
    Path(f"/tmp/claude-0/hist_audit/sheets/sheet{s // per}.html").write_text(html)
print(len(figs), "figures")
