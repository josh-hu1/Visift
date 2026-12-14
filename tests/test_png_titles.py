"""
A downloaded PNG names its chart, also where the card shows the title as a
heading and the figure on the page leaves it out.

The download itself runs in the browser (PNG_TITLE_SCRIPT swaps
layout.meta["export_title"] in while Plotly copies the layout); these tests
check what the script relies on. Real downloads were checked by hand from
recommendation, distribution, board and report cards.
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from visift import recommend
from visift.api import write_report
from visift.datasets import load_sample
from visift.row_usage import SEPARATOR
from visift.visualization.png_export import (
    PNG_TITLE_SCRIPT,
    PNG_WIDTH,
    png_filename,
    png_options,
)
from visift.visualization.renderer import (
    CARD_WRAP_CHARACTERS,
    chart_title,
    render_candidate,
    set_header,
)

LONG = pd.DataFrame(
    {
        "Monthly Recurring Revenue (USD)": np.r_[
            np.full(20, np.nan), np.random.default_rng(0).normal(100, 20, 280)
        ],
        "Customer Acquisition Channel": np.random.default_rng(1).choice(
            ["Organic search", "Paid social", "Referral partner"], 300
        ),
    }
)
CHART = {
    "chart": "bar",
    "x": "Customer Acquisition Channel",
    "y": "Monthly Recurring Revenue (USD)",
    "aggregation": "mean",
}


def _plain(text):
    return re.sub(r"<[^>]+>", " ", text).replace("  ", " ")


def test_card_figure_keeps_the_full_header_for_its_image():
    fig = render_candidate(LONG, CHART)
    own = chart_title(fig)
    set_header(fig, title=False, wrap=CARD_WRAP_CHARACTERS)

    shown = fig.layout.title.text
    export = fig.layout.meta["export_title"]
    assert own.split(" ")[0] not in shown  # the page shows only the row line
    # The image: the whole title, then the whole row line, nothing cut.
    words = _plain(export["text"]).split()
    assert words[: len(own.split())] == own.split()
    row_text = fig.layout.meta["row_usage"]["text"]
    assert " ".join(words[len(own.split()) :]) == " ".join(
        row_text.replace(SEPARATOR, " ").split()
    )
    # Laid out like the on-page header, so Plotly makes room for it.
    assert export["automargin"] is True and export["xref"] == "container"
    assert all(
        len(line) <= 60 for line in export["text"].split("<span")[0].split("<br>")
    )


def test_a_figure_with_its_title_needs_no_image_header():
    fig = render_candidate(LONG, CHART)
    set_header(fig, title=False)
    set_header(fig)
    assert "export_title" not in fig.layout.meta
    assert fig.layout.title.text.startswith(chart_title(fig).split(" ")[0])


def test_png_options_fix_width_and_name():
    options = png_options(png_filename("Average Spend ($) by Region"))
    assert options == {
        "format": "png",
        "filename": "average-spend-----by-region",
        "width": PNG_WIDTH,
        "scale": 2,
    }
    assert png_filename("***") == "visift-chart"


def test_script_swaps_the_header_only_for_the_download():
    script = PNG_TITLE_SCRIPT
    assert 'closest(".modebar-btn")' in script
    assert '"Download plot"' in script
    assert "meta.export_title" in script
    assert "setTimeout" in script  # puts the on-page header back
    assert "__visiftPngTitles" in script  # installed once


def test_report_downloads_name_their_charts(tmp_path):
    recs = recommend(load_sample("penguins"), target="species")
    page = write_report(recs, tmp_path / "report.html").read_text(encoding="utf-8")
    assert page.count(PNG_TITLE_SCRIPT) == 1
    configs = re.findall(r'"toImageButtonOptions": (\{[^}]*\})', page)
    assert len(configs) == len(recs) + len(recs.distributions) + len(recs.paradoxes)
    for config in map(json.loads, configs):
        assert config["width"] == PNG_WIDTH and config["filename"] != "visift-chart"
    # Every card figure leaves its title out on the page and keeps it for
    # the image.
    assert page.count('"export_title"') == len(configs)


@pytest.mark.slow
def test_app_cards_carry_image_headers():
    app = AppTest.from_file(
        str(Path(__file__).parents[1] / "web_app.py"), default_timeout=240
    )
    app.run()
    assert not app.exception
    specs = [json.loads(chart.proto.spec) for chart in app.get("plotly_chart")]
    cards = [s for s in specs if "rows used" in str(s["layout"].get("title", ""))]
    assert cards
    for spec in cards:
        export = spec["layout"]["meta"]["export_title"]["text"]
        assert spec["layout"]["meta"]["title"].split("<br>")[0][:12] in export
    configs = [json.loads(chart.proto.config) for chart in app.get("plotly_chart")]
    assert all(c["toImageButtonOptions"]["width"] == PNG_WIDTH for c in configs)
