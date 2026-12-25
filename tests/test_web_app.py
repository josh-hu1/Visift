"""Streamlit app behavior (headless AppTest): sample gallery and outcome picker."""

import copy
import datetime as dt
import decimal
import gc
import gzip
import io
import json
import threading
import tracemalloc
import uuid
import weakref
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

# The app needs the [app] extra (streamlit); skip cleanly without it.
AppTest = pytest.importorskip("streamlit.testing.v1").AppTest

import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

import web_app  # noqa: E402
from visift.io import load_table  # noqa: E402
from visift.pipeline import analyze  # noqa: E402
from visift.profiler import profile_dataset  # noqa: E402
from visift.session_file import loads_session, pin_key  # noqa: E402

APP = str(Path(__file__).resolve().parent.parent / "web_app.py")

pytestmark = pytest.mark.slow


def _run(app=None):
    # Not "app or ...": an AppTest that hasn't run yet has no elements and is
    # falsy, which would silently drop a prepared app.
    if app is None:
        app = AppTest.from_file(APP, default_timeout=240)
    _send_edits(app)
    app.run()
    assert not app.exception, [e.value for e in app.exception]
    return app


def _edit_table(app, rows):
    """Edit the upload preview's table of columns: {row: {column: value}}."""

    key = f"draft_columns::{app.session_state[web_app.DRAFT_KEY]['widgets']}"
    edits = {"edited_rows": rows, "added_rows": [], "deleted_rows": []}
    app.table_edits = (key, edits)
    return _run(app)


def _send_edits(app):
    """
    A browser sends a table's edits with every run. AppTest does so only in newer
    versions of Streamlit; in 1.65 (the last for Python 3.10) they are gone after
    one run.
    """

    if web_app.DRAFT_KEY in app.session_state and hasattr(app, "table_edits"):
        key, edits = app.table_edits
        if key.endswith(app.session_state[web_app.DRAFT_KEY]["widgets"]):
            app.session_state[key] = edits


def _selectbox(app, label):
    return next(s for s in app.selectbox if s.label == label)


def test_every_sample_file_exists_and_has_its_outcome():
    for label, (path, outcome, hook, credit) in web_app.SAMPLES.items():
        df = pd.read_csv(web_app.APP_DIR / path)
        assert len(df) > 100, label
        assert hook and credit, label
        if outcome is not None:
            assert outcome in df.columns, label


def test_default_is_penguins_with_species_preselected():
    app = _run()
    assert _selectbox(app, "Choose a dataset").value == "Palmer Penguins"
    assert _selectbox(app, "Focus on an outcome (optional)").value == "species"
    headers = [s.value for s in app.subheader]
    assert "Worth a closer look" in headers
    assert "Drivers of Species" in headers


@pytest.mark.parametrize(
    ("sample", "outcome"),
    [
        ("Titanic", "survived"),
        ("Bike Sharing (daily)", "cnt"),
        ("Synthetic sales", None),
    ],
)
def test_switching_samples_resets_the_outcome(sample, outcome):
    app = _run()
    _selectbox(app, "Choose a dataset").set_value(sample)
    app = _run(app)
    assert _selectbox(app, "Focus on an outcome (optional)").value == outcome
    assert any(sample in c.value for c in app.caption)


def test_outcome_can_be_cleared():
    app = _run()
    # The first option is "None" (no outcome).
    _selectbox(app, "Focus on an outcome (optional)").select_index(0)
    app = _run(app)
    headers = [s.value for s in app.subheader]
    assert "Recommended Visualizations" in headers
    assert not any(h.startswith("Drivers of") for h in headers)


def test_upload_option_keeps_the_current_analysis_until_a_file_is_analyzed():
    app = _run()
    before = _headings(app)
    _selectbox(app, "Choose a dataset").set_value(web_app.UPLOAD_OPTION)
    app = _run(app)
    assert any("Upload a CSV or Excel file to begin." in i.value for i in app.info)
    assert any("still shown: Palmer Penguins" in c.value for c in app.caption)
    assert _headings(app) == before


# --------------------------------------------------
# My board (pinned charts)
# --------------------------------------------------


def _pin_buttons(app):
    return [
        b
        for b in app.button
        if (b.key or "").startswith(("pin::card::", "pin::paradox::"))
    ]


def _board(app):
    return app.session_state["board"]["pins"] if "board" in app.session_state else []


def _click(app, button):
    button.click()
    return _run(app)


def test_pin_and_unpin():
    app = _run()
    first = _pin_buttons(app)[0]
    key = first.key
    app = _click(app, first)
    assert len(_board(app)) == 1
    assert any("1 of 4 pins" in c.value for c in app.caption)
    assert app.button(key=key).label == "Unpin from board"

    app = _click(app, app.button(key=key))
    assert _board(app) == []


def test_at_most_four_pins():
    app = _run()
    for _ in range(5):
        unpinned = [b for b in _pin_buttons(app) if b.label.startswith("📌")]
        app = _click(app, unpinned[0])
    assert len(_board(app)) == 4
    assert any("up to 4 charts" in t.value for t in app.toast)


def test_pins_survive_an_outcome_change():
    app = _run()
    app = _click(app, _pin_buttons(app)[0])
    pinned = [p["chart"].get("x") for p in _board(app)]
    app.selectbox(key="target::Palmer Penguins").select_index(0)
    app = _run(app)
    assert [p["chart"].get("x") for p in _board(app)] == pinned


def test_pins_reset_on_dataset_switch():
    app = _run()
    app = _click(app, _pin_buttons(app)[0])
    assert len(_board(app)) == 1
    _selectbox(app, "Choose a dataset").set_value("Titanic")
    app = _run(app)
    assert _board(app) == []
    assert any("Nothing pinned yet" in i.value for i in app.info)


def test_board_empty_state():
    app = _run()
    assert any("Nothing pinned yet" in i.value for i in app.info)


def test_tab_labels_do_not_change_when_pinning():
    # A changed tab label makes Streamlit rebuild the tabs and jump back to
    # the first one, so unpinning on the board would leave the board.
    app = _run()
    before = [tab.label for tab in app.tabs]
    app = _click(app, _pin_buttons(app)[0])
    assert [tab.label for tab in app.tabs] == before
    assert "My board" in before


# --------------------------------------------------
# Feedback thumbs
# --------------------------------------------------


def test_thumbs_vote_writes_one_row(tmp_path, monkeypatch):
    from visift.feedback import SQLiteFeedbackStore

    database = tmp_path / "votes.sqlite"
    monkeypatch.setenv("VISIFT_FEEDBACK_DB", str(database))

    app = _run()
    thumbs = [w for w in app.get("feedback")]
    assert thumbs, "every recommendation card has thumbs"
    thumbs[0].set_value(1)
    app = _run(app)

    (event,) = SQLiteFeedbackStore(database).events()
    assert event["vote"] == 1 and event["dataset"] == "Palmer Penguins"
    assert event["target"] == "species" and event["rank"] == 1
    assert any("Thanks, this helps" in c.value for c in app.caption)


def test_feedback_off_shows_no_thumbs(monkeypatch):
    # Disabled mode hides the thumbs entirely (rather than showing inert ones).
    monkeypatch.setenv("VISIFT_FEEDBACK", "off")
    app = _run()
    assert len(app.get("feedback")) == 0


def test_paradox_card_shows_its_title_once():
    import json

    app = _run()
    heading = "### Bill Length (mm) vs Bill Depth (mm) by Species"
    assert any(m.value == heading for m in app.markdown)
    specs = [json.loads(chart.proto.spec) for chart in app.get("plotly_chart")]
    titles = [str(s["layout"].get("title", {}).get("text", "")) for s in specs]
    assert not any(heading[4:] in t for t in titles), "figure repeats the heading"
    # The paradox scatter is still drawn (one trace per species), just untitled.
    assert any(
        s["layout"].get("legend", {}).get("title", {}).get("text") == "Species"
        and s["data"][0]["type"] == "scatter"
        for s in specs
    )
    # Recommendation cards name the chart in their heading (which wraps on a
    # phone); every figure's own header is just its row line.
    assert any(m.value.startswith("### #1 — Average ") for m in app.markdown)
    assert not any("Average Bill Length (mm)" in t for t in titles)
    assert all("rows used" in t for t in titles if t)


def test_dataset_tab_shows_the_correlation_overview():
    import json

    app = _run()
    assert any(m.value == "### Correlation overview" for m in app.markdown)
    specs = [json.loads(chart.proto.spec) for chart in app.get("plotly_chart")]
    assert any(s["data"][0]["type"] == "heatmap" for s in specs)


def test_type_override_form_reruns_with_the_new_type():
    app = _run()
    form_column = next(s for s in app.selectbox if s.label == "Column")
    form_type = next(s for s in app.selectbox if s.label == "Treat as")
    form_column.set_value("year")
    form_type.set_value("categorical")
    next(b for b in app.button if b.label == "Apply").click()
    app.run()
    assert not app.exception
    table = next(
        d.value
        for d in app.dataframe
        if "Semantic Type" in getattr(d.value, "columns", [])
    )
    year = table[table["Column"] == "year"]["Semantic Type"].iloc[0]
    assert year.startswith("Categorical (set by you; inferred Temporal")
    assert app.session_state["type_overrides"]["Palmer Penguins"] == {
        "year": "categorical"
    }

    next(b for b in app.button if b.label == "Reset column types").click()
    app.run()
    assert app.session_state["type_overrides"]["Palmer Penguins"] == {}


def _run_with_link(**params):
    app = AppTest.from_file(APP, default_timeout=240)
    for key, value in params.items():
        app.query_params[key] = value
    return _run(app)


def _link(app):
    """The app's query parameters. AppTest in Streamlit 1.57 has each in a list."""
    return {
        key: value[0] if isinstance(value, list) and len(value) == 1 else value
        for key, value in dict(app.query_params).items()
    }


def test_link_opens_a_sample_with_its_outcome():
    app = _run_with_link(dataset="titanic", target="survived")
    assert _selectbox(app, "Choose a dataset").value == "Titanic"
    assert _selectbox(app, "Focus on an outcome (optional)").value == "survived"
    assert _link(app) == {"dataset": "titanic", "target": "survived"}


def test_link_can_ask_for_no_outcome_and_ignores_unknown_values():
    app = _run_with_link(dataset="penguins", target="none")
    assert _selectbox(app, "Focus on an outcome (optional)").value is None

    app = _run_with_link(dataset="nope", target="x")
    assert _selectbox(app, "Choose a dataset").value == "Palmer Penguins"
    assert _selectbox(app, "Focus on an outcome (optional)").value == "species"

    app = _run_with_link(dataset="bike", target="not_a_column")
    assert _selectbox(app, "Focus on an outcome (optional)").value is None


def test_url_follows_the_users_choices():
    app = _run()
    assert _link(app) == {"dataset": "penguins", "target": "species"}
    _selectbox(app, "Choose a dataset").set_value("Bike Sharing (daily)")
    app.run()
    assert _link(app) == {"dataset": "bike", "target": "cnt"}
    # The link is read once: a later choice is not overridden by it.
    app = _run_with_link(dataset="titanic")
    _selectbox(app, "Choose a dataset").set_value("Palmer Penguins")
    app.run()
    assert _selectbox(app, "Choose a dataset").value == "Palmer Penguins"


def test_sidebar_shows_key_findings():
    app = _run()
    captions = [c.value for c in app.sidebar.caption]
    assert any(c.startswith("• The strongest drivers of Species") for c in captions)


def _controls_script():
    import streamlit as st

    import web_app

    count = st.session_state["count"]
    recommendations = [{"chart": "bar", "score": 50.0}] * count
    st.session_state["controls"] = web_app.recommendation_controls(recommendations)


@pytest.mark.parametrize(("count", "expected"), [(0, 0), (1, 1), (2, 2), (30, 5)])
def test_recommendation_count_control(count, expected):
    # One recommendation used to crash the app: a slider from 1 to 1.
    app = AppTest.from_function(_controls_script, default_timeout=60)
    app.session_state["count"] = count
    _run(app)

    assert app.session_state["controls"][2] == expected


@pytest.mark.parametrize(
    ("recommendations", "types", "expected"),
    [
        ([], ["bar"], "There are no charts to rank here."),
        (
            [{"chart": "box", "score": 40.0}],
            ["bar"],
            "None of these charts are of the selected chart types. "
            "Add chart types in the sidebar to see them.",
        ),
        (
            [{"chart": "bar", "score": 28.35}, {"chart": "box", "score": 34.96}],
            ["bar", "box"],
            "No chart here scores 35 or more: the strongest scores 34.9. Lower "
            "**Minimum score** in the sidebar to see weaker patterns.",
        ),
    ],
)
def test_empty_list_says_why(recommendations, types, expected):
    # 13 of 56 odd tables uploaded overnight had only charts below the default
    # minimum score; the list just said "No recommendations match".
    assert web_app.empty_list_message(recommendations, types, 35) == expected


def test_alternative_views_name_their_columns_and_skip_grouped_views():
    candidate = {
        "chart": "histogram",
        "x": "carat",
        "score": 64.0,
        "alternative_charts": [
            {
                "chart": "histogram",
                "chart_name": "Histogram",
                "title": "y distribution",
                "score": 67.31,
                "x": "y",
            },
            {"chart": "scatter", "chart_name": "Scatterplot", "title": "grouped"},
        ],
    }

    assert web_app.alternative_views(candidate) == [
        ("Histogram: y distribution (67.3/100)", {"chart": "histogram", "x": "y"})
    ]


def _twins():
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(0)
    size = rng.gamma(2.0, 1.0, 400) + 0.1
    return pd.DataFrame(
        {
            "size": size,
            "width": 2 * size + rng.normal(0, 0.01, 400),
            "noise": rng.normal(size=400),
        }
    )


def _folded_twin_script():
    import web_app
    from tests.test_web_app import _twins
    from visift.pipeline import analyze

    df = _twins()
    recommendation = next(
        r
        for r in analyze(df)["recommendations"]
        if r["chart"] == "scatter" and {r["x"], r["y"]} == {"size", "noise"}
    )
    web_app.display_recommendation(df, recommendation, 1)


def test_folded_twin_chart_can_be_shown_on_demand():
    app = AppTest.from_function(_folded_twin_script, default_timeout=120)
    _run(app)
    charts = len(app.get("plotly_chart"))

    (picker,) = [s for s in app.selectbox if s.label == "Show an alternative view"]
    assert picker.value is None
    assert any("width" in option for option in picker.options[1:])

    picker.set_value(0)
    _run(app)

    assert len(app.get("plotly_chart")) == charts + 1


def test_every_column_keeps_its_own_distribution():
    from visift.pipeline import analyze

    distributions = analyze(_twins())["distributions"]
    assert [d["x"] for d in distributions] == ["size", "width", "noise"]


def test_bars_with_the_same_title_are_told_apart():
    def bar(aggregation, score):
        return {
            "chart": "bar",
            "chart_name": "Bar chart",
            "title": "y by age",
            "score": score,
            "x": "age",
            "y": "y",
            "aggregation": aggregation,
        }

    candidate = {"alternative_charts": [bar("mean", 40.0), bar("binned_rate", 42.7)]}
    labels = [label for label, _ in web_app.alternative_views(candidate)]

    assert labels == [
        "Bar chart: y by age, mean (40.0/100)",
        "Bar chart: y by age, binned rate (42.7/100)",
    ]


def _distribution_pins(app):
    return [b for b in app.button if (b.key or "").startswith("pin::distribution::")]


def test_distributions_follow_relationships_six_first_then_all():
    app = _run()
    headers = [s.value for s in app.subheader]
    assert headers.index("Distributions") > headers.index("Other Recommendations")
    assert len(_distribution_pins(app)) == 6  # Penguins has 7 columns to show

    (show_all,) = [b for b in app.button if b.label.startswith("Show all")]
    assert show_all.label == "Show all 7 distributions"
    show_all.click()
    app = _run(app)
    assert len(_distribution_pins(app)) == 7
    assert not [b for b in app.button if b.label.startswith("Show all")]

    # Distribution cards carry no score.
    titles = [m.value for m in app.markdown if m.value.startswith("**")]
    assert not [t for t in titles if "istribution" in t and "score" in t]


def test_distributions_without_an_outcome_and_on_every_sample():
    app = _run()
    _selectbox(app, "Focus on an outcome (optional)").select_index(0)
    app = _run(app)
    headers = [s.value for s in app.subheader]
    assert headers.index("Distributions") > headers.index("Recommended Visualizations")
    for sample in ("Titanic", "Bike Sharing (daily)", "Synthetic sales"):
        _selectbox(app, "Choose a dataset").set_value(sample)
        app = _run(app)
        assert "Distributions" in [s.value for s in app.subheader]
        assert 1 <= len(_distribution_pins(app)) <= 6


# --------------------------------------------------
# Save analysis / Reopen a saved analysis
# --------------------------------------------------


def _reopen_script():
    import importlib
    from unittest import mock

    import streamlit as st

    import web_app

    # Register the app's components with this test runtime (Streamlit 1.65
    # keeps them per runtime, and web_app was first imported outside it).
    web_app = importlib.reload(web_app)

    class _Upload:
        file_id = st.session_state.get("_file_id", "saved-1")
        name = st.session_state.get("_file_name", "saved.visift")

        def getvalue(self):
            reads = st.session_state.setdefault("_reads", [])
            reads.append(self.name)
            return st.session_state["_file"]

    download_button = st.download_button

    def download(label, data=None, **kwargs):
        # The file a click on Save analysis would download.
        if label == "Save analysis" and st.session_state.get("_keep_saved_file"):
            st.session_state["_saved_file"] = data() if callable(data) else data
        return download_button(label, data, **kwargs)

    upload = None if st.session_state.get("_file") is None else _Upload()
    eager = st.session_state.get("_eager_save_bytes", web_app.EAGER_SAVE_BYTES)
    with (
        mock.patch.object(st, "file_uploader", return_value=upload),
        mock.patch.object(st, "download_button", download),
        mock.patch.object(web_app, "EAGER_SAVE_BYTES", eager),
    ):
        web_app.main()


def _reopen(data):
    app = AppTest.from_function(_reopen_script, default_timeout=240)
    app.session_state["_file"] = data
    app = _run(app)
    _selectbox(app, "Choose a dataset").set_value(web_app.REOPEN_OPTION)
    return _run(app)


def _headings(app):
    return [m.value for m in app.markdown if m.value.startswith("### #")]


def _saved_titanic_session():
    """Explore Titanic like a user, then build the file Save analysis would."""

    app = _run_with_link(dataset="titanic", target="survived")
    next(s for s in app.slider if s.label == "Minimum score").set_value(20)
    types = next(m for m in app.multiselect if m.label == "Chart types")
    types.set_value([chart for chart in types.value if chart != "box"])
    app = _run(app)

    next(s for s in app.selectbox if s.label == "Column").set_value("pclass")
    next(s for s in app.selectbox if s.label == "Treat as").set_value("categorical")
    next(b for b in app.button if b.label == "Apply").click()
    app = _run(app)

    app = _click(app, _pin_buttons(app)[0])
    distribution_pins = [
        b for b in app.button if (b.key or "").startswith("pin::distribution::")
    ]
    app = _click(app, distribution_pins[-1])

    filters = {
        "chart_types": next(
            m for m in app.multiselect if m.label == "Chart types"
        ).value,
        "minimum_score": next(
            s for s in app.slider if s.label == "Minimum score"
        ).value,
        "max_recommendations": next(
            s for s in app.slider if s.label == "Maximum recommendations"
        ).value,
        "show_all_distributions": True,
    }
    df = pd.read_csv(Path(APP).parent / web_app.SAMPLES["Titanic"][0])
    data = web_app.saved_analysis_bytes(
        df,
        app.session_state["loaded_source"],
        notices=[],
        target="survived",
        overrides=app.session_state["type_overrides"]["Titanic"],
        filters=filters,
        pins=_board(app),
    )
    return app, filters, data


def test_saved_analysis_reopens_with_its_settings_and_board():
    before, filters, data = _saved_titanic_session()
    assert len(_board(before)) == 2

    app = _reopen(data)
    name = "Titanic" + web_app.SAVED_SUFFIX

    assert any("Reopened **Titanic**" in s.value for s in app.success)
    assert not app.warning
    assert _selectbox(app, "Focus on an outcome (optional)").value == "survived"
    assert (
        next(m for m in app.multiselect if m.label == "Chart types").value
        == (filters["chart_types"])
    )
    assert next(s for s in app.slider if s.label == "Minimum score").value == 20
    assert app.session_state["type_overrides"][name] == {"pclass": "categorical"}
    assert app.session_state[web_app.show_all_key(name)] is True

    # Same charts in the same order, recomputed rather than read from the file.
    assert [web_app.chart_key(p["chart"]) for p in _board(app)] == [
        web_app.chart_key(p["chart"]) for p in _board(before)
    ]
    assert [p["chart"].get("score") for p in _board(app)] == [
        p["chart"].get("score") for p in _board(before)
    ]
    assert _headings(app) == _headings(before)
    assert "dataset" not in app.query_params


def test_reopen_lists_what_could_not_be_restored():
    _, _, data = _saved_titanic_session()
    document = json.loads(gzip.decompress(data))
    document["saved_with"]["visift"] = "0.0.1"
    document["settings"]["target"] = "nope"
    document["settings"]["type_overrides"]["ghost"] = "categorical"
    document["settings"]["filters"]["chart_types"].append("pie")
    document["settings"]["filters"]["chart_types"].append("bar")
    document["settings"]["filters"]["max_recommendations"] = 99
    document["settings"]["filters"]["palette"] = "dark"
    document["notes"] = "from a newer Visift"
    document["pins"].append(dict(document["pins"][0]))
    document["pins"].append(
        {
            "kind": "recommendation",
            "chart": "scatter",
            "x": "ghost",
            "y": "age",
            "aggregation": None,
            "group": None,
            "title": "Ghost vs Age",
        }
    )

    app = _reopen(gzip.compress(json.dumps(document).encode()))
    warning = " ".join(w.value for w in app.warning)

    assert "saved 2026" not in warning
    assert any("This is Visift" in s.value for s in app.success)
    assert any("2 of 4 pinned charts" in s.value for s in app.success)
    first_pin = document["pins"][0]["title"]
    for expected in (
        "“ghost” wasn't applied: the column isn't in the data",
        "Outcome “nope” can't be selected",
        "pie isn't among this analysis's recommendations",
        "Maximum recommendations was 99",
        "Pinned chart “Ghost vs Age” isn't generated",
        f"Pinned chart “{first_pin}” is in the file more than once",
        "so they were ignored: notes, settings.filters.palette.",
    ):
        assert expected in warning
    assert len(_board(app)) == 2
    assert (
        next(m for m in app.multiselect if m.label == "Chart types").value.count("bar")
        == 1
    )


def test_code_from_a_reopened_analysis_reads_the_saved_file(tmp_path, monkeypatch):
    before, _, data = _saved_titanic_session()
    app = _reopen(data)
    reopened = [c.value for c in app.code if "fig.show()" in c.value]
    original = [c.value for c in before.code if "fig.show()" in c.value]

    assert reopened and len(reopened) == len(original)
    assert not any(web_app.SAVED_SUFFIX in code for code in reopened)
    assert all("pd.read_csv" not in code for code in reopened)
    assert "with open('saved.visift', \"rb\") as file:" in reopened[0]
    assert "random sample" not in reopened[0]

    # Run against the saved file, the snippet draws what the original does.
    (tmp_path / "saved.visift").write_bytes(data)
    csv = Path(APP).parent / web_app.SAMPLES["Titanic"][0]
    (tmp_path / csv.name).write_bytes(csv.read_bytes())
    monkeypatch.chdir(tmp_path)
    figures = []
    for code in (reopened[0], original[0]):
        namespace: dict = {}
        exec(compile(code, "<snippet>", "exec"), namespace)  # noqa: S102
        # As JSON: Plotly 5 keeps NumPy arrays in to_plotly_json(), and == on
        # those isn't one answer.
        figures.append(namespace["fig"].to_json())
    assert figures[0] == figures[1]


def test_code_from_a_reopened_sample_says_how_it_differs_from_the_original():
    df = pd.DataFrame({"x": range(3), "y": range(3)})
    restore = {
        "file_name": "sales.visift",
        "saved": {
            "source": {
                "name": "sales.csv",
                "rows_in_file": 250_000,
                "columns_in_file": 9,
            },
            "notices": ["Read “$1,200” as numbers in 1 column (price)."],
        },
    }
    lines = "\n".join(web_app.reopened_data_lines(restore, df))

    assert "(3 rows × 2 columns)" in lines
    assert "random sample of 3 of the 250,000 rows in 'sales.csv'" in lines
    assert "2 of the 9 columns in 'sales.csv'" in lines
    assert "cleaned values in 'sales.csv'" in lines
    assert "open('sales.visift', \"rb\")" in lines


def test_save_wording_discloses_sampling_and_chosen_columns():
    df = pd.DataFrame({"x": range(3), "y": range(3)})
    whole = {"name": "a.csv", "kind": "upload", "rows_in_file": 3, "columns_in_file": 2}
    assert "random sample" not in web_app.save_wording(df, whole)
    assert "(3 rows × 2 columns)" in web_app.save_wording(df, whole)
    assert "Anyone you share it with can read that data" in web_app.save_wording(
        df, whole
    )

    sampled = {**whole, "rows_in_file": 250_000, "columns_in_file": 60}
    wording = web_app.save_wording(df, sampled)
    assert "3 of the 250,000 rows in your file, not your original upload" in wording
    assert "Only the 2 columns you chose are included" in wording


def test_upload_and_save_say_how_long_data_stays_on_the_server():
    app = AppTest.from_function(_reopen_script, default_timeout=240)
    app.session_state["_file"] = None
    app = _run(app)

    def notes(app):
        return [c.value for c in app.caption if web_app.RETENTION in c.value]

    assert not notes(app)  # a sample: nothing was uploaded

    for option in (web_app.UPLOAD_OPTION, web_app.REOPEN_OPTION):
        _selectbox(app, "Choose a dataset").set_value(option)
        app = _run(app)
        (note,) = notes(app)
        assert "on the server running Visift, not in your browser" in note
        assert "isn't removed at once" in note
        assert "can stay until the server restarts" in note

    source = {"name": "a", "kind": "upload", "rows_in_file": 3, "columns_in_file": 1}
    df = pd.DataFrame({"x": range(3)})
    wording = web_app.save_wording(df, source)
    assert "Saving doesn't remove your data from the server" in wording
    assert web_app.RETENTION in wording
    assert web_app.RETENTION not in web_app.save_wording(
        df, {**source, "kind": "sample"}
    )


def test_pins_are_saved_by_chart_identity():
    chart = {
        "chart": "bar",
        "x": "sex",
        "y": "survived",
        "aggregation": "mean",
        "score": 73.4,
    }
    assert pin_key(chart) == web_app.chart_key(chart)


def _prepare_script():
    import importlib
    from unittest import mock

    import streamlit as st

    import web_app
    from visift import session_file

    web_app = importlib.reload(web_app)  # see _reopen_script
    limit = st.session_state.get("_max_file_bytes", session_file.MAX_FILE_BYTES)
    with (
        mock.patch.object(web_app, "EAGER_SAVE_BYTES", 0),
        mock.patch.object(session_file, "MAX_FILE_BYTES", limit),
    ):
        web_app.main()


def _prepare(max_file_bytes=None):
    app = AppTest.from_function(_prepare_script, default_timeout=240)
    if max_file_bytes is not None:
        app.session_state["_max_file_bytes"] = max_file_bytes
    app = _run(app)
    prepare = next(b for b in app.button if b.label == "Prepare saved analysis")
    return _click(app, prepare)


def test_large_tables_build_the_file_before_offering_it():
    app = _prepare()
    _, prepared = app.session_state[web_app.PREPARED_SAVE_KEY]

    assert isinstance(prepared, bytes)
    assert loads_session(prepared)["source"]["name"] == "Palmer Penguins"
    assert not any("can't be saved" in c.value for c in app.caption)


def _save_buttons(app):
    return [e for e in app.get("download_button") if e.proto.label == "Save analysis"]


def test_a_prepared_file_is_never_offered_after_the_analysis_changes():
    app = _prepare()
    assert len(_save_buttons(app)) == 1

    # A setting changed after preparing: prepare again before downloading.
    next(s for s in app.slider if s.label == "Minimum score").set_value(50)
    app = _run(app)
    assert not _save_buttons(app)
    assert any(b.label == "Prepare saved analysis" for b in app.button)


def _titanic_file(df):
    source = {
        "name": "Titanic",
        "kind": "sample",
        "rows_in_file": len(df),
        "columns_in_file": df.shape[1],
    }
    filters = {
        "chart_types": ["bar", "histogram"],
        "minimum_score": 0,
        "max_recommendations": 10,
        "show_all_distributions": False,
    }
    return web_app.saved_analysis_bytes(
        df, source, [], "survived", {}, filters, pins=[]
    )


def test_a_prepared_file_is_never_offered_for_other_data():
    df = pd.read_csv(Path(APP).parent / web_app.SAMPLES["Titanic"][0])
    edited = df.copy()
    edited.loc[0, "age"] = 99.0

    app = AppTest.from_function(_reopen_script, default_timeout=240)
    app.session_state["_file"] = _titanic_file(df)
    app.session_state["_eager_save_bytes"] = 0
    app = _run(app)
    _selectbox(app, "Choose a dataset").set_value(web_app.REOPEN_OPTION)
    app = _run(app)
    prepare = next(b for b in app.button if b.label == "Prepare saved analysis")
    app = _click(app, prepare)
    assert len(_save_buttons(app)) == 1

    # Another file with the same name, size and settings but different data.
    app.session_state["_file"] = _titanic_file(edited)
    app.session_state["_file_id"] = "saved-2"
    app = _run(app)
    assert not _save_buttons(app)


def test_a_file_too_large_to_reopen_is_explained_instead_of_downloaded():
    app = _prepare(max_file_bytes=100)

    assert any(
        "can't be saved: The saved file would be larger" in c.value for c in app.caption
    )


# --------------------------------------------------
# Uploads
# --------------------------------------------------


TITANIC_CSV = Path(APP).parent / web_app.SAMPLES["Titanic"][0]


def _parquet_with(values):
    """A Parquet file of two ordinary columns and “extra”, which holds values."""

    rows = range(len(values))
    buffer = io.BytesIO()
    pq.write_table(
        pa.table({"team": ["ab"[i % 2] for i in rows], "x": rows, "extra": values}),
        buffer,
    )
    return buffer.getvalue()


# Issue 103: these used to end in an error trace.
NESTED = {
    "list": pa.array([[i, i + 1] for i in range(60)]),
    "struct": pa.array([{"a": i, "b": str(i)} for i in range(60)]),
    "map": pa.array([[("k", i)] for i in range(60)], pa.map_(pa.string(), pa.int64())),
    "binary": pa.array([bytes([200 + i % 5]) for i in range(60)]),
}
REFUSED = [
    pytest.param(b"a,b\n1,2\n1,2,3,4\n", "ragged.csv", "same number", id="ragged"),
    pytest.param(b"a,b\n", "header.csv", "no data rows", id="no rows"),
    pytest.param(b"PK\x03\x04 nope", "book.xlsx", "could not be opened", id="xlsx"),
    pytest.param("a,b\n1,2".encode("utf-16")[:-1], "x.csv", "cut off", id="utf-16"),
    pytest.param(
        b'[{"a": 1, "b": "x"}, {"a": 2, "b": "\\ud83d"}]',
        "x.json",
        "“b” in record 2 has half of a character",
        id="half of an emoji",
    ),
    *(
        pytest.param(_parquet_with(values), "x.parquet", f"“extra” ({kind})", id=kind)
        for kind, values in NESTED.items()
    ),
]


def _put_file(app, data, name="people.csv", file_id=None):
    app.session_state["_file"] = data
    app.session_state["_file_name"] = name
    app.session_state["_file_id"] = file_id or f"id-{hash((data, name))}"
    return _run(app)


def _upload_app(data, name="people.csv"):
    """A new session with data uploaded and analyzed as it is."""

    app = AppTest.from_function(_reopen_script, default_timeout=240)
    app.session_state["_file"] = data
    app.session_state["_file_name"] = name
    app = _run(app)
    _selectbox(app, "Choose a dataset").set_value(web_app.UPLOAD_OPTION)
    return _analyze(_run(app))


def _button(app, label):
    return next((b for b in app.button if b.label == label), None)


def _analyze(app):
    """Click Analyze in the upload preview."""

    return _click(app, _button(app, "Analyze"))


def _filter(app, label):
    return next(w for w in [*app.multiselect, *app.slider] if w.label == label)


def _customize(app, outcome, minimum_score, column):
    """Set an outcome, filters and a column type, and pin a chart."""

    _selectbox(app, "Focus on an outcome (optional)").set_value(outcome)
    app = _run(app)
    _selectbox(app, "Column").set_value(column)
    _selectbox(app, "Treat as").set_value("categorical")
    app = _click(app, next(b for b in app.button if b.label == "Apply"))
    _filter(app, "Minimum score").set_value(minimum_score)
    _filter(app, "Maximum recommendations").set_value(3)
    types = _filter(app, "Chart types")
    types.set_value([chart for chart in types.value if chart != "box"])
    app = _click(_run(app), _pin_buttons(app)[0])
    assert _board(app)
    return app


def _on_screen(app):
    """What a user sees and has set: results, outcome, filters, types and pins."""

    dataset = app.session_state["export_csv_name"]
    return {
        "headings": _headings(app),
        "summary": [c.value for c in app.caption if "chart candidates" in c.value],
        "takeaways": [i.value for i in app.main.info],
        "outcome": _selectbox(app, "Focus on an outcome (optional)").value,
        "filters": [
            _filter(app, label).value
            for label in ("Chart types", "Minimum score", "Maximum recommendations")
        ],
        "types": {
            name: dict(types)
            for name, types in app.session_state["type_overrides"].items()
            if types
        },
        "pins": [web_app.chart_key(p["chart"]) for p in _board(app)],
        "dataset": dataset,
    }


def _saved_file(app):
    """The file Save analysis would give for what is on screen."""

    current = app.session_state[web_app.CURRENT_KEY]
    name = current["source_name"]
    return web_app.saved_analysis_bytes(
        current["df"],
        app.session_state["loaded_source"],
        notices=[],
        target=current["target"],
        overrides=app.session_state["type_overrides"][name],
        filters={**current["filters"], "show_all_distributions": False},
        pins=_board(app),
    )


def test_a_parquet_file_with_a_few_uuids_is_analyzed_and_saved():
    # A chart of them ended in an error trace. Before this version, PyArrow takes them
    # for binary data.
    pytest.importorskip("pyarrow", minversion="21")
    ids = [uuid.UUID(int=i % 3) for i in range(60)]
    values = pa.ExtensionArray.from_storage(
        pa.uuid(), pa.array([i.bytes for i in ids], pa.binary(16))
    )
    app = _upload_app(_parquet_with(values), "shops.parquet")
    assert any("“extra” as text" in caption.value for caption in app.caption)
    saved = loads_session(_saved_file(app))["df"]
    assert saved["extra"].tolist() == [str(i) for i in ids]


@pytest.mark.parametrize(("data", "name", "message"), REFUSED)
def test_a_refused_upload_keeps_the_sample_analysis_on_screen(data, name, message):
    app = AppTest.from_function(_reopen_script, default_timeout=240)
    app.session_state["_file"] = None
    app = _run(app)
    _selectbox(app, "Choose a dataset").set_value("Titanic")
    app = _customize(_run(app), "age", 20, "pclass")
    before = _on_screen(app)

    _selectbox(app, "Choose a dataset").set_value(web_app.UPLOAD_OPTION)
    app = _run(app)
    assert _on_screen(app) == before

    app = _put_file(app, data, name)
    assert any(message in e.value for e in app.error)
    assert any("still shown: Titanic" in c.value for c in app.caption)
    assert app.tabs
    after = _on_screen(app)
    assert after["takeaways"] == before["takeaways"]
    assert after == before


def test_a_refused_upload_keeps_the_uploaded_analysis_and_its_controls_work():
    good = TITANIC_CSV.read_bytes()
    app = _upload_app(good)
    sample = _run_with_link(dataset="titanic", target="none")
    assert _headings(app) and _headings(app) == _headings(sample)

    app = _customize(app, "survived", 20, "pclass")
    before = _on_screen(app)

    # As if another file was still being analyzed when the refused one arrives.
    source = app.session_state["loaded_source"]
    app.session_state["loaded_source"] = {**source, "name": "other.csv"}
    app.session_state["load_notices"] = ["About the other file."]

    # Even a file with the same name.
    app = _put_file(app, b"a,b\n1,2\n1,2,3,4\n")
    assert any("same number" in e.value for e in app.error)
    assert _on_screen(app) == before
    assert app.session_state["loaded_source"] == source
    assert app.session_state["load_notices"] == []

    # The kept analysis still responds, and a second refused file or removing
    # it doesn't undo that.
    _filter(app, "Minimum score").set_value(10)
    _selectbox(app, "Focus on an outcome (optional)").set_value("fare")
    app = _run(app)
    changed = _on_screen(app)
    assert changed["outcome"] == "fare" and changed["filters"][1] == 10
    assert changed["pins"] == before["pins"]
    app = _put_file(app, b"a,b\n", "header.csv")
    assert any("no data rows" in e.value for e in app.error)
    assert _on_screen(app) == changed
    app = _put_file(app, None)
    assert not app.error
    assert _on_screen(app) == changed

    # A file that loads replaces it.
    bikes = Path(APP).parent / web_app.SAMPLES["Bike Sharing (daily)"][0]
    app = _analyze(_put_file(app, bikes.read_bytes(), "bikes.csv"))
    assert app.session_state["export_csv_name"] == "bikes.csv"
    assert not any("still shown" in c.value for c in app.caption)
    assert not _board(app)


def test_json_with_half_of_an_emoji_keeps_the_analysis_with_its_settings_and_pins():
    app = _customize(_upload_app(TITANIC_CSV.read_bytes()), "survived", 20, "pclass")
    before = _on_screen(app)
    assert before["outcome"] == "survived" and before["pins"]
    assert before["types"] == {"people.csv": {"pclass": "categorical"}}

    def file(change=None, ensure_ascii=True):
        rows = [
            {"n": i, "team": "yz"[i % 2], "note": "😀" if i % 3 else "x"}
            for i in range(60)
        ]
        rows[7].update(change or {})
        return json.dumps(rows, ensure_ascii=ensure_ascii)

    # These used to end in an error trace in place of the analysis, except for the last
    # one, which was read as Windows-1252: "ðŸ˜€" for a whole emoji.
    for number, (text, message) in enumerate(
        [
            (file({"note": "\ud83d"}), "“note” in record 8 has half"),
            (file({"half \ud83d": 1}), "the name of a field in record 8 has half"),
            (file({"tags": ["\ude00"]}), "“tags” in record 8 has half"),
            ('{"\\ud83d": ' + file() + "}", "the name of the list of records has half"),
            (file({"note": "\ud83d"}, ensure_ascii=False), "damaged or cut off"),
        ]
    ):
        data = text.encode("utf-8", "surrogatepass")
        app = _put_file(app, data, "teams.json", file_id=f"half-{number}")
        assert [message in e.value for e in app.error] == [True]
        assert any("still shown: people.csv" in c.value for c in app.caption)
        assert _button(app, "Analyze") is None
        assert _on_screen(app) == before

    # The same file with whole emoji only.
    app = _analyze(_put_file(app, file().encode(), "teams.json"))
    assert not app.error and app.session_state["export_csv_name"] == "teams.json"
    assert "😀" in app.session_state[web_app.CURRENT_KEY]["df"]["note"].tolist()


def test_a_refused_upload_keeps_a_reopened_analysis():
    _, _, data = _saved_titanic_session()
    app = _reopen(data)
    before = _on_screen(app)
    assert before["pins"] and before["types"]

    app.session_state["_file"] = None
    _selectbox(app, "Choose a dataset").set_value(web_app.UPLOAD_OPTION)
    app = _put_file(_run(app), b"a,b\n", "header.csv")
    assert any("no data rows" in e.value for e in app.error)
    assert _on_screen(app) == before


@pytest.mark.parametrize(
    ("option", "message"),
    [
        (web_app.UPLOAD_OPTION, "no data rows"),
        (web_app.REOPEN_OPTION, "isn't a Visift saved analysis"),
    ],
)
def test_a_refused_file_with_nothing_on_screen_just_says_why(option, message):
    app = AppTest.from_function(_reopen_script, default_timeout=240)
    app.session_state["_file"] = b"a,b\n"
    app.session_state["_file_name"] = "header.csv"
    app = _run(app)
    del app.session_state[web_app.CURRENT_KEY]
    _selectbox(app, "Choose a dataset").set_value(option)
    app = _run(app)
    assert any(message in e.value for e in app.error)
    assert not app.tabs


def _refused_saved_files():
    """(kind, bytes, message): every way a .visift file can be refused."""

    good = _titanic_file(pd.read_csv(TITANIC_CSV))
    document = json.loads(gzip.decompress(good))

    def packed(**changes):
        return gzip.compress(json.dumps({**document, **changes}).encode())

    numbers = b"1," * 9_000_000  # would take over 300 MB to read
    text = gzip.decompress(good)
    last_value = copy.deepcopy(document["data"])
    last_value["columns"][-1]["values"][-1] = {"$": "exec"}

    return [
        ("malformed: not gzip", b"id,name\n1,a\n", "isn't a Visift saved analysis"),
        ("malformed: cut off", good[: len(good) // 2], "damaged or incomplete"),
        ("malformed: not JSON", gzip.compress(b"{"), "damaged or incomplete"),
        (
            "malformed: JSON cut off after the table",
            gzip.compress(text[: text.rindex(b'"settings"')]),
            "damaged or incomplete",
        ),
        (
            "malformed: last value of the table",
            packed(data=last_value),
            "damaged or incomplete",
        ),
        ("malformed: no settings", packed(settings=None), "damaged or incomplete"),
        (
            "malformed: half of an emoji",
            packed(load_notices=["\ud83d"]),
            "damaged or incomplete",
        ),
        (
            "malformed: wrong row count",
            packed(data={**document["data"], "rows": 1}),
            "damaged or incomplete",
        ),
        (
            "oversized: packed",
            b"\x1f\x8b" + bytes(web_app.MAX_UPLOAD_MB * 1024 * 1024),
            "larger than 50 MB",
        ),
        (
            "oversized: unpacked",
            gzip.compress(b'{"format": "visift-session", "x": [' + numbers + b"1]}"),
            "too large to reopen",
        ),
        ("unsupported: other format", packed(format="x"), "isn't a Visift saved"),
        ("unsupported: newer", packed(format_version=2), "newer version of Visift"),
        ("unsupported: older", packed(format_version=0), "File format 0 isn't"),
    ]


def test_a_refused_saved_file_keeps_the_analysis_and_its_controls_work():
    app = AppTest.from_function(_reopen_script, default_timeout=240)
    app.session_state["_file"] = None
    app = _run(app)
    _selectbox(app, "Choose a dataset").set_value("Titanic")
    app = _customize(_run(app), "age", 20, "pclass")
    before = _on_screen(app)
    assert before["outcome"] == "age" and before["pins"]
    assert before["types"] == {"Titanic": {"pclass": "categorical"}}

    # Still there while no file has arrived: the uploader itself refuses files
    # over 50 MB or with another extension, and the script never sees those.
    _selectbox(app, "Choose a dataset").set_value(web_app.REOPEN_OPTION)
    app = _run(app)
    assert any("Choose a .visift file" in i.value for i in app.sidebar.info)
    assert _on_screen(app) == before

    for kind, data, message in _refused_saved_files():
        app = _put_file(app, data, "saved.visift", file_id=kind)
        assert any(message in e.value for e in app.sidebar.error), kind
        assert any("still shown: Titanic" in c.value for c in app.caption), kind
        assert not app.success, kind  # nothing says it was reopened
        assert _on_screen(app) == before, kind

    # The kept analysis still responds, and removing the file or picking
    # another refused one doesn't undo that.
    _filter(app, "Minimum score").set_value(10)
    _selectbox(app, "Focus on an outcome (optional)").set_value("fare")
    app = _click(_run(app), _pin_buttons(app)[1])
    changed = _on_screen(app)
    assert changed["outcome"] == "fare" and changed["filters"][1] == 10
    assert len(changed["pins"]) == len(before["pins"]) + 1
    app = _put_file(app, None)
    assert not app.error
    assert _on_screen(app) == changed
    app = _put_file(app, b"x", "saved.visift")
    assert _on_screen(app) == changed

    # A file that passes every check replaces it.
    app = _put_file(app, _titanic_file(pd.read_csv(TITANIC_CSV)), "saved.visift")
    assert not app.error and any("Reopened" in s.value for s in app.success)
    assert not any("still shown" in c.value for c in app.caption)
    assert not _board(app)


@pytest.mark.parametrize("current", ["sample", "reopened"])
def test_a_reopen_that_never_finished_leaves_nothing_behind(current, monkeypatch):
    _, _, data = _saved_titanic_session()
    app = AppTest.from_function(_reopen_script, default_timeout=240)

    if current == "sample":
        app.session_state["_file"] = None
        app = _run(app)
        _selectbox(app, "Choose a dataset").set_value("Titanic")
        app = _customize(_run(app), "age", 20, "pclass")
        _selectbox(app, "Choose a dataset").set_value(web_app.REOPEN_OPTION)
        name = "Titanic"
    else:  # the same name as the file that doesn't finish
        app.session_state["_file"] = data
        app = _run(app)
        _selectbox(app, "Choose a dataset").set_value(web_app.REOPEN_OPTION)
        app = _run(app)
        _filter(app, "Minimum score").set_value(10)
        _selectbox(app, "Focus on an outcome (optional)").set_value("age")
        name = "Titanic" + web_app.SAVED_SUFFIX

    app = _run(app)
    before = _on_screen(app)
    reopened = [s.value for s in app.success]
    show_all = (
        app.session_state[web_app.show_all_key(name)] if current == "reopened" else None
    )
    assert before["pins"] and before["outcome"] == "age"
    assert before["types"][name] == {"pclass": "categorical"}
    assert bool(reopened) is (current == "reopened")

    # A valid file with other settings, interrupted during its analysis.
    document = json.loads(gzip.decompress(data))
    document["settings"].update(target="fare", type_overrides={"sibsp": "categorical"})
    document["settings"]["filters"]["show_all_distributions"] = False
    document["pins"] = []
    other = gzip.compress(json.dumps(document).encode())
    with monkeypatch.context() as patch:
        patch.setattr("visift.pipeline.analyze", lambda *_, **__: web_app.st.stop())
        app = _put_file(app, other, "b.visift")
    assert not app.tabs

    app = _put_file(app, b"x", "c.visift")
    assert app.sidebar.error
    after = _on_screen(app)
    assert after["types"][name] == before["types"][name]
    assert {**after, "types": None} == {**before, "types": None}
    assert [s.value for s in app.success] == reopened
    if current == "reopened":
        assert app.session_state[web_app.show_all_key(name)] == show_all

    # Uninterrupted, it replaces everything, and a refused file then keeps that.
    # Its outcome picker is a new one: with the same key, the browser would go on
    # showing (and then send back) the outcome picked before.
    picker = _selectbox(app, "Focus on an outcome (optional)").key
    app = _put_file(app, other, "b.visift", file_id="again")
    assert _selectbox(app, "Focus on an outcome (optional)").key != picker
    replaced = _on_screen(app)
    assert replaced["outcome"] == "fare" and not replaced["pins"]
    assert replaced["types"]["Titanic" + web_app.SAVED_SUFFIX] == {
        "sibsp": "categorical"
    }
    app = _put_file(app, b"x", "c.visift", file_id="refused again")
    assert _on_screen(app) == replaced


# --------------------------------------------------
# Upload preview (docs/upload_preview.md)
# --------------------------------------------------

MESSY_CSV = Path(__file__).parent / "fixtures" / "messy_customers.csv"
OUTCOME = "Focus on an outcome (optional)"
DRAFT_OUTCOME = "Outcome for this table (optional)"


def _draft(app):
    return app.session_state[web_app.DRAFT_KEY]


def _choose(app, leave_out=(), types=None, outcome=None):
    """
    Edit the preview: columns to leave out, {column: label} for Treat as, and the
    outcome. Column edits replace earlier ones, as typing over them would.
    """

    names = list(_draft(app)["df"].columns)
    rows = {names.index(name): {"Use": False} for name in leave_out}
    for name, label in (types or {}).items():
        rows.setdefault(names.index(name), {})["Treat as"] = label

    if outcome is not None:
        _selectbox(app, DRAFT_OUTCOME).set_value(outcome)
        app = _run(app)

    return _edit_table(app, rows)


def _problems(app):
    return [e.value for e in app.main.error]


def _pinned_titanic():
    """The Titanic sample with an outcome, filters, a type and a pin set."""

    app = AppTest.from_function(_reopen_script, default_timeout=240)
    app.session_state["_file"] = None
    app.session_state["_keep_saved_file"] = True
    app = _run(app)
    _selectbox(app, "Choose a dataset").set_value("Titanic")
    return _customize(_run(app), "age", 20, "pclass")


def _saved(app):
    """What Save analysis would download now, without the time it was saved."""

    document = json.loads(gzip.decompress(app.session_state["_saved_file"]))
    del document["saved_at"]
    return document


def _open_draft(app, data=None, name="messy.csv"):
    _selectbox(app, "Choose a dataset").set_value(web_app.UPLOAD_OPTION)
    return _put_file(app, MESSY_CSV.read_bytes() if data is None else data, name)


def test_an_upload_is_shown_for_checking_and_changes_nothing_until_analyze():
    app = _pinned_titanic()
    before, saved = _on_screen(app), _saved(app)

    app = _open_draft(app)
    assert "Check your data" in [s.value for s in app.subheader]
    captions = " ".join(c.value for c in app.main.caption)
    assert "600 rows · 9 columns" in captions
    assert "Dropped 1 completely empty column" in captions
    assert "Read “Monthly spend” as numbers" in captions
    assert "Analyzing clears its 1 pinned chart" in captions
    sample, columns = (table.value for table in list(app.main.dataframe)[:2])
    assert sample.shape == (100, 9)
    assert dict(zip(columns["Column"], columns["Inferred type"], strict=True)) == {
        "Customer ID": "Identifier",
        "Region": "Categorical",
        "Tenure (months)": "Numeric Continuous",
        "Monthly spend": "Numeric Continuous",
        "Discount": "Categorical",
        "Signup date": "Datetime",
        "Support calls": "Numeric Discrete",
        "Churned": "Boolean",
        "Notes": "Categorical",
    }
    assert columns["Use"].all() and set(columns["Treat as"]) == {"As inferred"}
    assert _on_screen(app) == before

    # Draft choices reach neither the analysis on screen nor its saved file.
    app = _choose(app, ["Notes"], {"Support calls": "Ordinal"}, "Churned")
    assert not _problems(app)
    assert _on_screen(app) == before
    app = _run(app)  # the whole page, not only the preview
    assert _on_screen(app) == before and _saved(app) == saved

    app = _click(app, _button(app, "Cancel"))
    assert "Check your data" not in [s.value for s in app.subheader]
    assert _on_screen(app) == before and _saved(app) == saved

    # The file is still there; checking it again starts over.
    app = _click(app, _button(app, "Check this file"))
    assert _draft(app)["choices"] == {
        "columns": list(_draft(app)["df"].columns),
        "types": {},
        "target": None,
    }


def test_choices_that_do_not_fit_are_named_and_block_analyze():
    app = _open_draft(_pinned_titanic())
    before = _on_screen(app)

    def blocked(app, *expected):
        assert _on_screen(app) == before
        assert _button(app, "Analyze").disabled
        assert len(_problems(app)) == len(expected), _problems(app)
        for problem, text in zip(_problems(app), expected, strict=True):
            assert text in problem

    app = _choose(app, types={"Region": "Numeric Continuous", "Notes": "Datetime"})
    blocked(
        app,
        "Region can't be Numeric Continuous: its values are not numbers.",
        "Notes can't be Datetime: fewer than 90% of its values parse as dates.",
    )

    # The outcome's own column is left out: it stays chosen until the user decides.
    app = _choose(app, outcome="Churned")
    assert not _problems(app) and not _button(app, "Analyze").disabled
    app = _choose(app, leave_out=["Churned"])
    blocked(app, "Your outcome “Churned” isn't among the columns to analyze.")
    assert _selectbox(app, DRAFT_OUTCOME).value == "Churned"
    app = _choose(app, types={"Churned": "Identifier"})
    blocked(app, "Your outcome “Churned” is set to Identifier, which can't be")
    assert _selectbox(app, DRAFT_OUTCOME).value == "Churned"

    # Either way out works.
    app = _choose(app)
    assert not _problems(app) and _draft(app)["choices"]["target"] == "Churned"
    app = _choose(app, leave_out=["Churned"])
    _selectbox(app, DRAFT_OUTCOME).set_value("Region")
    app = _run(app)
    assert not _problems(app) and not _button(app, "Analyze").disabled
    assert "Churned" not in _selectbox(app, DRAFT_OUTCOME).options

    names = list(_draft(app)["df"].columns)
    app = _choose(app, leave_out=[n for n in names if n != "Region"])
    blocked(app, "Pick at least two columns to analyze.")

    # A type for a column that is left out doesn't block, but isn't lost quietly.
    app = _choose(app, leave_out=["Notes"], types={"Notes": "Datetime"})
    assert not _problems(app)
    assert any("type you set for Notes isn't used" in c.value for c in app.caption)
    app = _analyze(app)
    assert any("type set for Notes was dropped" in w.value for w in app.main.warning)
    assert not app.session_state["type_overrides"]["messy.csv"]


@pytest.mark.parametrize("event", ["fails", "cancelled", "refused", "removed"])
def test_the_latest_current_analysis_survives_a_draft_that_ends(event, monkeypatch):
    app = _open_draft(_pinned_titanic())
    app = _choose(app, ["Notes"], {"Support calls": "Ordinal"}, "Churned")
    choices = _draft(app)["choices"]

    # Edits to the analysis on screen after the draft was opened.
    _filter(app, "Minimum score").set_value(10)
    _selectbox(app, OUTCOME).set_value("fare")
    _selectbox(app, "Column").set_value("sibsp")
    _selectbox(app, "Treat as").set_value("categorical")
    app = _click(app, _button(app, "Apply"))
    app = _click(app, _pin_buttons(app)[1])
    latest, saved = _on_screen(app), _saved(app)
    assert latest["outcome"] == "fare" and latest["filters"][1] == 10
    assert latest["types"]["Titanic"] == {
        "pclass": "categorical",
        "sibsp": "categorical",
    }
    assert len(latest["pins"]) == 2
    assert _draft(app)["choices"] == choices  # and the draft keeps its own

    if event == "fails":

        def fail(*_, **__):
            raise RuntimeError("no luck")

        with monkeypatch.context() as patch:
            patch.setattr("visift.pipeline.analyze", fail)
            app = _analyze(app)
        assert any("messy.csv couldn't be analyzed" in p for p in _problems(app))
        assert any("RuntimeError: no luck" in c.value for c in app.code)
        assert _draft(app)["choices"] == choices
    elif event == "cancelled":
        with monkeypatch.context() as patch:
            # Interrupted while it is being analyzed.
            patch.setattr("visift.pipeline.analyze", lambda *_, **__: web_app.st.stop())
            controls = [*app.sidebar.selectbox, *app.sidebar.multiselect]
            controls = [c for c in [*controls, *app.sidebar.slider] if c.key]
            app = _analyze(app)
        assert _draft(app)["analyzing"]
        # That run didn't get to these controls. A browser still sends their
        # values, but AppTest only in newer versions of Streamlit.
        for control in controls:
            app.session_state[control.key] = control.value
        app = _click(app, app.button(key="cancel_analyzing"))
    elif event == "refused":
        app = _put_file(app, b"a,b\n1,2\n1,2,3,4\n", "ragged.csv")
        assert any("same number" in e.value for e in app.sidebar.error)
    else:
        app = _put_file(app, None)

    assert _on_screen(app) == latest
    app = _run(app)
    assert _on_screen(app) == latest and _saved(app) == saved

    if event == "fails":  # and can then be tried again, with the same choices
        app = _analyze(app)
        assert app.session_state["export_csv_name"] == "messy.csv"
        assert _selectbox(app, OUTCOME).value == "Churned"
    else:
        assert "Check your data" not in [s.value for s in app.subheader]


@pytest.mark.parametrize("how", ["fails", "cancelled", "blocked"])
def test_a_click_that_arrives_with_another_change_loses_neither(how, monkeypatch):
    """
    With Streamlit's fast reruns off, a click in the preview can run together with
    a change elsewhere on the page.
    """

    app = _open_draft(_pinned_titanic())
    app = _choose(app, outcome="Churned")
    _selectbox(app, OUTCOME).set_value("fare")
    app = _run(app)
    before, choices = _on_screen(app), _draft(app)["choices"]
    assert before["outcome"] == "fare"

    def rerun(**_):
        raise AssertionError("older versions would lose settings not drawn yet")

    def fail(*_, **__):
        raise RuntimeError("no luck")

    _filter(app, "Minimum score").set_value(10)
    _button(app, "Cancel" if how == "cancelled" else "Analyze").click()

    with monkeypatch.context() as patch:
        patch.setattr(web_app.st, "rerun", rerun)
        patch.setattr("visift.pipeline.analyze", fail)

        if how == "blocked":
            row = list(_draft(app)["df"].columns).index("Churned")
            app = _edit_table(app, {row: {"Use": False}})
        else:
            app = _run(app)

    after = _on_screen(app)
    assert after["outcome"] == "fare" and after["filters"][1] == 10
    assert after["pins"] == before["pins"] and after["types"] == before["types"]
    assert _draft(app)["open"] == (how != "cancelled")

    if how == "fails":
        assert any("messy.csv couldn't be analyzed" in p for p in _problems(app))
        assert _draft(app)["choices"] == choices
    elif how == "blocked":
        assert any("“Churned” isn't among the columns" in p for p in _problems(app))
        assert _button(app, "Analyze").disabled
        assert _draft(app)["choices"]["target"] == "Churned"
        assert "Churned" not in _draft(app)["choices"]["columns"]
    else:
        assert "Check your data" not in [s.value for s in app.subheader]

    assert _on_screen(_run(app)) == after


def test_the_result_is_what_analyze_gives_and_reopens_as_it_was():
    app = _choose(
        _open_draft(_pinned_titanic()),
        ["Notes", "Discount"],
        {"Support calls": "Ordinal"},
        "Churned",
    )
    app = _analyze(app)
    table = load_table(MESSY_CSV.read_bytes(), "messy.csv")["df"]
    expected = analyze(
        table.drop(columns=["Notes", "Discount"]),
        target="Churned",
        types={"Support calls": "ordinal"},
    )
    *_, result = app.session_state["_visift_analysis_cache"].values()
    for part, value in (
        ("candidates", result[1]),
        ("recommendations", result[2]),
        ("notes", result[3]),
        ("paradoxes", result[6]),
        ("distributions", result[7]),
    ):
        assert repr(value) == repr(expected[part]), part  # repr: some hold NaN

    # Titanic's pin and filters are gone, and that is said.
    (warning,) = [w.value for w in app.main.warning]
    assert "belongs to Titanic, so it was removed from the board" in warning
    assert "The filters set for Titanic were reset for this table" in warning
    shown = _on_screen(app)
    assert shown["outcome"] == "Churned" and not shown["pins"]
    assert shown["filters"][1:] == [35, 5]
    assert shown["types"]["messy.csv"] == {"Support calls": "ordinal"}
    assert not any("still shown" in c.value for c in app.caption)

    _filter(app, "Minimum score").set_value(15)
    app = _click(_run(app), _pin_buttons(app)[0])
    app = _click(app, _pin_buttons(app)[2])
    shown, saved = _on_screen(app), _saved(app)
    assert len(shown["pins"]) == 2
    # A rerun on click could lose the download (see display_save_analysis).
    save = next(
        b for b in app.get("download_button") if b.proto.label == "Save analysis"
    )
    assert save.proto.ignore_rerun

    # An edited draft of the same table still isn't what is saved.
    app = _click(app, _button(app, "Change columns, types or outcome"))
    assert _draft(app)["choices"] == {
        "columns": [c for c in table.columns if c not in ("Notes", "Discount")],
        "types": {"Support calls": "ordinal"},
        "target": "Churned",
    }
    app = _run(_choose(app, ["Region"], outcome="Monthly spend"))
    assert _saved(app) == saved and _on_screen(app) == shown

    reopened = _reopen(app.session_state["_saved_file"])
    again = _on_screen(reopened)
    for part in ("headings", "takeaways", "outcome", "filters", "pins"):
        assert again[part] == shown[part], part
    name = "messy.csv" + web_app.SAVED_SUFFIX
    assert again["types"][name] == {"Support calls": "ordinal"}
    pd.testing.assert_frame_equal(
        reopened.session_state[web_app.CURRENT_KEY]["df"],
        table.drop(columns=["Notes", "Discount"]),
    )


def test_a_large_analysis_is_saved_without_the_draft_that_is_open():
    app = _pinned_titanic()
    saved = _saved(app)

    # A large table's file is built on a click, and offered after that.
    app.session_state["_eager_save_bytes"] = 0
    app = _choose(_open_draft(app), ["Notes"], {"Tenure (months)": "Ordinal"})
    app = _click(app, _button(app, "Prepare saved analysis"))
    _, prepared = app.session_state[web_app.PREPARED_SAVE_KEY]
    assert app.session_state["_saved_file"] == prepared
    assert _saved(app) == saved

    # Editing the draft leaves that file as it is. Analyzing it withdraws the file.
    app = _run(_choose(app, ["Region"], outcome="Churned"))
    assert _save_buttons(app) and app.session_state["_saved_file"] == prepared
    app = _analyze(app)
    assert not _save_buttons(app)
    app = _click(app, _button(app, "Prepare saved analysis"))
    after = _saved(app)
    assert after["source"]["name"] == "messy.csv"
    assert after["settings"]["target"] == "Churned" and not after["pins"]


def test_pins_and_filters_carry_over_where_they_fit_the_same_table():
    app = _upload_app(MESSY_CSV.read_bytes(), "messy.csv")
    _selectbox(app, OUTCOME).set_value("Churned")
    _filter(app, "Minimum score").set_value(0)
    _filter(app, "Maximum recommendations").set_value(15)
    app = _run(app)
    _filter(app, "Chart types").set_value(["bar", "line"])
    app = _run(app)
    for column in ("Region", "Support calls", "Discount"):
        app = _click(app, next(b for b in _pin_buttons(app) if f"|{column}|" in b.key))
    distribution = next(b for b in _distribution_pins(app) if "|Tenure" in b.key)
    app = _click(app, distribution)
    pins = [web_app.chart_key(p["chart"]) for p in _board(app)]
    assert len(pins) == 4

    # The same data under another file name is the same table.
    app = _put_file(app, MESSY_CSV.read_bytes(), "renamed.csv")
    assert _draft(app)["choices"]["target"] == "Churned"
    app = _analyze(app)
    assert app.session_state["export_csv_name"] == "renamed.csv"
    assert [web_app.chart_key(p["chart"]) for p in _board(app)] == pins
    assert _on_screen(app)["filters"] == [["bar", "line"], 0, 15]
    assert not app.main.warning

    # Without two of the pinned charts' columns, without any date (so no line
    # chart), and with a type under which the histogram becomes a count bar. The
    # pins and filters are the latest ones, also those set with the draft open.
    app = _click(app, _button(app, "Change columns, types or outcome"))
    app = _choose(app, ["Discount", "Signup date"], {"Tenure (months)": "Categorical"})
    _filter(app, "Minimum score").set_value(5)
    app = _click(_run(app), next(b for b in app.button if b.label == "Unpin" and b.key))
    pins = [web_app.chart_key(p["chart"]) for p in _board(app)]
    assert len(pins) == 3
    app = _analyze(app)
    (warning,) = [w.value for w in app.main.warning]
    kept = [web_app.chart_key(p["chart"]) for p in _board(app)]
    assert kept == [p for p in pins if "|Region|" in p or "|Support calls|" in p]
    assert warning.count("isn't generated with these columns and types") == 2
    assert "Discount" in warning and "Tenure" in warning
    assert "Chart type filter: Line chart isn't among" in warning
    assert _on_screen(app)["filters"][:2] == [["bar"], 5]
    *_, result = app.session_state["_visift_analysis_cache"].values()
    available = web_app.available_pins(result[2], result[6], result[7])
    for pin in _board(app):  # with the new analysis's scores
        assert pin == available[(pin["kind"], web_app.chart_key(pin["chart"]))]

    # Same file name, shape and columns, one other value: another table.
    text = MESSY_CSV.read_text(encoding="utf-8-sig")
    app = _put_file(
        app, text.replace("C00000,East", "C00000,West").encode(), "renamed.csv"
    )
    assert _draft(app)["choices"]["target"] is None
    app = _analyze(app)
    assert not _board(app)
    (warning,) = [w.value for w in app.main.warning]
    assert warning.count("belongs to renamed.csv") == 1
    assert "The filters set for renamed.csv were reset" in warning
    assert _selectbox(app, OUTCOME).value is None


def test_a_reopened_analysis_of_the_same_data_is_of_the_same_table():
    app = AppTest.from_function(_reopen_script, default_timeout=240)
    app.session_state["_file"] = None
    app.session_state["_keep_saved_file"] = True
    app = _analyze(_choose(_open_draft(_run(app)), outcome="Churned"))
    _filter(app, "Minimum score").set_value(20)
    app = _click(_run(app), _pin_buttons(app)[0])
    before = _on_screen(app)

    app = _reopen(app.session_state["_saved_file"])
    app = _open_draft(app, name="again.csv")
    assert any("still shown: messy.csv (saved" in c.value for c in app.caption)
    assert _draft(app)["choices"]["target"] == "Churned"
    app = _analyze(app)
    after = _on_screen(app)
    assert app.session_state["export_csv_name"] == "again.csv"
    assert not app.main.warning
    for part in ("headings", "outcome", "filters", "pins"):
        assert after[part] == before[part], part


def test_a_reopened_analysis_survives_a_failed_upload_until_one_replaces_it(
    monkeypatch,
):
    data = _titanic_file(pd.read_csv(TITANIC_CSV))
    app = _reopen(data)
    (read,) = app.session_state[web_app.READ_KEY].values()
    app.session_state["_keep_saved_file"] = True
    app = _choose(_open_draft(_customize(app, "age", 20, "pclass")), outcome="Churned")
    _filter(app, "Minimum score").set_value(10)
    app = _run(app)
    before, saved = _on_screen(app), _saved(app)
    assert before["outcome"] == "age" and before["filters"][1] == 10
    assert len(before["pins"]) == 1

    def fail(*_, **__):
        raise RuntimeError("no luck")

    with monkeypatch.context() as patch:
        patch.setattr("visift.pipeline.analyze", fail)
        app = _analyze(app)
    assert any("messy.csv couldn't be analyzed" in p for p in _problems(app))
    assert _on_screen(app) == before and _saved(app) == saved

    # The table on screen is the one that was read, not another copy of it.
    on_screen = app.session_state[web_app.CURRENT_KEY]["df"]
    assert np.shares_memory(on_screen["fare"], read["df"]["fare"])

    app = _analyze(app)
    assert app.session_state["export_csv_name"] == "messy.csv"
    assert _selectbox(app, OUTCOME).value == "Churned"
    # Nothing above changed that table.
    pd.testing.assert_frame_equal(read["df"], loads_session(data)["df"])


def test_a_type_set_on_the_current_analysis_during_an_analysis_is_kept(monkeypatch):
    app = _open_draft(_pinned_titanic())
    before = _on_screen(app)

    def fail(*_, **__):
        raise RuntimeError("no luck")

    # Apply is clicked while the draft is being analyzed, which then fails. That
    # run never gets as far as the Dataset tab.
    _selectbox(app, "Column").set_value("sibsp")
    _selectbox(app, "Treat as").set_value("categorical")
    _draft(app)["analyzing"] = True
    with monkeypatch.context() as patch:
        patch.setattr("visift.pipeline.analyze", fail)
        app = _button(app, "Apply").click().run()
    app = _run(app)
    assert any("couldn't be analyzed" in p for p in _problems(app))
    after = _on_screen(app)
    assert after["types"]["Titanic"] == {
        "pclass": "categorical",
        "sibsp": "categorical",
    }
    for part in ("outcome", "filters", "pins"):
        assert after[part] == before[part], part


class _Interrupted(BaseException):
    """As Streamlit's own, not an Exception."""


class _Session(dict):
    """
    Session state whose n-th use raises: Streamlit interrupts a run for the next
    one at any use of the session, before it takes effect.
    """

    left = None

    def _use(self):
        if self.left is not None:
            self.left -= 1
            if self.left < 0:
                self.left = None
                raise _Interrupted

    def __getitem__(self, key):
        self._use()
        return super().__getitem__(key)

    def __setitem__(self, key, value):
        self._use()
        super().__setitem__(key, value)

    def __contains__(self, key):
        self._use()
        return super().__contains__(key)

    def get(self, key, default=None):
        return self[key] if key in self else default

    def setdefault(self, key, default=None):
        if key not in self:
            self[key] = default
        return self[key]

    def pop(self, key, *default):
        self._use()
        return super().pop(key, *default)

    def update(self, values):
        for key, value in values.items():
            self[key] = value


def test_an_interrupted_replacement_happens_whole_or_not_at_all(monkeypatch):
    old_df = pd.DataFrame({"g": list("abcd") * 10, "v": range(40)})
    new_df = pd.DataFrame({"g": list("abcd") * 10, "w": [i % 7 for i in range(40)]})
    chart = {"chart": "bar", "x": "g", "y": "v"}
    result = analyze(new_df)
    # In place of the engine: this is about what is stored, and when.
    monkeypatch.setattr(web_app, "profile_data", lambda *_: result["profile"])
    monkeypatch.setattr(
        web_app,
        "analyze_dataset",
        lambda *_, **__: (
            result["profile"],
            result["candidates"],
            result["recommendations"],
            result["notes"],
            [],
            0.0,
            result["paradoxes"],
            result["distributions"],
        ),
    )

    def session():
        """An analysis kept on screen, with a pin and a filter; a draft analyzing."""

        state = _Session()
        monkeypatch.setattr(web_app.st, "session_state", state)
        filters = {
            "chart_types": ["bar"],
            "minimum_score": 35,
            "max_recommendations": 1,
        }
        state[web_app.CURRENT_KEY] = {
            "df": old_df,
            "source_name": "same.csv",
            "target": None,
            "filters": filters,
            "unfiltered": filters,
            "types": {"g": "categorical"},
            "show_all": False,
            "loaded": {
                web_app.LOAD_NOTICES_KEY: [],
                web_app.LOADED_SOURCE_KEY: {"name": "same.csv"},
                web_app.LOADED_ID_KEY: ("sample", "old"),
                web_app.RESTORE_KEY: None,
                "board": {
                    "dataset": "same.csv",
                    "pins": [{"kind": "recommendation", "chart": chart}],
                },
            },
        }
        web_app.keep_current_analysis()
        state[f"minimum_score::{state[web_app.KEPT_KEY]['filters']['key']}"] = 10
        table = {"df": new_df, "notices": [], "rows_in_file": 40}
        draft = web_app.new_draft(("id", None), table, "same.csv")
        state[web_app.DRAFT_KEY] = draft
        web_app.set_choices(draft, ["g", "w"], {"w": "ordinal"}, None)
        draft["analyzing"] = True
        return state, draft

    def run(draft):
        if draft["analyzing"]:
            web_app.analyze_draft(draft, web_app.st.container())
        return web_app.keep_current_analysis()

    def shown(state, draft):
        kept = state[web_app.KEPT_KEY]
        return {
            "columns": list(kept["df"].columns),
            "filters": {k: v for k, v in kept["filters"].items() if k != "key"},
            "types": state["type_overrides"]["same.csv"],
            "pins": len(state["board"]["pins"]),
            "messages": draft["messages"],
        }

    state, draft = session()
    old = {**shown(state, draft), "messages": []}
    run(draft)
    new = shown(state, draft)
    assert old["pins"] == 1 and old["types"] == {"g": "categorical"}
    assert new["columns"] == ["g", "w"] and new["types"] == {"w": "ordinal"}
    assert new["pins"] == 0 and len(new["messages"]) == 2  # the pin and the filter

    for uses in range(200):
        state, draft = session()
        state.left = uses
        try:
            run(draft)
        except _Interrupted:
            pass
        else:
            break
        if draft["analyzing"]:  # not replaced yet: still the old one, untouched
            assert state[web_app.CURRENT_KEY]["df"] is old_df
            assert shown(state, draft) == old
        run(draft)  # the run that interrupted it
        assert shown(state, draft) == new, uses
    assert 10 < uses < 199


def test_the_same_table_means_the_same_data_and_schema():
    df = pd.DataFrame(
        {
            "a": [1, 2, 3],
            "b": ["x", None, "nan"],
            "c": pd.Series([1, "1", 2.5], dtype=object),
        }
    )
    key = web_app.table_key(df)
    assert web_app.table_key(df.copy()) == key

    def changed(**columns):
        return df.assign(**columns)

    for other in (
        changed(a=[1, 2, 4]),
        changed(a=[1.0, 2.0, 3.0]),
        changed(b=["x", "nan", None]),
        changed(c=pd.Series(["1", 1, 2.5], dtype=object)),
        df.rename(columns={"a": "A"}),
        df[["b", "a", "c"]],
        df.iloc[::-1].reset_index(drop=True),
        df.head(2),
    ):
        assert web_app.table_key(other) != key


def _text(*values, dtype="string"):
    return pd.Series(values, dtype=dtype)


def _objects(*values):
    return pd.Series(values, dtype=object)


def _categories(values, categories, ordered=False):
    return pd.Series(pd.Categorical(list(values), categories, ordered=ordered))


@pytest.mark.parametrize(
    ("column", "other"),
    [
        (_text("a", "😀"), _text("a", "😁")),
        (_text("é", "a"), _text("e\u0301", "a")),
        (_text("ab", "c"), _text("a", "bc")),
        (_text("a", "a\0b"), _text("a", "a\0c")),
        (_text("a", None), _text("a", "")),
        (_text("a", None), _text("a", "nan")),
        (_text("a", None, "b"), _text("a", "b", None)),
        (_text("1", "2"), _objects("1", "2")),
        (_objects("a", 1), _objects("a", "1")),
        (_objects("a", 1), _objects("a", 1.0)),
        (_objects("a", 1, 1), _objects("a", 1, True)),
        (_objects("a", 1, None), _objects("a", 1, "None")),
        (_objects("a", b"b"), _objects("a", "b")),
        (_objects("a\0", 1), _objects("a", 1)),
        (_objects(dt.date(2024, 1, 1)), _objects("2024-01-01")),
        (_objects(dt.date(2024, 1, 1)), _objects(dt.datetime(2024, 1, 1))),
        (pd.Series([0.1, None]), pd.Series([0.1, 0.0])),
        (pd.Series([0.1]), pd.Series([np.nextafter(0.1, 1)])),
        (pd.Series([1, 2]), pd.Series([1, 2], dtype="Int64")),
        (_categories("ab", ["a", "b"]), _categories("aa", ["a", "b"])),
        (_categories("ab", ["a", "b"]), _categories("ab", ["b", "a"])),
        (_categories("ab", ["a", "b"]), _categories("ab", ["a", "b", "c"])),
        (_categories("ab", ["a", "b"]), _categories("ab", ["a", "b"], ordered=True)),
        (_categories("ab", ["a", "b"]), _text("a", "b")),
        (_categories([1, 2], [1, 2]), _categories(["1", "2"], ["1", "2"])),
    ],
)
def test_a_changed_value_type_or_category_makes_another_table(column, other):
    beside = pd.Series(range(len(column)))
    table = pd.DataFrame({"a": beside, "b": column})
    changed = pd.DataFrame({"a": beside, "b": other})
    assert web_app.table_key(table) == web_app.table_key(table.copy())
    assert web_app.table_key(table) != web_app.table_key(changed)


def test_a_table_with_lists_is_not_taken_for_another():
    # As text, a long array leaves values out.
    with pytest.raises(TypeError, match="unhashable"):
        web_app.table_key(pd.DataFrame({"a": [np.zeros(2_000), None]}))


def _every_kind_of_column():
    texts = ["é", None, "e\u0301", "", "😀 and more", "é", "\0", "a\0b", "a", None]
    return pd.DataFrame(
        {
            "text": texts,
            "string": pd.Series(texts, dtype=pd.StringDtype("pyarrow")),
            "category": _categories([None, "é", "😀"] * 3 + ["é"], ["😀", "é", "z"]),
            "mixed": _objects(
                1, True, "1", 1.0, None, float("nan"), "😀", 2**70, "x" * 300, "1"
            ),
            "decimal": _objects(*map(decimal.Decimal, ["1.0", "1.00"] * 5)),
            "maybe": _objects(*[True, None, False, True, None] * 2),
            "whole": pd.Series([1, None] * 5, dtype="Int64"),
            "number": [0.1, None, -0.0, 0.0, 1e300] * 2,
            "date": pd.date_range("2024-01-01", periods=10, tz="Europe/Paris"),
        }
    )


@pytest.mark.parametrize("part", [1, 20, 200, web_app.KEY_PART_BYTES])
def test_the_same_table_is_recognized_however_it_is_stored(part, monkeypatch):
    df = _every_kind_of_column()
    key = web_app.table_key(df)

    # Some tools leave text under a missing cell.
    hidden = pa.array(df["string"].fillna("hidden").tolist()).buffers()
    present = pa.array(df["string"].notna()).buffers()[1]
    texts = pa.StringArray.from_buffers(len(df), hidden[1], hidden[2], present)
    texts = pd.Series(pd.arrays.ArrowStringArray(texts))
    assert texts.equals(df["string"])

    # A column is cut into parts by its size, which depends on how it is stored.
    monkeypatch.setattr(web_app, "KEY_PART_BYTES", part)
    for same in (
        df,
        df.assign(string=texts),
        df.astype({"string": pd.StringDtype("python")}),
        pd.concat([df[:3], df[3:4], df[4:]]),
        loads_session(_saved_table(df, "table.csv"))["df"],
    ):
        assert web_app.table_key(same) == key


@pytest.mark.parametrize("kind", ["emoji", "one long text among numbers"])
def test_identifying_a_table_does_not_make_all_its_texts_python_strings(kind):
    if kind == "emoji":
        column = pd.Series([f"{i:05d} 😀 " + "word " * 100 for i in range(20_000)])
    else:
        column = _objects(*range(2_000), "x" * 32_767)  # Excel's longest
    df = pd.DataFrame({"column": column})
    web_app.table_key(df.head())

    tracemalloc.start()
    try:
        web_app.table_key(df)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak < 4 * web_app.KEY_PART_BYTES


def test_a_file_is_told_apart_by_its_contents_and_recognized_after_a_reopen():
    rows = [
        {
            "team": ["🟥 red", "🟩 green", "Zoë"][i % 3],
            "score": round(10 * (i % 3) + (i * 7) % 11 / 2, 1),
            "hours": (i * 7) % 11 + i % 3,
            "note": [i, "1", None, True, "😀 fine", 1.5][i % 6],
        }
        for i in range(90)
    ]

    def file(row=0, **values):
        changed = [*rows[:row], {**rows[row], **values}, *rows[row + 1 :]]
        return json.dumps(changed).encode()

    others = [
        file(89, team="Zoe\u0308"),  # looks the same
        file(88, note="😁 fine"),
        file(1, note=1),  # was the text 1
        file(3, note=1),  # was true
        file(2, note=""),  # was missing
    ]
    assert len({file(), *others}) == 6

    def assert_recognized(app, before):
        assert _draft(app)["choices"]["target"] == "score"
        app = _analyze(app)
        after = _on_screen(app)
        for part in ("headings", "outcome", "filters", "pins"):
            assert after[part] == before[part], part
        assert not app.main.warning
        return app

    app = _upload_app(file(), "team.json")
    _selectbox(app, OUTCOME).set_value("score")
    _filter(app, "Minimum score").set_value(5)
    app = _click(_run(app), _pin_buttons(app)[0])
    before = _on_screen(app)
    assert before["pins"]

    # The same name and shape, and another table.
    for other in others:
        app = _put_file(app, other, "team.json")
        assert _draft(app)["choices"]["target"] is None
    app = assert_recognized(_put_file(app, file(), "team.json", "again"), before)

    app = _reopen(_saved_file(app))
    app = _open_draft(app, others[0], "team.json")
    assert _draft(app)["choices"]["target"] is None
    assert_recognized(_put_file(app, file(), "team.json", "again"), before)


def test_a_wide_table_starts_with_its_first_50_columns(monkeypatch):
    df = pd.DataFrame({f"v{i}": [i, i + 1, i * 2, 7] * 5 for i in range(60)})
    app = _open_draft(_pinned_titanic(), df.to_csv(index=False).encode(), "wide.csv")
    before = _on_screen(app)
    assert _draft(app)["choices"]["columns"] == [f"v{i}" for i in range(50)]
    assert set(_draft(app)["profiles"]) == {f"v{i}" for i in range(50)}

    def pick(app, *names):
        return _edit_table(app, {int(name[1:]): {"Use": True} for name in names})

    app = pick(app, "v55", "v51")
    assert "52 columns are picked." in _problems(app)[0]
    assert "clear 2 more" in _problems(app)[0]
    assert {"v51", "v55"} <= set(_draft(app)["profiles"])

    app = _click(app, _button(app, "Clear all"))
    assert _problems(app) == ["Pick at least two columns to analyze."]
    app = pick(app, "v55", "v3")
    assert _draft(app)["choices"]["columns"] == ["v3", "v55"]  # the file's order

    def fail(*_, **__):
        raise RuntimeError("no luck")

    with monkeypatch.context() as patch:
        patch.setattr("visift.pipeline.analyze", fail)
        app = _analyze(app)
    assert "couldn't be analyzed" in _problems(app)[0]
    assert _draft(app)["choices"]["columns"] == ["v3", "v55"]
    assert _on_screen(app) == before
    app = _analyze(app)
    assert list(app.session_state[web_app.CURRENT_KEY]["df"].columns) == ["v3", "v55"]
    assert _saved(app)["source"]["columns_in_file"] == 60


def test_another_sheet_opens_its_own_draft(tmp_path):
    pytest.importorskip("openpyxl")
    path = tmp_path / "book.xlsx"
    with pd.ExcelWriter(path) as writer:
        pd.read_csv(TITANIC_CSV).to_excel(writer, sheet_name="people", index=False)
        load_table(MESSY_CSV.read_bytes(), "m.csv")["df"].to_excel(
            writer, sheet_name="customers", index=False
        )
    app = _upload_app(path.read_bytes(), "book.xlsx")
    app = _customize(app, "survived", 20, "pclass")
    before = _on_screen(app)

    _selectbox(app, "Sheet").set_value("customers")
    app = _run(app)
    assert "Region" in _draft(app)["choices"]["columns"]
    assert _on_screen(app) == before
    app = _click(app, _button(app, "Cancel"))
    assert _on_screen(app) == before

    # Back on the analyzed sheet, the draft starts from that analysis.
    _selectbox(app, "Sheet").set_value("people")
    app = _run(app)
    assert _draft(app)["choices"]["target"] == "survived"
    assert _draft(app)["choices"]["types"] == {"pclass": "categorical"}
    app = _analyze(app)
    assert {**_on_screen(app), "summary": None} == {**before, "summary": None}


def test_choosing_a_sample_drops_an_open_draft_and_says_so():
    app = _open_draft(_pinned_titanic())
    _selectbox(app, "Choose a dataset").set_value("Synthetic sales")
    app = _run(app)
    assert web_app.DRAFT_KEY not in app.session_state
    assert any("messy.csv was closed without being" in t.value for t in app.toast)
    assert "Check your data" not in [s.value for s in app.subheader]
    assert app.tabs


def test_the_preview_shows_dates_in_several_formats_as_they_are():
    df = pd.DataFrame(
        {"mixed": ["01/02/2021", "2021-01-02"], "iso": ["2021-01-02"] * 2}
    )
    profile = {
        "column_profiles": [
            {"name": name, "semantic_type": "datetime"} for name in df.columns
        ]
    }
    preview = web_app.build_display_preview(df, profile)
    assert preview["mixed"].tolist() == df["mixed"].tolist()
    assert preview["iso"].tolist() == ["Jan 02, 2021"] * 2


def _offsets_csv(*endings, time="T12:00:00"):
    """60 dates, a week apart, with these UTC offsets in turn."""

    days = pd.date_range("2024-01-01", periods=60, freq="7D")
    rows = [
        f"{day:%Y-%m-%d}{time}{endings[i % len(endings)]},"
        f"{'ab'[i % 2]},{'xyz'[i % 3]},{i + i % 4},{i % 5 + i % 2 * 3}.5,{i % 7 + 60 - i}"
        for i, day in enumerate(days)
    ]
    return "\n".join(["when,team,shop,sales,cost,visits", *rows]).encode()


@pytest.mark.parametrize(
    ("time", "endings", "instant"),
    [
        ("T12:00:00", ("+01:00", "+02:00", "Z"), "11:00"),
        (" 14:30", ("-05:00", "-08:00"), "19:30"),
    ],
    ids=["", "no seconds"],
)
def test_dates_with_different_utc_offsets_get_a_time_axis_and_are_saved_as_written(
    time, endings, instant
):
    # Issue 106: this ended in an error on pandas 2, and in a text column on pandas 3.
    data = _offsets_csv(*endings, time=time)
    app = _open_draft(_pinned_titanic(), data, "offsets.csv")
    sample, columns = (table.value for table in list(app.main.dataframe)[:2])
    assert columns["Inferred type"][0] == "Datetime (shown in UTC)"
    assert sample["when"][0] == f"2024-01-01{time}{endings[0]}"

    app = _analyze(_choose(app, types={"when": "Datetime"}))
    assert not _problems(app)
    shown = _on_screen(app)
    assert any("Sales Over When" in heading for heading in shown["headings"])
    assert any(f"2024-01-01 {instant} UTC" in text for text in shown["takeaways"])
    figures = [json.loads(chart.proto.spec) for chart in app.get("plotly_chart")]
    titles = [f["layout"].get("xaxis", {}).get("title", {}) for f in figures]
    assert "When (UTC)" in [title.get("text") for title in titles]

    saved = _saved_file(app)
    assert loads_session(saved)["df"]["when"].tolist() == (
        load_table(data, "offsets.csv")["df"]["when"].tolist()
    )
    reopened = _on_screen(_reopen(saved))
    assert reopened["headings"] == shown["headings"]
    assert reopened["takeaways"] == shown["takeaways"]


def test_dates_with_and_without_a_utc_offset_are_refused_and_change_nothing():
    reason = (
        "when can't be Datetime: not every date has a UTC offset such as +01:00, so "
        "Visift can't tell how far apart 2024-01-01T12:00:00+01:00 and "
        "2024-01-08T12:00:00 are; add the offset to every date, or remove the time "
        "zone from all of them."
    )
    app = _pinned_titanic()
    before, saved = _on_screen(app), _saved(app)

    # In the preview of an upload.
    app = _open_draft(app, _offsets_csv("+01:00", ""), "unclear.csv")
    columns = list(app.main.dataframe)[1].value
    assert columns["Inferred type"][0] == "Text (unclear UTC offsets)"
    app = _choose(app, types={"when": "Datetime"})
    assert _problems(app) == [reason]
    assert _button(app, "Analyze").disabled
    app = _run(app)
    assert _on_screen(app) == before and _saved(app) == saved

    # On the analysis on screen, once the file is analyzed without that type.
    app = _customize(_analyze(_choose(app)), "team", 0, "team")
    before, saved = _on_screen(app), _saved(app)
    _selectbox(app, "Column").set_value("when")
    _selectbox(app, "Treat as").set_value("datetime")
    app = _click(app, _button(app, "Apply"))
    assert _problems(app) == [reason]
    assert _on_screen(app) == before and _saved(app) == saved

    # In a saved analysis, where an earlier version on pandas 2 allowed it.
    current = app.session_state[web_app.CURRENT_KEY]
    app = _reopen(
        web_app.saved_analysis_bytes(
            current["df"],
            app.session_state["loaded_source"],
            notices=[],
            target="team",
            overrides={"when": "datetime", "team": "categorical"},
            filters={**current["filters"], "show_all_distributions": False},
            pins=_board(app),
        )
    )
    warnings = " ".join(warning.value for warning in app.warning)
    assert "“when” → Datetime wasn't applied: not every date has" in warnings
    restored = _on_screen(app)
    for part in ("headings", "takeaways", "outcome", "filters", "pins"):
        assert restored[part] == before[part], part
    assert list(restored["types"].values()) == [{"team": "categorical"}]


def test_the_preview_shows_dates_with_different_utc_offsets_as_they_are():
    # In UTC, the first one is on the day before.
    offsets = ["2021-01-02T00:30:00+01:00", "2021-07-02T00:30:00+02:00"]
    df = pd.DataFrame({"when": offsets, "one": offsets[:1] * 2})
    preview = web_app.build_display_preview(df, profile_dataset(df))
    assert preview["when"].tolist() == offsets
    assert preview["one"].tolist() == ["Jan 02, 2021"] * 2


# --------------------------------------------------
# What a session keeps in memory, and that it is its own
# --------------------------------------------------


def test_sessions_with_the_same_file_name_and_size_stay_separate():
    df = pd.read_csv(TITANIC_CSV)
    first = df.to_csv(index=False).encode()
    second = df.assign(survived=1 - df["survived"]).to_csv(index=False).encode()
    assert first != second and len(first) == len(second)

    # What each file looks like with no other session around.
    alone = []
    for data in (first, second):
        web_app.profile_data.clear()
        alone.append(_on_screen(_upload_app(data)))
    assert alone[0]["takeaways"] != alone[1]["takeaways"]

    def assert_holds(app, data):
        """The session's own table, and nothing of the other's."""
        pd.testing.assert_frame_equal(
            app.session_state[web_app.CURRENT_KEY]["df"],
            load_table(data, "people.csv")["df"],
        )

    def without_time(state):
        return {
            **state,
            "summary": [s.split(" · analyzed")[0] for s in state["summary"]],
        }

    one, two = _upload_app(first), _upload_app(second)
    assert without_time(_on_screen(one)) == without_time(alone[0])
    assert without_time(_on_screen(two)) == without_time(alone[1])

    # Types, filters, outcome and pins in one session don't reach the other.
    one = _customize(one, "survived", 20, "pclass")
    two = _run(two)
    assert without_time(_on_screen(two)) == without_time(alone[1])
    mine = _on_screen(one)
    two = _customize(two, "age", 5, "sibsp")
    theirs = _on_screen(two)
    one = _run(one)
    assert _on_screen(one) == mine
    assert mine["types"] == {"people.csv": {"pclass": "categorical"}}
    assert theirs["types"] == {"people.csv": {"sibsp": "categorical"}}

    # Nor does reopening each one's saved analysis (again the same name).
    saved = []
    for app, data in ((one, first), (two, second)):
        assert_holds(app, data)
        saved.append(_saved_file(app))
    for app, file in ((one, saved[0]), (two, saved[1])):
        app.session_state["_file"] = file
        app.session_state["_file_id"] = "saved-2"
        app.session_state["_file_name"] = "people.visift"
        _selectbox(app, "Choose a dataset").set_value(web_app.REOPEN_OPTION)
    one, two = _run(one), _run(two)
    for app, state, data in ((one, mine, first), (two, theirs, second)):
        reopened = _on_screen(app)
        for part in ("headings", "outcome", "filters", "pins"):
            assert reopened[part] == state[part]
        assert_holds(app, data)

    # Every step above ran on the table that was read, once per file, and didn't
    # change it.
    for app, data in ((one, first), (two, second)):
        assert app.session_state["_reads"] == ["people.csv", "people.visift"]
        (read,) = app.session_state[web_app.READ_KEY].values()
        pd.testing.assert_frame_equal(read["df"], load_table(data, "people.csv")["df"])


def _one_off_table(seed):
    rng = np.random.default_rng(seed)
    n = rng.normal(size=300) + np.tile([0, 2, 4], 100)
    m = n + rng.normal(size=300)
    df = pd.DataFrame({"n": n, "m": m, "group": ["a", "b", "c"] * 100})
    return df.round(3)


def _saved_table(df, name):
    source = {
        "name": name,
        "kind": "upload",
        "rows_in_file": len(df),
        "columns_in_file": df.shape[1],
    }
    filters = {
        "chart_types": None,
        "minimum_score": None,
        "max_recommendations": None,
        "show_all_distributions": False,
    }
    return web_app.saved_analysis_bytes(df, source, [], None, {}, filters, pins=[])


def test_only_tables_on_screen_or_being_checked_stay_in_memory(monkeypatch):
    numbers = {}  # file: a weak reference to the numbers that were read from it
    beside = {}  # file: which others were in memory while it was read

    def in_memory():
        gc.collect()
        return {name for name, values in numbers.items() if values() is not None}

    def watched(load, name=None):
        def loader(data, *args, **kwargs):
            file = name or args[0]
            beside[file] = in_memory()
            loaded = load(data, *args, **kwargs)
            values = loaded["df"]["n"].to_numpy()
            while values.base is not None:
                values = values.base
            numbers[file] = weakref.ref(values)
            return loaded

        return loader

    monkeypatch.setattr("visift.io.load_table", watched(load_table))
    monkeypatch.setattr(
        "visift.session_file.loads_session", watched(loads_session, "d.visift")
    )

    def csv(seed):
        return _one_off_table(seed).to_csv(index=False).encode()

    app = _analyze(_open_draft(_pinned_titanic(), csv(1), "a.csv"))
    assert in_memory() == {"a.csv"}
    app = _put_file(app, csv(2), "b.csv")
    assert in_memory() == {"a.csv", "b.csv"}
    # The draft is dropped before the next file is read.
    app = _put_file(app, csv(3), "c.csv")
    assert beside["c.csv"] == {"a.csv"}
    assert in_memory() == {"a.csv", "c.csv"}
    app = _run(_analyze(app))
    assert app.session_state["export_csv_name"] == "c.csv"
    assert in_memory() == {"c.csv"}

    # A reopened analysis replaces it only once it is complete.
    _selectbox(app, "Choose a dataset").set_value(web_app.REOPEN_OPTION)
    app = _put_file(app, b"x", "refused.visift")
    assert app.sidebar.error and in_memory() == {"c.csv"}
    app = _put_file(app, _saved_table(_one_off_table(4), "d.csv"), "d.visift")
    assert beside["d.visift"] == {"c.csv"}
    assert app.session_state["export_csv_name"] == "d.csv" + web_app.SAVED_SUFFIX
    app = _run(app)  # Streamlit has the values from before a run until the next one
    assert in_memory() == {"d.visift"}

    _selectbox(app, "Choose a dataset").set_value("Titanic")
    app = _run(_run(app))
    assert not in_memory()


def test_files_in_another_session_change_nothing_in_this_one():
    mine = _upload_app(TITANIC_CSV.read_bytes(), "titanic.csv")
    mine.session_state["_keep_saved_file"] = True
    mine = _customize(mine, "age", 20, "pclass")
    mine = _put_file(mine, MESSY_CSV.read_bytes(), "messy.csv")
    mine = _choose(mine, ["Notes"], {"Support calls": "Ordinal"}, "Churned")

    def state(app):
        return _on_screen(app), _saved(app), dict(_draft(app)["choices"])

    before = state(mine)
    assert before[0]["pins"]

    other = _upload_app(_one_off_table(0).to_csv(index=False).encode(), "0.csv")
    for i in range(1, 6):
        other = _put_file(
            other, _one_off_table(i).to_csv(index=False).encode(), f"{i}.csv"
        )
    _selectbox(other, "Choose a dataset").set_value(web_app.REOPEN_OPTION)
    for i in range(3):
        other = _put_file(
            other, _saved_table(_one_off_table(i), "x.csv"), f"{i}.visift"
        )
    theirs = _on_screen(other)

    mine = _run(mine)
    assert state(mine) == before
    mine = _analyze(mine)
    assert mine.session_state["export_csv_name"] == "messy.csv"
    pd.testing.assert_frame_equal(
        mine.session_state[web_app.CURRENT_KEY]["df"],
        load_table(MESSY_CSV.read_bytes(), "messy.csv")["df"].drop(columns="Notes"),
    )
    assert _on_screen(_run(other)) == theirs
    # No run above had to read a file again.
    assert mine.session_state["_reads"] == ["titanic.csv", "messy.csv"]
    assert len(other.session_state["_reads"]) == 6 + 3


def test_a_sheet_is_read_once_while_it_is_chosen(tmp_path):
    pytest.importorskip("openpyxl")
    path = tmp_path / "book.xlsx"
    with pd.ExcelWriter(path) as writer:
        for seed, sheet in enumerate(["one", "two", "three"]):
            _one_off_table(seed).to_excel(writer, sheet_name=sheet, index=False)

    app = _upload_app(path.read_bytes(), "book.xlsx")
    reads = []
    # The first sheet is Visift's choice, so it is kept with the one chosen last.
    for sheet in ["one", "two", "one", "two", "three", "one", "two"]:
        _selectbox(app, "Sheet").set_value(sheet)
        app = _run(_run(app))
        assert _draft(app)["file"][1] == sheet
        reads.append(len(app.session_state["_reads"]))
    assert reads == [1, 2, 2, 2, 3, 3, 4]


@pytest.mark.parametrize("newer", ["a", "b"])
def test_a_session_reads_one_file_at_a_time_and_only_once(monkeypatch, newer):
    # Using the app while a file is read starts the next run beside that one.
    monkeypatch.setattr(web_app.st, "session_state", {})
    events, got = [], []

    def run(file, during=None):
        def read():
            events.append(("start", file))
            if during is not None:
                during.start()
                during.join(0.5)  # over by then, unless it waits for this run
            events.append(("end", file))
            return object()

        got.append(web_app.read_once(SimpleNamespace(file_id=file), read))

    next_run = threading.Thread(target=run, args=(newer,))
    run("a", during=next_run)
    next_run.join()

    if newer == "a":
        assert events == [("start", "a"), ("end", "a")]
        assert got[0] is got[1]
    else:
        assert events == [("start", "a"), ("end", "a"), ("start", "b"), ("end", "b")]


def test_large_files_that_differ_in_one_row_have_their_own_profile():
    # Streamlit's hash of a table this long would read a sample of its rows.
    df = pd.DataFrame({"group": ["a", "b"] * 30_000, "value": range(60_000)})
    other = df.copy()
    other.loc[7, "value"] = 987_654

    assert web_app.profile_data(df) == profile_dataset(df)
    assert web_app.profile_data(other) == profile_dataset(other)


def test_tables_that_differ_in_their_categories_have_their_own_profile():
    values = ["low", "high"] * 100
    df = pd.DataFrame({"dose": _categories(values, ["low", "high"]), "x": range(200)})
    other = df.assign(dose=_categories(values, ["low", "high", "never"]))
    assert profile_dataset(df) != profile_dataset(other)

    assert web_app.profile_data(df) == profile_dataset(df)
    assert web_app.profile_data(other) == profile_dataset(other)


def _uploader_script():
    import streamlit as st

    import web_app

    chosen = web_app.chosen_file("Upload a file", key="file", type=["csv"])
    if chosen is not None:
        st.session_state["seen"] = (chosen.name, chosen.getvalue())
        st.session_state["is_the_file"] = chosen is st.session_state["file"]


def test_the_uploader_gives_the_file_and_not_its_copy_of_it():
    app = _run(AppTest.from_function(_uploader_script))
    assert "seen" not in app.session_state

    app.file_uploader[0].set_value(("a.csv", b"a,b\n1,2\n", "text/csv"))
    app = _run(app)
    assert app.session_state["seen"] == ("a.csv", b"a,b\n1,2\n")
    assert app.session_state["is_the_file"]


def test_the_correlation_overview_is_worked_out_once_per_analysis(monkeypatch):
    import visift.overview

    worked_out = []

    def counted(df, profile, real=visift.overview.correlation_overview):
        worked_out.append(list(df.columns))
        return real(df, profile)

    monkeypatch.setattr(visift.overview, "correlation_overview", counted)
    app = _run()
    first = [m.value for m in app.markdown if m.value == "### Correlation overview"]
    app.sidebar.slider[0].set_value(60)
    app = _run(app)
    assert len(worked_out) == 1
    assert first == ["### Correlation overview"]
    assert first[0] in [m.value for m in app.markdown]

    _selectbox(app, "Choose a dataset").set_value("Titanic")
    app = _run(app)
    assert len(worked_out) == 2
    assert worked_out[0] != worked_out[1]


def test_using_a_reopened_analysis_does_not_change_what_was_read():
    _, _, data = _saved_titanic_session()
    app = _reopen(data)
    (read,) = app.session_state[web_app.READ_KEY].values()
    app = _customize(app, "age", 5, "sibsp")
    app = _click(app, next(b for b in app.button if b.label == "Unpin" and b.key))
    app = _run(app)

    # One table in memory, not one more for every rerun, and read once.
    on_screen = app.session_state[web_app.CURRENT_KEY]["df"]
    assert np.shares_memory(on_screen["fare"], read["df"]["fare"])
    assert app.session_state["_reads"] == ["saved.visift"]

    expected = loads_session(data)
    pd.testing.assert_frame_equal(read["df"], expected.pop("df"))
    assert {**read, "df": None} == {**expected, "df": None}
