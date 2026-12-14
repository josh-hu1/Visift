"""Streamlit app behavior (headless AppTest): sample gallery and outcome picker."""

from pathlib import Path

import pandas as pd
import pytest

# The app needs the [app] extra (streamlit); skip cleanly without it.
AppTest = pytest.importorskip("streamlit.testing.v1").AppTest

import web_app  # noqa: E402

APP = str(Path(__file__).resolve().parent.parent / "web_app.py")

pytestmark = pytest.mark.slow


def _run(app=None):
    # Not "app or ...": an AppTest that hasn't run yet has no elements and is
    # falsy, which would silently drop a prepared app.
    if app is None:
        app = AppTest.from_file(APP, default_timeout=240)
    app.run()
    assert not app.exception, [e.value for e in app.exception]
    return app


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


def test_upload_option_waits_for_a_file():
    app = _run()
    _selectbox(app, "Choose a dataset").set_value(web_app.UPLOAD_OPTION)
    app = _run(app)
    assert any("Upload a CSV or Excel file to begin." in i.value for i in app.info)
    assert not app.subheader  # nothing analyzed until a file arrives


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


def test_link_opens_a_sample_with_its_outcome():
    app = _run_with_link(dataset="titanic", target="survived")
    assert _selectbox(app, "Choose a dataset").value == "Titanic"
    assert _selectbox(app, "Focus on an outcome (optional)").value == "survived"
    assert dict(app.query_params) == {"dataset": "titanic", "target": "survived"}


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
    assert dict(app.query_params) == {"dataset": "penguins", "target": "species"}
    _selectbox(app, "Choose a dataset").set_value("Bike Sharing (daily)")
    app.run()
    assert dict(app.query_params) == {"dataset": "bike", "target": "cnt"}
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
