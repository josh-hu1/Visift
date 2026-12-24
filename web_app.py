import hashlib
import math
import secrets
import threading
import time
import uuid
import zlib
from html import escape as html_escape
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import streamlit as st

from visift.distributions import distribution_takeaway
from visift.explain import SUITABILITY_WEIGHTS, score_breakdown
from visift.export import chart_code, html_report
from visift.feedback import REASONS, default_store, feedback_enabled, make_event
from visift.insight import plain_english_insight
from visift.io import MAX_COLUMNS, MAX_UPLOAD_MB, UploadError, load_table
from visift.overview import correlation_overview
from visift.pipeline import analyze
from visift.profiler import profile_dataset
from visift.scoring.engine import (
    chart_display_name,
    recommendation_strength,
    summary_reasons,
)
from visift.semantic_types import OVERRIDE_TYPES, check_type_override
from visift.session_file import (
    FILE_SUFFIX,
    CannotSave,
    check_saveable,
    dumps_session,
    loads_session,
    pin_key,
)
from visift.summary import key_findings
from visift.target import split_by_target, suggest_target
from visift.value_normalization import offsets_differ, to_datetimes
from visift.visualization.png_export import PNG_TITLE_SCRIPT, png_filename, png_options
from visift.visualization.renderer import (
    CARD_WRAP_CHARACTERS,
    humanize_column_name,
    is_currency_column,
    render_candidate,
    render_correlation_overview,
    set_header,
    visualization_title,
)


def apply_custom_theme():
    """
    Apply a dark neon-green UI theme to Streamlit.
    """

    st.markdown(
        """
        <style>

        /* The PNG title script (mount_png_titles) draws nothing: take its
           empty element out of the layout so it adds no gap. */
        .st-key-visift-png-titles {
            display: none;
        }

        /* A file the uploader itself refuses (too large, or another
           extension): show its reason under the file name. Streamlit only
           shows it on hover. */
        [data-testid="stFileChip"]:has([role="alert"]) {
            flex-wrap: wrap;
            height: auto;
            max-height: none;
        }

        [data-testid="stFileChip"] [role="alert"] {
            position: static;
            flex-basis: 100%;
            width: auto;
            height: auto;
            margin: 0;
            padding: 0 0 0.35rem;
            overflow: visible;
            clip: auto;
            clip-path: none;
            white-space: normal;
            font-size: 0.875rem;
        }

        /* =========================
           Global app
        ========================= */

        .stApp {
            background-color: #000000;
            color: #E8FFE8;
        }

        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
        }

        .visift-header {
            display: flex;
            align-items: baseline;
            flex-wrap: wrap;
            gap: 0.4rem 0.9rem;
            margin-bottom: 0.25rem;
        }

        .visift-title {
            font-size: 2rem;
            font-weight: 800;
            color: #39FF14;
            letter-spacing: -0.02em;
        }

        .visift-tagline {
            font-size: 1.05rem;
            color: #9CB39C;
        }

        .visift-scorebar {
            display: flex;
            width: 100%;
            height: 14px;
            border-radius: 7px;
            overflow: hidden;
            background: #111111;
            margin: 0.35rem 0 0.25rem 0;
        }

        .visift-scorebar span {
            display: block;
            height: 100%;
        }


        /* =========================
           Sidebar
        ========================= */

        section[data-testid="stSidebar"] {
            background-color: #050505;
            border-right: 1px solid #1A1A1A;
        }

        section[data-testid="stSidebar"] * {
            color: #E8FFE8 !important;
        }


        /* =========================
           Headers / text
        ========================= */

        h1,
        h2,
        h3,
        h4,
        h5,
        h6 {
            color: #E8FFE8 !important;
            font-weight: 700 !important;
        }

        p,
        li,
        label {
            color: #E8FFE8;
        }

        small {
            color: #A5B8A5 !important;
        }

        .stCaption {
            color: #93A593 !important;
        }


        /* =========================
           Links
        ========================= */

        a {
            color: #39FF14 !important;
        }

        a:hover {
            color: #7CFF5B !important;
        }


        /* =========================
           Tabs
        ========================= */

        button[data-baseweb="tab"] {
            color: #A5B8A5 !important;
            background: transparent !important;
        }

        button[data-baseweb="tab"]:hover {
            color: #E8FFE8 !important;
        }

        button[data-baseweb="tab"][aria-selected="true"] {
            color: #39FF14 !important;
            border-bottom: 2px solid #39FF14 !important;
        }


        /* =========================
           Buttons
        ========================= */

        .stButton > button {
            background-color: #0A0A0A;
            color: #39FF14;
            border: 1px solid #39FF14;
            border-radius: 8px;
        }

        .stButton > button:hover {
            background-color: #102010;
            color: #7CFF5B;
            border-color: #7CFF5B;
        }

        .stButton > button[kind="primary"]:enabled {
            background-color: #39FF14;
        }

        .stButton > button[kind="primary"]:enabled * {
            color: #000000 !important;
        }

        .stButton > button[kind="primary"]:enabled:hover {
            background-color: #7CFF5B;
        }

        .stButton > button:disabled {
            color: #6B7D6B;
            border-color: #3A463A;
        }


        /* =========================
           Radio buttons
        ========================= */

        div[role="radiogroup"] label {
            color: #E8FFE8 !important;
        }


        /* =========================
           Inputs / dropdowns
        ========================= */

        div[data-baseweb="select"] > div {
            background-color: #050505 !important;
            border: 1px solid #242424 !important;
            color: #E8FFE8 !important;
        }

        div[data-baseweb="select"] input {
            color: #E8FFE8 !important;
        }

        input,
        textarea {
            background-color: #0A0A0A !important;
            color: #E8FFE8 !important;
        }


       /* =========================
        Multiselect chart-type tags
        ========================= */

        /* Entire selected tag */
        div[data-testid="stMultiSelect"] [data-baseweb="tag"],
        div[data-testid="stMultiSelect"] div[data-baseweb="tag"],
        div[data-testid="stMultiSelect"] span[data-baseweb="tag"] {
            background: #0B0B0B !important;
            background-color: #0B0B0B !important;
            background-image: none !important;

            border: 1px solid #39FF14 !important;
            border-radius: 6px !important;

            box-shadow: none !important;
        }

        /* All text inside the selected tag */
        div[data-testid="stMultiSelect"] [data-baseweb="tag"] *,
        div[data-testid="stMultiSelect"] [data-baseweb="tag"] span {
            color: #39FF14 !important;
            font-weight: 600 !important;
        }

        /* Close / X button */
        div[data-testid="stMultiSelect"] [data-baseweb="tag"] button {
            background: transparent !important;
            background-color: transparent !important;
            color: #39FF14 !important;
            border: none !important;
        }

        /* X icon */
        div[data-testid="stMultiSelect"] [data-baseweb="tag"] svg {
            fill: #39FF14 !important;
            color: #39FF14 !important;
        }

        /* Hover */
        div[data-testid="stMultiSelect"] [data-baseweb="tag"]:hover {
            background: #102010 !important;
            background-color: #102010 !important;
            border-color: #7CFF5B !important;
        }

        /* Main multiselect box */
        div[data-testid="stMultiSelect"] div[data-baseweb="select"] > div {
            background-color: #050505 !important;
            border: 1px solid #242424 !important;
        }


        /* =========================
           Dropdown menu
        ========================= */

        div[data-baseweb="popover"] {
            background-color: #080808 !important;
        }

        div[data-baseweb="menu"] {
            background-color: #080808 !important;
        }

        li[role="option"] {
            background-color: #080808 !important;
            color: #E8FFE8 !important;
        }

        li[role="option"]:hover {
            background-color: #102010 !important;
            color: #39FF14 !important;
        }

        li[role="option"][aria-selected="true"] {
            background-color: #0D1A0D !important;
            color: #39FF14 !important;
        }


        /* =========================
           Sliders
        ========================= */

        .stSlider * {
            color: #E8FFE8 !important;
        }

        div[data-testid="stSlider"] div[role="slider"] {
            background-color: #39FF14 !important;
            border-color: #39FF14 !important;
        }


        /* =========================
           Metric cards
        ========================= */

        div[data-testid="stMetric"] {
            background-color: #070707;
            border: 1px solid #1A1A1A;
            border-left: 3px solid #39FF14;
            padding: 12px;
            border-radius: 10px;
        }

        div[data-testid="stMetricLabel"] {
            color: #A5B8A5 !important;
        }

        div[data-testid="stMetricValue"] {
            color: #E8FFE8 !important;
            font-weight: 700;
        }


        /* =========================
           Containers / cards
        ========================= */

        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #030303;
            border-color: #1D1D1D !important;
            border-radius: 10px;
        }


        /* =========================
           Expanders
        ========================= */

        details {
            background-color: #050505 !important;
            border: 1px solid #1A1A1A !important;
            border-radius: 8px !important;
        }

        details summary {
            color: #E8FFE8 !important;
        }

        details summary:hover {
            color: #39FF14 !important;
        }


        /* =========================
           Dataframes / tables
        ========================= */

        .stDataFrame,
        .stTable {
            background-color: #050505;
            border-radius: 8px;
        }

        [data-testid="stDataFrame"] {
            border: 1px solid #1A1A1A;
            border-radius: 8px;
            overflow: hidden;
        }

        [data-testid="stDataFrame"] div {
            color: #E8FFE8 !important;
        }


        /* =========================
           Alerts / insight boxes
        ========================= */

        div[data-testid="stAlert"] {
            background-color: #071107 !important;
            border: 1px solid #1F6F1F !important;
            color: #E8FFE8 !important;
            border-radius: 8px;
        }

        div[data-testid="stAlert"] p {
            color: #DFFFF0 !important;
        }


        /* =========================
           File uploader
        ========================= */

        section[data-testid="stFileUploaderDropzone"] {
            background-color: #070707 !important;
            border: 1px dashed #39FF14 !important;
        }

        section[data-testid="stFileUploaderDropzone"] * {
            color: #E8FFE8 !important;
        }


        /* =========================
           Code blocks
        ========================= */

        code {
            color: #39FF14 !important;
        }

        pre {
            background-color: #050505 !important;
            border: 1px solid #1A1A1A !important;
            color: #E8FFE8 !important;
        }


        /* =========================
           Horizontal rules
        ========================= */

        hr {
            border-color: #1A1A1A !important;
        }


        /* =========================
           Scrollbars
        ========================= */

        ::-webkit-scrollbar {
            width: 10px;
            height: 10px;
        }

        ::-webkit-scrollbar-track {
            background: #050505;
        }

        ::-webkit-scrollbar-thumb {
            background: #292929;
            border-radius: 8px;
        }

        ::-webkit-scrollbar-thumb:hover {
            background: #39FF14;
        }

        </style>
        """,
        unsafe_allow_html=True,
    )


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Visift", page_icon="📊", layout="wide", initial_sidebar_state="expanded"
)


# ==================================================
# DISPLAY HELPERS
# ==================================================


def strength_color(strength):
    """
    Map recommendation strength to a
    Streamlit badge color.
    """

    colors = {
        "Excellent": "green",
        "Strong": "blue",
        "Moderate": "orange",
        "Weak": "gray",
        "Very weak": "red",
    }

    return colors.get(strength, "gray")


def format_semantic_type(value):
    """
    Convert semantic-type identifiers into
    clean display text.
    """

    return str(value).replace("_", " ").title()


# ==================================================
# DATA LOADING
# ==================================================


APP_DIR = Path(__file__).resolve().parent

UPLOAD_OPTION = "Upload your own file"
REOPEN_OPTION = "Reopen a saved analysis"


def plotly_config(title):
    """
    Chart toolbar settings. The camera button downloads a 2x PNG named after
    the chart (rendered in the browser; no server-side image export), with
    the chart's title in it even where the card shows the title as a heading
    (see visift.visualization.png_export and mount_png_titles).
    """

    return {
        "displaylogo": False,
        "responsive": True,
        "toImageButtonOptions": png_options(png_filename(title)),
    }


# Registered once: puts each chart's title into its downloaded PNG.
_PNG_TITLES = st.components.v2.component(
    "visift_png_titles", js=f"export default function () {{{PNG_TITLE_SCRIPT}}}"
)


def mount_png_titles():
    """Install the PNG title script in the page (idempotent, draws nothing)."""

    _PNG_TITLES(key="visift-png-titles")


_SCROLL_TO_TOP = st.components.v2.component(
    "visift_scroll_to_top",
    js="""export default function () {
        document.querySelector('[data-testid="stMain"]')?.scrollTo(0, 0);
    }""",
)


def export_csv_name():
    """File name the exported code reads (the sample's file or the upload)."""

    return st.session_state.get("export_csv_name", "data.csv")


def exported_code(chart, df):
    """
    chart_code for the data on screen. A reopened analysis has no CSV of its
    own: the code reads the .visift file it was reopened from, which holds the
    table exactly as analyzed, and says how that differs from the original.
    """

    name = export_csv_name()
    code = chart_code(chart, name, df)
    restore = st.session_state.get(RESTORE_KEY)

    if restore is None or restore["source_name"] != name:
        return code

    return code.replace(
        f"df = pd.read_csv({name!r})", "\n".join(reopened_data_lines(restore, df))
    )


def reopened_data_lines(restore, df):
    """The lines that load a reopened analysis's table in exported code."""

    source = restore["saved"]["source"]
    rows, columns = df.shape
    file_name = restore["file_name"]
    lines = [
        f"# The table exactly as Visift analyzed it ({rows:,} rows × {columns} "
        "columns),",
        f"# read from the saved analysis {file_name!r} (needs the visift package).",
    ]

    if source["rows_in_file"] > rows:
        lines.append(
            f"# It is a random sample of {rows:,} of the {source['rows_in_file']:,} "
            f"rows in {source['name']!r}."
        )

    if source["columns_in_file"] > columns:
        lines.append(
            f"# It has {columns} of the {source['columns_in_file']} columns in "
            f"{source['name']!r}."
        )

    if restore["saved"]["notices"]:
        lines.append(
            f"# Visift cleaned values in {source['name']!r} when loading it (see the "
            "notices), so that file differs from this table."
        )

    return [
        *lines,
        "from visift.session_file import loads_session",
        "",
        f'with open({file_name!r}, "rb") as file:',
        '    df = loads_session(file.read())["df"]',
    ]


# One-click sample datasets: label -> (file, outcome to preselect, hook, credit).
SAMPLES = {
    "Palmer Penguins": (
        "src/visift/samples/penguins.csv",
        "species",
        "A relationship that flips within species (Simpson's paradox).",
        "Gorman, Williams & Fraser (2014), palmerpenguins, CC0.",
    ),
    "Titanic": (
        "src/visift/samples/titanic.csv",
        "survived",
        "Who survived?",
        "titanic3 by Thomas Cason, from hbiostat.org/data courtesy of "
        "Vanderbilt Biostatistics.",
    ),
    "Bike Sharing (daily)": (
        "src/visift/samples/bike_sharing_day.csv",
        "cnt",
        "What drives daily rentals?",
        "Fanaee-T (2013), UCI Machine Learning Repository, CC BY 4.0.",
    ),
    "Bank Marketing (5,000-row sample)": (
        "src/visift/samples/bank_marketing_sample.csv",
        "y",
        "Who subscribes to a term deposit?",
        "Moro, Rita & Cortez (2014), UCI Machine Learning Repository, CC BY 4.0.",
    ),
    "Synthetic sales": (
        "synthetic_sales.csv",
        None,
        "Generated data with planted relationships.",
        "Generated by scripts/generate_synthetic_sales.py.",
    ),
}

DEFAULT_SAMPLE = "Palmer Penguins"

# Short names for shareable links: ?dataset=titanic&target=survived
SAMPLE_SLUGS = {
    "Palmer Penguins": "penguins",
    "Titanic": "titanic",
    "Bike Sharing (daily)": "bike",
    "Bank Marketing (5,000-row sample)": "bank",
    "Synthetic sales": "sales",
}
NO_TARGET = "none"


def link_request():
    """
    (sample label, target) asked for by the page URL, read once per session
    so later choices aren't overridden. target is None when absent and
    NO_TARGET for an explicit ?target=none.
    """

    if "link_request" not in st.session_state:
        by_slug = {slug: label for label, slug in SAMPLE_SLUGS.items()}
        label = by_slug.get(str(st.query_params.get("dataset", "")).lower())
        target = st.query_params.get("target") if label else None
        st.session_state["link_request"] = (label, target)

    return st.session_state["link_request"]


def update_link(source_name, target):
    """Keep the URL in step with the view (samples only: never a file name)."""

    slug = SAMPLE_SLUGS.get(source_name)

    if slug is None:
        st.query_params.clear()
        return

    wanted = {"dataset": slug, "target": target if target is not None else NO_TARGET}

    if dict(st.query_params) != wanted:
        st.query_params.from_dict(wanted)


@st.cache_data(show_spinner=False)
def read_sample(path):
    return pd.read_csv(APP_DIR / path)


# Said wherever data is uploaded or saved. It promises no time: Streamlit keeps a
# closed session for a while, in case the browser comes back.
RETENTION = (
    "What you upload stays in that server's memory while it is on screen or being "
    "checked, and isn't removed at once when you replace it or close the tab. A "
    "summary of each column can stay until the server restarts."
)
UPLOAD_NOTE = (
    "Your data is analyzed on the server running Visift, not in your browser. "
    + RETENTION
)


def chosen_file(label, key, **options):
    """
    st.file_uploader, without another copy of the file in memory: the widget
    returns a copy at every rerun, and session state has the file itself.
    """

    copied = st.file_uploader(label, key=key, **options)

    if copied is None:  # also when the server no longer has the file
        st.session_state.pop(READ_KEY, None)
        return None

    return st.session_state.get(key, copied)


# Session keys of what was read from the file in the uploader, and of the lock for
# reading it (see read_once).
READ_KEY = "read_files"
READING_KEY = "reading_files"


def read_once(file, read, sheet=None):
    """
    What read() gives for a chosen file, kept in the session because every rerun
    asks for it. No other session shares it or can push it out.

    Only the last file is kept (of a workbook, the default sheet, None, and the one
    chosen last). The rest is dropped before a file is read, so that memory holds no
    table that isn't on screen or being checked.
    """

    # Using the app while a file is read starts the next run beside this one. That
    # run waits here instead of reading the file too. If it was stopped as well by
    # then, it ends at the next line, without dropping what a later run has read.
    with st.session_state.setdefault(READING_KEY, threading.Lock()):
        kept = st.session_state.setdefault(READ_KEY, {})
        key = (file.file_id, sheet)

        if key not in kept:
            for other in list(kept):
                if other[0] != file.file_id or None not in (other[1], sheet):
                    del kept[other]

            # Changed in place: Streamlit can interrupt a run at any use of the
            # session, and what was read is then still there for the next run.
            kept[key] = read()

        return kept[key]


def read_upload(file, sheet=None):
    def read():
        return load_table(file.getvalue(), file.name, sheet=sheet)

    return read_once(file, read, sheet)


def show_upload_error(error):
    st.error(error.message)

    if error.hint:
        st.caption(error.hint)

    with st.expander("Technical details"):
        st.code(error.detail or error.message, language=None)


# Session key of the notices from loading the current upload (none for samples).
LOAD_NOTICES_KEY = "load_notices"
# Session key of where the current data came from, for Save analysis:
# {"name", "kind" ("sample" or "upload"), "rows_in_file", "columns_in_file"}.
LOADED_SOURCE_KEY = "loaded_source"
# Session key of which load the current data came from (upload, sheet, sample
# or reopened file), so a prepared saved analysis is never offered for other
# data. Not written to the file.
LOADED_ID_KEY = "loaded_id"


# Session key of the analysis on screen: its data and settings after each
# complete run, so that a refused file can leave it as it is.
CURRENT_KEY = "current_analysis"
# Session key of the analysis kept on screen while another file is chosen, checked
# or refused: a copy of CURRENT_KEY's record from that moment, plus the refused
# file's id. An analyzed upload is shown this way too.
KEPT_KEY = "kept_analysis"


def remember_current_analysis(
    df, source_name, restore, target, filters, recommendations
):
    # Starts an empty board if this dataset has none yet.
    board_pins(st.session_state.get("export_csv_name", ""))

    st.session_state[CURRENT_KEY] = {
        # A reopened analysis already keeps its table; don't keep a second one.
        "df": df if restore is None else restore["saved"]["df"],
        "source_name": source_name,
        "target": target,
        "filters": filters,
        # What no filtering looks like here, to tell which filters were set.
        "unfiltered": fit_filters(NO_FILTERS, recommendations)[0],
        "types": type_overrides(source_name),
        "show_all": bool(st.session_state.get(show_all_key(source_name))),
        # Another file can start loading, and set these, without reaching the
        # screen. The board is the live one, so later pins are in it.
        "loaded": {
            LOAD_NOTICES_KEY: st.session_state.get(LOAD_NOTICES_KEY),
            LOADED_SOURCE_KEY: st.session_state.get(LOADED_SOURCE_KEY),
            LOADED_ID_KEY: st.session_state.get(LOADED_ID_KEY),
            # None unless this is a reopened analysis: an earlier one's record
            # would keep its table in memory.
            RESTORE_KEY: restore,
            "board": st.session_state["board"],
        },
    }


def keep_current_analysis(refused_id=None, note=True):
    """
    Stay on the analysis that was on screen, with its outcome, filters, types and
    pins. Returns what load_data does; stops the script if there was no analysis.
    note: say that it is still shown.

    The record is copied once per refused file, because the filter widgets start
    from it and must not restart when the user changes them.
    """

    kept = st.session_state.get(KEPT_KEY)
    current = st.session_state.get(CURRENT_KEY)

    if (
        kept is None
        or refused_id not in (None, kept["refused_id"])
        # An upload was analyzed since.
        or kept["loaded"][LOADED_ID_KEY] != current["loaded"][LOADED_ID_KEY]
    ):
        if current is None:
            st.stop()

        kept = {
            **current,
            "filters": {**current["filters"], "key": f"kept::{uuid.uuid4().hex}"},
            "refused_id": refused_id,
        }
        # A saved analysis of the same name may have replaced these without
        # reaching the screen; an upload that was just analyzed sets them here.
        name = kept["source_name"]
        st.session_state.setdefault("type_overrides", {})[name] = kept["types"]
        st.session_state[show_all_key(name)] = kept["show_all"]
        # Last: if the run is interrupted before this, the next one starts over.
        st.session_state[KEPT_KEY] = kept

    st.session_state.update(kept["loaded"])

    if note:
        st.caption(f"Your current analysis is still shown: {kept['source_name']}")

    return (kept["df"], kept["source_name"], kept["target"])


def load_upload(area):
    """
    Upload widget plus everything around it: sheet choice for workbooks, friendly
    errors, and in area the preview where the table is checked before it is
    analyzed (see UPLOAD PREVIEW below). Returns the analysis to show as
    load_data does: the current one, until an upload has been analyzed. Stops the
    script if there is none yet.
    """

    uploaded_file = chosen_file(
        "Upload a file",
        key="uploaded_file",
        type=[
            "csv",
            "tsv",
            "txt",
            "xlsx",
            "xlsm",
            "json",
            "jsonl",
            "ndjson",
            "parquet",
        ],
        help=(
            "CSV, TSV, TXT (comma, semicolon, tab or pipe separated), Excel "
            f".xlsx, JSON / JSON Lines or Parquet, up to {MAX_UPLOAD_MB} MB. Files over 100,000 rows are "
            "analyzed on a random sample."
        ),
    )
    st.caption(UPLOAD_NOTE)

    if uploaded_file is None:
        st.info("Upload a CSV or Excel file to begin.")
        drop_draft()

        return keep_current_analysis()

    draft = st.session_state.get(DRAFT_KEY)

    if draft is not None and draft["file"][0] != uploaded_file.file_id:
        draft = None  # or its table would still be in memory while the next is read
        drop_draft()

    # Load with Visift's default choice first (for workbooks: the first sheet
    # that holds a table). Even if that fails, the sheet picker is shown
    # before the error, so a different sheet can always be chosen.
    try:
        table = read_upload(uploaded_file)
        error = None
        sheet_names = table["sheet_names"]
        default_sheet = table["sheet"]
    except UploadError as caught:
        table = None
        error = caught
        sheet_names = caught.sheet_names
        default_sheet = sheet_names[0] if sheet_names else None

    sheet = default_sheet

    if len(sheet_names) > 1:
        sheet = st.selectbox(
            "Sheet",
            options=sheet_names,
            index=sheet_names.index(default_sheet),
            key=f"sheet::{uploaded_file.name}",
        )

        if table is None or sheet != table["sheet"]:
            try:
                table = read_upload(uploaded_file, sheet)
                error = None
            except UploadError as caught:
                table = None
                error = caught

    if table is None:
        show_upload_error(error)
        drop_draft()

        return keep_current_analysis((uploaded_file.file_id, sheet))

    file = (uploaded_file.file_id, table["sheet"])
    draft = st.session_state.get(DRAFT_KEY)

    if draft is None or draft["file"] != file:
        drop_draft()
        draft = new_draft(file, table, uploaded_file.name)
        st.session_state[DRAFT_KEY] = draft

    # Three places: what replaces a panel in its own place, in the same run, can
    # keep parts of it.
    clicked_area, analyzing_area, area = area.empty(), area.empty(), area.empty()

    if draft["open"] and preview_clicked(draft):
        with clicked_area.container():
            draft_panel(draft)

        clicked_area.empty()

        if draft["open"] and not draft["analyzing"]:  # the choices have a problem
            set_choices(draft, **draft["choices"])

    if draft["analyzing"]:
        with analyzing_area.container():
            progress_area = draft_panel(draft)

        analyze_draft(draft, progress_area)

        if draft["open"]:  # it failed: the choices can be changed again
            analyzing_area.empty()
            set_choices(draft, **draft["choices"])
        else:
            # Analyze was far down the page. Show the new analysis from its start,
            # where anything that couldn't be carried over is listed.
            with analyzing_area:
                _SCROLL_TO_TOP(key=f"scroll-to-top::{draft['widgets']}")

    on_screen = is_on_screen(draft)

    if draft["open"]:
        with area.container():
            display_upload_preview()

        st.info(f"Check {draft['name']} on the page, then click **Analyze**.")
    else:
        if on_screen:
            for notice in draft["notices"]:
                st.caption(f"ℹ️ {notice}")

        if draft["messages"]:
            area.warning(
                "Some settings couldn't be carried over:\n"
                + "\n".join(f"- {message}" for message in draft["messages"]),
                icon="⚠️",
            )

        st.button(
            "Change columns, types or outcome" if on_screen else "Check this file",
            on_click=change_draft,
            args=(open_draft, draft["file"]),
        )

    return keep_current_analysis(note=draft["open"] or not on_screen)


def load_data(area):
    """
    Sidebar dataset picker: one-click samples, an uploaded file (checked in area
    before it is analyzed) or a saved analysis.

    Returns (df, source_name, outcome to preselect or None).
    """

    with st.sidebar:
        st.header("Dataset")

        options = [*SAMPLES, UPLOAD_OPTION, REOPEN_OPTION]
        requested, _ = link_request()

        choice = st.selectbox(
            "Choose a dataset",
            options=options,
            index=options.index(requested or DEFAULT_SAMPLE),
        )

        if choice == UPLOAD_OPTION:
            return load_upload(area)

        drop_draft()

        if choice == REOPEN_OPTION:
            return load_saved_analysis()

        # A sample needs nothing of the files that were open before.
        for key in (KEPT_KEY, READ_KEY, RESTORE_KEY):
            st.session_state.pop(key, None)

        st.session_state[LOAD_NOTICES_KEY] = []

        path, outcome, hook, credit = SAMPLES[choice]

        requested, requested_target = link_request()
        if choice == requested and requested_target is not None:
            outcome = None if requested_target == NO_TARGET else requested_target

        st.caption(f"{hook}  \n*{credit}*")

        try:
            df = read_sample(path)

        except FileNotFoundError:
            st.error(f"{path} could not be found.")

            st.stop()

    st.session_state[LOADED_SOURCE_KEY] = {
        "name": choice,
        "kind": "sample",
        "rows_in_file": len(df),
        "columns_in_file": df.shape[1],
    }
    st.session_state[LOADED_ID_KEY] = ("sample", choice)

    return (df, choice, outcome)


# ==================================================
# UPLOAD PREVIEW (check a table before it is analyzed)
# States, rules and acceptance criteria: docs/upload_preview.md
# ==================================================

# Session key of the draft: an uploaded table, and the columns, types and outcome
# chosen for it so far. The analysis on screen, and what it saves, never read it.
DRAFT_KEY = "upload_draft"
AS_INFERRED = "As inferred"
PREVIEW_ROWS = 100


def new_draft(file, table, name):
    draft = {
        "file": file,
        "name": name,
        "df": table["df"],
        # The same table, even from another upload, keeps its pins and filters.
        "table_id": table_key(table["df"]),
        "notices": list(table["notices"]),
        "source": {
            "name": name,
            "kind": "upload",
            "rows_in_file": table["rows_in_file"],
            "columns_in_file": table["df"].shape[1],
        },
        "table_ids": {},  # of analyses that aren't from an upload, once compared
        "profiles": {},  # column: its inferred profile, once read
        "problems": {},  # (column, type): why it doesn't fit, once checked
    }
    open_draft(draft)

    return draft


def current_analysis_of(draft):
    """
    The analysis on screen if it is of the draft's table, else None. It can also
    be a sample or a reopened analysis with the same data.
    """

    current = st.session_state.get(CURRENT_KEY)

    if current is None:
        return None

    kind, loaded = current["loaded"][LOADED_ID_KEY][:2]

    if kind == "upload":  # the whole table's id, also if columns were left out
        table_id = loaded
    else:
        table_ids = draft["table_ids"]

        if (kind, loaded) not in table_ids:
            table_ids[kind, loaded] = table_key(current["df"])

        table_id = table_ids[kind, loaded]

    return current if table_id == draft["table_id"] else None


def is_on_screen(draft):
    """Whether the analysis on screen came from checking this upload's table."""

    current = st.session_state.get(CURRENT_KEY)

    return current is not None and current["loaded"][LOADED_ID_KEY][:2] == (
        "upload",
        draft["table_id"],
    )


def open_draft(draft):
    """Start choosing: from the analysis of this table, or from what is inferred."""

    draft.update(open=True, analyzing=False, error=None, messages=[])
    current = current_analysis_of(draft)

    if current is None:
        set_choices(draft, list(draft["df"].columns[:MAX_COLUMNS]), {}, None)
    else:
        set_choices(
            draft, list(current["df"].columns), current["types"], current["target"]
        )


def set_choices(draft, columns, types, target):
    """Start the preview's widgets from these choices."""

    draft["start"] = {"columns": columns, "types": dict(types), "target": target}
    draft["choices"] = dict(draft["start"])
    # New widget keys: the old widgets hold edits made since the last start.
    draft["widgets"] = uuid.uuid4().hex


def clear_columns(draft):
    choices = draft["choices"]
    set_choices(draft, [], choices["types"], choices["target"])


def close_draft(draft):
    draft.update(open=False, analyzing=False)


def change_draft(change, file):
    """
    change(draft), as a button's on_click, if the draft is still of this file. Not
    with the draft itself as an argument: Streamlit keeps those after the button is
    gone, and the draft's table with them.
    """

    draft = st.session_state.get(DRAFT_KEY)

    if draft is not None and draft["file"] == file:
        change(draft)


def drop_draft():
    """Forget the draft, and say so if it was still open."""

    draft = st.session_state.pop(DRAFT_KEY, None)

    if draft is not None and draft["open"]:
        st.toast(f"{draft['name']} was closed without being analyzed.")


def draft_problems(draft):
    """What has to be decided before the draft can be analyzed, as sentences."""

    df, choices = draft["df"], draft["choices"]
    columns, types, target = choices["columns"], choices["types"], choices["target"]
    problems = []

    if len(columns) < min(2, df.shape[1]):
        least = "two columns" if df.shape[1] > 1 else "one column"
        problems.append(f"Pick at least {least} to analyze.")

    if len(columns) > MAX_COLUMNS:
        problems.append(
            f"{len(columns)} columns are picked. Visift analyzes up to {MAX_COLUMNS} "
            f"at a time, so clear {len(columns) - MAX_COLUMNS} more."
        )

    for column in columns:
        if column in types:
            key = (column, types[column])

            if key not in draft["problems"]:
                draft["problems"][key] = type_problem(df, *key)

            if draft["problems"][key] is not None:
                problems.append(draft["problems"][key])

    if target is not None and target not in columns:
        problems.append(
            f"Your outcome “{target}” isn't among the columns to analyze. Pick the "
            "column again, or choose another outcome or None."
        )
    elif target is not None and target not in target_columns(draft_profile(draft)):
        kind = types.get(target, draft["profiles"][target]["semantic_type"])
        problems.append(
            f"Your outcome “{target}” is set to {format_semantic_type(kind)}, which "
            "can't be an outcome. Change its type, or choose another outcome or None."
        )

    return problems


def draft_profile(draft):
    """The picked columns' profile, with the types chosen for them."""

    types = draft["choices"]["types"]

    return {
        "column_profiles": [
            {
                **draft["profiles"][column],
                "semantic_type": types.get(
                    column, draft["profiles"][column]["semantic_type"]
                ),
            }
            for column in draft["choices"]["columns"]
        ]
    }


def read_types(draft):
    """Infer the picked columns' types, each once: a wide table takes long."""

    unread = [c for c in draft["choices"]["columns"] if c not in draft["profiles"]]

    if unread:
        with st.spinner("Reading the column types..."):
            profile = profile_data(draft["df"][unread])

        draft["profiles"].update(zip(unread, profile["column_profiles"], strict=True))


def column_picker(draft):
    """The table of columns: which to analyze, and how to treat each."""

    df, start = draft["df"], draft["start"]
    names = list(df.columns)
    labels = {format_semantic_type(t): t for t in OVERRIDE_TYPES}
    profiles = [draft["profiles"].get(name) for name in names]

    def inferred(profile):
        if profile is None:
            return "Read when picked"

        note = f" ({profile['type_note']})" if "type_note" in profile else ""
        return format_semantic_type(profile["semantic_type"]) + note

    edited = st.data_editor(
        pd.DataFrame(
            {
                "Use": [name in set(start["columns"]) for name in names],
                "Column": [str(name) for name in names],
                "Inferred type": [inferred(profile) for profile in profiles],
                "Treat as": [
                    format_semantic_type(start["types"][name])
                    if name in start["types"]
                    else AS_INFERRED
                    for name in names
                ],
                "Missing": [
                    None if p is None else f"{p['missing_percent']:.1f}%"
                    for p in profiles
                ],
                "Unique": [None if p is None else p["unique_count"] for p in profiles],
            }
        ),
        key=f"draft_columns::{draft['widgets']}",
        num_rows="fixed",
        hide_index=True,
        width="stretch",
        height=35 * min(len(names) + 1, 14) + 3,
        disabled=draft["analyzing"] or ["Column", "Inferred type", "Missing", "Unique"],
        column_config={
            "Use": st.column_config.CheckboxColumn(width=62, pinned=True),
            "Column": st.column_config.TextColumn(width=110, pinned=True),
            "Inferred type": st.column_config.TextColumn(width=130),
            "Treat as": st.column_config.SelectboxColumn(
                options=[AS_INFERRED, *labels], required=True, width=150
            ),
            "Missing": st.column_config.TextColumn(width=70),
            "Unique": st.column_config.NumberColumn(width=70),
        },
    )
    draft["choices"]["columns"] = [
        name for name, use in zip(names, edited["Use"], strict=True) if use
    ]
    draft["choices"]["types"] = {
        name: labels[label]
        for name, label in zip(names, edited["Treat as"], strict=True)
        if label != AS_INFERRED
    }


def target_picker(draft):
    """The outcome for this table. One that isn't available stays selected."""

    key = f"draft_target::{draft['widgets']}"
    chosen = st.session_state.get(key, draft["start"]["target"])
    profile = draft_profile(draft)
    options = [None, *target_columns(profile)]

    if chosen not in options:
        options.append(chosen)

    draft["choices"]["target"] = st.selectbox(
        "Outcome for this table (optional)",
        options=options,
        index=options.index(draft["start"]["target"])
        if draft["start"]["target"] in options
        else 0,
        key=key,
        format_func=target_name,
        help="The column you want to explain. You can also pick it after analyzing.",
        disabled=draft["analyzing"],
    )
    suggested_target_caption(profile)


@st.fragment
def display_upload_preview():
    """
    The draft's table and choices, above the analysis on screen. A fragment:
    editing reruns only this part, so it can't touch that analysis.
    """

    draft = st.session_state.get(DRAFT_KEY)

    if draft is not None and draft["open"] and not draft["analyzing"]:
        draft_panel(draft)

        if draft["analyzing"] or not draft["open"]:
            st.rerun()


def preview_clicked(draft):
    """
    Whether Analyze or Cancel was clicked, for a run of the whole page. A click
    normally runs only the preview, which then restarts the page. But it can also
    arrive together with a change elsewhere, if Streamlit's fast reruns are off.
    The page must not be restarted then: before the rest of it is drawn, older
    versions of Streamlit (1.57 is one) would forget the current analysis's
    outcome and filters.
    """

    return any(
        st.session_state.get(f"draft_{button}::{draft['widgets']}")
        for button in ("analyze", "cancel")
    )


def draft_panel(draft):
    """
    The draft's table and choices, then Analyze and Cancel. While the draft is
    being analyzed the choices can't be changed, and the place of the buttons is
    returned for the progress, so it appears where the user clicked.
    """

    analyzing = draft["analyzing"]
    df = draft["df"]
    current = st.session_state.get(CURRENT_KEY)

    with st.container(border=True):
        st.subheader("Check your data")
        sheet = f" · sheet “{draft['file'][1]}”" if draft["file"][1] else ""
        st.caption(
            f"**{draft['name']}**{sheet} · {len(df):,} rows · {df.shape[1]} columns. "
            "Nothing is analyzed until you click **Analyze**."
        )

        for notice in draft["notices"]:
            st.caption(f"ℹ️ {notice}")

        read_types(draft)

        rows = min(PREVIEW_ROWS, len(df))
        st.markdown(f"**First {rows} rows**" if rows < len(df) else "**All rows**")
        st.dataframe(
            build_display_preview(
                df, {"column_profiles": draft["profiles"].values()}, rows=rows
            ),
            width="stretch",
            height=min(35 * (rows + 1) + 3, 248),
            hide_index=True,
        )

        st.markdown("**Columns to analyze**")

        if df.shape[1] > MAX_COLUMNS:
            st.caption(
                f"This table has {df.shape[1]} columns. Wide tables are slow to "
                f"analyze, so Visift uses up to {MAX_COLUMNS} at a time."
            )
            st.button(
                "Clear all",
                on_click=change_draft,
                args=(clear_columns, draft["file"]),
                disabled=analyzing,
                key=f"draft_clear::{draft['widgets']}",
            )

        column_picker(draft)
        read_types(draft)
        st.caption(
            "**Treat as** changes how a column is charted, not its values. "
            "Double-click a cell to change it; on a narrow screen, swipe the table "
            "sideways to reach it."
        )

        with st.expander("What the types mean"):
            st.markdown(
                "\n".join(
                    f"- **{format_semantic_type(t)}:** {meaning}"
                    for t, meaning in OVERRIDE_TYPES.items()
                )
            )

        target_picker(draft)

        problems = draft_problems(draft)
        for problem in problems:
            st.error(problem)

        unused = [
            str(c)
            for c in draft["choices"]["types"]
            if c not in draft["choices"]["columns"]
        ]
        if unused:
            st.caption(
                f"The type you set for {', '.join(unused)} isn't used, because the "
                "column isn't picked."
            )

        if current is not None:
            st.caption(replacing_caption(draft, current))

        if analyzing:
            return st.container()

        if draft["error"] is not None:
            st.error(
                f"{draft['name']} couldn't be analyzed. Your choices are kept: "
                "change the columns or types and try again, or cancel."
            )
            with st.expander("Technical details"):
                st.code(draft["error"], language=None)

        with st.container(horizontal=True):
            analyze_clicked = st.button(
                "Analyze",
                type="primary",
                disabled=bool(problems),
                key=f"draft_analyze::{draft['widgets']}",
            )
            cancel_clicked = st.button(
                "Cancel", key=f"draft_cancel::{draft['widgets']}"
            )

        if cancel_clicked:
            close_draft(draft)
        elif analyze_clicked and not problems:
            # If the analysis fails, the widgets start again from these choices.
            set_choices(draft, **draft["choices"])
            draft.update(analyzing=True, error=None)


def replacing_caption(draft, current):
    """What Analyze does to the analysis on screen."""

    name = current["source_name"]
    pins = len(current["loaded"]["board"]["pins"])
    text = f"{name} stays on screen below until the new analysis is ready."

    if current_analysis_of(draft) is not None:
        return text + (
            " Pinned charts that still exist are kept, with their new scores."
            if pins
            else ""
        )

    if pins:
        charts = "1 pinned chart" if pins == 1 else f"{pins} pinned charts"
        text += (
            f" Analyzing clears its {charts}; click **Save analysis** in the sidebar "
            "first to keep them."
        )

    return text


def analyze_draft(draft, area):
    """
    Analyze the draft, with the progress in area. Nothing on screen or in the
    session's settings changes unless this succeeds; if it fails, the draft opens
    again with the reason.
    """

    choices = draft["choices"]
    columns, types, target = choices["columns"], choices["types"], choices["target"]
    types = {column: types[column] for column in columns if column in types}
    df = draft["df"]

    if len(columns) < df.shape[1]:
        df = df[columns]

    with area:
        progress_bar = st.progress(0.0, text=f"Analyzing {draft['name']}...")
        st.button(
            "Cancel",
            on_click=change_draft,
            args=(close_draft, draft["file"]),
            key="cancel_analyzing",
        )

    def show_progress(stage, fraction):
        progress_bar.progress(
            min(max(fraction, 0.0), 1.0), text=f"{draft['name']}: {stage}..."
        )

    try:
        profile = profile_data(df, tuple(sorted(types.items())))

        if target is not None and target not in target_columns(profile):
            raise ValueError(f"{target!r} can't be an outcome")

        # Cached, so showing it below doesn't analyze the table again.
        result = analyze_dataset(df, target, progress=show_progress, types=types)
        replacement, messages = analyzed_upload(draft, df, types, target, result)
    except Exception as error:
        draft.update(analyzing=False, error=f"{type(error).__name__}: {error}")
    else:
        # The whole replacement, in one step: Streamlit can interrupt a run at any
        # use of the session, so there is only one. keep_current_analysis then
        # shows the new record, with new widgets.
        st.session_state[CURRENT_KEY] = replacement
        close_draft(draft)
        draft["messages"] = messages


def analyzed_upload(draft, df, types, target, result):
    """
    The record of an analyzed draft, which replaces the one on screen (see
    remember_current_analysis), and what of that one couldn't be carried over.
    Pins and filters carry over only from an analysis of the same table, where
    they fit the new columns and types.
    """

    _, _, recommendations, _, _, _, paradoxes, distributions = result
    old = st.session_state.get(CURRENT_KEY)
    same_table = current_analysis_of(draft) is not None
    wanted = NO_FILTERS
    pins = []
    messages = [
        f"The type set for {column} was dropped, because the column isn't analyzed."
        for column in draft["choices"]["types"]
        if column not in types
    ]

    if old is not None:
        available = (
            available_pins(recommendations, paradoxes, distributions)
            if same_table
            else {}
        )

        for pin in old["loaded"]["board"]["pins"]:
            snapshot = available.get((pin["kind"], chart_key(pin["chart"])))

            if snapshot is not None:
                pins.append(snapshot)
                continue

            why = (
                "isn't generated with these columns and types"
                if same_table
                else f"belongs to {old['source_name']}"
            )
            messages.append(
                f"Pinned chart “{pin_title(old['df'], pin)}” {why}, so it was "
                "removed from the board."
            )

        # Those the user set, up to now: the record is from the last full run.
        wanted = {
            name: None if is_default(value, old["unfiltered"][name]) else value
            for name, value in latest_filters(old).items()
        }

        if not same_table and wanted != NO_FILTERS:
            wanted = NO_FILTERS
            messages.append(
                f"The filters set for {old['source_name']} were reset for this table."
            )

    filters, changed = fit_filters(wanted, recommendations)

    replacement = {
        "df": df,
        "source_name": draft["name"],
        "target": target,
        "filters": filters,
        "unfiltered": fit_filters(NO_FILTERS, recommendations)[0],
        "types": types,
        "show_all": same_table and old["show_all"],
        "loaded": {
            LOAD_NOTICES_KEY: list(draft["notices"]),
            LOADED_SOURCE_KEY: draft["source"],
            # A new last part for every analysis, so its outcome picker is new.
            LOADED_ID_KEY: ("upload", draft["table_id"], uuid.uuid4().hex),
            RESTORE_KEY: None,
            "board": {"dataset": draft["name"], "pins": pins},
        },
    }

    return replacement, messages + changed


def is_default(value, default):
    """Chart types can be listed in another order."""

    if isinstance(default, list):
        return set(value) == set(default)

    return value == default


def latest_filters(current):
    """The current analysis's filters, with changes made since its last full run."""

    kept = st.session_state.get(KEPT_KEY)
    filters = current["filters"]

    if kept is None:
        return filters

    # The filter widgets' keys, see recommendation_controls.
    return {
        name: st.session_state.get(f"{name}::{kept['filters']['key']}", value)
        for name, value in filters.items()
    }


# ==================================================
# ENGINE
# ==================================================


def table_key(df):
    """
    Identifies a table by its data and schema: the column names and types, every
    value in its row, and which cells are empty. Streamlit's own hash of a
    DataFrame reads only a 10,000-row sample from 50,000 rows up, so two different
    files could share a cache entry.
    """

    columns = [df.index.to_series(), *(df.iloc[:, i] for i in range(df.shape[1]))]

    return tuple(map(str, df.columns)), tuple(map(column_key, columns))


def column_key(column):
    """
    Identifies a column by its type, its values in order, and which are missing.

    Texts are hashed as Arrow stores them, by their lengths and their UTF-8 end to
    end. pandas would make Python strings of the whole column to hash it, at 4 bytes
    per character in a text with an emoji, and copy them.
    """

    if isinstance(column.dtype, pd.CategoricalDtype):
        # Their order, and categories that no row has, change an analysis too.
        categories = column.cat.categories.to_series()
        kind = f"category, ordered: {column.cat.ordered}"
        return kind, column_key(categories), column_key(column.cat.codes)

    values, sizes = hashlib.sha256(), hashlib.sha256()

    if column.dtype == object or pd.api.types.is_string_dtype(column):
        # Where the parts end can differ for the same data, but not the hashes.
        for texts, bytes_each in text_parts(column):
            values.update(texts)
            sizes.update(bytes_each)
    else:
        values.update(pd.util.hash_pandas_object(column, index=False).to_numpy())

    missing = hashlib.sha256(column.isna().to_numpy())

    return value_types(column), *(h.hexdigest() for h in (values, sizes, missing))


KEY_PART_BYTES = 1 << 20


def text_parts(column):
    """
    The UTF-8 of a column's texts, end to end, and how many bytes each one has (0 if
    missing). In parts of about KEY_PART_BYTES at most, or of one text.
    """

    if getattr(column.dtype, "storage", None) == "python":
        column = column.astype(object)

    if column.dtype == object:
        texts = (v for v in column.to_numpy() if isinstance(v, (str, bytes)))
        size = sum(map(len, texts))
    else:
        size = column.memory_usage(index=False)

    if size > KEY_PART_BYTES and len(column) > 1:
        # Half the limit on average; a part with longer texts is split again.
        rows = max(1, len(column) * KEY_PART_BYTES // (2 * size))
        for start in range(0, len(column), rows):
            yield from text_parts(column.iloc[start : start + rows])

    elif column.dtype == object:
        texts = column.to_numpy(copy=True)
        texts[column.isna().to_numpy()] = ""
        try:
            texts = list(map(str.encode, texts))
        except TypeError:  # not only text
            texts = list(map(value_text, texts))
        yield b"".join(texts), np.fromiter(map(len, texts), "int64", len(texts))

    else:
        texts = pa.array(column, from_pandas=True)
        if isinstance(texts, pa.ChunkedArray):
            texts = texts.combine_chunks()
        texts = texts.cast(pa.large_binary()).fill_null(b"")
        _, ends, data = texts.buffers()
        ends = np.frombuffer(ends, "int64", len(texts) + 1, 8 * texts.offset)
        yield (data or b"")[ends[0] : ends[-1]], np.diff(ends)


def value_text(value):
    """The text of a value in a mixed column, whose type is in value_types."""

    hash(value)  # raises for a list or an array, whose text can leave values out

    return value if isinstance(value, bytes) else str(value).encode()


def value_types(column):
    """
    The column's type; for a mixed column, also each value's, as the number 1 and
    the text "1" have the same text.
    """

    if column.dtype != object:
        return str(column.dtype)

    kind = pd.api.types.infer_dtype(column)

    if kind.startswith("mixed"):
        names = "|".join(type(value).__name__ for value in column)
        kind = hashlib.sha256(names.encode()).hexdigest()

    return f"object: {kind}"


@st.cache_data(show_spinner=False, max_entries=16, hash_funcs={pd.DataFrame: table_key})
def profile_data(df, types=()):
    """
    Profile the dataset (cached; needed before analysis for the target picker).
    types: the user's type overrides as sorted (column, type) pairs.
    """

    return profile_dataset(df, dict(types))


ANALYSIS_CACHE_SIZE = 4


def analyze_dataset(df, target=None, progress=None, types=None):
    """
    Run the full recommendation pipeline.

    Results are cached per session so changing interface filters does not
    rerun the analysis. This is a plain session-state cache rather than
    st.cache_data because the progress callback updates a Streamlit element
    created outside the function, which st.cache_data forbids
    (CacheReplayClosureError on a real server).
    """

    key = (table_key(df), target, tuple(sorted((types or {}).items())))

    cache = st.session_state.setdefault("_visift_analysis_cache", {})

    if key in cache:
        return cache[key]

    start = time.perf_counter()

    analysis = analyze(df, target=target, progress=progress, types=types)

    elapsed = time.perf_counter() - start

    result = (
        analysis["profile"],
        analysis["candidates"],
        analysis["recommendations"],
        analysis["notes"],
        analysis["noted_charts"],
        elapsed,
        analysis["paradoxes"],
        analysis["distributions"],
    )

    while len(cache) >= ANALYSIS_CACHE_SIZE:
        cache.pop(next(iter(cache)))

    cache[key] = result

    return result


# ==================================================
# HEADER
# ==================================================


def display_header():
    """
    One-line header: name and what it does.
    """

    st.markdown(
        "<div class='visift-header'><span class='visift-title'>Visift</span>"
        "<span class='visift-tagline'>ranks the charts worth looking at first "
        "in a dataset, with the evidence for each</span></div>",
        unsafe_allow_html=True,
    )


# ==================================================
# DATASET OVERVIEW
# ==================================================


def display_dataset_metrics(
    df, profile, candidates, recommendations, elapsed=None, source_name=None
):
    """
    One compact line of dataset and engine facts.
    """

    missing_values = int(df.isna().sum().sum())

    top_score = recommendations[0]["score"] if recommendations else 0

    parts = [
        f"**{source_name}**" if source_name else None,
        f"{profile['rows']:,} rows",
        f"{profile['columns']} columns",
        f"{len(candidates)} chart candidates",
        f"top score {top_score:.1f}",
        f"{missing_values:,} missing values",
        f"analyzed in {elapsed:.1f} s" if elapsed is not None else None,
    ]

    line = " · ".join(part for part in parts if part)

    st.caption(line)

    return line.replace("**", "")


def build_column_profile_table(profile):
    """
    Convert column profiles into a cleaner
    dataframe for display.
    """

    rows = []

    for column in profile["column_profiles"]:
        rows.append(
            {
                "Column": (column["name"]),
                "Semantic Type": (
                    format_semantic_type(column["semantic_type"])
                    + (f" ({column['type_note']})" if "type_note" in column else "")
                    + (
                        f" (set by you; inferred {format_semantic_type(column['inferred_type'])})"
                        if "inferred_type" in column
                        else ""
                    )
                ),
                "Unique Values": (column["unique_count"]),
                "Missing": (column["missing_count"]),
                "Missing %": (f"{column['missing_percent']:.1f}%"),
                "Pandas Type": (column["pandas_dtype"]),
            }
        )

    return pd.DataFrame(rows)


def build_display_preview(df, profile, rows=100):
    """
    Build a display-only dataframe with
    friendlier dates, currency formatting,
    and numeric formatting.

    The original dataframe remains unchanged.
    """

    preview = df.head(rows).copy()

    semantic_types = {
        column["name"]: (column["semantic_type"])
        for column in profile["column_profiles"]
    }

    for column in preview.columns:
        semantic_type = semantic_types.get(column)

        original_series = df[column]

        # -----------------------------------
        # Datetime display
        # -----------------------------------

        if semantic_type == "datetime":
            parsed = to_datetimes(preview[column])

            # Dates written in several formats don't all parse here, and those with
            # different UTC offsets are in UTC, where the day can be another one. Show
            # both as they are, or the values would look missing or changed.
            if parsed.notna().equals(preview[column].notna()) and not offsets_differ(
                preview[column], parsed
            ):
                preview[column] = parsed.dt.strftime("%b %d, %Y")

        # -----------------------------------
        # Currency display
        # -----------------------------------

        elif semantic_type in {
            "numeric_continuous",
            "numeric_discrete",
        } and is_currency_column(column):
            numeric = pd.to_numeric(preview[column], errors="coerce")

            preview[column] = numeric.map(
                lambda value: f"${value:,.2f}" if pd.notna(value) else None
            )

        # -----------------------------------
        # Integer numeric display
        # -----------------------------------

        elif pd.api.types.is_integer_dtype(original_series):
            numeric = pd.to_numeric(preview[column], errors="coerce")

            preview[column] = numeric.map(
                lambda value: f"{int(value):,}" if pd.notna(value) else None
            )

        # -----------------------------------
        # Continuous numeric display
        # -----------------------------------

        elif semantic_type == "numeric_continuous":
            numeric = pd.to_numeric(preview[column], errors="coerce")

            preview[column] = numeric.map(
                lambda value: f"{value:,.2f}" if pd.notna(value) else None
            )

    return preview


# ==================================================
# SCORE DISPLAY
# ==================================================


def display_score_breakdown(candidate):
    """
    The score formula with this chart's numbers: the same math as the bar.
    """

    breakdown = score_breakdown(candidate)
    components = candidate["components"]

    rows = [
        {
            "Part": label,
            "Value": round(float(components[key]), 1),
            "Weight": weight,
            "Contribution": round(weight * float(components[key]), 1),
        }
        for key, label, weight in SUITABILITY_WEIGHTS
    ]

    rows.append(
        {
            "Part": "= Chart suitability",
            "Value": round(breakdown["suitability"], 1),
            "Weight": None,
            "Contribution": None,
        }
    )

    st.markdown("**Chart suitability** (is this a good chart for these columns?)")

    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    st.markdown(
        f"**Pattern strength** {breakdown['pattern_strength']:.1f}/100 gives a "
        f"pattern factor of 0.35 + 0.65 × {breakdown['pattern_strength']:.1f}/100 "
        f"= **{breakdown['pattern_factor']:.2f}**. Even no pattern keeps 35% of "
        "the suitability, which is why pure noise lands around 35."
    )

    st.markdown(f"**Score:** {breakdown['formula']}")


# ==================================================
# RECOMMENDATION CARD
# ==================================================


# ==================================================
# MY BOARD (pinned charts)
# ==================================================

MAX_PINS = 4


def chart_key(chart):
    """Stable identity of a chart: type, columns, aggregation, grouping."""

    return "|".join(
        str(chart.get(part) or "")
        for part in ("chart", "x", "y", "aggregation", "group")
    )


def alternative_views(candidate):
    """
    The scored alternative views of a recommendation, as (label, chart)
    pairs the renderer can draw. These are the charts folded under it,
    including those of near-duplicate columns. Grouped Simpson's paradox
    views have no score and are shown under Worth a closer look instead.
    """

    views = []

    for alternative in candidate.get("alternative_charts", []):
        if "score" not in alternative:
            continue

        chart = {
            key: alternative[key]
            for key in ("chart", "x", "y", "aggregation", "group")
            if key in alternative
        }
        # The aggregation tells apart two bars of the same columns (a mean
        # bar and a binned-rate bar share a title).
        aggregation = alternative.get("aggregation")
        detail = f", {aggregation.replace('_', ' ')}" if aggregation else ""
        label = (
            f"{alternative['chart_name']}: {alternative['title']}{detail} "
            f"({alternative['score']:.1f}/100)"
        )
        views.append((label, chart))

    return views


def board_pins(dataset_key):
    """
    Pinned charts for the current dataset (a list of snapshots). Pins
    survive outcome and filter changes and reset when the dataset changes.
    """

    board = st.session_state.get("board")

    if board is None or board["dataset"] != dataset_key:
        board = {"dataset": dataset_key, "pins": []}
        st.session_state["board"] = board

    return board["pins"]


def toggle_pin(dataset_key, snapshot):
    pins = board_pins(dataset_key)
    key = chart_key(snapshot["chart"])

    for index, pin in enumerate(pins):
        if chart_key(pin["chart"]) == key:
            del pins[index]
            return

    if len(pins) >= MAX_PINS:
        st.toast(
            f"You can pin up to {MAX_PINS} charts. Unpin one on the My board tab "
            "first.",
            icon="📌",
        )
        return

    pins.append(snapshot)


def pin_button(snapshot, context):
    """Pin/Unpin toggle for one chart (context keeps widget keys unique)."""

    dataset_key = st.session_state.get("export_csv_name", "")
    key = chart_key(snapshot["chart"])
    pinned = any(chart_key(pin["chart"]) == key for pin in board_pins(dataset_key))

    st.button(
        "Unpin from board" if pinned else "📌 Pin to board",
        key=f"pin::{context}::{key}",
        on_click=toggle_pin,
        args=(dataset_key, snapshot),
        help="Collect up to 4 charts on the My board tab to compare them.",
    )


# ==================================================
# SAVED ANALYSES (download a .visift file, reopen it later)
# ==================================================

# Session key of the reopened analysis being restored (see begin_restore).
RESTORE_KEY = "restore"
SAVED_SUFFIX = " (saved analysis)"


def load_saved_analysis():
    """
    Upload widget for a .visift file. Restores its settings the first time
    each file is opened. Returns (df, source name, outcome to preselect).

    The current analysis stays on screen until a file has passed every check,
    because the uploader itself refuses files that are over the size limit or
    have another extension, and the script never sees those.
    """

    uploaded_file = chosen_file(
        "Saved analysis",
        key="reopened_file",
        type=[FILE_SUFFIX.lstrip(".")],
        help="A .visift file made with Save analysis.",
    )
    st.caption(UPLOAD_NOTE)

    if uploaded_file is None:
        st.info(
            "Choose a .visift file made with **Save analysis** to pick up where "
            "you left off."
        )

        return keep_current_analysis()

    try:
        saved = read_once(
            uploaded_file, lambda: loads_session(uploaded_file.getvalue())
        )
    except UploadError as error:
        show_upload_error(error)

        return keep_current_analysis(uploaded_file.file_id)

    st.session_state.pop(KEPT_KEY, None)

    df = saved["df"].copy(deep=False)
    source_name = saved["source"]["name"] + SAVED_SUFFIX

    restore = st.session_state.get(RESTORE_KEY)
    if restore is None or restore["id"] != uploaded_file.file_id:
        restore = begin_restore(
            df, saved, source_name, uploaded_file.file_id, uploaded_file.name
        )

    for notice in saved["notices"]:
        st.caption(f"ℹ️ {notice}")

    st.session_state[LOAD_NOTICES_KEY] = list(saved["notices"])
    st.session_state[LOADED_SOURCE_KEY] = {
        key: saved["source"][key]
        for key in ("name", "kind", "rows_in_file", "columns_in_file")
    }
    st.session_state[LOADED_ID_KEY] = ("reopen", uploaded_file.file_id)

    return (df, source_name, restore["target"])


def begin_restore(df, saved, source_name, restore_id, file_name):
    """
    Put a saved analysis's settings in place for a fresh start on its data:
    column types and Show all now; the outcome through the target picker's
    default; filters and pins once the analysis has run (they depend on it).
    Anything that can't be restored is listed in restore["messages"].
    """

    messages = []
    settings = saved["settings"]

    if saved["ignored"]:
        ignored = saved["ignored"]
        more = f" and {len(ignored) - 10:,} more" if len(ignored) > 10 else ""
        messages.append(
            "This version of Visift doesn't use these saved items, so they were "
            f"ignored: {', '.join(ignored[:10])}{more}."
        )

    overrides = {}

    for column, semantic_type in settings["type_overrides"].items():
        if column not in df.columns:
            messages.append(
                f"Column type for “{column}” wasn't applied: the column isn't in "
                "the data."
            )
            continue

        if semantic_type not in OVERRIDE_TYPES:
            messages.append(
                f"“{column}” → {semantic_type} wasn't applied: this version of "
                "Visift doesn't offer that type."
            )
            continue

        problem = check_type_override(df[column], semantic_type)

        if problem is not None:
            messages.append(
                f"“{column}” → {format_semantic_type(semantic_type)} wasn't "
                f"applied: {problem}."
            )
            continue

        overrides[column] = semantic_type

    # Everything is checked: replace the session's settings. New objects, not
    # changes in place, because the analysis still on screen may own the old ones
    # (see keep_current_analysis).
    st.session_state.setdefault("type_overrides", {})[source_name] = overrides
    st.session_state[show_all_key(source_name)] = bool(
        settings["filters"]["show_all_distributions"]
    )
    st.session_state["board"] = {"dataset": source_name, "pins": []}

    restore = {
        "id": restore_id,
        "file_name": file_name,
        "source_name": source_name,
        "saved": saved,
        "target": settings["target"],
        "applied_overrides": dict(overrides),
        "messages": messages,
        "pending": {"target", "filters", "pins"},
        "filters": None,
        "restored_pins": 0,
    }
    st.session_state[RESTORE_KEY] = restore

    return restore


def active_restore(source_name):
    """The restore record when the reopened analysis is on screen, else None."""

    restore = st.session_state.get(RESTORE_KEY)

    if restore is None or restore["source_name"] != source_name:
        return None

    return restore


def check_restored_target(restore, target):
    """Once: say so if the saved outcome couldn't be selected."""

    if "target" not in restore["pending"]:
        return

    restore["pending"].discard("target")
    saved_target = restore["target"]

    if saved_target is not None and target != saved_target:
        restore["messages"].append(
            f"Outcome “{saved_target}” can't be selected in this version of "
            "Visift (it isn't offered as an outcome for this data), so no outcome "
            "is selected."
        )


def fit_saved_filters(restore, recommendations):
    """
    Once: the saved filters, fitted to this analysis's recommendations, with
    a message for each value that had to change.
    """

    if "filters" not in restore["pending"]:
        return restore["filters"]

    restore["pending"].discard("filters")
    filters, messages = fit_filters(
        restore["saved"]["settings"]["filters"], recommendations
    )
    restore["filters"] = {"key": restore["id"], **filters}
    restore["messages"] += messages

    return restore["filters"]


NO_FILTERS = {"chart_types": None, "minimum_score": None, "max_recommendations": None}


def fit_filters(saved, recommendations):
    """
    Filters fitted to an analysis's recommendations (None: the default), and a
    message for each value that had to change.
    """

    messages = []
    available = sorted({candidate["chart"] for candidate in recommendations})

    if saved["chart_types"] is None:
        chart_types = available
    else:
        listed = list(dict.fromkeys(saved["chart_types"]))  # once each, in order
        chart_types = [chart for chart in listed if chart in available]
        missing = [chart for chart in listed if chart not in available]

        if missing:
            names = ", ".join(chart_display_name(chart) for chart in missing)
            messages.append(
                f"Chart type filter: {names} isn't among this analysis's "
                "recommendations, so it can't be selected."
            )

    minimum_score = saved["minimum_score"]
    if minimum_score is None:
        minimum_score = 35
    elif not 0 <= minimum_score <= 100:
        fitted = min(max(minimum_score, 0), 100)
        messages.append(
            f"Minimum score {minimum_score} is outside 0–100, so it is set to {fitted}."
        )
        minimum_score = fitted

    maximum_display = min(15, len(recommendations))
    top_n = saved["max_recommendations"]
    if top_n is None:
        top_n = min(5, maximum_display)
    elif top_n > maximum_display or top_n < 1:
        fitted = min(max(top_n, 1), max(maximum_display, 1))
        messages.append(
            f"Maximum recommendations was {top_n}; this analysis can show "
            f"{maximum_display}, so it is set to {fitted}."
        )
        top_n = fitted

    filters = {
        "chart_types": chart_types,
        "minimum_score": minimum_score,
        "max_recommendations": top_n,
    }

    return filters, messages


def available_pins(recommendations, paradoxes, distributions):
    """Every chart of an analysis that can be pinned: {(kind, chart key): pin}."""

    available = {}

    for candidate in recommendations:
        available[("recommendation", chart_key(candidate))] = {
            "kind": "recommendation",
            "chart": dict(candidate),
        }

    for paradox in paradoxes:
        grouped_chart = {
            "chart": "scatter",
            "x": paradox["x"],
            "y": paradox["y"],
            "group": paradox["group"],
        }
        available[("paradox", chart_key(grouped_chart))] = {
            "kind": "paradox",
            "chart": grouped_chart,
            "paradox": dict(paradox),
        }

    for chart in distributions:
        available[("distribution", chart_key(chart))] = {
            "kind": "distribution",
            "chart": dict(chart),
        }

    return available


def restore_pins(restore, recommendations, paradoxes, distributions):
    """
    Once: put the saved pins back on the board, matched by chart identity
    against the freshly computed charts (never the saved scores).
    """

    if "pins" not in restore["pending"]:
        return

    restore["pending"].discard("pins")

    available = available_pins(recommendations, paradoxes, distributions)
    pins = board_pins(restore["source_name"])
    seen = set()

    for saved_pin in restore["saved"]["pins"]:
        title = saved_pin["title"] or pin_key(saved_pin)
        identity = (saved_pin["kind"], pin_key(saved_pin))
        snapshot = available.get(identity)

        if identity in seen:
            restore["messages"].append(
                f"Pinned chart “{title}” is in the file more than once, so it is "
                "on the board once."
            )
        elif snapshot is None:
            restore["messages"].append(
                f"Pinned chart “{title}” isn't generated by this version of Visift "
                "for this data, so it isn't on the board."
            )
        elif len(pins) >= MAX_PINS:
            restore["messages"].append(
                f"Only {MAX_PINS} charts can be pinned, so “{title}” isn't on the board."
            )
        else:
            pins.append(snapshot)

        seen.add(identity)

    restore["restored_pins"] = len(pins)


def display_restore_summary(restore):
    """What was reopened, and anything that couldn't be restored."""

    from visift import __version__

    saved = restore["saved"]
    version = saved["saved_with"]
    version_note = "" if version == __version__ else f" This is Visift {__version__}."
    saved_pins = len(saved["pins"])
    pins = restore["restored_pins"]

    if saved_pins == 0:
        pin_note = ""
    elif pins == saved_pins:
        pin_note = (
            f" {pins} pinned chart{'s are' if pins != 1 else ' is'} on the board."
        )
    else:
        pin_note = f" {pins} of {saved_pins} pinned charts are on the board."

    restored = (
        "Everything else was restored as saved, except what is listed below."
        if restore["messages"]
        else "The outcome, column types and filters were restored as saved."
    )

    st.success(
        f"Reopened **{saved['source']['name']}**, saved {saved['saved_at'][:10]} "
        f"with Visift {version}.{version_note} The analysis was recomputed from "
        f"the saved data. {restored}{pin_note}",
        icon="📂",
    )

    if restore["messages"]:
        st.warning(
            "Some saved settings couldn't be restored exactly:\n"
            + "\n".join(f"- {message}" for message in restore["messages"]),
            icon="⚠️",
        )


def save_wording(df, source):
    """What a saved analysis contains, said before the download."""

    rows, columns = df.shape
    parts = [
        "**Save analysis** downloads a .visift file you can reopen later from "
        f"*Choose a dataset → {REOPEN_OPTION}*. It contains the data exactly as "
        f"analyzed here ({rows:,} rows × {columns} columns) and the file name, "
        "plus your outcome, column types, filters and pinned charts. Anyone you "
        "share it with can read that data. Scores aren't stored; they are "
        "recomputed when you reopen it."
    ]

    if source["rows_in_file"] > rows:
        parts.append(
            f"This is the random sample Visift analyzed, {rows:,} of the "
            f"{source['rows_in_file']:,} rows in your file, not your original upload."
        )

    if source["columns_in_file"] > columns:
        parts.append(f"Only the {columns} columns you chose are included.")

    if source["kind"] == "upload":
        parts.append(
            "Saving doesn't remove your data from the server running Visift. "
            + RETENTION
        )

    return " ".join(parts)


def pin_title(df, pin):
    chart = pin["chart"]

    if pin["kind"] == "paradox":
        return f"{chart['x']} vs {chart['y']} by {chart['group']}"

    return visualization_title(chart, df)


def saved_analysis_bytes(df, source, notices, target, overrides, filters, pins):
    """The .visift file for the analysis on screen (pins as board snapshots)."""

    return dumps_session(
        df,
        source_name=source["name"],
        source_kind=source["kind"],
        rows_in_file=source["rows_in_file"],
        columns_in_file=source["columns_in_file"],
        notices=notices,
        target=target,
        type_overrides=overrides,
        filters=filters,
        pins=[
            {
                "kind": pin["kind"],
                **{
                    field: pin["chart"].get(field)
                    for field in ("chart", "x", "y", "aggregation", "group")
                },
                "title": pin_title(df, pin),
            }
            for pin in pins
        ],
    )


def display_save_analysis(df, source_name, target, filters):
    """Sidebar: what the file holds, then the download button."""

    source = st.session_state.get(LOADED_SOURCE_KEY)

    if source is None:
        return

    st.caption(save_wording(df, source))

    # Read the session now: the download callback runs outside the script.
    pins = list(board_pins(st.session_state.get("export_csv_name", "")))
    overrides = dict(type_overrides(source_name))
    notices = list(st.session_state.get(LOAD_NOTICES_KEY, []))
    show_all = bool(st.session_state.get(show_all_key(source_name)))

    def build_saved_analysis():
        # Runs only when the button is clicked.
        return saved_analysis_bytes(
            df,
            source,
            notices=notices,
            target=target,
            overrides=overrides,
            filters={**filters, "show_all_distributions": show_all},
            pins=pins,
        )

    try:
        check_saveable(df)
    except CannotSave as problem:
        st.caption(f"This analysis can't be saved: {problem}")
        return

    stem = source["name"].rsplit(".", 1)[0] if "." in source["name"] else source["name"]
    download = {
        "label": "Save analysis",
        "file_name": f"{stem}{FILE_SUFFIX}",
        "mime": "application/gzip",
        "icon": "💾",
        # No rerun: starting one can drop Streamlit's reply that the file is ready,
        # which leaves the button disabled without a download.
        "on_click": "ignore",
    }

    if table_bytes(df, source_name) <= EAGER_SAVE_BYTES:
        # Small enough that the file always fits: build it on click.
        st.download_button(data=build_saved_analysis, **download)
        return

    # A large table could exceed what Visift can reopen. Build the file first,
    # so a problem is said here instead of the download silently failing.
    fingerprint = repr(
        (
            st.session_state.get(LOADED_ID_KEY),
            df.shape,
            list(df.columns),
            notices,
            source,
            target,
            sorted(overrides.items()),
            filters,
            show_all,
            [chart_key(pin["chart"]) for pin in pins],
        )
    )

    if st.button("Prepare saved analysis", icon="💾", key="prepare_saved_analysis"):
        with st.spinner("Preparing the file..."):
            try:
                prepared = build_saved_analysis()
            except CannotSave as problem:
                prepared = problem
        st.session_state[PREPARED_SAVE_KEY] = (fingerprint, prepared)

    stored = st.session_state.get(PREPARED_SAVE_KEY)

    if stored is None or stored[0] != fingerprint:
        return

    if isinstance(stored[1], CannotSave):
        st.caption(f"This analysis can't be saved: {stored[1]}")
    else:
        st.download_button(data=stored[1], **download)


# Above this much table memory, Save analysis builds the file before offering
# the download (see display_save_analysis).
EAGER_SAVE_BYTES = 25 * 1024 * 1024
PREPARED_SAVE_KEY = "prepared_saved_analysis"


def table_bytes(df, source_name):
    """In-memory size of the table, worked out once per dataset."""

    key = (source_name, df.shape)
    cached = st.session_state.get("table_bytes")

    if cached is None or cached[0] != key:
        cached = (key, int(df.memory_usage(deep=True).sum()))
        st.session_state["table_bytes"] = cached

    return cached[1]


# ==================================================
# FEEDBACK (thumbs on recommendations)
# ==================================================


def feedback_session_id():
    """A random id per app session (not an identity)."""

    if "feedback_session" not in st.session_state:
        st.session_state["feedback_session"] = uuid.uuid4().hex

    return st.session_state["feedback_session"]


def feedback_salt():
    """Random per session; salts uploaded column names and is never stored."""

    if "feedback_salt" not in st.session_state:
        st.session_state["feedback_salt"] = secrets.token_hex(16)

    return st.session_state["feedback_salt"]


def record_vote(widget_key, reason_key, candidate, rank):
    """on_change for the thumbs and the reason pills: upsert or clear."""

    context = st.session_state.get("feedback_context", {})
    value = st.session_state.get(widget_key)  # 1 = up, 0 = down, None = cleared
    reason = st.session_state.get(reason_key) if value == 0 else None

    event = make_event(
        session_id=feedback_session_id(),
        salt=feedback_salt(),
        dataset=context.get("dataset", ""),
        uploaded=context.get("uploaded", False),
        target=context.get("target"),
        candidate=candidate,
        rank=rank,
        vote=1 if value == 1 else -1,
        reason=reason,
    )

    store = default_store()

    if value is None:
        store.clear(event)
    else:
        store.record(event)


def feedback_controls(candidate, rank):
    """Thumbs up/down (and a reason after a thumbs down) for one card."""

    if not feedback_enabled():
        return

    context = st.session_state.get("feedback_context", {})
    base = (
        f"{context.get('dataset', '')}::{context.get('target')}::{chart_key(candidate)}"
    )
    widget_key = f"vote::{base}"
    reason_key = f"reason::{base}"

    vote = st.feedback(
        "thumbs",
        key=widget_key,
        on_change=record_vote,
        args=(widget_key, reason_key, dict(candidate), rank),
    )

    if vote == 0:
        st.pills(
            "What's wrong with it? (optional)",
            REASONS,
            key=reason_key,
            on_change=record_vote,
            args=(widget_key, reason_key, dict(candidate), rank),
        )

    if vote is not None:
        st.caption("Thanks, this helps tune the ranking.")


SEGMENT_COLORS = {
    "semantic_fit": "#2B2F2B",
    "readability": "#363B36",
    "data_quality": "#414741",
    "sample_support": "#4C534C",
    "pattern": "#1E4D16",
    "score": "#39FF14",
}


def score_bar_html(breakdown):
    """
    A stacked bar from 0 to 100: the score (accent) followed by what each
    part of the formula cost (muted). Hover a segment for its explanation;
    aria-label carries the formula as text.
    """

    ordered = [breakdown["segments"][-1], *breakdown["segments"][:-1]]
    spans = "".join(
        f"<span style='width:{segment['value']:.3f}%;"
        f"background:{SEGMENT_COLORS[segment['key']]}' "
        f"title='{html_escape(segment['detail'])}'></span>"
        for segment in ordered
        if segment["value"] > 0
    )

    return (
        f"<div class='visift-scorebar' role='img' "
        f"aria-label='{html_escape(breakdown['formula'])}'>{spans}</div>"
    )


def display_recommendation(df, candidate, rank):
    """
    Render one polished recommendation card.
    """

    title = visualization_title(candidate, df)

    chart_name = chart_display_name(candidate["chart"])

    score = candidate["score"]

    strength = recommendation_strength(score)

    color = strength_color(strength)

    alternatives = candidate.get("alternative_charts", [])

    with st.container(border=True):
        # -----------------------------------
        # Header
        # -----------------------------------

        header_left, header_right = st.columns([6, 1])

        with header_left:
            st.markdown(f"### #{rank} — {title}")

            badges = f":{color}-badge[{strength}] :gray-badge[{chart_name}]"

            if candidate.get("paradox"):
                badges += " :orange-badge[Simpson's paradox]"

            st.markdown(badges)

        with header_right:
            st.metric("Score", f"{score:.1f}")

        # -----------------------------------
        # Plain-English takeaway
        # -----------------------------------

        insight = plain_english_insight(df, candidate)

        # Escape "$" so Streamlit Markdown doesn't read it as math.
        st.info(insight.replace("$", "\\$"), icon="💡")

        # -----------------------------------
        # Visualization
        # -----------------------------------

        fig = render_candidate(df, candidate)
        # The heading above names the chart and wraps on a narrow screen.
        set_header(fig, title=False, wrap=CARD_WRAP_CHARACTERS)

        st.plotly_chart(fig, width="stretch", config=plotly_config(title))

        # -----------------------------------
        # How the score is built
        # -----------------------------------

        breakdown = score_breakdown(candidate)

        st.markdown(score_bar_html(breakdown), unsafe_allow_html=True)

        caption = breakdown["formula"]

        if alternatives:
            caption += (
                f" · {len(alternatives)} alternative "
                f"view{'' if len(alternatives) == 1 else 's'}"
            )

        st.caption(caption)

        pin_column, feedback_column = st.columns([1, 2])

        with pin_column:
            pin_button({"kind": "recommendation", "chart": dict(candidate)}, "card")

        with feedback_column:
            feedback_controls(candidate, rank)

        # -----------------------------------
        # Details
        # -----------------------------------

        with st.expander("Recommendation details"):
            evidence_tab, scoring_tab, code_tab = st.tabs(
                ["Evidence", "Score breakdown", "Python code"]
            )

            with evidence_tab:
                st.markdown("#### Key evidence")

                for reason in summary_reasons(candidate):
                    st.write(f"• {reason}")

                if alternatives:
                    st.markdown("#### Alternative views")

                    views = alternative_views(candidate)

                    for label, _ in views:
                        st.write(f"• {label}")

                    if len(views) < len(alternatives):
                        st.write("• Grouped view (see Worth a closer look)")

                    if views:
                        # Pick by position, not label, and key the picker on
                        # its options so a stale choice never carries over to
                        # a different set of views.
                        options = "\n".join(label for label, _ in views)
                        choice = st.selectbox(
                            "Show an alternative view",
                            [None, *range(len(views))],
                            format_func=lambda i: "None" if i is None else views[i][0],
                            key=(
                                f"alternative_{rank}_{chart_key(candidate)}_"
                                f"{zlib.crc32(options.encode())}"
                            ),
                        )

                        if choice is not None:
                            view = views[choice][1]
                            st.markdown(f"**{visualization_title(view, df)}**")
                            view_fig = render_candidate(df, view)
                            set_header(view_fig, title=False, wrap=CARD_WRAP_CHARACTERS)
                            st.plotly_chart(
                                view_fig,
                                width="stretch",
                                config=plotly_config(visualization_title(view, df)),
                                key=f"alternative_chart_{rank}_{chart_key(view)}",
                            )

            with scoring_tab:
                st.markdown("#### Component scores")

                display_score_breakdown(candidate)

            with code_tab:
                st.caption(
                    "pandas + Plotly code that rebuilds this chart's data "
                    "(styling left out). Copy it with the button on the code."
                )

                st.code(exported_code(candidate, df), language="python")


# ==================================================
# SIDEBAR FILTERS
# ==================================================


NON_TARGET_TYPES = {"identifier", "text", "empty", "unknown"}


def target_columns(profile):
    """The columns that can be an outcome."""

    return [
        column["name"]
        for column in profile["column_profiles"]
        if column["semantic_type"] not in NON_TARGET_TYPES
    ]


def suggested_target_caption(profile):
    suggested, reason = suggest_target(profile)

    if suggested is not None:
        st.caption(f"Suggested: **{suggested}** — {reason}")


def target_name(column):
    return "None" if column is None else column


def target_control(profile, default_target=None, dataset_key=""):
    """
    Optional outcome column. Defaults to none (or to the sample's known
    outcome); the suggestion is only a hint. The widget is keyed by dataset
    so switching datasets resets it to that dataset's default.
    """

    options = [None, *target_columns(profile)]
    index = options.index(default_target) if default_target in options else 0

    with st.sidebar:
        target = st.selectbox(
            "Focus on an outcome (optional)",
            options=options,
            index=index,
            key=f"target::{dataset_key}",
            format_func=target_name,
            help=(
                "Pick the column you want to explain. Charts involving it are "
                "listed first as its drivers, ranked by their usual score."
            ),
        )

        suggested_target_caption(profile)

    return target


def recommendation_controls(recommendations, restored=None):
    """
    Build recommendation filtering controls.

    restored: the filters of a reopened saved analysis, as fitted by
    fit_saved_filters, or of an analysis kept after a refused upload (with
    "key", unique to that reopening or refusal, so the widgets start from those
    values). None for everything else, which leaves the widgets exactly as
    before.
    """

    with st.sidebar:
        st.divider()

        st.header("Recommendations")

        available_chart_types = sorted(
            {candidate["chart"] for candidate in recommendations}
        )

        def widget_key(name):
            return None if restored is None else f"{name}::{restored['key']}"

        selected_chart_types = st.multiselect(
            "Chart types",
            options=available_chart_types,
            default=available_chart_types
            if restored is None
            else [t for t in restored["chart_types"] if t in available_chart_types],
            format_func=chart_display_name,
            key=widget_key("chart_types"),
        )

        minimum_score = st.slider(
            "Minimum score",
            min_value=0,
            max_value=100,
            value=35 if restored is None else restored["minimum_score"],
            help=("Hide recommendations below this score."),
            key=widget_key("minimum_score"),
        )

        maximum_display = min(15, len(recommendations))

        if maximum_display > 1:
            top_n = st.slider(
                "Maximum recommendations",
                min_value=1,
                max_value=maximum_display,
                value=min(5, maximum_display)
                if restored is None
                else min(max(restored["max_recommendations"], 1), maximum_display),
                key=widget_key("max_recommendations"),
            )

        else:
            # A slider needs two different ends; with one chart (or none)
            # there is nothing to choose.
            top_n = maximum_display

    return (selected_chart_types, minimum_score, top_n)


# ==================================================
# RECOMMENDATIONS TAB
# ==================================================


def display_paradoxes(df, paradoxes):
    """
    "Worth a closer look": relationships that reverse (or only appear)
    within groups. Not scored on the 0-100 scale.
    """

    if not paradoxes:
        return

    st.subheader("Worth a closer look")

    st.caption(
        "These relationships change direction once you split the data into "
        "groups (Simpson's paradox), so the overall trend can mislead. Listed "
        "separately; they do not affect the scores below."
    )

    for paradox in paradoxes:
        with st.container(border=True):
            label = (
                "Reversal" if paradox["kind"] == "reversal" else "Hidden within groups"
            )

            st.markdown(
                f"### {humanize_column_name(paradox['x'])} vs "
                f"{humanize_column_name(paradox['y'])} by "
                f"{humanize_column_name(paradox['group'])}"
            )

            st.markdown(f":orange-badge[Simpson's paradox] :gray-badge[{label}]")

            st.info(paradox["sentence"], icon="🔀")

            grouped_chart = {
                "chart": "scatter",
                "x": paradox["x"],
                "y": paradox["y"],
                "group": paradox["group"],
            }

            fig = render_candidate(df, grouped_chart)
            # The card heading above already names the chart (as on the board).
            set_header(fig, title=False, wrap=CARD_WRAP_CHARACTERS)

            st.plotly_chart(
                fig,
                width="stretch",
                config=plotly_config(
                    f"{paradox['x']} vs {paradox['y']} by {paradox['group']}"
                ),
            )

            pin_button(
                {"kind": "paradox", "chart": grouped_chart, "paradox": dict(paradox)},
                "paradox",
            )

            with st.expander("Python code"):
                st.code(exported_code(grouped_chart, df), language="python")

            with st.expander("Group-level evidence"):
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                humanize_column_name(paradox["group"]): g["group"],
                                "Rows": g["n"],
                                "Spearman ρ": round(g["rho"], 3),
                            }
                            for g in paradox["groups"]
                        ]
                        + [
                            {
                                humanize_column_name(paradox["group"]): "All rows",
                                "Rows": paradox["n"],
                                "Spearman ρ": round(paradox["overall"], 3),
                            }
                        ]
                    ),
                    width="stretch",
                    hide_index=True,
                )

                st.caption(
                    f"Pooled within-group ρ = {paradox['within']:+.3f} "
                    f"(p = {paradox['within_p']:.1e}); overall ρ = "
                    f"{paradox['overall']:+.3f} (p = {paradox['overall_p']:.1e}). "
                    "Both survive a Bonferroni correction over every pair and "
                    "grouping checked."
                    if paradox["kind"] == "reversal"
                    else f"Pooled within-group ρ = {paradox['within']:+.3f} "
                    f"(p = {paradox['within_p']:.1e}); overall ρ = "
                    f"{paradox['overall']:+.3f}."
                )

    st.divider()


def display_board_tab(df, source_name, stats_line, target, notes):
    """
    'My board': pinned charts side by side, with an HTML download.
    """

    dataset_key = st.session_state.get("export_csv_name", "")
    pins = board_pins(dataset_key)

    st.subheader("My board")

    if not pins:
        st.info(
            f"Nothing pinned yet. Use **📌 Pin to board** under any chart "
            f"(recommendations or Worth a closer look) to collect up to "
            f"{MAX_PINS} charts here and compare them side by side."
        )

        return

    st.caption(
        f"{len(pins)} of {MAX_PINS} pins · pins stay while you change the outcome "
        "or filters, and reset when you switch datasets."
    )

    columns = st.columns(2)

    for index, pin in enumerate(pins):
        chart = pin["chart"]

        with columns[index % 2], st.container(border=True):
            if pin["kind"] == "paradox":
                title = f"{chart['x']} vs {chart['y']} by {chart['group']}"
                st.markdown(f"**{title}**  \n:orange-badge[Simpson's paradox]")
            elif pin["kind"] == "distribution":
                title = visualization_title(chart, df)
                st.markdown(f"**{title}** · distribution (not scored)")
            else:
                title = visualization_title(chart, df)
                st.markdown(f"**{title}** · score {chart['score']:.1f}")

            fig = render_candidate(df, chart)

            # The card already shows the title.
            set_header(fig, title=False, wrap=CARD_WRAP_CHARACTERS)

            st.plotly_chart(
                fig,
                width="stretch",
                config=plotly_config(title),
                key=f"board-chart::{chart_key(chart)}",
            )

            if pin["kind"] == "paradox":
                st.caption(pin["paradox"]["sentence"])
            elif pin["kind"] == "distribution":
                st.caption(distribution_takeaway(df, chart).replace("$", "\\$"))
            else:
                st.caption(score_breakdown(chart)["formula"])

            st.button(
                "Unpin",
                key=f"board-unpin::{chart_key(chart)}",
                on_click=toggle_pin,
                args=(dataset_key, pin),
            )

    def build_board_report():
        return html_report(
            df,
            source_name=f"{source_name} (my board)",
            stats_line=stats_line,
            target=target,
            paradoxes=[pin["paradox"] for pin in pins if pin["kind"] == "paradox"],
            recommendations=[
                pin["chart"] for pin in pins if pin["kind"] == "recommendation"
            ],
            notes=notes,
            insight=plain_english_insight,
            distributions=[
                pin["chart"] for pin in pins if pin["kind"] == "distribution"
            ],
            notices=st.session_state.get(LOAD_NOTICES_KEY, []),
        )

    st.download_button(
        "Download board as HTML",
        data=build_board_report,
        file_name=f"visift-board-{dataset_key.rsplit('.', 1)[0]}.html",
        mime="text/html",
    )


def display_recommendations_tab(
    df,
    candidates,
    recommendations,
    selected_chart_types,
    minimum_score,
    top_n,
    target=None,
    paradoxes=(),
    distributions=(),
    dataset_key="",
):
    """
    Display globally ranked recommendations.

    Simpson's paradox findings come first ("Worth a closer look"); with a
    target, its drivers are shown next in their own section. Every column's
    own distribution follows the relationships, unscored, in column order.
    """

    display_paradoxes(df, list(paradoxes))

    display_relationships(
        df,
        candidates,
        recommendations,
        selected_chart_types,
        minimum_score,
        top_n,
        target,
    )

    if distributions:
        st.divider()
        display_distributions(df, list(distributions), dataset_key)


def display_relationships(
    df, candidates, recommendations, selected_chart_types, minimum_score, top_n, target
):
    """The ranked two-column charts: drivers then the rest with a target."""

    if target is not None:
        drivers, recommendations = split_by_target(recommendations, target)

        st.subheader(f"Drivers of {humanize_column_name(target)}")

        st.write(
            f"Charts that involve **{target}**, ranked by the same score as "
            f"everything else."
        )

        display_recommendation_list(
            df, drivers, selected_chart_types, minimum_score, top_n
        )

        st.divider()

        st.subheader("Other Recommendations")

        display_recommendation_list(
            df, recommendations, selected_chart_types, minimum_score, top_n
        )

        return

    st.subheader("Recommended Visualizations")

    st.caption(
        f"{len(candidates)} valid chart candidates, ranked by chart "
        "suitability and pattern strength."
    )

    display_recommendation_list(
        df, recommendations, selected_chart_types, minimum_score, top_n
    )


DISTRIBUTIONS_SHOWN_FIRST = 6

DISTRIBUTION_COLUMNS = 3


def show_all_key(dataset_key):
    return f"show_all_distributions::{dataset_key}"


def shown_distributions(distributions, dataset_key):
    """The distributions the tab shows: the first six, or all after Show all."""

    if st.session_state.get(show_all_key(dataset_key)):
        return list(distributions)
    return list(distributions)[:DISTRIBUTIONS_SHOWN_FIRST]


def display_distributions(df, distributions, dataset_key):
    """
    Every eligible column's own chart (histogram or count bar), unscored, in
    the dataset's column order, as a compact grid: the first six, then all.
    """

    st.subheader("Distributions")

    st.caption(
        "One chart per column, in the order of your file. Distributions are "
        "not scored or ranked: Visift makes no claim about which are more "
        "interesting."
    )

    shown = shown_distributions(distributions, dataset_key)

    for start in range(0, len(shown), DISTRIBUTION_COLUMNS):
        row = st.columns(DISTRIBUTION_COLUMNS)
        for offset, chart in enumerate(shown[start : start + DISTRIBUTION_COLUMNS]):
            with row[offset], st.container(border=True):
                display_distribution(df, chart)

    hidden = len(distributions) - len(shown)
    if hidden > 0:
        st.button(
            f"Show all {len(distributions)} distributions",
            key=f"show-all::{dataset_key}",
            on_click=lambda: st.session_state.update({show_all_key(dataset_key): True}),
        )


def display_distribution(df, chart):
    """One compact distribution card: title, takeaway, chart, pin."""

    title = visualization_title(chart, df)

    st.markdown(f"**{title}**")

    st.caption(distribution_takeaway(df, chart).replace("$", "\\$"))

    fig = render_candidate(df, chart)

    fig.update_layout(height=260)
    set_header(fig, title=False, wrap=CARD_WRAP_CHARACTERS)

    st.plotly_chart(
        fig,
        width="stretch",
        config=plotly_config(title),
        key=f"distribution-chart::{chart_key(chart)}",
    )

    pin_button({"kind": "distribution", "chart": dict(chart)}, "distribution")


def filter_recommendations(recommendations, selected_chart_types, minimum_score, top_n):
    """The recommendations a list shows under the sidebar filters."""

    return [
        candidate
        for candidate in recommendations
        if (
            candidate["chart"] in selected_chart_types
            and candidate["score"] >= minimum_score
        )
    ][:top_n]


def shown_recommendations(
    recommendations, target, selected_chart_types, minimum_score, top_n
):
    """Everything the Recommendations tab shows, in order (drivers first)."""

    if target is None:
        return filter_recommendations(
            recommendations, selected_chart_types, minimum_score, top_n
        )

    drivers, others = split_by_target(recommendations, target)

    return filter_recommendations(
        drivers, selected_chart_types, minimum_score, top_n
    ) + filter_recommendations(others, selected_chart_types, minimum_score, top_n)


def empty_list_message(recommendations, selected_chart_types, minimum_score):
    """Why a ranked list shows nothing, and what would show more."""

    if not recommendations:
        return "There are no charts to rank here."

    of_type = [c for c in recommendations if c["chart"] in selected_chart_types]

    if not of_type:
        return (
            "None of these charts are of the selected chart types. "
            "Add chart types in the sidebar to see them."
        )

    # Rounded down, so a best of 34.96 never reads as reaching 35.
    best = math.floor(max(float(c["score"]) for c in of_type) * 10) / 10

    return (
        f"No chart here scores {minimum_score} or more: the strongest scores "
        f"{best:.1f}. Lower **Minimum score** in the sidebar to see weaker "
        "patterns."
    )


def display_recommendation_list(
    df, recommendations, selected_chart_types, minimum_score, top_n
):
    """
    Filter and render one ranked list of recommendations.
    """

    filtered = filter_recommendations(
        recommendations, selected_chart_types, minimum_score, top_n
    )

    if not filtered:
        st.info(
            empty_list_message(recommendations, selected_chart_types, minimum_score)
        )

        return

    st.caption(
        f"Showing {len(filtered)} recommendation{'' if len(filtered) == 1 else 's'}."
    )

    for rank, candidate in enumerate(filtered, start=1):
        display_recommendation(df, candidate, rank)


# ==================================================
# DATASET TAB
# ==================================================


def display_notes_summary(notes):
    """
    One line near the top when some relationships were set aside.
    """

    if not notes:
        return

    count = len(notes)

    st.caption(
        f"ℹ️ **Dataset notes:** {notes[0]['reason']}"
        + (f" (+{count - 1} more)" if count > 1 else "")
        + " See the Dataset tab."
    )


def display_dataset_notes(df, notes, noted_charts):
    """
    Redundant or trivially related columns, with their statistics, and the
    charts kept out of the ranking because of them.
    """

    st.markdown("### Dataset notes")

    if not notes:
        st.caption("No near-duplicate or near-deterministic columns found.")

        return

    st.write(
        "These columns are related by construction rather than by anything "
        "worth discovering. Visift treats near-duplicates as one variable and "
        "does not rank charts between related columns; their scores are "
        "unchanged. A near-duplicate's own two-column charts are kept as "
        "alternative views of the matching chart: open **Recommendation "
        "details** on that chart to list them and show any of them. Every "
        "column keeps its own distribution under **Distributions**."
    )

    for note in notes:
        st.markdown(
            f"- {note['reason']} "
            f"<span style='opacity:0.7'>({note['statistic']} = "
            f"{note['value']:.3f})</span>",
            unsafe_allow_html=True,
        )

    if noted_charts:
        st.caption("Charts set aside (not ranked):")

        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Chart": visualization_title(chart, df),
                        "Type": chart_display_name(chart["chart"]),
                        "Score": round(float(chart["score"]), 1),
                    }
                    for chart in noted_charts
                ]
            ),
            width="stretch",
            hide_index=True,
        )


OVERVIEW_KEY = "correlation_overview"


def display_correlation_overview(df, profile):
    """
    Spearman correlations between numeric columns, as a map of the table.
    Context only: it is not scored and changes no ranking.
    """

    # Worked out once per analysis, because it can take seconds for a large table.
    kept = st.session_state.get(OVERVIEW_KEY)

    if kept is None or kept[0] is not profile:
        kept = (profile, correlation_overview(df, profile))
        st.session_state[OVERVIEW_KEY] = kept

    overview = kept[1]

    if overview is None:
        return

    st.markdown("### Correlation overview")

    shown = len(overview["columns"])
    total = overview["numeric_columns"]
    st.caption(
        "Spearman rank correlation between numeric columns, on the rows where "
        "both are present; columns that move together are placed next to each "
        "other. This is a map, not a ranking: a strong pair still has to pass "
        "its chart's significance checks to be recommended."
        + (
            f" Showing the {shown} of {total} numeric columns with the strongest "
            "correlations."
            if shown < total
            else ""
        )
    )

    fig = render_correlation_overview(overview)
    # The section heading already names the chart.
    fig.update_layout(title=None, margin=dict(t=20))

    st.plotly_chart(
        fig,
        width="stretch",
        config=plotly_config("Correlation overview"),
        key="correlation-overview",
    )


def type_overrides(dataset_key):
    """The user's column-type overrides for this dataset: {column: type}."""

    return st.session_state.setdefault("type_overrides", {}).setdefault(dataset_key, {})


# Session key of why the last type set in the Dataset tab doesn't fit, until shown.
TYPE_PROBLEM_KEY = "type_problem"


def type_problem(df, column, semantic_type):
    """Why the column can't have this type, as a sentence, or None."""

    problem = check_type_override(df[column], semantic_type)

    if problem is None:
        return None

    return f"{column} can't be {format_semantic_type(semantic_type)}: {problem}."


def display_type_overrides(df, dataset_key):
    """Let the user fix a misread column type; the analysis then reruns."""

    st.markdown("#### Fix a column type")

    st.caption(
        "If a column was misread (an ID or a ZIP code read as a number, "
        "ratings 1–5 read as a measurement), set its type here and the "
        "recommendations are recomputed."
    )

    overrides = type_overrides(dataset_key)

    with st.form("type_override_form", border=False):
        column_col, type_col, button_col = st.columns(
            [2, 3, 1], vertical_alignment="bottom"
        )
        table = f"{dataset_key}::{st.session_state[LOADED_ID_KEY][-1]}"
        column_key, type_key = f"type_column::{table}", f"type_choice::{table}"
        column_col.selectbox("Column", list(map(str, df.columns)), key=column_key)
        type_col.selectbox(
            "Treat as",
            list(OVERRIDE_TYPES),
            format_func=lambda t: f"{format_semantic_type(t)}: {OVERRIDE_TYPES[t]}",
            key=type_key,
        )

        # Callbacks, because a run that analyzes an upload doesn't get as far as
        # this tab, and a click made meanwhile would be lost.
        def apply():
            column = st.session_state[column_key]
            semantic_type = st.session_state[type_key]
            problem = type_problem(df, column, semantic_type)

            if problem is None:
                overrides[column] = semantic_type
            else:
                st.session_state[TYPE_PROBLEM_KEY] = problem

        button_col.form_submit_button("Apply", on_click=apply)

    problem = st.session_state.pop(TYPE_PROBLEM_KEY, None)

    if problem is not None:
        st.error(problem)

    if overrides:
        st.caption(
            "Set by you: "
            + ", ".join(
                f"{column} → {format_semantic_type(t)}"
                for column, t in overrides.items()
            )
        )

        st.button(
            "Reset column types", key="reset_type_overrides", on_click=overrides.clear
        )


def display_dataset_tab(df, profile, source_name, notes=(), noted_charts=()):
    """
    Display dataset metadata and preview.
    """

    st.subheader("Dataset")

    st.caption(f"Source: {source_name}")

    display_dataset_notes(df, list(notes), list(noted_charts))

    display_correlation_overview(df, profile)

    st.markdown("### Inferred column types")

    st.write(
        "The engine combines pandas data types, "
        "column names, cardinality, and observed "
        "values to infer how each column should "
        "be interpreted."
    )

    st.dataframe(build_column_profile_table(profile), width="stretch", hide_index=True)

    display_type_overrides(df, source_name)

    st.markdown("### Data preview")

    preview_rows = min(100, len(df))

    st.caption(f"Showing the first {preview_rows} rows.")

    preview = build_display_preview(df, profile, rows=preview_rows)

    st.dataframe(preview, width="stretch", hide_index=True)


# ==================================================
# HOW IT WORKS
# ==================================================


def method_card(number, title, description):
    """
    Display one compact methodology card.
    """

    with st.container(border=True):
        st.markdown(f"### {number}. {title}")

        st.write(description)


def display_method_tab():
    """
    Explain the recommendation pipeline.
    """

    st.subheader("How Visift Works")

    st.write(
        "The engine separates whether a chart "
        "**can be made well** from whether it is "
        "**likely to reveal something useful**."
    )

    row1_col1, row1_col2, row1_col3 = st.columns(3)

    with row1_col1:
        method_card(
            1,
            "Profile",
            ("Analyze types, missing values, cardinality, and distributions."),
        )

    with row1_col2:
        method_card(
            2,
            "Generate",
            (
                "Create semantically valid two-column bar, scatter, line, "
                "box-plot and heatmap candidates. Each column's own histogram "
                "or count bar is listed under Distributions, unscored."
            ),
        )

    with row1_col3:
        method_card(
            3,
            "Evaluate",
            ("Measure semantic fit, readability, data quality, and sample support."),
        )

    row2_col1, row2_col2 = st.columns(2)

    with row2_col1:
        method_card(
            4,
            "Measure patterns",
            (
                "Use chart-specific statistics to "
                "estimate how much useful structure "
                "the chart may reveal."
            ),
        )

    with row2_col2:
        method_card(
            5,
            "Rank & diversify",
            (
                "Combine suitability and pattern "
                "strength, rank candidates, and "
                "remove redundant views."
            ),
        )

    st.markdown("### Recommendation score")

    st.write(
        "A high score requires both a chart that "
        "is appropriate for the data and evidence "
        "of an informative pattern. A visualization "
        "cannot rank highly simply because it is "
        "technically valid."
    )

    score1, score2, score3, score4 = st.columns(4)

    score1.metric("Excellent", "80–100")

    score2.metric("Strong", "65–79")

    score3.metric("Moderate", "50–64")

    score4.metric("Weak", "35–49")

    st.markdown("### Feedback")

    st.write(
        "The 👍 / 👎 under each recommendation (and an optional reason after a "
        "👎) is saved to help evaluate and tune the ranking later. Each vote "
        "stores the chart type, the columns it uses, its rank, score and score "
        "components, the selected outcome, and a random session id. No data "
        "values are stored. For an uploaded file, the file name is never stored "
        "and column names are replaced by a token salted per session, so they "
        "can't be read back. On the hosted demo the "
        "votes live in a file on the server, which can be reset when the app is "
        "redeployed."
    )


# ==================================================
# MAIN APPLICATION
# ==================================================


def main():
    """
    Run the Visift frontend.
    """
    apply_custom_theme()
    mount_png_titles()
    display_header()

    upload_area = st.container()  # above the analysis on screen
    df, source_name, default_target = load_data(upload_area)

    st.session_state["export_csv_name"] = (
        Path(SAMPLES[source_name][0]).name if source_name in SAMPLES else source_name
    )

    # -----------------------------------
    # Dataset validation
    # -----------------------------------

    if df.empty:
        st.error("The dataset contains no rows.")

        st.stop()

    if len(df.columns) == 0:
        st.error("The dataset contains no columns.")

        st.stop()

    # -----------------------------------
    # Analysis
    # -----------------------------------

    try:
        overrides = type_overrides(source_name)
        # Drop overrides for columns that are gone (e.g. a new column subset).
        for column in [c for c in overrides if c not in df.columns]:
            del overrides[column]

        restore = active_restore(source_name)

        target = target_control(
            profile_data(df, tuple(sorted(overrides.items()))),
            default_target=default_target,
            # A new picker for each reopened or analyzed file, so it starts from
            # that file's outcome: the browser would keep the one picked in an
            # earlier file of the same name.
            dataset_key=source_name
            if source_name in SAMPLES
            else f"{source_name}::{st.session_state[LOADED_ID_KEY][-1]}",
        )

        update_link(source_name, target)

        if restore is not None:
            check_restored_target(restore, target)

        st.session_state["feedback_context"] = {
            "dataset": source_name,
            "uploaded": source_name not in SAMPLES,
            "target": target,
        }

        progress_bar = st.progress(0.0, text="Analyzing dataset...")

        def show_progress(stage, fraction):
            progress_bar.progress(min(max(fraction, 0.0), 1.0), text=f"{stage}...")

        (
            profile,
            candidates,
            recommendations,
            notes,
            noted_charts,
            elapsed,
            paradoxes,
            distributions,
        ) = analyze_dataset(df, target, progress=show_progress, types=overrides)

        progress_bar.empty()

        if restore is not None:
            fit_saved_filters(restore, recommendations)
            restore_pins(restore, recommendations, paradoxes, distributions)

    except Exception as error:
        st.error(
            "The visualization engine encountered "
            "an error while analyzing this dataset."
        )

        st.exception(error)

        st.stop()

    # -----------------------------------
    # Overview
    # -----------------------------------

    stats_line = display_dataset_metrics(
        df, profile, candidates, recommendations, elapsed, source_name
    )

    if restore is not None:
        display_restore_summary(restore)

    display_notes_summary(notes)

    # -----------------------------------
    # Controls
    # -----------------------------------

    kept = st.session_state.get(KEPT_KEY)

    if kept is not None:
        saved_filters = kept["filters"]
    else:
        saved_filters = None if restore is None else restore["filters"]

    (selected_chart_types, minimum_score, top_n) = recommendation_controls(
        recommendations, restored=saved_filters
    )

    filters = {
        "chart_types": list(selected_chart_types),
        "minimum_score": int(minimum_score),
        "max_recommendations": int(top_n),
    }
    remember_current_analysis(
        df, source_name, restore, target, filters, recommendations
    )

    report_recommendations = shown_recommendations(
        recommendations, target, selected_chart_types, minimum_score, top_n
    )

    def build_report():
        # Runs only when the button is clicked.
        return html_report(
            df,
            source_name=source_name,
            stats_line=stats_line,
            target=target,
            paradoxes=paradoxes,
            recommendations=report_recommendations,
            notes=notes,
            insight=plain_english_insight,
            findings=findings,
            distributions=shown_distributions(distributions, source_name),
            notices=st.session_state.get(LOAD_NOTICES_KEY, []),
        )

    findings = key_findings(
        {
            "profile": profile,
            "recommendations": recommendations,
            "paradoxes": paradoxes,
            "notes": notes,
            "candidates": candidates,
        },
        df,
        target,
    )

    with st.sidebar:
        st.markdown("### Key findings")
        for finding in findings:
            # Escape "$" so Streamlit Markdown doesn't read it as math.
            st.caption("• " + finding.replace("$", "\\$"))

        st.download_button(
            "Download HTML report",
            data=build_report,
            file_name=f"visift-report-{export_csv_name().rsplit('.', 1)[0]}.html",
            mime="text/html",
            help=("A self-contained page with the charts shown here (works offline)."),
        )

        display_save_analysis(df, source_name, target, filters)

    # -----------------------------------
    # Navigation
    # -----------------------------------

    # The labels must not change between runs: a changed label makes
    # Streamlit rebuild the tabs and jump back to the first one (e.g. after
    # unpinning on the board). The pin count is shown inside the board tab.
    (recommendations_tab, board_tab, dataset_tab, method_tab) = st.tabs(
        ["Recommendations", "My board", "Dataset", "How it works"], key="main_tabs"
    )

    with recommendations_tab:
        display_recommendations_tab(
            df,
            candidates,
            recommendations,
            selected_chart_types,
            minimum_score,
            top_n,
            target=target,
            paradoxes=paradoxes,
            distributions=distributions,
            dataset_key=source_name,
        )

    with board_tab:
        display_board_tab(df, source_name, stats_line, target, notes)

    with dataset_tab:
        display_dataset_tab(df, profile, source_name, notes, noted_charts)

    with method_tab:
        display_method_tab()


if __name__ == "__main__":
    main()
