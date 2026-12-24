"""
The notebook API: from a DataFrame to ranked, explained charts in one call.

    import visift

    recs = visift.recommend(df, target="species")
    recs                    # a ranked table in Jupyter
    recs[0].figure()        # the Plotly figure
    recs.distributions      # every column's own chart, in column order
    recs[0].takeaway        # "Average ... is highest for ..."
    print(recs[0].code())   # a pandas + Plotly snippet that rebuilds it
    visift.report(df, "report.html", target="species")

Nothing here opens a browser or calls fig.show(); Jupyter renders the
returned figures and tables inline.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cached_property
from html import escape
from pathlib import Path
from typing import Any, SupportsIndex, overload

import pandas as pd
import plotly.graph_objects as go

from visift.distributions import distribution_takeaway
from visift.explain import ScoreBreakdown, score_breakdown
from visift.export import chart_code, html_report
from visift.frames import with_string_columns
from visift.insight import plain_english_insight
from visift.overview import correlation_overview
from visift.paradox import Paradox
from visift.pipeline import Analysis, DatasetNote, analyze
from visift.row_usage import RowUsage
from visift.scoring.engine import chart_display_name, recommendation_strength
from visift.summary import key_findings
from visift.types import DistributionChart
from visift.types import Recommendation as RankedChart
from visift.visualization.renderer import (
    ChartData,
    chart_data,
    render_candidate,
    render_correlation_overview,
    visualization_title,
)

__all__ = [
    "Distribution",
    "Recommendation",
    "Recommendations",
    "recommend",
    "report",
    "stats_line",
]


@dataclass(frozen=True, eq=False)
class Recommendation:
    """One ranked chart: what it shows, how it scored, and why."""

    rank: int
    title: str
    chart: str
    x: str
    y: str | None
    score: float
    band: str
    takeaway: str
    driver: bool
    breakdown: ScoreBreakdown = field(repr=False)
    evidence: list[str] = field(repr=False)
    raw: RankedChart = field(repr=False)
    data: pd.DataFrame = field(repr=False)
    source_name: str = field(repr=False, default="data.csv")

    @property
    def chart_name(self) -> str:
        return chart_display_name(self.chart)

    @cached_property
    def _chart_data(self) -> ChartData:
        return chart_data(self.data, self.raw)

    @property
    def row_usage(self) -> RowUsage:
        """Rows available, used and excluded (with reasons) for this chart."""

        return self._chart_data.usage

    def figure(self) -> go.Figure:
        """The Plotly figure, as the app draws it."""

        return render_candidate(self.data, self.raw)

    def code(self) -> str:
        """A pandas + Plotly snippet that rebuilds the chart from source_name."""

        return chart_code(self.raw, self.source_name, self.data, self._chart_data)

    def to_dict(self) -> dict[str, Any]:
        """
        JSON-friendly summary: identity, score, takeaway, evidence, breakdown
        and row usage.
        """

        return {
            "rank": self.rank,
            "title": self.title,
            "chart": self.chart,
            "x": self.x,
            "y": self.y,
            "aggregation": self.raw.get("aggregation"),
            "score": round(self.score, 2),
            "band": self.band,
            "driver": self.driver,
            "takeaway": self.takeaway,
            "evidence": self.evidence,
            "components": {
                key: value
                for key, value in self.raw["components"].items()
                if isinstance(value, (int, float))
            },
            "breakdown": self.breakdown,
            "row_usage": self.row_usage.to_dict(),
        }

    def _repr_html_(self) -> str:
        return (
            f"<p><b>#{self.rank} {escape(self.title)}</b> · {escape(self.chart_name)}"
            f" · score {self.score:.1f} ({escape(self.band)})<br>"
            f"{escape(self.takeaway)}<br><small>{escape(self.breakdown['formula'])}"
            "</small></p>"
        )


@dataclass(frozen=True, eq=False)
class Distribution:
    """
    One column's own chart (a histogram or a count bar), listed in the
    dataset's column order. Distributions are not scored or ranked: Visift
    makes no claim about which are more interesting.
    """

    position: int
    title: str
    chart: str
    x: str
    takeaway: str
    raw: DistributionChart = field(repr=False)
    data: pd.DataFrame = field(repr=False)
    source_name: str = field(repr=False, default="data.csv")

    @property
    def chart_name(self) -> str:
        return chart_display_name(self.chart)

    @cached_property
    def _chart_data(self) -> ChartData:
        return chart_data(self.data, self.raw)

    @property
    def row_usage(self) -> RowUsage:
        """Rows available, used and excluded (with reasons) for this chart."""

        return self._chart_data.usage

    def figure(self) -> go.Figure:
        """The Plotly figure, as the app draws it."""

        return render_candidate(self.data, self.raw)

    def code(self) -> str:
        """A pandas + Plotly snippet that rebuilds the chart from source_name."""

        return chart_code(self.raw, self.source_name, self.data, self._chart_data)

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly summary: identity, takeaway and row usage (no score)."""

        return {
            "position": self.position,
            "title": self.title,
            "chart": self.chart,
            "x": self.x,
            "aggregation": self.raw.get("aggregation"),
            "takeaway": self.takeaway,
            "row_usage": self.row_usage.to_dict(),
        }

    def _repr_html_(self) -> str:
        return (
            f"<p><b>{escape(self.title)}</b> · {escape(self.chart_name)}<br>"
            f"{escape(self.takeaway)}</p>"
        )


class Recommendations(list[Recommendation]):
    """
    The ranked recommendations (a plain list of two-column charts), plus
    what the app shows around them: every column's distribution (unscored,
    in column order), Simpson's paradoxes and dataset notes.
    """

    def __init__(
        self,
        items: list[Recommendation],
        *,
        target: str | None,
        analysis: Analysis,
        data: pd.DataFrame,
        source_name: str,
        distributions: list[Distribution] | None = None,
        notices: list[str] | None = None,
    ) -> None:
        super().__init__(items)
        self.distributions: list[Distribution] = list(distributions or [])
        # What loading the file changed (a sampled upload, dropped empty
        # rows); empty for a DataFrame passed in directly.
        self.notices: list[str] = list(notices or [])
        self.target = target
        self.analysis = analysis
        self.data = data
        self.source_name = source_name

    @overload
    def __getitem__(self, index: SupportsIndex) -> Recommendation: ...

    @overload
    def __getitem__(self, index: slice) -> list[Recommendation]: ...

    def __getitem__(
        self, index: SupportsIndex | slice
    ) -> Recommendation | list[Recommendation]:
        return list.__getitem__(self, index)

    @property
    def summary(self) -> list[str]:
        """Key findings: a few deterministic sentences built from the evidence."""

        return key_findings(self.analysis, self.data, self.target)

    @property
    def paradoxes(self) -> list[Paradox]:
        """Simpson's paradox findings ("Worth a closer look"); never scored."""

        return self.analysis["paradoxes"]

    @property
    def notes(self) -> list[DatasetNote]:
        """Redundant or trivially related columns, kept out of the ranking."""

        return self.analysis["notes"]

    def correlation_overview(self) -> go.Figure | None:
        """
        Heatmap of Spearman correlations between the numeric columns
        (clustered; context only, never scored). None with fewer than 3.
        """

        overview = correlation_overview(self.data, self.analysis["profile"])
        return None if overview is None else render_correlation_overview(overview)

    def to_frame(self) -> pd.DataFrame:
        columns = ["rank", "title", "chart", "x", "y", "score", "band", "driver"]
        rows = [{c: getattr(r, c) for c in columns} for r in self]
        frame = pd.DataFrame(rows, columns=columns)
        frame["takeaway"] = [r.takeaway for r in self]
        return frame

    def _repr_html_(self) -> str:
        rows = "".join(
            f"<tr><td>{r.rank}</td><td>{escape(r.title)}</td>"
            f"<td>{escape(r.chart_name)}</td><td>{r.score:.1f}</td>"
            f"<td>{escape(r.band)}</td><td>{escape(r.takeaway)}</td></tr>"
            for r in self
        )
        heading = f"Visift: {len(self)} recommendations" + (
            f", drivers of <b>{escape(self.target)}</b> first" if self.target else ""
        )
        if self.paradoxes:
            heading += f"; {len(self.paradoxes)} Simpson's paradox finding(s)"
        if self.distributions:
            heading += (
                f"; {len(self.distributions)} column distributions in .distributions"
            )
        return (
            f"<p>{heading}</p><table><thead><tr><th>#</th><th>Chart</th>"
            "<th>Type</th><th>Score</th><th>Band</th><th>Takeaway</th></tr>"
            f"</thead><tbody>{rows}</tbody></table>"
        )


def stats_line(analysis: Analysis, source_name: str) -> str:
    """'penguins.csv · 344 rows · 8 columns · 41 chart candidates' (report header)."""

    profile = analysis["profile"]
    return " · ".join(
        [
            source_name,
            f"{profile['rows']:,} rows",
            f"{profile['columns']} columns",
            f"{len(analysis['candidates'])} chart candidates",
        ]
    )


def _wrap(
    analysis: Analysis,
    df: pd.DataFrame,
    target: str | None,
    top: int | None,
    source_name: str,
) -> Recommendations:
    drivers = {id(r) for r in analysis["drivers"]} if target is not None else set()
    ranked = analysis["recommendations"]
    ranked = ranked if top is None else ranked[:top]

    items = [
        Recommendation(
            rank=rank,
            title=visualization_title(r, df),
            chart=r["chart"],
            x=r["x"],
            y=r.get("y"),
            score=float(r["score"]),
            band=recommendation_strength(float(r["score"])),
            takeaway=plain_english_insight(df, r),
            driver=id(r) in drivers,
            breakdown=score_breakdown(r),
            evidence=list(r["reasons"]),
            raw=r,
            data=df,
            source_name=source_name,
        )
        for rank, r in enumerate(ranked, start=1)
    ]

    distributions = [
        Distribution(
            position=position,
            title=visualization_title(d, df),
            chart=d["chart"],
            x=d["x"],
            takeaway=distribution_takeaway(df, d),
            raw=d,
            data=df,
            source_name=source_name,
        )
        for position, d in enumerate(analysis["distributions"], start=1)
    ]

    return Recommendations(
        items,
        target=target,
        analysis=analysis,
        data=df,
        source_name=source_name,
        distributions=distributions,
    )


def recommend(
    df: pd.DataFrame,
    target: str | None = None,
    top: int | None = 5,
    *,
    types: Mapping[str, str] | None = None,
    source_name: str = "data.csv",
    n_jobs: int | None = 1,
) -> Recommendations:
    """
    Rank the two-column charts worth looking at first in df, and list every
    column's own distribution (recs.distributions, unscored, in column order).

    target: an outcome column to explain; charts involving it ("drivers")
    come first. top: how many ranked charts to return (None for all); it
    does not limit the distributions. types overrides
    inferred column types, e.g. {"zip": "categorical", "id": "identifier"}
    (see visift.semantic_types.OVERRIDE_TYPES; ValueError if a column can't
    take the type). source_name is the file name the code snippets read
    from. Column names are used as text (a column named 0 is "0"); repeated
    names raise ValueError, and so does a text with half of a character in
    it, such as an emoji that was cut in two.
    """

    if target is not None and target not in df.columns:
        raise KeyError(f"target {target!r} is not a column of the DataFrame")

    # Charts, code and takeaways name columns by text, as analysis does.
    df = with_string_columns(df)
    target = None if target is None else str(target)

    analysis = analyze(df, target=target, types=types, n_jobs=n_jobs)
    return _wrap(analysis, df, target, top, source_name)


def report(
    df: pd.DataFrame,
    path: str | Path,
    target: str | None = None,
    top: int | None = 10,
    *,
    types: Mapping[str, str] | None = None,
    source_name: str = "data.csv",
    n_jobs: int | None = 1,
) -> Path:
    """
    Write the offline HTML report (paradoxes, the top recommendations with
    takeaways and score breakdowns, every column's distribution, dataset
    notes) to path and return it.
    """

    recs = recommend(
        df, target, top, types=types, source_name=source_name, n_jobs=n_jobs
    )
    return write_report(recs, path)


def write_report(recs: Recommendations, path: str | Path) -> Path:
    page = html_report(
        recs.data,
        source_name=recs.source_name,
        stats_line=stats_line(recs.analysis, recs.source_name),
        target=recs.target,
        paradoxes=recs.paradoxes,
        recommendations=[r.raw for r in recs],
        notes=recs.notes,
        distributions=[d.raw for d in recs.distributions],
        insight=plain_english_insight,
        findings=recs.summary,
        notices=recs.notices,
    )
    out = Path(path)
    out.write_text(page, encoding="utf-8")
    return out
