"""
Frozen reference detectors for the mechanical-relationship rules (R1-R6) and
the scheduling and selection caveats (K1-K3).

Evaluation code only: nothing in src/visift imports this module, and it
changes no score, rank or output of Visift. It exists so the pre-registration
(evaluation/mechanical_rules_preregistration.md) fixes every rule exactly,
in code, before any synthetic or external result is seen. A later production
implementation must reproduce these detectors' flags on every table in the
regression gates; where the two differ, the difference is reported, and this
file is not edited to match.

Every threshold is a module constant below and is frozen with this commit.

Each detector takes the table and Visift's own analysis of it
(``visift.pipeline.analyze``) and returns plain dicts:

- suppression rules (R1, R2, R3, R5): {"rule", "columns": (a, b), "reason",
  "evidence"} for an unordered column pair whose charts would leave the
  ranking and move to the notes;
- annotation rules (R4, R6) and caveats (K1-K3): {"rule", "columns" or
  "chart", "text", "evidence"}, which change no rank.
"""

from __future__ import annotations

import itertools
import warnings
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from visift.redundancy import bias_corrected_cramers_v, eta_squared
from visift.semantic_types import calendar_field, is_calendar_label_text

# --------------------------------------------------
# Frozen thresholds
# --------------------------------------------------

MIN_ROWS = 30  # minimum pairwise support anywhere (the redundancy module's)

# R1 whole near-duplicate clusters
R1_PAIR_SPEARMAN_FLOOR = 0.90

# R2 timestamp components
R2_MATCH_SHARE = 0.99
R2_MAX_OFFSETS = 2
R2_MIN_PART_VALUES = 3  # 2 for year
R2_PARTS = (
    ("hour", 24),
    ("day", None),
    ("month", None),
    ("year", None),
    ("weekday", 7),
)

# R3 sentinel-coded missingness
R3_MIN_SENTINEL_SHARE = 0.05
R3_DETERMINES = 0.99
R3_REST_MAX = 0.50
R3_RESIDUAL_MAX = 0.30  # |Spearman| or eta (sqrt of eta squared)

# R4 shared trend
R4_TREND_MIN = 0.50
R4_LEVELS_MIN = 0.50
R4_MIN_YEARS = 20  # yearly changes needed
R4_P_MIN = 0.10

# R5 calendar schedules
R5_MIN_SPAN_DAYS = 730
R5_CONSISTENT = 0.99
R5_MAX_LEVELS = 12

# R6 nonlinear joint determination
R6_PRESCREEN_R2 = 0.99
R6_CV_R2 = 0.999
R6_SINGLE_MAX = 0.99
R6_MAX_ROWS = 50_000
R6_MIN_ROWS = 100

# K1 uneven calendar coverage with a mix shift
K1_RATIO = 3.0
K1_SHIFT = 0.30
K1_P = 0.001
K1_MAX_PARTNER_LEVELS = 31

# K2 calendar gaps tied to the measure
K2_MIN_EXPECTED = 5.0
K2_PARTNER_LEVELS = (2, 12)
K2_P = 0.001
K2_ETA2_MIN = 0.01
K2_V_MIN = 0.10

# K3 selective recording
K3_MAX_SHARE = 0.50
K3_RANK_BISERIAL = 0.30
K3_P = 0.001

NUMERIC = {"numeric_continuous", "numeric_discrete"}
WEEKDAY_NAMES = {
    "mon", "tue", "tues", "wed", "thu", "thur", "thurs", "fri", "sat", "sun",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
}  # fmt: skip


# --------------------------------------------------
# Helpers
# --------------------------------------------------


def _types(analysis: dict[str, Any]) -> dict[str, str]:
    return {
        p["name"]: p["semantic_type"] for p in analysis["profile"]["column_profiles"]
    }


def _noted_pairs(analysis: dict[str, Any]) -> set[frozenset[str]]:
    return {
        frozenset((c["x"], c["y"]))
        for c in analysis.get("noted_charts", [])
        if c.get("y") is not None
    }


def _datetimes(df: pd.DataFrame, types: dict[str, str]) -> dict[str, pd.Series]:
    out = {}
    for c, t in types.items():
        if t != "datetime" or c not in df.columns:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            parsed = pd.to_datetime(df[c], utc=True, errors="coerce", format="mixed")
        if parsed.notna().mean() >= 0.9:
            out[c] = parsed
    return out


def _part(ts: pd.Series, part: str) -> pd.Series:
    if part == "weekday":
        return ts.dt.dayofweek.astype("float")
    return getattr(ts.dt, part).astype("float")


def is_calendar_column(series: pd.Series) -> bool:
    """A month/quarter/day/week number, month names or weekday names."""

    if calendar_field(series) or is_calendar_label_text(series):
        return True
    values = {str(v).strip().lower() for v in series.dropna().unique()}
    return bool(values) and values <= WEEKDAY_NAMES


def _spearman(a: pd.Series, b: pd.Series) -> tuple[float, float, int]:
    d = pd.DataFrame({"a": a, "b": b}).dropna()
    if len(d) < 3 or d["a"].nunique() < 2 or d["b"].nunique() < 2:
        return (float("nan"), float("nan"), len(d))
    rho, p = stats.spearmanr(d["a"], d["b"])
    return (float(rho), float(p), len(d))


def _association(x: pd.Series, y: pd.Series, numeric_x: bool, numeric_y: bool) -> float:
    """|Spearman| for two numeric columns, eta for numeric by categorical, V otherwise."""

    if numeric_x and numeric_y:
        return abs(_spearman(x, y)[0])
    if numeric_x:
        return float(np.sqrt(max(0.0, eta_squared(y, x))))
    if numeric_y:
        return float(np.sqrt(max(0.0, eta_squared(x, y))))
    return float(bias_corrected_cramers_v(x, y))


def _chart_key(c: dict[str, Any]) -> str:
    return "|".join(str(c.get(k) or "") for k in ("chart", "x", "y", "aggregation"))


# --------------------------------------------------
# R1 whole near-duplicate clusters (suppress)
# --------------------------------------------------


def r1_clusters(df: pd.DataFrame, analysis: dict[str, Any]) -> list[dict[str, Any]]:
    aliases = analysis.get("aliases", {})
    clusters: dict[str, set[str]] = {}
    for member, rep in aliases.items():
        if member != rep:
            clusters.setdefault(rep, {rep}).add(member)
    noted = _noted_pairs(analysis)
    flagged = []
    for members in clusters.values():
        for a, b in itertools.combinations(sorted(members), 2):
            if frozenset((a, b)) in noted:
                continue
            rho, _, n = _spearman(
                pd.to_numeric(df[a], errors="coerce"),
                pd.to_numeric(df[b], errors="coerce"),
            )
            if (
                n >= MIN_ROWS
                and np.isfinite(rho)
                and abs(rho) >= R1_PAIR_SPEARMAN_FLOOR
            ):
                flagged.append({
                    "rule": "R1",
                    "columns": (a, b),
                    "reason": (
                        f"{a} and {b} are in one near-duplicate group ({', '.join(sorted(members))}); "
                        f"Spearman {rho:.2f} with each other."
                    ),
                    "evidence": {"cluster": sorted(members), "spearman": round(rho, 4), "n": n},
                })  # fmt: skip
    return flagged


# --------------------------------------------------
# R2 timestamp components (suppress)
# --------------------------------------------------


def r2_parts(df: pd.DataFrame, analysis: dict[str, Any]) -> list[dict[str, Any]]:
    types = _types(analysis)
    flagged = []
    for t, ts in _datetimes(df, types).items():
        for c in df.columns:
            if c == t or not pd.api.types.is_numeric_dtype(df[c]):
                continue
            for part, period in R2_PARTS:
                base = _part(ts, part)
                d = pd.DataFrame({"v": df[c].astype("float"), "p": base}).dropna()
                if len(d) < MIN_ROWS:
                    continue
                need = 2 if part == "year" else R2_MIN_PART_VALUES
                if d["p"].nunique() < need:
                    continue
                diff = d["v"] - d["p"]
                if period:
                    diff = diff % period
                counts = diff.value_counts()
                offsets = list(counts.index[:R2_MAX_OFFSETS])
                share = counts.iloc[:R2_MAX_OFFSETS].sum() / len(d)
                if counts.iloc[0] / len(d) >= R2_MATCH_SHARE:
                    offsets, share = offsets[:1], counts.iloc[0] / len(d)
                elif share < R2_MATCH_SHARE:
                    continue
                if any(d["p"][diff == o].nunique() < need for o in offsets):
                    continue
                flagged.append({
                    "rule": "R2",
                    "columns": (c, t),
                    "reason": f"{c} is the {part} of {t} in {share:.1%} of rows.",
                    "evidence": {"part": part, "offsets": [float(o) for o in offsets], "share": round(float(share), 4)},
                })  # fmt: skip
                break
    return flagged


# --------------------------------------------------
# R3 sentinel-coded missingness (suppress)
# --------------------------------------------------


def r3_sentinels(
    df: pd.DataFrame, analysis: dict[str, Any], target: str | None = None
) -> list[dict[str, Any]]:
    types = _types(analysis)
    flagged: list[dict[str, Any]] = []
    seen: set[frozenset[str]] = set()
    for x in [c for c in df.columns if types.get(c) in NUMERIC and c != target]:
        xv = pd.to_numeric(df[x], errors="coerce")
        present = xv.notna()
        if present.sum() < MIN_ROWS:
            continue
        for s in sorted({xv.min(), xv.max()}):
            is_s = present & (xv == s)
            share = is_s.sum() / present.sum()
            if share < R3_MIN_SENTINEL_SHARE or (present & ~is_s).sum() < MIN_ROWS:
                continue
            for y in df.columns:
                if y in (x, target) or frozenset((x, y)) in seen:
                    continue
                yv = df[y]
                y_numeric = types.get(y) in NUMERIC
                ys = yv[is_s].dropna()
                if ys.empty:
                    continue
                if y_numeric:
                    yn = pd.to_numeric(yv, errors="coerce")
                    edges = [e for e in {yn.min(), yn.max()} if np.isfinite(e)]
                    hit = None
                    for v in edges:
                        a = (yn[is_s] == v).mean()
                        b = (yn[present & ~is_s] == v).mean()
                        if a >= R3_DETERMINES and b <= R3_REST_MAX:
                            hit = (v, a, b)
                            break
                    if hit is None:
                        continue
                    v = hit[0]
                    y_is_v = yn == v
                    rest = present & ~is_s & yn.notna() & ~y_is_v
                    if rest.sum() < MIN_ROWS:
                        continue
                    residual = abs(_spearman(xv[rest], yn[rest])[0])
                    direction = (hit[1], hit[2])
                else:
                    v = ys.value_counts().index[0]
                    y_is_v = yv == v
                    a = y_is_v[is_s].mean()
                    back = is_s[y_is_v].mean() if y_is_v.any() else 0.0
                    if a < R3_DETERMINES or back < R3_DETERMINES:
                        continue
                    rest = present & ~is_s & yv.notna() & ~y_is_v
                    if rest.sum() < MIN_ROWS or yv[rest].nunique() < 2:
                        continue
                    residual = float(np.sqrt(max(0.0, eta_squared(yv[rest], xv[rest]))))
                    direction = (float(a), float(back))
                if not np.isfinite(residual) or residual >= R3_RESIDUAL_MAX:
                    continue
                seen.add(frozenset((x, y)))
                flagged.append({
                    "rule": "R3",
                    "columns": (x, y),
                    "reason": (
                        f"{x} = {s:g} marks {y} = {v} ({share:.1%} of rows); "
                        f"without those rows the link is weak ({residual:.2f})."
                    ),
                    "evidence": {"sentinel": float(s), "share": round(float(share), 4), "partner_value": str(v),
                                 "determines": [round(float(z), 4) for z in direction],
                                 "residual": round(float(residual), 4), "rest_rows": int(rest.sum())},
                })  # fmt: skip
    return flagged


# --------------------------------------------------
# R5 calendar schedules (suppress)
# --------------------------------------------------


def r5_schedules(
    df: pd.DataFrame, analysis: dict[str, Any], r2: list[dict[str, Any]] | None = None
) -> list[dict[str, Any]]:
    types = _types(analysis)
    r2 = r2 if r2 is not None else r2_parts(df, analysis)
    flagged = []
    for t, ts in _datetimes(df, types).items():
        span = (ts.max() - ts.min()).days
        if span < R5_MIN_SPAN_DAYS or ts.dt.year.nunique() < 2:
            continue
        key = ts.dt.strftime("%m-%d")
        day_parts = [
            f["columns"][0]
            for f in r2
            if f["columns"][1] == t and f["evidence"]["part"] in ("month", "day")
        ]
        for z in df.columns:
            if z == t or not (2 <= df[z].nunique() <= R5_MAX_LEVELS):
                continue
            d = pd.DataFrame({"k": key, "z": df[z], "t": ts}).dropna()
            if len(d) < MIN_ROWS:
                continue
            consistent = float((d.groupby("k")["z"].nunique() == 1).mean())
            if consistent < R5_CONSISTENT:
                continue
            d = d.sort_values("t")
            changes = int((d["z"] != d["z"].shift()).sum())
            per_year = changes / d["t"].dt.year.nunique()
            if per_year > d["z"].nunique() + 1:
                continue
            for other in [t, *day_parts]:
                if other == z:
                    continue
                flagged.append({
                    "rule": "R5",
                    "columns": (z, other),
                    "reason": f"{z} follows a fixed calendar: the same level on the same date every year.",
                    "evidence": {"datetime": t, "consistent_share": round(consistent, 4), "runs_per_year": round(per_year, 2)},
                })  # fmt: skip
    return flagged


# --------------------------------------------------
# R4 shared trend (annotate)
# --------------------------------------------------


def _yearly(ts: pd.Series, values: pd.Series) -> pd.Series:
    d = pd.DataFrame({"t": ts, "v": values}).dropna().sort_values("t")
    if d.empty:
        return pd.Series(dtype=float)
    month = d["t"].iloc[0].month
    d = d[d["t"].dt.month == month]
    return d.groupby(d["t"].dt.year)["v"].first()


def r4_shared_trend(df: pd.DataFrame, analysis: dict[str, Any]) -> list[dict[str, Any]]:
    types = _types(analysis)
    aliases = analysis.get("aliases", {})
    numeric = [
        c for c in df.columns if types.get(c) in NUMERIC and aliases.get(c, c) == c
    ]
    out = []
    for t, ts in _datetimes(df, types).items():
        if ts.nunique() < len(ts.dropna()) * 0.99:
            continue  # not one row per time point
        tnum = (ts - ts.min()).dt.total_seconds()
        trending = [
            c for c in numeric if abs(_spearman(df[c], tnum)[0]) >= R4_TREND_MIN
        ]
        for a, b in itertools.combinations(trending, 2):
            levels = _spearman(df[a], df[b])[0]
            if not np.isfinite(levels) or abs(levels) < R4_LEVELS_MIN:
                continue
            ya, yb = _yearly(ts, df[a]), _yearly(ts, df[b])
            both = pd.DataFrame({"a": ya, "b": yb}).dropna()
            both = (
                both[both.index.to_series().diff().fillna(1) == 1]
                if len(both)
                else both
            )
            # Log changes (growth rates) when both series are strictly positive,
            # else plain changes.
            changes = (np.log(both) if (both > 0).all().all() else both).diff().dropna()
            if len(changes) < R4_MIN_YEARS:
                continue
            rho, p, n = _spearman(changes["a"], changes["b"])
            if not np.isfinite(p) or p < R4_P_MIN:
                continue
            first, last = int(both.index.min()), int(both.index.max())
            out.append({
                "rule": "R4",
                "columns": (a, b),
                "text": (
                    f"Both series trend over {first} to {last}. Their year-over-year changes are not "
                    f"clearly related (Spearman {rho:.2f}, p {p:.2f}, {n} years), so the link shown "
                    "may mostly reflect the shared trend."
                ),
                "evidence": {"datetime": t, "levels": round(float(levels), 4), "changes_rho": round(float(rho), 4),
                             "p": round(float(p), 4), "years": n},
            })  # fmt: skip
    return out


# --------------------------------------------------
# R6 nonlinear joint determination (annotate: dataset note)
# --------------------------------------------------


def _quadratic_r2(X: np.ndarray, y: np.ndarray) -> float:
    Z = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)
    cols = [np.ones(len(Z))] + [Z[:, i] for i in range(Z.shape[1])]
    cols += [Z[:, i] * Z[:, j] for i in range(Z.shape[1]) for j in range(i, Z.shape[1])]
    A = np.column_stack(cols)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ coef
    tss = ((y - y.mean()) ** 2).sum()
    return float(1 - (resid**2).sum() / tss) if tss > 0 else 0.0


def _cv_r2(X: np.ndarray, y: np.ndarray) -> float:
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.model_selection import KFold, cross_val_score

    model = HistGradientBoostingRegressor(max_iter=200, random_state=0)
    cv = KFold(5, shuffle=True, random_state=0)
    return float(cross_val_score(model, X, y, cv=cv, scoring="r2").mean())


def r6_joint(df: pd.DataFrame, analysis: dict[str, Any]) -> list[dict[str, Any]]:
    types = _types(analysis)
    aliases = analysis.get("aliases", {})
    numeric = [
        c for c in df.columns if types.get(c) in NUMERIC and aliases.get(c, c) == c
    ]
    noted = _noted_pairs(analysis)
    out = []
    for triple in itertools.combinations(numeric, 3):
        if any(frozenset(p) in noted for p in itertools.combinations(triple, 2)):
            continue
        d = df[list(triple)].apply(pd.to_numeric, errors="coerce").dropna()
        if len(d) < R6_MIN_ROWS:
            continue
        if len(d) > R6_MAX_ROWS:
            d = d.sample(R6_MAX_ROWS, random_state=0)
        passed = []
        for y in triple:
            x1, x2 = (c for c in triple if c != y)
            Y = d[y].to_numpy(float)
            if Y.std() == 0:
                continue
            if _quadratic_r2(d[[x1, x2]].to_numpy(float), Y) < R6_PRESCREEN_R2:
                continue
            if (
                max(_quadratic_r2(d[[x]].to_numpy(float), Y) for x in (x1, x2))
                > R6_SINGLE_MAX
            ):
                continue
            single = max(_cv_r2(d[[x]].to_numpy(float), Y) for x in (x1, x2))
            if single > R6_SINGLE_MAX:
                continue
            r2 = _cv_r2(d[[x1, x2]].to_numpy(float), Y)
            if r2 >= R6_CV_R2:
                passed.append((y, round(r2, 5), round(single, 4)))
        if passed:
            names = ", ".join(triple[:-1]) + " and " + triple[-1]
            best = max(r for _, r, _ in passed)
            out.append({
                "rule": "R6",
                "columns": triple,
                "text": (
                    f"{names} are tied by a near-exact formula (out-of-sample R² {best:.4f}): "
                    "any one follows closely from the other two."
                ),
                "evidence": {"orientations": passed, "rows": len(d)},
            })  # fmt: skip
    return out


# --------------------------------------------------
# Caveats (annotate a chart's takeaway)
# --------------------------------------------------


def _measure_link(
    df: pd.DataFrame, z: str, m: str, numeric_m: bool
) -> tuple[bool, str, float]:
    d = df[[z, m]].dropna()
    if len(d) < MIN_ROWS or d[z].nunique() < 2:
        return (False, "", float("nan"))
    if numeric_m and d[m].nunique() > 2:
        groups = [g[m].to_numpy(float) for _, g in d.groupby(z) if len(g) > 0]
        p = float(stats.kruskal(*groups).pvalue)
        e2 = float(eta_squared(d[z], d[m]))
        return (p <= K2_P and e2 >= K2_ETA2_MIN, f"eta2 {e2:.3f}", p)
    table = pd.crosstab(d[z], d[m])
    if min(table.shape) < 2:
        return (False, "", float("nan"))
    p = float(stats.chi2_contingency(table)[1])
    v = float(bias_corrected_cramers_v(d[z], d[m]))
    return (p <= K2_P and v >= K2_V_MIN, f"V {v:.2f}", p)


def caveats(
    df: pd.DataFrame,
    analysis: dict[str, Any],
    charts: list[dict[str, Any]],
    excluded_partners: dict[str, set[str]] | None = None,
) -> list[dict[str, Any]]:
    """K1-K3 for the given ranked charts. excluded_partners maps a calendar
    column to columns that may not serve as its K1/K2 partner (its R2/R5
    partners and redundancy-flagged partners)."""

    types = _types(analysis)
    excluded_partners = excluded_partners or {}
    noted = _noted_pairs(analysis)
    calendar = {c for c in df.columns if is_calendar_column(df[c])}
    out = []
    for chart in charts:
        x, y, kind = chart.get("x"), chart.get("y"), chart.get("chart")
        if y is None:
            continue
        key = _chart_key(chart)
        # K1 uneven calendar coverage with a mix shift
        for g in [
            c for c in (x, y) if c in calendar and kind in ("bar", "box", "heatmap")
        ]:
            counts = df[g].value_counts()
            if len(counts) < 2:
                continue
            ratio = counts.max() / counts.median()
            if ratio < K1_RATIO:
                continue
            best = None
            for o in df.columns:
                if (
                    o in (x, y, g)
                    or o in calendar
                    or o in excluded_partners.get(g, set())
                    or frozenset((g, o)) in noted
                ):
                    continue
                d = df[[g, o]].dropna()
                if len(d) < MIN_ROWS:
                    continue
                if d[o].nunique() <= K1_MAX_PARTNER_LEVELS:
                    table = pd.crosstab(d[g], d[o])
                    if min(table.shape) < 2:
                        continue
                    p = float(stats.chi2_contingency(table)[1])
                    v = float(bias_corrected_cramers_v(d[g], d[o]))
                    label = "Cramér's V"
                elif types.get(o) in NUMERIC:
                    groups = [grp[o].to_numpy(float) for _, grp in d.groupby(g)]
                    p = float(stats.kruskal(*groups).pvalue)
                    v = float(np.sqrt(max(0.0, eta_squared(d[g], d[o]))))
                    label = "eta"
                else:
                    continue
                if p <= K1_P and v >= K1_SHIFT and (best is None or v > best[1]):
                    best = (o, v, label)
            if best is None:
                continue
            top = counts.index[0]
            out.append({
                "rule": "K1",
                "chart": key,
                "text": (
                    f"Rows are uneven across {g}: {top} holds {counts.max() / counts.sum():.1%} of rows, against a "
                    f"median of {counts.median() / counts.sum():.1%} per level. {best[0]} also differs across {g} "
                    f"({best[2]} {best[1]:.2f}), so differences between levels may partly reflect that mix."
                ),
                "evidence": {"calendar": g, "ratio": round(float(ratio), 2), "partner": best[0], "shift": round(best[1], 4)},
            })  # fmt: skip
        # K2 calendar gaps tied to the measure
        if kind in ("bar", "box"):
            for g in [c for c in (x, y) if c in calendar]:
                m = y if g == x else x
                numeric_m = types.get(m) in NUMERIC
                lo, hi = K2_PARTNER_LEVELS
                for z in df.columns:
                    if (
                        z in (x, y)
                        or z in calendar
                        or z in excluded_partners.get(g, set())
                    ):
                        continue
                    if not (lo <= df[z].nunique() <= hi) or pd.api.types.is_float_dtype(
                        df[z]
                    ):
                        continue
                    table = pd.crosstab(df[g], df[z])
                    n = table.values.sum()
                    if n < MIN_ROWS:
                        continue
                    expected = np.outer(table.sum(1), table.sum(0)) / n
                    gaps = [
                        (table.index[i], table.columns[j])
                        for i, j in zip(  # noqa: B905
                            *np.where(
                                (table.values == 0) & (expected >= K2_MIN_EXPECTED)
                            )
                        )
                    ]
                    if not gaps:
                        continue
                    linked, effect, p = _measure_link(df, z, m, numeric_m)
                    if not linked:
                        continue
                    by_level: dict[Any, list[Any]] = {}
                    for a, b in gaps:
                        by_level.setdefault(b, []).append(a)
                    first = next(iter(by_level))
                    out.append({
                        "rule": "K2",
                        "chart": key,
                        "text": (
                            f"No {first} rows fall on {', '.join(map(str, by_level[first]))} ({z}). "
                            f"{z} is related to {m} ({effect}), so differences between {g} levels "
                            f"may partly reflect {z}."
                        ),
                        "evidence": {"calendar": g, "partner": z, "gaps": [list(map(str, gp)) for gp in gaps],
                                     "effect": effect, "p": p},
                    })  # fmt: skip
        # K3 selective recording
        if kind == "scatter":
            both = df[[x, y]].dropna()
            share = len(both) / len(df) if len(df) else 1.0
            if share >= K3_MAX_SHARE:
                continue
            sparse = x if df[x].notna().mean() < df[y].notna().mean() else y
            recorded = df[sparse].notna()
            best = None
            for o in df.columns:
                if o == sparse or types.get(o) not in NUMERIC or df[o].nunique() < 3:
                    continue
                a, b = df[o][recorded].dropna(), df[o][~recorded].dropna()
                if len(a) < MIN_ROWS or len(b) < MIN_ROWS:
                    continue
                res = stats.mannwhitneyu(a, b)
                r = 2 * res.statistic / (len(a) * len(b)) - 1
                if (
                    res.pvalue <= K3_P
                    and abs(r) >= K3_RANK_BISERIAL
                    and (best is None or abs(r) > abs(best[1]))
                ):
                    best = (o, r, float(a.median()), float(b.median()))
            if best is None:
                continue
            word = "higher" if best[1] > 0 else "lower"
            out.append({
                "rule": "K3",
                "chart": key,
                "text": (
                    f"{sparse} is recorded in {df[sparse].notna().mean():.1%} of rows, and those rows have "
                    f"{word} {best[0]} (median {best[2]:.4g} vs {best[3]:.4g}). The chart shows only recorded "
                    "rows, so the pattern may not hold for the others."
                ),
                "evidence": {"sparse": sparse, "share": round(share, 4), "column": best[0], "rank_biserial": round(float(best[1]), 4)},
            })  # fmt: skip
    return out


# --------------------------------------------------
# Everything at once
# --------------------------------------------------


def detect_all(
    df: pd.DataFrame,
    analysis: dict[str, Any],
    target: str | None = None,
    caveat_charts: int | None = 10,
) -> dict[str, Any]:
    r1 = r1_clusters(df, analysis)
    r2 = r2_parts(df, analysis)
    r3 = r3_sentinels(df, analysis, target)
    r5 = r5_schedules(df, analysis, r2)
    suppressed = r1 + r2 + r3 + r5
    excluded: dict[str, set[str]] = {}
    for f in r2 + r5:
        a, b = f["columns"]
        excluded.setdefault(a, set()).add(b)
        excluded.setdefault(b, set()).add(a)
    pairs = {frozenset(f["columns"]) for f in suppressed}
    ranked = [
        c
        for c in analysis["recommendations"]
        if frozenset((c.get("x"), c.get("y"))) not in pairs
    ]
    charts = ranked if caveat_charts is None else ranked[:caveat_charts]
    return {
        "suppress": suppressed,
        "annotate": r4_shared_trend(df, analysis) + r6_joint(df, analysis),
        "caveats": caveats(df, analysis, charts, excluded),
        "ranked_after": [_chart_key(c) for c in ranked],
    }
