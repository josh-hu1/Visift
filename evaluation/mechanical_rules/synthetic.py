"""
Synthetic positive controls, hard negative controls and pure-noise tables
for the mechanical-relationship rules and caveats.

Frozen with the pre-registration and NOT run before it was committed. Every
scenario plants one structure (or a near miss of it) and states what the
frozen reference detector must do: fire on the planted pair or chart
("positive") or stay silent on it ("negative"). Pure-noise tables must
produce nothing from any rule.

    PYTHONPATH=src:. python -m evaluation.mechanical_rules.synthetic \
        evaluation/results/mechanical_rules_v1/synthetic.json
"""

from __future__ import annotations

import json
import sys
import warnings
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from evaluation.mechanical_rules import reference as ref

warnings.filterwarnings("ignore")

SIZES = (50, 200, 1000, 5000, 50000)
REPLICATES = {50: 20, 200: 100, 1000: 100, 5000: 100, 50000: 20}


@dataclass(frozen=True)
class Scenario:
    name: str
    rule: str  # R1..R6, K1..K3, or "all" for pure noise
    kind: str  # "positive" | "negative" | "noise"
    make: Callable[[np.random.Generator, int], tuple[pd.DataFrame, Any]]
    gated_sizes: tuple[int, ...]  # sizes whose rate is gated; others reported


def _dates(rng: np.random.Generator, n: int, start: str, days: int) -> pd.Series:
    offsets = np.sort(rng.integers(0, days, n))
    return pd.Series(pd.Timestamp(start) + pd.to_timedelta(offsets, unit="D"))


def _daily(n: int, start: str = "2011-01-01") -> pd.Series:
    return pd.Series(pd.date_range(start, periods=n, freq="D"))


def _extras(rng: np.random.Generator, n: int) -> dict[str, Any]:
    return {
        "noise_a": rng.normal(size=n),
        "noise_b": rng.gamma(2.0, 1.0, n),
        "group": rng.choice(list("ABCD"), n),
    }


# ---------------- R1 ----------------


def r1_noisy_readings(rng, n):
    latent = rng.normal(size=n)
    df = pd.DataFrame({"mid": latent, "low": latent + rng.normal(0, 0.22, n),
                       "high": latent + rng.normal(0, 0.22, n), **_extras(rng, n)})  # fmt: skip
    return df, ("low", "high")


def r1_outside_cluster(rng, n):
    latent = rng.normal(size=n)
    df = pd.DataFrame({"mid": latent, "low": latent + rng.normal(0, 0.1, n),
                       "loose": latent + rng.normal(0, 0.5, n), **_extras(rng, n)})  # fmt: skip
    return df, ("low", "loose")


# ---------------- R2 ----------------


def r2_hourly_local(rng, n):
    hours = np.sort(rng.choice(6 * 365 * 24, size=n, replace=False))
    utc = pd.Series(
        pd.Timestamp("2013-01-01", tz="UTC") + pd.to_timedelta(hours, unit="h")
    )
    local = utc.dt.tz_convert("America/New_York")
    df = pd.DataFrame({"time_hour": utc.dt.strftime("%Y-%m-%dT%H:%M:%SZ"), "hour": local.dt.hour,
                       "day": local.dt.day, "month": local.dt.month, "temp": rng.normal(15, 8, n)})  # fmt: skip
    expected = [p for p in ("hour", "day", "month") if df[p].nunique() >= 3]
    return df, [(p, "time_hour") for p in expected]


def r2_daily_codes(rng, n):
    t = _dates(rng, n, "2011-01-01", 731)
    df = pd.DataFrame({"dteday": t.dt.strftime("%Y-%m-%d"), "yr": t.dt.year - 2011, "mnth": t.dt.month,
                       "weekday": (t.dt.dayofweek + 1) % 7, "cnt": rng.poisson(4000, n)})  # fmt: skip
    expected = [
        (c, "dteday")
        for c, need in (("yr", 2), ("mnth", 3), ("weekday", 3))
        if df[c].nunique() >= need
    ]
    return df, expected


def r2_noisy_hour(rng, n):
    df, _ = r2_hourly_local(rng, n)
    df["hour"] = df["hour"].astype("int64")
    bump = rng.random(n) < 0.05
    df.loc[bump, "hour"] = (df.loc[bump, "hour"] + rng.choice([-1, 1], bump.sum())) % 24
    return df, [("hour", "time_hour")]


def r2_flags_beside_dates(rng, n):
    t = _dates(rng, n, "2011-01-01", 731)
    df = pd.DataFrame({"dteday": t.dt.strftime("%Y-%m-%d"), "holiday": (rng.random(n) < 0.03).astype(int),
                       "workingday": (t.dt.dayofweek < 5).astype(int), "rare": (rng.random(n) < 0.005).astype(int),
                       "cnt": rng.poisson(4000, n)})  # fmt: skip
    return df, [("holiday", "dteday"), ("workingday", "dteday"), ("rare", "dteday")]


# ---------------- R3 ----------------


def r3_shared_not_measured(rng, n):
    x = rng.lognormal(3, 0.4, n)
    y = np.exp(0.2 * (np.log(x) - 3) / 0.4 + rng.normal(0, 1, n)) * 80
    missing = rng.random(n) < 0.30
    x[missing], y[missing] = 0, 0
    y[(~missing) & (rng.random(n) < 0.25)] = 0
    return pd.DataFrame(
        {"skin": np.round(x), "insulin": np.round(y), **_extras(rng, n)}
    ), [("skin", "insulin")]


def r3_never_contacted(rng, n):
    never = rng.random(n) < 0.80
    days = np.where(never, -1, rng.integers(1, 400, n))
    outcome = np.where(never, "unknown", rng.choice(["failure", "success", "other"], n))
    return pd.DataFrame({"pdays": days, "poutcome": outcome, **_extras(rng, n)}), [
        ("pdays", "poutcome")
    ]


def r3_rain_runoff(rng, n):
    rain = np.where(rng.random(n) < 0.6, 0.0, rng.gamma(2, 5, n))
    runoff = np.where(
        rain == 0, 0.0, np.maximum(0.01, 0.5 * rain + rng.normal(0, 1, n))
    )
    return pd.DataFrame(
        {"rain": rain.round(2), "runoff": runoff.round(2), **_extras(rng, n)}
    ), [("rain", "runoff")]


def r3_max_edge_category(rng, n):
    cyl = rng.choice([4, 6, 8], n, p=[0.5, 0.24, 0.26])
    origin = np.where(cyl == 8, "usa", rng.choice(["usa", "europe", "japan"], n))
    return pd.DataFrame({"cylinders": cyl, "origin": origin, **_extras(rng, n)}), [
        ("cylinders", "origin")
    ]


def r3_real_zero_counts(rng, n):
    preg = rng.poisson(np.where(rng.random(n) < 0.15, 0, 4))
    visits = rng.poisson(np.where(rng.random(n) < 0.2, 0, 3))
    return pd.DataFrame({"pregnancies": preg, "visits": visits, **_extras(rng, n)}), [
        ("pregnancies", "visits")
    ]


# ---------------- R5 ----------------


def _season(t: pd.Series) -> np.ndarray:
    md = t.dt.month * 100 + t.dt.day
    return np.select(
        [md < 321, md < 621, md < 923, md < 1221],
        ["winter", "spring", "summer", "fall"],
        "winter",
    )


def r5_astronomical_season(rng, n):
    t = _daily(n)
    df = pd.DataFrame(
        {
            "dteday": t.dt.strftime("%Y-%m-%d"),
            "season": _season(t),
            "cnt": rng.poisson(4000, n),
        }
    )
    return df, [("season", "dteday")]


def r5_fiscal_quarter(rng, n):
    t = _daily(n)
    q = np.array(
        ["Q3", "Q3", "Q3", "Q4", "Q4", "Q4", "Q1", "Q1", "Q1", "Q2", "Q2", "Q2"]
    )[t.dt.month - 1]
    df = pd.DataFrame(
        {
            "date": t.dt.strftime("%Y-%m-%d"),
            "fiscal_q": q,
            "sales": rng.gamma(3, 100, n),
        }
    )
    return df, [("fiscal_q", "date")]


def r5_frost(rng, n):
    t = _daily(n)
    temp = (
        10
        - 12 * np.cos(2 * np.pi * (t.dt.dayofyear - 15) / 365.25)
        + rng.normal(0, 4, n)
    )
    df = pd.DataFrame(
        {
            "date": t.dt.strftime("%Y-%m-%d"),
            "frost": np.where(temp < 0, "yes", "no"),
            "temp": temp,
        }
    )
    return df, [("frost", "date")]


def r5_workingday(rng, n):
    t = _daily(n)
    df = pd.DataFrame({"date": t.dt.strftime("%Y-%m-%d"), "workingday": (t.dt.dayofweek < 5).astype(int),
                       "cnt": rng.poisson(4000, n)})  # fmt: skip
    return df, [("workingday", "date")]


def r5_one_year(rng, n):
    m = min(n, 364)
    t = _daily(m)
    df = pd.DataFrame(
        {
            "dteday": t.dt.strftime("%Y-%m-%d"),
            "season": _season(t),
            "cnt": rng.poisson(4000, m),
        }
    )
    return df, [("season", "dteday")]


# ---------------- R4 (sizes are years of monthly data) ----------------


def _monthly(years: int) -> pd.Series:
    return pd.Series(pd.date_range("1960-01-01", periods=12 * years + 1, freq="MS"))


def _r4_years(n: int) -> int:
    return {50: 10, 200: 21, 1000: 40, 5000: 80, 50000: 160}[n]


def r4_independent_walks(rng, n):
    t = _monthly(_r4_years(n))
    m = len(t)
    a = np.cumsum(1.0 + rng.normal(0, 1, m))
    b = np.cumsum(0.8 + rng.normal(0, 1, m))
    return pd.DataFrame({"date": t.dt.strftime("%Y-%m-%d"), "a": a, "b": b}), ("a", "b")


def r4_co_moving(rng, n):
    t = _monthly(_r4_years(n))
    m = len(t)
    s1, s2 = rng.normal(0, 1, m), rng.normal(0, 1, m)
    a = np.cumsum(1.0 + s1)
    b = np.cumsum(1.0 + 0.8 * s1 + 0.6 * s2)
    return pd.DataFrame({"date": t.dt.strftime("%Y-%m-%d"), "a": a, "b": b}), ("a", "b")


def r4_cointegrated(rng, n):
    t = _monthly(_r4_years(n))
    m = len(t)
    a = np.cumsum(1.0 + rng.normal(0, 1, m))
    e = np.zeros(m)
    for i in range(1, m):
        e[i] = 0.5 * e[i - 1] + rng.normal(0, 1)
    return pd.DataFrame({"date": t.dt.strftime("%Y-%m-%d"), "a": a, "b": a + e}), (
        "a",
        "b",
    )


# ---------------- R6 ----------------


def _magnus(temp: np.ndarray, dewp: np.ndarray) -> np.ndarray:
    gamma = lambda x: 17.625 * x / (243.04 + x)  # noqa: E731
    return 100 * np.exp(gamma(dewp) - gamma(temp))


def r6_magnus(rng, n):
    temp = rng.uniform(-10, 35, n)
    dewp = temp - rng.gamma(2, 4, n)
    tf, df_ = np.round(temp * 1.8 + 32, 1), np.round(dewp * 1.8 + 32, 1)
    humid = np.round(_magnus((tf - 32) / 1.8, (df_ - 32) / 1.8), 2)
    return pd.DataFrame({"temp": tf, "dewp": df_, "humid": humid, **_extras(rng, n)}), (
        "temp",
        "dewp",
        "humid",
    )


def r6_share(rng, n):
    x1, x2 = rng.lognormal(0, 0.5, n), rng.lognormal(0, 0.5, n)
    share = np.round(x1 / (x1 + x2), 4)
    return pd.DataFrame(
        {
            "part": np.round(x1, 3),
            "other": np.round(x2, 3),
            "share": share,
            **_extras(rng, n),
        }
    ), ("part", "other", "share")


def r6_tree_volume(rng, n):
    girth = rng.uniform(8, 21, n)
    height = rng.uniform(63, 87, n)
    volume = 0.002 * girth**2 * height * np.exp(rng.normal(0, 0.1, n))
    return pd.DataFrame(
        {"girth": girth.round(1), "height": height.round(0), "volume": volume.round(1)}
    ), ("girth", "height", "volume")


def r6_correlated_triple(rng, n):
    z = rng.normal(size=n)
    df = pd.DataFrame({c: z + rng.normal(0, 0.3, n) for c in ("u", "v", "w")})
    return df, ("u", "v", "w")


# ---------------- K1-K3 (the chart is given) ----------------


def _months(rng, n, peak):
    p = np.full(12, (1 - peak) / 11)
    p[4] = peak
    return rng.choice(np.arange(1, 13), n, p=p)


def k1_uneven_with_mix(rng, n):
    month = _months(rng, n, 0.30)
    cell = np.where(
        np.isin(month, [5, 6, 7]), rng.random(n) < 0.15, rng.random(n) < 0.9
    )
    contact = np.where(cell, "cellular", "telephone")
    y = (rng.random(n) < np.where(cell, 0.15, 0.08)).astype(int)
    df = pd.DataFrame({"month": month, "contact": contact, "y": y})
    return df, {"chart": "bar", "x": "month", "y": "y", "aggregation": "mean"}


def k1_uneven_independent(rng, n):
    month = _months(rng, n, 0.30)
    df = pd.DataFrame(
        {
            "month": month,
            "contact": rng.choice(["cellular", "telephone"], n),
            "y": (rng.random(n) < 0.1).astype(int),
        }
    )
    return df, {"chart": "bar", "x": "month", "y": "y", "aggregation": "mean"}


def k1_even_with_mix(rng, n):
    month = rng.integers(1, 13, n)
    cell = np.where(
        np.isin(month, [5, 6, 7]), rng.random(n) < 0.15, rng.random(n) < 0.9
    )
    df = pd.DataFrame(
        {
            "month": month,
            "contact": np.where(cell, "cellular", "telephone"),
            "y": (rng.random(n) < 0.1).astype(int),
        }
    )
    return df, {"chart": "bar", "x": "month", "y": "y", "aggregation": "mean"}


def _meals(rng, n):
    day = rng.choice(["Thur", "Fri", "Sat", "Sun"], n, p=[0.25, 0.1, 0.35, 0.3])
    lunch = np.where(
        day == "Thur",
        rng.random(n) < 0.9,
        np.where(day == "Fri", rng.random(n) < 0.4, False),
    )
    return day, np.where(lunch, "Lunch", "Dinner")


def k2_weekday_meal(rng, n):
    day, time = _meals(rng, n)
    bill = 15 + 6 * (time == "Dinner") + rng.normal(0, 6, n)
    return pd.DataFrame({"day": day, "time": time, "total_bill": bill.round(2)}), {
        "chart": "bar",
        "x": "day",
        "y": "total_bill",
        "aggregation": "mean",
    }


def k2_gap_unrelated(rng, n):
    day, time = _meals(rng, n)
    bill = 18 + rng.normal(0, 6, n)
    return pd.DataFrame({"day": day, "time": time, "total_bill": bill.round(2)}), {
        "chart": "bar",
        "x": "day",
        "y": "total_bill",
        "aggregation": "mean",
    }


def k2_impossible_dates(rng, n):
    t = _dates(rng, n, "2013-01-01", 365)
    df = pd.DataFrame(
        {"month": t.dt.month, "day": t.dt.day, "temp": rng.normal(15, 8, n)}
    )
    return df, {"chart": "bar", "x": "month", "y": "temp", "aggregation": "mean"}


def k3_selective_gust(rng, n):
    wind = rng.gamma(3, 3, n)
    gust = np.where(
        wind > np.quantile(wind, 0.75), wind * 1.5 + rng.normal(0, 1, n), np.nan
    )
    df = pd.DataFrame(
        {"wind_speed": wind, "wind_gust": gust, "temp": rng.normal(15, 8, n)}
    )
    return df, {"chart": "scatter", "x": "temp", "y": "wind_gust"}


def k3_missing_at_random(rng, n):
    wind = rng.gamma(3, 3, n)
    gust = np.where(rng.random(n) < 0.25, wind * 1.5 + rng.normal(0, 1, n), np.nan)
    df = pd.DataFrame(
        {"wind_speed": wind, "wind_gust": gust, "temp": rng.normal(15, 8, n)}
    )
    return df, {"chart": "scatter", "x": "temp", "y": "wind_gust"}


# ---------------- pure noise ----------------


def pure_noise(rng, n):
    t = _dates(rng, n, "2010-01-01", 3 * 365)
    df = pd.DataFrame({"date": t.dt.strftime("%Y-%m-%d"), "a": rng.normal(size=n), "b": rng.gamma(2, 1, n),
                       "c": rng.integers(0, 10, n), "g": rng.choice(list("ABCD"), n), "flag": rng.integers(0, 2, n),
                       "month": rng.integers(1, 13, n)})  # fmt: skip
    return df, None


GATED = (200, 1000, 5000, 50000)
SCENARIOS = [
    Scenario("noisy_readings", "R1", "positive", r1_noisy_readings, GATED),
    Scenario("outside_cluster", "R1", "negative", r1_outside_cluster, GATED),
    Scenario("hourly_local", "R2", "positive", r2_hourly_local, GATED),
    Scenario("daily_codes", "R2", "positive", r2_daily_codes, GATED),
    Scenario("noisy_hour", "R2", "negative", r2_noisy_hour, GATED),
    Scenario("flags_beside_dates", "R2", "negative", r2_flags_beside_dates, GATED),
    Scenario("shared_not_measured", "R3", "positive", r3_shared_not_measured, GATED),
    Scenario("never_contacted", "R3", "positive", r3_never_contacted, GATED),
    Scenario("rain_runoff", "R3", "negative", r3_rain_runoff, GATED),
    Scenario("max_edge_category", "R3", "negative", r3_max_edge_category, GATED),
    Scenario("real_zero_counts", "R3", "negative", r3_real_zero_counts, GATED),
    Scenario(
        "astronomical_season",
        "R5",
        "positive",
        r5_astronomical_season,
        (1000, 5000, 50000),
    ),
    Scenario(
        "fiscal_quarter", "R5", "positive", r5_fiscal_quarter, (1000, 5000, 50000)
    ),
    Scenario("frost", "R5", "negative", r5_frost, GATED),
    Scenario("workingday", "R5", "negative", r5_workingday, GATED),
    Scenario("one_year", "R5", "negative", r5_one_year, GATED),
    Scenario(
        "independent_walks",
        "R4",
        "positive",
        r4_independent_walks,
        (200, 1000, 5000, 50000),
    ),
    Scenario("co_moving", "R4", "negative", r4_co_moving, (1000, 5000, 50000)),
    Scenario(
        "cointegrated", "R4", "negative", r4_cointegrated, (200, 1000, 5000, 50000)
    ),
    Scenario("magnus", "R6", "positive", r6_magnus, (50000,)),
    Scenario("share", "R6", "positive", r6_share, (50000,)),
    Scenario("tree_volume", "R6", "negative", r6_tree_volume, GATED),
    Scenario("correlated_triple", "R6", "negative", r6_correlated_triple, GATED),
    Scenario("uneven_with_mix", "K1", "positive", k1_uneven_with_mix, GATED),
    Scenario("uneven_independent", "K1", "negative", k1_uneven_independent, GATED),
    Scenario("even_with_mix", "K1", "negative", k1_even_with_mix, GATED),
    Scenario("weekday_meal", "K2", "positive", k2_weekday_meal, (1000, 5000, 50000)),
    Scenario("gap_unrelated", "K2", "negative", k2_gap_unrelated, GATED),
    Scenario("impossible_dates", "K2", "negative", k2_impossible_dates, GATED),
    Scenario("selective_gust", "K3", "positive", k3_selective_gust, GATED),
    Scenario("missing_at_random", "K3", "negative", k3_missing_at_random, GATED),
    Scenario("pure_noise", "all", "noise", pure_noise, GATED),
]

POSITIVE_RATE_MIN = 0.95
NEGATIVE_RATE_MAX = {"default": 0.01, "cointegrated": 0.05}


def _analysis(df: pd.DataFrame, full: bool) -> dict[str, Any]:
    if full:
        from visift.pipeline import analyze

        return analyze(df)
    from visift.profiler import profile_dataset

    return {
        "profile": profile_dataset(df),
        "aliases": {},
        "noted_charts": [],
        "recommendations": [],
    }


def _fires(s: Scenario, df: pd.DataFrame, planted: Any) -> bool:
    if s.rule in ("R1", "R6"):
        analysis = _analysis(df, True)
    else:
        analysis = _analysis(df, False)
    if s.rule == "all":
        analysis = _analysis(df, True)
        found = ref.detect_all(df, analysis, caveat_charts=None)
        return bool(found["suppress"] or found["annotate"] or found["caveats"])
    if s.rule.startswith("K"):
        hits = ref.caveats(df, analysis, [planted])
        return any(h["rule"] == s.rule for h in hits)
    detector = {"R1": ref.r1_clusters, "R2": ref.r2_parts, "R3": ref.r3_sentinels,
                "R4": ref.r4_shared_trend, "R5": ref.r5_schedules, "R6": ref.r6_joint}[s.rule]  # fmt: skip
    flags = {frozenset(f["columns"]) for f in detector(df, analysis)}
    wanted = planted if isinstance(planted, list) else [planted]
    hit = [frozenset(p) in flags for p in wanted]
    return all(hit) if s.kind == "positive" else any(hit)


def main(path: str) -> None:
    out = []
    for s in SCENARIOS:
        for n in SIZES:
            reps = REPLICATES[n]
            fired = 0
            for r in range(reps):
                rng = np.random.default_rng([zlib.crc32(s.name.encode()), n, r])
                df, planted = s.make(rng, n)
                fired += _fires(s, df, planted)
            rate = fired / reps
            gated = n in s.gated_sizes
            if s.kind == "positive":
                ok = rate >= POSITIVE_RATE_MIN
            else:
                ok = rate <= NEGATIVE_RATE_MAX.get(s.name, NEGATIVE_RATE_MAX["default"])
            out.append({"scenario": s.name, "rule": s.rule, "kind": s.kind, "n": n, "replicates": reps,
                        "fired": fired, "rate": rate, "gated": gated, "pass": ok if gated else None})  # fmt: skip
            print(out[-1], flush=True)
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
