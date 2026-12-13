"""Pooled metrics over the 48 relationship insights, before and after, and every rank move."""
import sys
import pandas as pd
R = sys.argv[1]  # evaluation/results
H = R + "/history/before_cyclical_fields"
def load(base, mode):
    frames = []
    for suite in ("", "_holdout", "_confirmation"):
        d = f"real_world{suite}{'_target' if mode else ''}_v1"
        root = H if (base == "before" and suite != "_holdout") else R
        frames.append(pd.read_csv(f"{root}/{d}/expected_insight_ranks.csv"))
    df = pd.concat(frames)
    return df[df["kind"] == "relationship"]
def metrics(df):
    out = {}
    for k in (3, 5, 10):
        out[f"R@{k}"] = int((df["rank"] <= k).sum())
        cap = df.groupby("dataset").size().clip(upper=k).sum()
        out[f"CR@{k}"] = round(100 * out[f"R@{k}"] / cap, 1)
    out["MRR"] = round((1 / df["rank"]).fillna(0).mean(), 4)
    out["n"] = len(df)
    return out
for mode in (False, True):
    b, a = load("before", mode), load("after", mode)
    print("outcome" if mode else "no outcome", "before", metrics(b))
    print("outcome" if mode else "no outcome", "after ", metrics(a))
    m = b.merge(a, on=["dataset", "expected_insight"], suffixes=("_b", "_a"))
    moved = m[(m["rank_b"].fillna(-1) != m["rank_a"].fillna(-1))]
    for _, r in moved.iterrows():
        print("   move", r["dataset"], r["expected_insight"], r["rank_b"], "->", r["rank_a"])
