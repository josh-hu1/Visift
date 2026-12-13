"""Requirements 4 and 5: main (run_base) vs the implementation (run_new)."""
import json
base = json.load(open("/tmp/claude-0/cyc_impl/run_base.json"))
new = json.load(open("/tmp/claude-0/cyc_impl/run_new.json"))
sim = json.load(open("/tmp/claude-0/cyc_sim/sim_main.json"))
RECLASS = {"uci_bike_sharing_day": {"mnth"}, "sample_bike": {"mnth"}, "uci_bank_marketing": {"day"},
           "sample_bank": {"day"}, "nyc_weather_2013": {"month", "day"}}
fails = []
# main today reproduces the simulation's baseline exactly
for k, v in base.items():
    s = sim[k + "|base"]
    for f in ("n_candidates", "scored", "order", "distributions", "ranks"):
        if v[f] != s[f]: fails.append(("main != sim base", k, f))
for k, b in base.items():
    n = new[k]; name = k.split("|")[1]; cols = RECLASS.get(name, set())
    involves = lambda key: bool(set(key.split("|")[1:3]) & cols)
    # 4: same score for every chart not involving a reclassified column, same relative order
    for key, score in b["scored"].items():
        if n["scored"].get(key) != score: fails.append(("score changed", k, key, score, n["scored"].get(key)))
    old_order = [x for x in b["order"]]
    new_order = [x for x in n["order"] if not involves(x)]
    if old_order != new_order: fails.append(("order changed", k))
    # 5: every new candidate involves a reclassified column; one new distribution per column
    added = set(n["scored"]) - set(b["scored"])
    bad = [a for a in added if not involves(a)]
    if bad: fails.append(("new candidate not involving column", k, bad[:3]))
    if set(n["distributions"]) - set(b["distributions"]) != cols: fails.append(("distributions", k))
    if len(n["distributions"]) != len(b["distributions"]) + len(cols): fails.append(("distribution count", k))
    if set(b["scored"]) - set(n["scored"]): fails.append(("candidate lost", k))
    print(f"{k}: {len(b['scored'])} -> {len(n['scored'])} scored, {len(added)} new, all involve {sorted(cols) or '-'}")
print("FAILS:", fails if fails else "none")
