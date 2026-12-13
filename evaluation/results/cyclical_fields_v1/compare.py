import json, sys
sim = json.load(open(sys.argv[1])); new = json.load(open(sys.argv[2]))
fails = 0
for k, v in new.items():
    s = sim.get(k + "|C") or sim[k + "|base"]
    for field in ("n_candidates", "scored", "order", "distributions", "ranks"):
        if v[field] != s[field]:
            fails += 1
            if field == "scored":
                diff = {x: (s[field].get(x), v[field].get(x)) for x in set(s[field]) | set(v[field]) if s[field].get(x) != v[field].get(x)}
                print("MISMATCH", k, field, list(diff.items())[:8])
            else:
                print("MISMATCH", k, field, str(s[field])[:200], "|", str(v[field])[:200])
print(len(new), "table-modes compared;", fails, "mismatching fields")
