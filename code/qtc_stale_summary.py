import json, statistics as st
from collections import defaultdict
from pathlib import Path
for ds, name in [("dp", "DP"), ("neus", "NEU")]:
    rows = json.load(open(Path(__file__).resolve().parent.parent / "runs" / f"qtc_stale_{ds}.json", encoding="utf-8"))
    g = defaultdict(lambda: defaultdict(list))
    for r in rows:
        g[r["round"]][r["strategy"]].append(r["f1"])
    for rr in [0, 4]:
        m = {s: st.mean(g[rr][s]) for s in ["naive", "lag(ours)", "oracle", "qtc_oracle", "qtc_naive", "qtc_stale"]}
        print(name, rr, {k: round(v, 4) for k, v in m.items()},
              "gains:", {k: round(v - m["naive"], 4) for k, v in m.items()})