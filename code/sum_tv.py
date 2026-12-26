# -*- coding: utf-8 -*-
"""Third-detector (Faster R-CNN) three-seed summary: naive/lag/oracle mean and SD, gain, headroom and eta."""
import json
import statistics as st
from collections import defaultdict

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

for tag, path in [("DeepPCB", "runs/seed_eval_dp_tv.json"),
                  ("NEU-DET", "runs/seed_eval_neu_tv.json")]:
    rows = json.load(open(f"{ROOT}/{path}", encoding="utf-8"))
    g = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        g[(r["mode"], r["round"])][r["strategy"]][r["seed"]] = r["f1"]
    print(f"\n=== {tag} ===")
    for (mode, rd), d in sorted(g.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        def ms(s):
            v = list(d[s].values())
            return st.mean(v), (st.stdev(v) if len(v) > 1 else 0.0)
        n, ns = ms("naive"); l, ls = ms("lag"); o, os_ = ms("oracle")
        gain = l - n
        head = o - n
        eta = gain / head if head > 0 else float("nan")
        print(f"{mode:8s} r{rd}  naive={n:.3f}±{ns:.3f}  lag={l:.3f}±{ls:.3f}  "
              f"oracle={o:.3f}±{os_:.3f}  gain={gain:+.3f}  head={head:.3f}  eta={eta*100:.1f}%")
