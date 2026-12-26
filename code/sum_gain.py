# -*- coding: utf-8 -*-
"""Compute the mean and standard deviation of the gain and the gain/SD ratio per (dataset, detector, mode, round)."""
import json
import statistics as st
from collections import defaultdict

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SRC = [
    ("DP", "v8n", "runs/seed_eval_dp.json"),
    ("DP", "v8s", "runs/seed_eval_dp_y8s.json"),
    ("NEU", "v8n", "runs/seed_eval_neus.json"),
    ("NEU", "v8s", "runs/seed_eval_neus_y8s.json"),
    ("DP", "R", "runs/seed_eval_dp_tv.json"),
    ("NEU", "R", "runs/seed_eval_neus_tv.json"),
]

gains = []
cells = []
for ds, det, path in SRC:
    rows = json.load(open(f"{ROOT}/{path}", encoding="utf-8"))
    per = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        per[(r["mode"], r["round"])][r["strategy"]][r["seed"]] = r["f1"]
    for (mode, rd), d in per.items():
        g = []
        for s in d["naive"]:
            g.append(d["lag"][s] - d["naive"][s])
        m = st.mean(g); sd = st.stdev(g) if len(g) > 1 else 0.0
        cells.append((ds, det, mode, rd, m, sd, (m / sd) if sd else float("inf")))
        if rd == 0:
            gains.append(m)

cells.sort(key=lambda t: t[6] if t[6] != float("inf") else 99)
print(f"{'ds':4s} {'det':4s} {'mode':8s} r  gain     sd     gain/sd")
for c in cells:
    print(f"{c[0]:4s} {c[1]:4s} {c[2]:8s} {c[3]}  {c[4]:+.3f}  {c[5]:.3f}  {c[6]:6.1f}")

fin = [c[6] for c in cells if c[6] != float("inf")]
print(f"\ngain/SD range (cells with seeds):{min(fin):.1f}–{max(fin):.1f}")
print(f"cold-start 12-cell mean eta is reported separately; mean gain here {st.mean(gains):.3f}")
