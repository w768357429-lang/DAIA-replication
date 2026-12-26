# -*- coding: utf-8 -*-
"""Summarize key Protocol S statistics: cold-start eta, pooled median and gain/SD lower bounds."""
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = [
    ("DP", "y8n", "runs/seed_eval_dp.json"),
    ("DP", "y8s", "runs/seed_eval_dp_y8s.json"),
    ("DP", "frcnn", "runs/seed_eval_dp_tv.json"),
    ("NEUS", "y8n", "runs/seed_eval_neus.json"),
    ("NEUS", "y8s", "runs/seed_eval_neus_y8s.json"),
    ("NEUS", "frcnn", "runs/seed_eval_neus_tv.json"),
]
cells = defaultdict(lambda: defaultdict(dict))
for ds, det, p in SRC:
    for r in json.loads((ROOT / p).read_text(encoding="utf-8")):
        cells[(ds, det, r["mode"], r["round"])][r["seed"]][r["strategy"]] = r["f1"]

eta_cold, eta_yolo = [], []
all_eta = []
gains_ts = []
detail = []
for (ds, det, mode, rd), by in sorted(cells.items()):
    ss = sorted(by)
    def m(k): return st.mean([by[s][k] for s in ss])
    n, l, o = m("naive"), m("lag"), m("oracle")
    gs = [by[s]["lag"] - by[s]["naive"] for s in ss]
    g, gsd = st.mean(gs), (st.stdev(gs) if len(gs) > 1 else 0.0)
    eta = g / (o - n) if (o - n) > 0.01 else float("nan")
    if rd == 0:
        eta_cold.append(eta)
        if det != "frcnn":
            eta_yolo.append(eta)
    if (o - n) > 0.01:
        all_eta.append(eta)
    if len(gs) > 1 and gsd > 0:
        gains_ts.append((g / gsd, ds, det, mode, rd, g, gsd))
    detail.append((ds, det, mode, rd, n, l, o, g, gsd, eta))

for d in detail:
    print("%-5s %-5s %-8s r%d naive=%.3f lag=%.3f oracle=%.3f gain=%+.3f sd=%.3f eta=%.1f%%"
          % (d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7], d[8], 100 * d[9]))
print("\ncold η (12 cells): mean=%.1f%% min=%.1f max=%.1f median=%.1f"
      % (100 * st.mean(eta_cold), 100 * min(eta_cold), 100 * max(eta_cold), 100 * st.mean(sorted(eta_cold))))
print("cold η YOLO 8 cells: mean=%.1f%% min=%.1f max=%.1f"
      % (100 * st.mean(eta_yolo), 100 * min(eta_yolo), 100 * max(eta_yolo)))
print("all cells η median=%.1f%% mean=%.1f%% (n=%d)" % (100 * st.median(all_eta), 100 * st.mean(all_eta), len(all_eta)))
gains_ts.sort()
print("min gain/sd: %.2f  %s" % (gains_ts[0][0], gains_ts[0][1:]))
print("max gain/sd: %.2f  %s" % (gains_ts[-1][0], gains_ts[-1][1:]))
