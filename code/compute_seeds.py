# -*- coding: utf-8 -*-
"""Aggregate eval_seeds.py outputs into mean and standard deviation across seeds, and compute the lag-minus-naive gain and its standard deviation."""
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load(p):
    return json.loads((ROOT / p).read_text(encoding="utf-8"))


def agg(rows):
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by[(r["mode"], r["round"], r["phi"])][r["strategy"]].append(r["f1"])
    out = []
    for (mode, rd, phi), d in sorted(by.items()):
        rec = {"mode": mode, "round": rd, "phi": phi, "n": len(d["naive"])}
        for s in ["naive", "lag", "oracle"]:
            v = d[s]
            rec[s] = (st.mean(v), st.stdev(v) if len(v) > 1 else 0.0)
        gains = [l - n for l, n in zip(d["lag"], d["naive"])]
        rec["gain"] = (st.mean(gains), st.stdev(gains) if len(gains) > 1 else 0.0)
        out.append(rec)
    return out


def show(name, rows):
    print(f"\n=== {name} ===")
    print(f"{'mode':9s} {'r':>2s} {'phi':>5s} {'n':>2s} | {'naive':>14s} {'lag':>14s} "
          f"{'oracle':>14s} | {'lag-naive':>14s}")
    for r in rows:
        f = lambda t: f"{t[0]:.3f}±{t[1]:.3f}"
        print(f"{r['mode']:9s} {r['round']:2d} {r['phi']:5.3f} {r['n']:2d} | "
              f"{f(r['naive']):>14s} {f(r['lag']):>14s} {f(r['oracle']):>14s} | "
              f"{f(r['gain']):>14s}")


all_out = {}
for ds, path in [("DeepPCB", "runs/seed_eval_dp.json"), ("NEU-DET", "runs/seed_eval_neu.json")]:
    rows = agg(load(path))
    show(ds, rows)
    all_out[ds] = rows

(ROOT / "runs/seed_summary.json").write_text(
    json.dumps(all_out, ensure_ascii=False, indent=1), encoding="utf-8")
print("\n-> runs/seed_summary.json")
