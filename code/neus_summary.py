# -*- coding: utf-8 -*-
"""Protocol S (NEU-DET stratified) summary: mean and SD F1, gain, headroom, eta, and deployment realised false alarms versus budget."""
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
K = 0.16

SRC = [("yolov8n", "runs/seed_eval_neus.json"),
       ("yolov8s", "runs/seed_eval_neus_y8s.json"),
       ("frcnn", "runs/seed_eval_neus_tv.json")]


def density(ds):
    n_gt = n_img = 0
    lbl = ROOT / f"data/{ds}/labels/test"
    for p in lbl.glob("*.txt"):
        n_img += 1
        n_gt += sum(1 for line in p.read_text(encoding="utf-8").splitlines() if len(line.split()) >= 5)
    return n_gt / n_img


def summarise(tag, srcs):
    dens = density("neu")
    budget = K * dens
    out = {}
    print(f"\n########## {tag}  (budget B={budget:.3f}, density {dens:.2f}) ##########")
    for det, path in srcs:
        p = ROOT / path
        if not p.exists():
            print(f"[miss] {path}")
            continue
        rows = json.loads(p.read_text(encoding="utf-8"))
        g = defaultdict(lambda: defaultdict(list))
        for r in rows:
            g[(r["mode"], r["round"])][r["strategy"]].append(r)
        for (mode, rd), d in sorted(g.items(), key=lambda kv: (kv[0][1], kv[0][0])):
            def ms(name, key="f1"):
                v = [x[key] for x in d[name]]
                return st.mean(v), (st.stdev(v) if len(v) > 1 else 0.0)
            n, ns = ms("naive"); l, ls = ms("lag"); o, os_ = ms("oracle")
            fn, _ = ms("naive", "fp_per_img"); fl, _ = ms("lag", "fp_per_img"); fo, _ = ms("oracle", "fp_per_img")
            gain = l - n
            head = o - n
            eta = gain / head if head > 0.01 else float("nan")
            phi = st.mean([x["phi"] for x in d["naive"]])
            print(f"{det:8s} {mode:8s} r{rd} phi={phi:.3f}  "
                  f"naive={n:.3f}±{ns:.3f} lag={l:.3f}±{ls:.3f} oracle={o:.3f}±{os_:.3f}  "
                  f"gain={gain:+.3f} eta={eta*100:5.1f}%  "
                  f"FP/img: naive={fn:.2f} lag={fl:.2f} oracle={fo:.2f}")
            out[f"{det}|{mode}|r{rd}"] = dict(phi=round(phi, 3), naive=round(n, 3), naive_sd=round(ns, 3),
                                             lag=round(l, 3), lag_sd=round(ls, 3), oracle=round(o, 3),
                                             oracle_sd=round(os_, 3), gain=round(gain, 3),
                                             eta=round(eta, 3) if head > 0.01 else None,
                                             fp_naive=round(fn, 2), fp_lag=round(fl, 2),
                                             fp_oracle=round(fo, 2), budget=round(budget, 3))
    return out


s = summarise("Protocol S: NEU stratified", SRC)
(ROOT / "runs/neus_summary.json").write_text(json.dumps(s, indent=1), encoding="utf-8")

a = summarise("Protocol A: NEU original order (control)",
              [("yolov8n", "runs/seed_eval_neu.json"),
               ("yolov8s", "runs/seed_eval_neu_y8s.json"),
               ("frcnn", "runs/seed_eval_neu_tv.json")])
(ROOT / "runs/neua_summary.json").write_text(json.dumps(a, indent=1), encoding="utf-8")

print("\n=== cold-start eta comparison (S vs A, YOLOv8n, 3 seeds)===")
for k in sorted(set(s) | set(a)):
    if not k.endswith("|r0") or not k.startswith("yolov8n"):
        continue
    es = (s.get(k, {}).get("eta") or 0) * 100
    ea = (a.get(k, {}).get("eta") or 0) * 100
    print(f"  {k:26s} S={es:5.1f}%   A={ea:5.1f}%")
