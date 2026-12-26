# -*- coding: utf-8 -*-
"""Generate LaTeX table rows for the Protocol S main table, Protocol O appendix table and QTC table. All numbers come from seed_eval_*.json, qtc_baseline*.json, qtc_stale_*.json and qtc_full_summary.json."""
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def agg(path, ds):
    rows = [r for r in json.loads((ROOT / path).read_text(encoding="utf-8")) if r["dataset"] == ds]
    cells = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        cells[(r["mode"], r["round"])][r["seed"]][r["strategy"]] = r
    out = {}
    for k, by in cells.items():
        rec = {}
        for s in ("naive", "lag", "oracle"):
            f = [by[seed][s]["f1"] for seed in by]
            fp = [by[seed][s]["fp_per_img"] for seed in by]
            p = [by[seed][s]["precision"] for seed in by]
            rc = [by[seed][s]["recall"] for seed in by]
            rec[s] = dict(f1=st.mean(f), sd=st.stdev(f) if len(f) > 1 else 0.0,
                          fp=st.mean(fp), p=st.mean(p), r=st.mean(rc))
        gs = [by[seed]["lag"]["f1"] - by[seed]["naive"]["f1"] for seed in by]
        rec["gain"] = st.mean(gs)
        rec["gsd"] = st.stdev(gs) if len(gs) > 1 else 0.0
        rec["phi"] = st.mean([by[seed]["naive"]["phi"] for seed in by])
        rec["nseed"] = len(by)
        out[k] = rec
    return out


def f3(x):
    return f"{x:.3f}"


def fcell(v, show_sd=True):
    if show_sd and v["sd"] > 0:
        return f"${f3(v['f1'])}_{{\\pm {v['sd']:.3f}}}$"
    return f"${f3(v['f1'])}$"


def gcell(rec):
    if rec["gsd"] > 0:
        return f"${rec['gain']:+.3f}_{{\\pm {rec['gsd']:.3f}}}$"
    return f"${rec['gain']:+.3f}$"


def rows_for(ds_label, res, det_label, detkey, both_r0_shared=True):
    out = []
    for rd in (0, 4):
        key = ("longtail", rd)
        if key not in res:
            continue
        rl = res[key]
        ru = res[("uniform", rd)]
        same = abs(rl["lag"]["f1"] - ru["lag"]["f1"]) < 1e-9
        if rd == 0 and same:
            out.append((rd, ds_label, det_label, "both", rl))
        elif rd == 4 and same:
            out.append((rd, ds_label, det_label, "both", rl))
        else:
            out.append((rd, ds_label, det_label, "long", rl))
            out.append((rd, ds_label, det_label, "unif", ru))
    return out


def emit_table(title, items, with_fp=False):
    print(f"\n%% ===== {title} =====")
    for rd, ds, det, mode, r in items:
        phi = f"{r['phi']:.3f}"
        line = f"{ds} & {det} & {mode} & {phi} & {fcell(r['naive'])} & {fcell(r['lag'])} & {fcell(r['oracle'])} & {gcell(r)}"
        if with_fp:
            fp = f"{r['naive']['fp']:.2f}/{r['lag']['fp']:.2f}/{r['oracle']['fp']:.2f}"
            pr = f"{r['lag']['p']:.2f}/{r['lag']['r']:.2f}"
            line += f" & {fp} & {pr}"
        print(line + r"\\")


res_dp = agg("runs/seed_eval_dp.json", "dp")
res_dp_y8s = agg("runs/seed_eval_dp_y8s.json", "dp")
res_dp_tv = agg("runs/seed_eval_dp_tv.json", "dp")
res_neus = agg("runs/seed_eval_neus.json", "neus")
res_neus_y8s = agg("runs/seed_eval_neus_y8s.json", "neus")
res_neus_tv = agg("runs/seed_eval_neus_tv.json", "neus")
res_neu = agg("runs/seed_eval_neu.json", "neu")
res_neu_y8s = agg("runs/seed_eval_neu_y8s.json", "neu")
res_neu_tv = agg("runs/seed_eval_neu_tv.json", "neu")

main = []
main += rows_for("DeepPCB", res_dp, "v8n", "v8n")
main += rows_for("DeepPCB", res_dp_tv, "FRCNN", "frcnn")
main += rows_for("DeepPCB", res_dp_y8s, "v8s", "y8s")

main.sort(key=lambda t: (t[1], t[2], t[0], t[3]))
emit_table("MAIN S rows (DP + could be sorted)", main, with_fp=True)

neus_items = []
neus_items += rows_for("NEU-DET", res_neus, "v8n", "v8n")
neus_items += rows_for("NEU-DET", res_neus_y8s, "v8s", "y8s")
neus_items += rows_for("NEU-DET", res_neus_tv, "FRCNN", "frcnn")
neus_items.sort(key=lambda t: (t[2], t[0], t[3]))
emit_table("NEU protocol S rows", neus_items, with_fp=True)

neu_items = []
neu_items += rows_for("NEU-DET", res_neu, "v8n", "v8n")
neu_items += rows_for("NEU-DET", res_neu_y8s, "v8s", "y8s")
neu_items += rows_for("NEU-DET", res_neu_tv, "FRCNN", "frcnn")
neu_items.sort(key=lambda t: (t[2], t[0], t[3]))
emit_table("NEU protocol O rows", neu_items, with_fp=True)
