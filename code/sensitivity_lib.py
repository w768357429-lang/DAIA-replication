# -*- coding: utf-8 -*-
"""Read-only recomputation from cached predictions/schedules for DAIA revision."""
import json, math, sys, statistics as st
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LAG_TS = [0, 7, 14, 21, 28]
K_BUDGET = 0.16

CFG = {
    "dp":   dict(data="data/yolo", preds="runs/preds",     sched="runs/schedule.json",     scale=640.0, split=None),
    "neus": dict(data="data/neu",  preds="runs/neu_s_preds", sched="runs/neu_s_schedule.json", scale=1.0, split="data/neu_s/split.json"),
    "neu":  dict(data="data/neu",  preds="runs/neu_preds",   sched="runs/neu_schedule.json",   scale=1.0, split=None),
}
DET_SEEDS = {
    "v8n": ["_s0", "_s1", "_s2"],
    "v8s": ["_y8s", "_y8s_s1", "_y8s_s2"],
    "frcnn": ["_tv", "_tv_s1", "_tv_s2"],
}
SUFFIX = {
    "_s0": "", "_s1": "_s1", "_s2": "_s2", "_y8s": "_y8s",
    "_y8s_s1": "_y8s_s1", "_y8s_s2": "_y8s_s2",
    "_tv": "_tv", "_tv_s1": "_tv_s1", "_tv_s2": "_tv_s2",
}
_cache = {}

def jload(p):
    p = str(p)
    if p not in _cache:
        _cache[p] = json.loads(Path(p).read_text(encoding="utf-8"))
    return _cache[p]

def load_gt(lbl_dir, scale):
    gt = {}
    for f in Path(lbl_dir).glob("*.txt"):
        rows = []
        for line in f.read_text(encoding="utf-8").splitlines():
            p = line.split()
            if len(p) < 5:
                continue
            cls = int(p[0]); cx, cy, w, h = [float(v) for v in p[1:5]]
            rows.append([cls, (cx - w/2)*scale, (cy - h/2)*scale,
                         (cx + w/2)*scale, (cy + h/2)*scale])
        gt[f.stem] = rows
    return gt

def mask_rows(rows, ent, t):
    keep = []
    for i, b in enumerate(rows):
        if ent is None or i >= len(ent):
            keep.append(b)
        elif ent[i][1] and ent[i][2] <= t:
            keep.append(b)
    return keep

def gt_at(gt_full, sched, hist_stems, t):
    return {s: (rows if s in hist_stems else mask_rows(rows, sched.get(s), t))
            for s, rows in gt_full.items()}

def iou(a, b):
    x1 = max(a[1], b[1]); y1 = max(a[2], b[2])
    x2 = min(a[3], b[3]); y2 = min(a[4], b[4])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2-x1)*(y2-y1)
    ua = (a[3]-a[1])*(a[4]-a[2]) + (b[3]-b[1])*(b[4]-b[2]) - inter
    return inter/ua if ua > 0 else 0.0

def mark_tp_fp(preds, gt, iou_thr=0.33):
    recs = []
    for stem, rows in preds.items():
        rows_sorted = sorted(rows, key=lambda r: -r[5])
        g = gt.get(stem, [])
        used = [False]*len(g)
        for r in rows_sorted:
            best, best_iou = -1, 0.0
            for i, gb in enumerate(g):
                if used[i] or gb[0] != r[0]:
                    continue
                v = iou(gb, r)
                if v > best_iou:
                    best, best_iou = i, v
            if best_iou >= iou_thr:
                used[best] = True
                recs.append((r[5], 1, stem))
            else:
                recs.append((r[5], 0, stem))
    return recs

def arrays(r):
    return (np.array([x[0] for x in r], dtype=float),
            np.array([x[1] for x in r], dtype=int),
            np.array([x[2] for x in r], dtype=object))

def pick_thr(sc, is_fp, n_img, budget):
    if len(sc) == 0:
        return 1.0
    order = np.argsort(-sc)
    cfp = np.cumsum(is_fp[order])
    ok = np.where(cfp <= budget*n_img)[0]
    return float(sc[order][ok[-1]]) if len(ok) else 1.0

def eval_at(sc, tp, thr, n_img, n_gt):
    m = sc >= thr
    tp_ = int((tp[m] == 1).sum()); fp_ = int((tp[m] == 0).sum())
    recall = tp_/n_gt if n_gt else 0.0
    prec = tp_/max(tp_+fp_, 1)
    return dict(f1=round(float(2*prec*recall/max(prec+recall, 1e-9)), 4),
                recall=round(float(recall), 4), precision=round(float(prec), 4),
                fp_per_img=round(fp_/n_img, 3), thr=round(float(thr), 4))

def q_of(sc, thr):
    return float((sc >= thr).mean()) if len(sc) else 0.0

def thr_at_q(sc, q):
    if len(sc) == 0:
        return 1.0
    if q >= 1.0:
        return float(sc.min())
    return float(np.quantile(sc, 1.0 - q))

def ap50_from_preds(preds, gt, iou_thr=0.5):
    recs = mark_tp_fp(preds, gt, iou_thr)
    if not recs:
        return 0.0
    recs = sorted(recs, key=lambda x: -x[0])
    conf = np.array([r[0] for r in recs], dtype=float)
    tp = np.array([r[1] for r in recs], dtype=int)
    ctp = np.cumsum(tp); cfp = np.cumsum(1-tp)
    precision = ctp/np.maximum(ctp+cfp, 1)
    n_gt = sum(len(v) for v in gt.values())
    recall = ctp/n_gt
    mrec = np.concatenate([[0.0], recall, [1.0]])
    mpre = np.concatenate([[0.0], precision, [0.0]])
    for i in range(len(mpre)-2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i+1])
    idx = np.linspace(0, 1, 101)
    return float(np.sum(np.interp(idx, mrec, mpre))/101)

def prep(dataset):
    c = CFG[dataset]
    key = ("prep", dataset)
    if key in _cache:
        return _cache[key]
    sched = jload(ROOT/c["sched"])
    split_cfg = jload(ROOT/c["split"]) if c.get("split") else None
    gt = {"test": load_gt(ROOT/c["data"]/"labels/test", c["scale"]),
          "cal": load_gt(ROOT/c["data"]/"labels/cal", c["scale"]),
          "stream": load_gt(ROOT/c["data"]/"labels/stream", c["scale"])}
    cal_sorted = sorted(gt["cal"].keys())
    n_hist = max(1, int(round(len(cal_sorted)*0.40)))
    hist_cal = set(cal_sorted[:n_hist])
    if split_cfg and split_cfg.get("cal_hist"):
        hist_cal = set(split_cfg["cal_hist"])
    stream_sorted = sorted(gt["stream"].keys())
    hist_stream = set(stream_sorted[:max(1, int(round(len(stream_sorted)*0.40)))])
    if split_cfg and split_cfg.get("stream_hist"):
        hist_stream = set(split_cfg["stream_hist"])
    n_img_test = len(gt["test"]); n_gt_test = sum(len(v) for v in gt["test"].values())
    density = n_gt_test/n_img_test
    budget = K_BUDGET*density
    all_test_stems = sorted(gt["test"].keys())
    rng0 = np.random.RandomState(20261214)
    aud0 = set(rng0.choice(all_test_stems, 50, replace=False).tolist())
    hold0 = set(all_test_stems) - aud0
    obj = dict(c=c, sched=sched, split_cfg=split_cfg, gt=gt, hist_cal=hist_cal,
               hist_stream=hist_stream, density=density, budget=budget, hold0=hold0,
               n_hist=n_hist)
    _cache[key] = obj
    return obj

def run_one(dataset, det, mode, seed, r, iou_thr=0.33, bk_n=200, rho_mode=None,
            rho_sched_dataset="same", cal_sched_mode=None, audit_n=0, audit_seed=0,
            return_details=False, t_override=None):
    P = prep(dataset)
    c = P["c"]; sched = P["sched"]; gt = P["gt"]
    if rho_mode is None: rho_mode = mode
    if cal_sched_mode is None: cal_sched_mode = mode
    days, vis_all = sched["days"], sched["visible"]
    t = days[r]
    if t_override is not None:
        t = t_override
    vis_cal_mode = vis_all[cal_sched_mode]
    vis_rho = vis_all[rho_mode]
    preds = jload(ROOT/c["preds"]/f"{mode}_naive_r{r}{SUFFIX[seed]}.json")
    bk_all = preds["backlog"]
    bk_sorted = sorted(bk_all.keys())
    if P["split_cfg"]:
        bk_keys = [s for s in P["split_cfg"]["stream"] if s in bk_all][:bk_n]
    else:
        bk_keys = bk_sorted[:bk_n]
    bk = {s: bk_all[s] for s in bk_keys}
    gt_bk = {s: gt["stream"][s] for s in bk}
    hist_bk = set(bk_sorted[:P["n_hist"]])
    if P["split_cfg"] and P["split_cfg"].get("backlog_hist"):
        # scale? use same backlog hist list as original eval_seeds: split_cfg["backlog_hist"] & set(bk)
        hist_bk = set(P["split_cfg"]["backlog_hist"]) & set(bk)
    sc_bk, tp_bk, _ = arrays(mark_tp_fp(bk, gt_bk, iou_thr))
    n_img_bk = len(gt_bk)
    thr_full = pick_thr(sc_bk, (tp_bk == 0).astype(int), n_img_bk, P["budget"])
    q_full = q_of(sc_bk, thr_full)
    # need rho at current t only; use vis_rho stream & hist_bk
    gt_bk_m = gt_at(gt_bk, vis_rho["stream"], hist_bk, t)
    _, tp_m, _ = arrays(mark_tp_fp(bk, gt_bk_m, iou_thr))
    thr_m = pick_thr(sc_bk, (tp_m == 0).astype(int), n_img_bk, P["budget"])
    q_m = q_of(sc_bk, thr_m)
    rho = q_full/q_m if q_m > 0 else 1.0

    test_sc, test_tp, test_st = arrays(mark_tp_fp(preds["test"], gt["test"], iou_thr))
    keep0 = np.array([s in P["hold0"] for s in test_st])
    n_img0 = len(P["hold0"])
    n_gt0 = sum(len(gt["test"][s]) for s in P["hold0"])

    gt_cal_t = gt_at(gt["cal"], vis_cal_mode["cal"], P["hist_cal"], t)
    cal_sc, cal_tp, _ = arrays(mark_tp_fp(preds["cal"], gt_cal_t, iou_thr))
    thr_naive = pick_thr(cal_sc, (cal_tp == 0).astype(int), len(gt_cal_t), P["budget"])
    q_cal = q_of(cal_sc, thr_naive)
    thr_lag = thr_at_q(cal_sc, min(1.0, q_cal*rho))

    cal_sc_o, cal_tp_o, _ = arrays(mark_tp_fp(preds["cal"], gt["cal"], iou_thr))
    thr_oracle = pick_thr(cal_sc_o, (cal_tp_o == 0).astype(int), len(gt["cal"]), P["budget"])

    arms = {"naive": thr_naive, "lag": thr_lag, "oracle": thr_oracle}
    out = {}
    # test evaluation
    for name, thr in arms.items():
        m = eval_at(test_sc[keep0], test_tp[keep0], thr, n_img0, n_gt0)
        if return_details:
            # cal snapshot FP counts: visible vs complete labels
            # marks against gt_cal_t (visible) already in cal_sc/cal_tp; masks for threshold
            mvis = cal_sc >= thr
            vis_fp = int((cal_tp[mvis] == 0).sum())/len(gt["cal"])
            # complete-label diagnostic: mark cal preds vs complete labels
            csc, ctp, _ = arrays(mark_tp_fp(preds["cal"], gt["cal"], iou_thr))
            mful = csc >= thr
            full_fp = int((ctp[mful] == 0).sum())/len(gt["cal"])
            m["cal_vis_fp"] = round(vis_fp, 3)
            m["cal_full_fp"] = round(full_fp, 3)
            m["thr"] = round(thr, 4)
        out[name] = m
    out["_rho"] = round(rho, 4)
    out["_phi"] = round(sum(1 for s, ent in vis_cal_mode["cal"].items() for i, e in enumerate(ent)
                            if (s in P["hist_cal"]) or (e[1] and e[2] <= t)) /
                        max(1, sum(len(ent) for ent in vis_cal_mode["cal"].values())), 3)
    return out

def agg_setting(dataset, det, rd, iou_thr=0.33, bk_n=200, **kw):
    out = {}
    for mode in ("longtail", "uniform"):
        recs = []
        for seed in DET_SEEDS[det]:
            try:
                recs.append(run_one(dataset, det, mode, seed, rd, iou_thr=iou_thr, bk_n=bk_n, return_details=True, **kw))
            except FileNotFoundError as e:
                print("missing", e); recs = []; break
        if not recs: continue
        rec = {}
        for a in ("naive", "lag", "oracle"):
            rec[a] = {k: st.mean(x[a][k] for x in recs) for k in recs[0][a]}
        rec["gain"] = rec["lag"]["f1"] - rec["naive"]["f1"]
        rec["eta"] = rec["gain"]/(rec["oracle"]["f1"]-rec["naive"]["f1"]) if abs(rec["oracle"]["f1"]-rec["naive"]["f1"])>1e-12 else float("nan")
        rec["phi"] = st.mean(x["_phi"] for x in recs)
        rec["rho"] = st.mean(x["_rho"] for x in recs)
        rec["nseed"] = len(recs)
        # seed-level gain sd (if 3 seeds)
        gs = [x["lag"]["f1"]-x["naive"]["f1"] for x in recs]
        rec["gain_sd"] = st.stdev(gs) if len(gs) > 1 else 0.0
        out[mode] = rec
    return out

if __name__ == "__main__":
    # quick validation against seed_eval json
    print("check recomputation vs seed_eval:")
    for ds, fn in [("dp","runs/seed_eval_dp.json"),("neus","runs/seed_eval_neus.json")]:
        rows = jload(ROOT/fn)
        by = {}
        for r in rows:
            if r["round"]==0 and r["mode"]=="longtail" and r["strategy"]=="naive":
                by[r["seed"]] = r["f1"]
        print(ds, "stored", by)
        for seed in (["_s0","_s1","_s2"] if ds=="dp" else ["_s0","_s1","_s2"]):
            try:
                rec = run_one(ds, "v8n", "longtail", seed, 0)
                print(" ", seed, "recomp", rec["naive"]["f1"], "lag", rec["lag"]["f1"])
            except Exception as e:
                print(" err", seed, e)