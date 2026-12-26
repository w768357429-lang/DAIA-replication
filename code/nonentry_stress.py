# -*- coding: utf-8 -*-
"""Heterogeneous non-entry stress test for label-side lag correction.

The main simulations draw non-confirmation independently of defect properties.
This script keeps the r4 detector (protocol A) and the cached test predictions
fixed, and re-draws which calibration/stream boxes are finally confirmed under
four schedules:

  * homogeneous_p70 : every box is confirmed with probability 0.70;
  * area_gradient   : small boxes 0.55, middle 0.75, large 0.85;
  * class_imbalance : rare classes 0.55, middle classes 0.70, dominant 0.85;
  * combined        : both area and class effects (0.45-0.90).

Box area tertiles and class frequencies are computed per dataset from the
public ground-truth metadata (data/*/meta.json).  Delay days are kept from the
original simulated schedule.  For each schedule we compare Naive, lag-corrected
and full-label Oracle F1 at three time points (days 0, 14, 28), averaging over
three YOLOv8n seeds, two delay laws, and three independent confirmation draws.
"""

import json
import random
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import eval_seeds as S  # noqa: E402

sys.path.insert(0, str(ROOT / "code/code_neu"))
import daia_eval as E  # noqa: E402

SCHEMES = ["homogeneous_p70", "area_gradient", "class_imbalance", "combined"]
TS = [0, 14, 28]
SEEDS = ["", "_s1", "_s2"]
REPS = 3


def dataset_meta(dataset):
    if dataset == "dp":
        meta_path = ROOT / "data/yolo/meta.json"
    else:
        meta_path = ROOT / "data/neu_s/meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    areas, classes = [], []
    for k, boxes in meta.items():
        for b in boxes:
            areas.append(float(b["area"]))
            classes.append(int(b["cls"]))
    a33, a67 = np.percentile(areas, [33.333, 66.667]).tolist()
    counts = defaultdict(int)
    for c in classes:
        counts[c] += 1
    ranked = sorted(counts, key=lambda c: (-counts[c], c))
    n_cls = len(ranked)
    # bottom third rare, middle third medium, top third dominant
    rare = set(ranked[max(0, 2 * n_cls // 3):])
    dom = set(ranked[:max(1, n_cls // 3)])
    return meta, float(a33), float(a67), rare, dom


def confirm_probability(meta_entry, a33, a67, rare, dom, scheme):
    cls = int(meta_entry["cls"])
    area = float(meta_entry["area"])
    if scheme == "homogeneous_p70":
        return 0.70
    if scheme == "area_gradient":
        if area <= a33:
            return 0.55
        if area >= a67:
            return 0.85
        return 0.75
    if scheme == "class_imbalance":
        if cls in dom:
            return 0.85
        if cls in rare:
            return 0.55
        return 0.70
    # combined: additive area/class effects around 0.70
    p = 0.70
    p += -0.12 if area <= a33 else (0.12 if area >= a67 else 0.0)
    p += -0.10 if cls in rare else (0.10 if cls in dom else 0.0)
    return float(min(0.90, max(0.45, p)))


def reflag(vis_part, meta, prefix, a33, a67, rare, dom, scheme, seed):
    rng = random.Random(seed)
    out = {}
    for stem, ents in vis_part.items():
        boxes = meta.get(f"{prefix}/{stem}", [])
        rows = []
        for i, _, d in ents:
            if i < len(boxes):
                p = confirm_probability(boxes[i], a33, a67, rare, dom, scheme)
            else:
                p = 0.70
            rows.append([i, rng.random() < p, d])
        out[stem] = rows
    return out


def main():
    rows = []
    for dataset in ["dp", "neus"]:
        c = S.CFG[dataset]
        sched = json.loads((ROOT / c["sched"]).read_text(encoding="utf-8"))
        days, vis_all = sched["days"], sched["visible"]
        split_cfg = None
        if c.get("split"):
            split_cfg = json.loads((ROOT / c["split"]).read_text(encoding="utf-8"))
        hist_cal = set(split_cfg["cal_hist"]) if split_cfg and split_cfg.get("cal_hist") else None
        hist_bk = set(split_cfg["backlog_hist"]) if split_cfg and split_cfg.get("backlog_hist") else None
        meta, a33, a67, rare, dom = dataset_meta(dataset)

        gt_test = S.load_gt(ROOT / c["data"] / "labels/test", c["scale"])
        gt_cal = S.load_gt(ROOT / c["data"] / "labels/cal", c["scale"])
        gt_stream = S.load_gt(ROOT / c["data"] / "labels/stream", c["scale"])
        if hist_cal is None:
            hist_cal = set(sorted(gt_cal)[:max(1, int(round(len(gt_cal) * c["hist_frac"])))])
        if hist_bk is None:
            hist_bk = set(sorted(gt_stream)[:max(1, int(round(len(gt_stream) * c["hist_frac"])))])
        n_img_test_all = len(gt_test)
        n_gt_test_all = sum(len(v) for v in gt_test.values())
        budget = S.K_BUDGET * n_gt_test_all / n_img_test_all
        print(f"=== {dataset}: n_test={n_img_test_all} budget={budget:.4f} "
              f"area cut=({a33:.0f},{a67:.0f}) rare={sorted(rare)} dom={sorted(dom)}")

        for mode in ["longtail", "uniform"]:
            vis = vis_all[mode]
            for suf in SEEDS:
                fp = ROOT / c["preds"] / f"{mode}_naive_r4{suf}.json"
                if not fp.exists():
                    print(f"[miss] {fp}")
                    continue
                p_json = json.loads(fp.read_text(encoding="utf-8"))
                test_sc_all, test_tp_all, test_st = S.arrays(E.mark_tp_fp(p_json["test"], gt_test))
                all_stems = sorted(set(test_st))
                rng0 = np.random.RandomState(20261214)
                aud0 = set(rng0.choice(all_stems, 50, replace=False).tolist())
                keep = ~np.array([s in aud0 for s in test_st])
                hold = sorted(set(test_st[keep]))
                n_img = len(hold)
                n_gt = sum(len(gt_test.get(s, [])) for s in hold)
                test_sc, test_tp = test_sc_all[keep], test_tp_all[keep]

                cal_sc_o, cal_tp_o, _ = S.arrays(E.mark_tp_fp(p_json["cal"], gt_cal))
                thr_o = S.pick_thr(cal_sc_o, (cal_tp_o == 0).astype(int), len(gt_cal), budget)
                f1_o = S.eval_at(test_sc, test_tp, thr_o, n_img, n_gt)["f1"]

                if split_cfg:
                    bk_keys = [s for s in split_cfg["stream"] if s in p_json["backlog"]][:200]
                else:
                    # DeepPCB backlog: sorted first 200 stream images, as in other scripts.
                    bk_keys = [s for s in sorted(p_json["backlog"]) if s not in set(sorted(gt_stream)[:0])][:200]
                bk = {s: p_json["backlog"][s] for s in bk_keys}
                gt_bk = {s: gt_stream[s] for s in bk}
                sc_bk, tp_bk, _ = S.arrays(E.mark_tp_fp(bk, gt_bk))
                thr_full = S.pick_thr(sc_bk, (tp_bk == 0).astype(int), len(gt_bk), budget)
                q_full = S.q_of(sc_bk, thr_full)

                for scheme in SCHEMES:
                    for rep in range(REPS):
                        base = 7000 + 1000 * SCHEMES.index(scheme) + 100 * rep
                        vis_s = reflag(vis["stream"], meta, "stream", a33, a67, rare, dom,
                                       scheme, base + 1)
                        vis_c = reflag(vis["cal"], meta, "cal", a33, a67, rare, dom,
                                       scheme, base + 2)
                        for t in TS:
                            _, tp_m, _ = S.arrays(E.mark_tp_fp(
                                bk, S.gt_at(gt_bk, vis_s, hist_bk, t)))
                            thr_m = S.pick_thr(sc_bk, (tp_m == 0).astype(int),
                                               len(gt_bk), budget)
                            q_m = S.q_of(sc_bk, thr_m)
                            rho = (q_full / q_m) if q_m > 0 else 1.0
                            gt_cal_t = S.gt_at(gt_cal, vis_c, hist_cal, t)
                            cal_sc, cal_tp, _ = S.arrays(E.mark_tp_fp(p_json["cal"], gt_cal_t))
                            thr_n = S.pick_thr(cal_sc, (cal_tp == 0).astype(int),
                                               len(gt_cal_t), budget)
                            q = S.q_of(cal_sc, thr_n)
                            thr_l = S.thr_at_q(cal_sc, min(1.0, q * rho))
                            e_n = S.eval_at(test_sc, test_tp, thr_n, n_img, n_gt)
                            e_l = S.eval_at(test_sc, test_tp, thr_l, n_img, n_gt)
                            rows.append({
                                "dataset": dataset, "model": "yolov8n",
                                "mode": mode, "seed": suf or "_s0", "rep": rep,
                                "scheme": scheme, "t": t,
                                "phi": round(float(S.completeness(vis_c, t, hist_cal)), 4),
                                "rho": round(float(rho), 4),
                                "naive_f1": round(float(e_n["f1"]), 4),
                                "lag_f1": round(float(e_l["f1"]), 4),
                                "oracle_f1": round(float(f1_o), 4),
                                "gap": round(float(e_l["f1"] - e_n["f1"]), 4),
                                "naive_fp_per_img": round(float(e_n["fp_per_img"]), 4),
                                "lag_fp_per_img": round(float(e_l["fp_per_img"]), 4),
                            })

    g = defaultdict(list)
    for r in rows:
        g[(r["dataset"], r["scheme"], r["t"])].append(r)
    summary = []
    print(f"\n{'data':5s} {'scheme':18s} {'t':>3s} {'n':>3s} {'phi':>5s} "
          f"{'naive':>6s} {'lag':>6s} {'oracle':>6s} {'gap':>7s} {'fpN':>5s} {'fpL':>5s}")
    for key in sorted(g):
        vals = g[key]
        def mean(k):
            return float(st.mean([v[k] for v in vals]))
        rec = {
            "dataset": key[0], "scheme": key[1], "t": key[2], "n": len(vals),
            "phi_mean": round(mean("phi"), 4),
            "naive_f1": round(mean("naive_f1"), 4),
            "lag_f1": round(mean("lag_f1"), 4),
            "oracle_f1": round(mean("oracle_f1"), 4),
            "gap_mean": round(mean("gap"), 4),
            "gap_min": round(min(v["gap"] for v in vals), 4),
            "gap_max": round(max(v["gap"] for v in vals), 4),
            "naive_fp_per_img": round(mean("naive_fp_per_img"), 4),
            "lag_fp_per_img": round(mean("lag_fp_per_img"), 4),
        }
        summary.append(rec)
        print(f"{rec['dataset']:5s} {rec['scheme']:18s} {rec['t']:3d} {rec['n']:3d} "
              f"{rec['phi_mean']:5.3f} {rec['naive_f1']:6.3f} {rec['lag_f1']:6.3f} "
              f"{rec['oracle_f1']:6.3f} {rec['gap_mean']:+7.4f} "
              f"{rec['naive_fp_per_img']:5.2f} {rec['lag_fp_per_img']:5.2f}")

    (ROOT / "runs/nonentry_stress.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    (ROOT / "runs/nonentry_stress_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n-> runs/nonentry_stress.json")


if __name__ == "__main__":
    main()