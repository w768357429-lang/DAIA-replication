# -*- coding: utf-8 -*-
"""Quantify the share of NEU cold-start loss attributable to class arrival by splitting test F1 by predicted class at the same threshold and budget k = 0.16."""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
import daia_eval as E
import eval_seeds as S

NAMES = {0: "crazing", 1: "inclusion", 2: "patches", 3: "pitted", 4: "rolled", 5: "scratches"}
SEEN = {0, 1, 2}


def analyse(ds):
    c = S.CFG[ds]
    sched = json.loads((ROOT / c["sched"]).read_text(encoding="utf-8"))
    days, vis = sched["days"], sched["visible"]
    gt = {k: S.load_gt(ROOT / c["data"] / f"labels/{k}", c["scale"]) for k in ("test", "cal", "stream")}
    n_img = len(gt["test"]); n_gt = sum(len(v) for v in gt["test"].values())
    budget = 0.16 * n_gt / n_img

    cal_sorted = sorted(gt["cal"]); hist_cal = set(cal_sorted[:max(1, int(round(len(cal_sorted) * 0.4)))])
    p = json.loads((ROOT / c["preds"] / "longtail_naive_r0.json").read_text(encoding="utf-8"))

    gt_cal_t = S.gt_at(gt["cal"], vis["longtail"]["cal"], hist_cal, 0)
    cal_sc, cal_tp, _ = S.arrays(E.mark_tp_fp(p["cal"], gt_cal_t))
    thr = S.pick_thr(cal_sc, (cal_tp == 0).astype(int), len(gt_cal_t), budget)


    per = defaultdict(lambda: dict(tp=0, fp=0, n_gt=0))
    for stem, rows in p["test"].items():
        g = gt["test"].get(stem, [])
        used = [False] * len(g)
        for r in sorted(rows, key=lambda x: -x[5]):
            if r[5] < thr:
                continue
            best, bi = 0.0, -1
            for i, gb in enumerate(g):
                if used[i] or gb[0] != r[0]:
                    continue
                v = E.iou(gb, r)
                if v > best:
                    best, bi = v, i
            if best >= E.IOU_THR:
                used[bi] = True
                per[r[0]]["tp"] += 1
            else:
                per[r[0]]["fp"] += 1
        for i, gb in enumerate(g):
            per[gb[0]]["n_gt"] += 1

    tot_tp = sum(v["tp"] for v in per.values())
    tot_fp = sum(v["fp"] for v in per.values())
    print(f"\n=== {ds} r0 longtail, thr={thr:.4f}, budget={budget:.3f} ===")
    print(f"{'class':10s} {'GT':>5s} {'TP':>5s} {'FP':>5s} {'recall':>7s} {'share_FP':>9s}")
    for k in sorted(per):
        v = per[k]
        print(f"{NAMES.get(k,k):10s} {v['n_gt']:5d} {v['tp']:5d} {v['fp']:5d} "
              f"{v['tp']/max(v['n_gt'],1):7.2f} {v['fp']/max(tot_fp,1):9.1%}")


    def f1(tp, fp, n_gt_):
        rec = tp / max(n_gt_, 1); prec = tp / max(tp + fp, 1)
        return 2 * prec * rec / max(prec + rec, 1e-9)

    all_gt = sum(v["n_gt"] for v in per.values())
    seen = [v for k, v in per.items() if k in SEEN]
    s_tp = sum(v["tp"] for v in seen); s_fp = sum(v["fp"] for v in seen)
    s_gt = sum(v["n_gt"] for v in seen)
    print(f"  all       F1={f1(tot_tp, tot_fp, all_gt):.3f}  (TP={tot_tp}, FP={tot_fp}, GT={all_gt})")
    print(f"  seen-only F1={f1(s_tp, s_fp, s_gt):.3f}  (TP={s_tp}, FP={s_fp}, GT={s_gt})")
    print(f"  unseen/rare-class GT share = {(all_gt - s_gt)/max(all_gt,1):.1%}")


for d in ("neu", "dp"):
    analyse(d)
