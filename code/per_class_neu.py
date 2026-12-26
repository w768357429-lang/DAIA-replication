# -*- coding: utf-8 -*-
"""NEU round 0: per-class recall change between naive and lag thresholds, separating label-delay loss from class loss."""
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
c = S.CFG["neu"]
sched = json.loads((ROOT / c["sched"]).read_text(encoding="utf-8"))
vis, days = sched["visible"], sched["days"]
gt = {k: S.load_gt(ROOT / c["data"] / f"labels/{k}", c["scale"]) for k in ("test", "cal", "stream")}
n_img = len(gt["test"]); budget = 0.16 * sum(len(v) for v in gt["test"].values()) / n_img
cal_sorted = sorted(gt["cal"]); hist_cal = set(cal_sorted[:max(1, int(round(len(cal_sorted) * .4)))])
p = json.loads((ROOT / c["preds"] / "longtail_naive_r0.json").read_text(encoding="utf-8"))

cal_sc, cal_tp, _ = S.arrays(E.mark_tp_fp(p["cal"], S.gt_at(gt["cal"], vis["longtail"]["cal"], hist_cal, 0)))
thr_n = S.pick_thr(cal_sc, (cal_tp == 0).astype(int), len(gt["cal"]), budget)
q_cal = S.q_of(cal_sc, thr_n)

stream_sorted = sorted(gt["stream"])
bk = {s: p["backlog"][s] for s in sorted(p["backlog"])[:200]}
gt_bk = {s: gt["stream"][s] for s in bk}
sc_bk, _, _ = S.arrays(E.mark_tp_fp(bk, gt_bk))
hist80 = set(sorted(bk)[:80])
_, tp_m, _ = S.arrays(E.mark_tp_fp(bk, S.gt_at(gt_bk, vis["longtail"]["stream"], hist80, 0)))
thr_full = S.pick_thr(sc_bk, (np.array([b[0] for b in [1]] * 0) if False else (S.arrays(E.mark_tp_fp(bk, gt_bk))[1] == 0).astype(int)), len(gt_bk), budget)
q_full = S.q_of(sc_bk, thr_full)
thr_m = S.pick_thr(sc_bk, (tp_m == 0).astype(int), len(gt_bk), budget)
rho = q_full / S.q_of(sc_bk, thr_m)
thr_l = S.thr_at_q(cal_sc, min(1.0, q_cal * rho))

print(f"thr_naive={thr_n:.4f}  thr_lag={thr_l:.4f}  rho(hist40)={rho:.2f}")


def per_class(thr):
    d = defaultdict(lambda: [0, 0, 0])   # tp, fp, gt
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
                used[bi] = True; d[r[0]][0] += 1
            else:
                d[r[0]][1] += 1
        for gb in g:
            d[gb[0]][2] += 1
    return d


a, b = per_class(thr_n), per_class(thr_l)
print(f"{'class':10s} {'GT':>4s} {'rec@naive':>9s} {'rec@lag':>8s}")
for k in sorted(set(a) | set(b)):
    ga = a[k][2]
    print(f"{NAMES.get(k,k):10s} {ga:4d} {a[k][0]/max(ga,1):9.2f} {b[k][0]/max(ga,1):8.2f}")
