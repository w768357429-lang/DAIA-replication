# -*- coding: utf-8 -*-
"""Diagnostic: split the test set by whether the board type was seen, to identify whether threshold failure is driven by delay or by distribution shift."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import daia_v2 as V

ROOT = V.ROOT


def main():
    sched = json.loads((ROOT / "runs/schedule.json").read_text(encoding="utf-8"))
    days = sched["days"]
    gt_test = V.load_gt(ROOT / "data/yolo/labels/test")
    gt_cal = V.load_gt(ROOT / "data/yolo/labels/cal")
    gt_stream = V.load_gt(ROOT / "data/yolo/labels/stream")
    seen_groups = set(s[:5] for s in gt_cal)
    seen = set(s for s in gt_test if s[:5] in seen_groups)
    unseen = set(gt_test) - seen
    print(f"seen={len(seen)} unseen={len(unseen)} groups_seen={sorted(seen_groups)}")

    hist_cal = set(sorted(gt_cal)[:V.HIST_CAL])
    rows = []
    for mode in ["longtail", "uniform"]:
        vis = sched["visible"][mode]
        for r in V.ROUNDS:
            tag = f"{mode}_naive_r{r}"
            p = json.loads((ROOT / "runs/preds" / f"{tag}.json").read_text(encoding="utf-8"))
            t = days[r]
            bk_sorted = sorted(p["backlog"])
            bk = {s: p["backlog"][s] for s in bk_sorted[:200]}
            gt_bk = {s: gt_stream[s] for s in bk}
            rho = V.learn_rho(bk, gt_bk, vis["stream"], set(bk_sorted[:V.HIST_CAL]), V.LAG_TS)[t]["rho"]

            gt_cal_t = V.gt_at(gt_cal, vis["cal"], hist_cal, t)
            cal_sc, cal_tp, _ = V.arrays(V.rec(p["cal"], gt_cal_t))
            thr_n = V.pick_thr(cal_sc, (cal_tp == 0).astype(int), len(gt_cal_t))
            q = V.q_of(cal_sc, thr_n)
            thr_lag = V.thr_at_q(cal_sc, min(1.0, q * rho))
            cal_sc_o, cal_tp_o, _ = V.arrays(V.rec(p["cal"], gt_cal))
            thr_o = V.pick_thr(cal_sc_o, (cal_tp_o == 0).astype(int), len(gt_cal))

            sc, tp, st = V.arrays(V.rec(p["test"], gt_test))
            for sub_name, sub in [("seen", seen), ("unseen", unseen)]:
                m = np.array([s in sub for s in st])
                imgs = sorted(sub)
                n_img = len(imgs); n_gt = sum(len(gt_test[s]) for s in imgs)
                for sname, thr in [("naive", thr_n), ("lag", thr_lag), ("oracle", thr_o)]:
                    e = V.eval_at(sc[m], tp[m], thr, n_img, n_gt)
                    e.update({"mode": mode, "r": r, "subset": sub_name,
                              "strategy": sname, "rho": round(rho, 2)})
                    rows.append(e)
    print(f"{'mode':9s} {'r':>2s} {'subset':7s} {'strategy':7s} {'F1':>6s} {'recall':>7s} "
          f"{'prec':>6s} {'fp/img':>7s} {'thr':>6s}")
    for e in rows:
        print(f"{e['mode']:9s} {e['r']:2d} {e['subset']:7s} {e['strategy']:7s} "
              f"{e['f1']:6.3f} {e['recall']:7.3f} {e['precision']:6.3f} "
              f"{e['fp_per_img']:7.3f} {e['thr']:6.3f}")
    (ROOT / "runs/diag_shift.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1),
                                               encoding="utf-8")


if __name__ == "__main__":
    main()
