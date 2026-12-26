# -*- coding: utf-8 -*-
"""Budget-definition diagnostic: rescale the per-image false-alarm budget by defect density and rerun the sweep to check whether the mechanism reappears; normalized B = k * (n_gt / n_img)."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import daia_v2 as V

ROOT = V.ROOT
KS = [0.08, 0.16, 0.24, 0.40]
TS = [0, 7, 14, 21, 28]


def main():
    sched = json.loads((ROOT / "runs/neu_schedule.json").read_text(encoding="utf-8"))
    gt_test = V.load_gt(ROOT / "data/neu/labels/test")
    gt_cal = V.load_gt(ROOT / "data/neu/labels/cal")
    gt_stream = V.load_gt(ROOT / "data/neu/labels/stream")
    n_img = len(gt_test)
    n_gt = sum(len(v) for v in gt_test.values())
    dens = n_gt / n_img
    print(f"test: imgs={n_img} gt={n_gt} density={dens:.2f}/img")

    hist_cal = set(sorted(gt_cal)[:V.HIST_CAL])
    rows = []
    for mode in ["longtail", "uniform"]:
        vis = sched["visible"][mode]
        p = json.loads((ROOT / "runs/neu_preds" / f"{mode}_naive_r4.json").read_text(encoding="utf-8"))
        bk_sorted = sorted(p["backlog"])
        bk = {s: p["backlog"][s] for s in bk_sorted[:V.BK_N]}
        gt_bk = {s: gt_stream[s] for s in bk}
        hist_bk = set(bk_sorted[:max(1, int(round(V.BK_N * V.HIST_FRAC)))])
        rho_tab = V.learn_rho(bk, gt_bk, vis["stream"], hist_bk, V.LAG_TS)

        test_sc, test_tp, _ = V.arrays(V.rec(p["test"], gt_test))
        cal_sc_o, cal_tp_o, _ = V.arrays(V.rec(p["cal"], gt_cal))

        for k in KS:
            B = k * dens
            thr_o = V.pick_thr(cal_sc_o, (cal_tp_o == 0).astype(int), len(gt_cal), budget=B)
            e_o = V.eval_at(test_sc, test_tp, thr_o, n_img, n_gt)
            for t in TS:
                rho = rho_tab[t]["rho"]
                gt_cal_t = V.gt_at(gt_cal, vis["cal"], hist_cal, t)
                cal_sc, cal_tp, _ = V.arrays(V.rec(p["cal"], gt_cal_t))
                thr_n = V.pick_thr(cal_sc, (cal_tp == 0).astype(int), len(gt_cal), budget=B)
                q = V.q_of(cal_sc, thr_n)
                thr_l = V.thr_at_q(cal_sc, min(1.0, q * rho))
                e_n = V.eval_at(test_sc, test_tp, thr_n, n_img, n_gt)
                e_l = V.eval_at(test_sc, test_tp, thr_l, n_img, n_gt)
                rows.append({"mode": mode, "k": k, "B": round(B, 3), "t": t,
                             "phi": round(__import__("sweep_t").phi_of(gt_cal, vis["cal"], hist_cal, t), 3),
                             "naive": e_n["f1"], "lag": e_l["f1"], "oracle": e_o["f1"],
                             "n_fp": e_n["fp_per_img"], "l_fp": e_l["fp_per_img"],
                             "o_fp": e_o["fp_per_img"],
                             "gap": round(e_l["f1"] - e_n["f1"], 4)})

    print(f"{'mode':9s} {'k':>5s} {'B':>6s} {'t':>3s} {'phi':>5s} "
          f"{'naive':>6s} {'lag':>6s} {'oracl':>6s} {'n_fp':>5s} {'l_fp':>5s} {'gap':>6s}")
    for r in rows:
        print(f"{r['mode']:9s} {r['k']:5.2f} {r['B']:6.3f} {r['t']:3d} {r['phi']:5.2f} "
              f"{r['naive']:6.3f} {r['lag']:6.3f} {r['oracle']:6.3f} "
              f"{r['n_fp']:5.2f} {r['l_fp']:5.2f} {r['gap']:6.3f}")

    print("\n--- normalized: lag gain over naive by k, t=0 and t=14---")
    for k in KS:
        for t in [0, 14]:
            sub = [r for r in rows if r["k"] == k and r["t"] == t]
            g = np.mean([r["gap"] for r in sub])
            nn = np.mean([r["naive"] for r in sub])
            ll = np.mean([r["lag"] for r in sub])
            oo = np.mean([r["oracle"] for r in sub])
            print(f"k={k:.2f} B={sub[0]['B']:.2f} t={t:2d}: "
                  f"naive={nn:.3f} lag={ll:.3f} oracle={oo:.3f} gap={g:+.3f}")

    (ROOT / "runs/neu_budget_sweep.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
