# -*- coding: utf-8 -*-
"""Protocol S budget sweep for NEU-DET with a stratified stream and protocol A (detector fixed at final round-4 quality); rho is learned at each k's budget B."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
import eval_seeds as S

sys.path.insert(0, str(ROOT / "code/code_neu"))
import daia_eval as E

KS = [0.08, 0.16, 0.24, 0.40]
TS = [0, 7, 14, 21, 28]


def phi_of(gt_cal, sched, hist, t):
    tot = vis = 0
    for stem, rows in gt_cal.items():
        ent = sched.get(stem)
        for i, _ in enumerate(rows):
            tot += 1
            if stem in hist:
                vis += 1
            elif ent is not None and i < len(ent) and ent[i][1] and ent[i][2] <= t:
                vis += 1
    return vis / max(tot, 1)


def main():
    sched = json.loads((ROOT / "runs/neu_s_schedule.json").read_text(encoding="utf-8"))
    split_cfg = json.loads((ROOT / "data/neu_s/split.json").read_text(encoding="utf-8"))
    gt_test = S.load_gt(ROOT / "data/neu/labels/test", 1.0)
    gt_cal = S.load_gt(ROOT / "data/neu/labels/cal", 1.0)
    gt_stream = S.load_gt(ROOT / "data/neu/labels/stream", 1.0)
    n_img = len(gt_test)
    n_gt = sum(len(v) for v in gt_test.values())
    dens = n_gt / n_img
    print(f"test: imgs={n_img} gt={n_gt} density={dens:.2f}/img")

    hist_cal = set(split_cfg["cal_hist"])
    hist_bk = set(split_cfg["backlog_hist"])
    rows = []
    for mode in ["longtail", "uniform"]:
        vis = sched["visible"][mode]
        p = json.loads((ROOT / "runs/neu_s_preds" / f"{mode}_naive_r4.json").read_text(encoding="utf-8"))
        bk_keys = [s for s in split_cfg["stream"] if s in p["backlog"]][:200]
        bk = {s: p["backlog"][s] for s in bk_keys}
        gt_bk = {s: gt_stream[s] for s in bk}
        sc_bk, tp_bk, _ = S.arrays(E.mark_tp_fp(bk, gt_bk))

        test_sc, test_tp, _ = S.arrays(E.mark_tp_fp(p["test"], gt_test))
        cal_sc_o, cal_tp_o, _ = S.arrays(E.mark_tp_fp(p["cal"], gt_cal))

        for k in KS:
            B = k * dens
            thr_full = S.pick_thr(sc_bk, (tp_bk == 0).astype(int), len(gt_bk), budget=B)
            q_full = S.q_of(sc_bk, thr_full)
            thr_o = S.pick_thr(cal_sc_o, (cal_tp_o == 0).astype(int), len(gt_cal), budget=B)
            e_o = S.eval_at(test_sc, test_tp, thr_o, n_img, n_gt)
            for t in TS:
                gt_m = S.gt_at(gt_bk, vis["stream"], hist_bk, t)
                _, tp_m, _ = S.arrays(E.mark_tp_fp(bk, gt_m))
                thr_m = S.pick_thr(sc_bk, (tp_m == 0).astype(int), len(gt_bk), budget=B)
                q_m = S.q_of(sc_bk, thr_m)
                rho = (q_full / q_m) if q_m > 0 else 1.0
                gt_cal_t = S.gt_at(gt_cal, vis["cal"], hist_cal, t)
                cal_sc, cal_tp, _ = S.arrays(E.mark_tp_fp(p["cal"], gt_cal_t))
                thr_n = S.pick_thr(cal_sc, (cal_tp == 0).astype(int), len(gt_cal_t), budget=B)
                q = S.q_of(cal_sc, thr_n)
                thr_l = S.thr_at_q(cal_sc, min(1.0, q * rho))
                e_n = S.eval_at(test_sc, test_tp, thr_n, n_img, n_gt)
                e_l = S.eval_at(test_sc, test_tp, thr_l, n_img, n_gt)
                rows.append({"mode": mode, "k": k, "B": round(B, 3), "t": t,
                             "rho": round(rho, 3),
                             "phi": round(phi_of(gt_cal, vis["cal"], hist_cal, t), 3),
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

    print("\n--- protocol S: lag gain over naive by k, t=0 and t=14---")
    for k in KS:
        for t in [0, 14]:
            sub = [r for r in rows if r["k"] == k and r["t"] == t]
            print(f"k={k:.2f} B={sub[0]['B']:.2f} t={t:2d}: "
                  f"naive={np.mean([r['naive'] for r in sub]):.3f} "
                  f"lag={np.mean([r['lag'] for r in sub]):.3f} "
                  f"oracle={np.mean([r['oracle'] for r in sub]):.3f} "
                  f"gap={np.mean([r['gap'] for r in sub]):+.3f}")

    (ROOT / "runs/neus_budget_sweep.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
