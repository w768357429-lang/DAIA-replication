# -*- coding: utf-8 -*-
"""Confirmation-rate sensitivity: sweep the final confirmation fraction from 0.60 to 0.95 while keeping delays unchanged and re-drawing final confirmation flags."""
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import daia_v2 as V
import sweep_t as S

ROOT = V.ROOT
PS = [0.60, 0.70, 0.80, 0.90, 0.95]
TS = [7, 14, 21, 28]


def reflag(sched_vis, p, seed):
    """Re-draw final confirmation flags at the new confirmation rate while keeping delays unchanged."""
    rng = random.Random(seed)
    out = {}
    for stem, ents in sched_vis.items():
        out[stem] = [[i, rng.random() < p, d] for (i, _, d) in ents]
    return out


def main():
    base = json.loads((ROOT / "runs/schedule.json").read_text(encoding="utf-8"))
    gt_test = V.load_gt(ROOT / "data/yolo/labels/test")
    gt_cal = V.load_gt(ROOT / "data/yolo/labels/cal")
    gt_stream = V.load_gt(ROOT / "data/yolo/labels/stream")
    seen_groups = set(s[:5] for s in gt_cal)
    seen = set(s for s in gt_test if s[:5] in seen_groups)
    hist_cal = set(sorted(gt_cal)[:V.HIST_CAL])

    rows = []
    for mode in ["longtail", "uniform"]:
        p_json = json.loads((ROOT / "runs/preds" / f"{mode}_naive_r4.json").read_text(encoding="utf-8"))
        bk_sorted = sorted(p_json["backlog"])
        bk = {s: p_json["backlog"][s] for s in bk_sorted[:200]}
        bk_set = set(bk_sorted[:V.HIST_CAL])
        gt_bk = {s: gt_stream[s] for s in bk}

        test_sc, test_tp, test_st = V.arrays(V.rec(p_json["test"], gt_test))
        m_seen = np.array([s in seen for s in test_st])
        imgs = sorted(seen)
        n_img, n_gt = len(imgs), sum(len(gt_test[s]) for s in imgs)

        cal_sc_o, cal_tp_o, _ = V.arrays(V.rec(p_json["cal"], gt_cal))
        thr_o = V.pick_thr(cal_sc_o, (cal_tp_o == 0).astype(int), len(gt_cal))
        f1_o = V.eval_at(test_sc[m_seen], test_tp[m_seen], thr_o, n_img, n_gt)["f1"]

        for p in PS:
            vis_s = reflag(base["visible"][mode]["stream"], p, 1000 + int(p * 100))
            vis_c = reflag(base["visible"][mode]["cal"], p, 2000 + int(p * 100))
            rho_tab = V.learn_rho(bk, gt_bk, vis_s, bk_set, V.LAG_TS)
            for t in TS:
                gt_cal_t = V.gt_at(gt_cal, vis_c, hist_cal, t)
                cal_sc, cal_tp, _ = V.arrays(V.rec(p_json["cal"], gt_cal_t))
                thr_n = V.pick_thr(cal_sc, (cal_tp == 0).astype(int), len(gt_cal_t))
                q = V.q_of(cal_sc, thr_n)
                rho = rho_tab[t]["rho"]
                thr_l = V.thr_at_q(cal_sc, min(1.0, q * rho))
                e_n = V.eval_at(test_sc[m_seen], test_tp[m_seen], thr_n, n_img, n_gt)
                e_l = V.eval_at(test_sc[m_seen], test_tp[m_seen], thr_l, n_img, n_gt)
                rows.append({"mode": mode, "p": p, "t": t,
                             "phi": round(S.phi_of(gt_cal, vis_c, hist_cal, t), 3),
                             "rho": round(rho, 3), "f1_naive": e_n["f1"], "f1_lag": e_l["f1"],
                             "f1_oracle": f1_o, "fp_naive": e_n["fp_per_img"],
                             "fp_lag": e_l["fp_per_img"],
                             "gap": round(e_l["f1"] - e_n["f1"], 4)})

    print(f"{'mode':9s} {'p':>4s} {'t':>3s} {'phi':>5s} {'rho':>5s} "
          f"{'naive':>6s} {'lag':>6s} {'oracl':>6s} {'n_fp':>5s} {'l_fp':>5s} {'gap':>6s}")
    for r in rows:
        print(f"{r['mode']:9s} {r['p']:4.2f} {r['t']:3d} {r['phi']:5.2f} {r['rho']:5.2f} "
              f"{r['f1_naive']:6.3f} {r['f1_lag']:6.3f} {r['f1_oracle']:6.3f} "
              f"{r['fp_naive']:5.2f} {r['fp_lag']:5.2f} {r['gap']:6.3f}")

    print("\n--- maximum gap at each confirmation rate (t=28, loosest)---")
    for mode in ["longtail", "uniform"]:
        for p in PS:
            sub = [r for r in rows if r["mode"] == mode and r["p"] == p and r["t"] == 28]
            if sub:
                s = sub[0]
                print(f"{mode:9s} p={p:.2f} phi={s['phi']:.2f} "
                      f"naive={s['f1_naive']:.3f} lag={s['f1_lag']:.3f} gap={s['gap']:+.3f}")

    (ROOT / "runs/sens_confirm.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1),
                                                 encoding="utf-8")


if __name__ == "__main__":
    main()
