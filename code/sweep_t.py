# -*- coding: utf-8 -*-
"""Confirmation-rate sweep: fix the detector and vary only the label completeness available at calibration time to see when naive catches up with lag."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import daia_v2 as V

ROOT = V.ROOT
TS = list(range(0, 29, 2))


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
    sched = json.loads((ROOT / "runs/schedule.json").read_text(encoding="utf-8"))
    gt_test = V.load_gt(ROOT / "data/yolo/labels/test")
    gt_cal = V.load_gt(ROOT / "data/yolo/labels/cal")
    gt_stream = V.load_gt(ROOT / "data/yolo/labels/stream")
    seen_groups = set(s[:5] for s in gt_cal)
    seen = set(s for s in gt_test if s[:5] in seen_groups)
    hist_cal = set(sorted(gt_cal)[:V.HIST_CAL])

    rows = []
    for mode in ["longtail", "uniform"]:
        vis = sched["visible"][mode]
        for model_r in [4, 2]:
            p = json.loads((ROOT / "runs/preds" / f"{mode}_naive_r{model_r}.json").read_text(encoding="utf-8"))
            bk_sorted = sorted(p["backlog"])
            bk = {s: p["backlog"][s] for s in bk_sorted[:200]}
            gt_bk = {s: gt_stream[s] for s in bk}
            rho_tab = V.learn_rho(bk, gt_bk, vis["stream"], set(bk_sorted[:V.HIST_CAL]), V.LAG_TS)

            test_sc, test_tp, test_st = V.arrays(V.rec(p["test"], gt_test))
            m_seen = np.array([s in seen for s in test_st])
            imgs = sorted(seen)
            n_img = len(imgs)
            n_gt = sum(len(gt_test[s]) for s in imgs)

            cal_sc_o, cal_tp_o, _ = V.arrays(V.rec(p["cal"], gt_cal))
            thr_o = V.pick_thr(cal_sc_o, (cal_tp_o == 0).astype(int), len(gt_cal))

            for t in TS:

                ks = sorted(rho_tab)
                rho = float(np.interp(t, ks, [rho_tab[k]["rho"] for k in ks]))
                gt_cal_t = V.gt_at(gt_cal, vis["cal"], hist_cal, t)
                cal_sc, cal_tp, _ = V.arrays(V.rec(p["cal"], gt_cal_t))
                thr_n = V.pick_thr(cal_sc, (cal_tp == 0).astype(int), len(gt_cal_t))
                q = V.q_of(cal_sc, thr_n)
                thr_l = V.thr_at_q(cal_sc, min(1.0, q * rho))

                rec = {"mode": mode, "model_round": model_r, "t": t,
                       "phi": round(phi_of(gt_cal, vis["cal"], hist_cal, t), 3),
                       "rho": round(rho, 3)}
                for name, thr in [("naive", thr_n), ("lag", thr_l), ("oracle", thr_o)]:
                    e = V.eval_at(test_sc[m_seen], test_tp[m_seen], thr, n_img, n_gt)
                    rec[name] = e["f1"]
                    rec[f"{name}_fp"] = e["fp_per_img"]
                rows.append(rec)

    hdr = (f"{'mode':9s} {'mdl':>3s} {'t':>3s} {'phi':>5s} {'rho':>5s} "
           f"{'naive':>6s} {'lag':>6s} {'oracle':>6s} {'n_fp':>6s} {'l_fp':>6s}")
    print(hdr)
    for r in rows:
        print(f"{r['mode']:9s} {r['model_round']:3d} {r['t']:3d} {r['phi']:5.2f} {r['rho']:5.2f} "
              f"{r['naive']:6.3f} {r['lag']:6.3f} {r['oracle']:6.3f} "
              f"{r['naive_fp']:6.2f} {r['lag_fp']:6.2f}")

    print("\n--- confirmation rate needed for naive to catch up with lag (gap < 0.01) ---")
    for mode in ["longtail", "uniform"]:
        for mr in [4, 2]:
            sub = [r for r in rows if r["mode"] == mode and r["model_round"] == mr]
            hit = [r for r in sub if r["lag"] - r["naive"] < 0.01]
            if hit:
                print(f"{mode} mdl{r}: phi={hit[0]['phi']:.2f} (t={hit[0]['t']}d)  "
                      f"naive={hit[0]['naive']:.3f} lag={hit[0]['lag']:.3f}")
            else:
                print(f"{mode} mdl{mr}: not caught up, final phi={sub[-1]['phi']:.2f} "
                      f"gap={sub[-1]['lag']-sub[-1]['naive']:.3f}")

    (ROOT / "runs/sweep_t.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1),
                                            encoding="utf-8")


if __name__ == "__main__":
    main()
