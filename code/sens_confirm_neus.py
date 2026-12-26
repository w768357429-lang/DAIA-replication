# -*- coding: utf-8 -*-
"""NEU-DET high-phi crossover: vary confirmation rate p on the Protocol S stratified stream with the detector fixed at final round-4 quality (protocol A)."""
import json
import random
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
import eval_seeds as S

sys.path.insert(0, str(ROOT / "code/code_neu"))
import daia_eval as E

PS = [0.60, 0.70, 0.80, 0.85, 0.90, 0.95]
TS = [0, 7, 14, 21, 28]
SEEDS = ["", "_s1", "_s2"]


def reflag(sched_vis, p, seed):
    """Re-draw final confirmation flags at the new final confirmation rate while keeping delays unchanged."""
    rng = random.Random(seed)
    out = {}
    for stem, ents in sched_vis.items():
        out[stem] = [[i, rng.random() < p, d] for (i, _, d) in ents]
    return out


def main():
    c = S.CFG["neus"]
    sched = json.loads((ROOT / c["sched"]).read_text(encoding="utf-8"))
    days, vis_all = sched["days"], sched["visible"]
    split_cfg = json.loads((ROOT / c["split"]).read_text(encoding="utf-8"))
    hist_cal = set(split_cfg["cal_hist"])
    hist_bk = set(split_cfg["backlog_hist"])

    gt_test = S.load_gt(ROOT / c["data"] / "labels/test", c["scale"])
    gt_cal = S.load_gt(ROOT / c["data"] / "labels/cal", c["scale"])
    gt_stream = S.load_gt(ROOT / c["data"] / "labels/stream", c["scale"])

    n_img_test_all = len(gt_test)
    n_gt_test_all = sum(len(v) for v in gt_test.values())
    budget = S.K_BUDGET * n_gt_test_all / n_img_test_all

    rows = []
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

            bk_keys = [s for s in split_cfg["stream"] if s in p_json["backlog"]][:200]
            bk = {s: p_json["backlog"][s] for s in bk_keys}
            gt_bk = {s: gt_stream[s] for s in bk}
            sc_bk, tp_bk, _ = S.arrays(E.mark_tp_fp(bk, gt_bk))
            thr_full = S.pick_thr(sc_bk, (tp_bk == 0).astype(int), len(gt_bk), budget)
            q_full = S.q_of(sc_bk, thr_full)

            for p in PS:
                seed_base = 3000 + int(round(p * 100))
                vis_s = reflag(vis["stream"], p, seed_base + 1)
                vis_c = reflag(vis["cal"], p, seed_base + 2)
                for t in TS:
                    _, tp_m, _ = S.arrays(E.mark_tp_fp(bk, S.gt_at(gt_bk, vis_s, hist_bk, t)))
                    thr_m = S.pick_thr(sc_bk, (tp_m == 0).astype(int), len(gt_bk), budget)
                    q_m = S.q_of(sc_bk, thr_m)
                    rho = (q_full / q_m) if q_m > 0 else 1.0

                    gt_cal_t = S.gt_at(gt_cal, vis_c, hist_cal, t)
                    cal_sc, cal_tp, _ = S.arrays(E.mark_tp_fp(p_json["cal"], gt_cal_t))
                    thr_n = S.pick_thr(cal_sc, (cal_tp == 0).astype(int), len(gt_cal_t), budget)
                    q = S.q_of(cal_sc, thr_n)
                    thr_l = S.thr_at_q(cal_sc, min(1.0, q * rho))
                    e_n = S.eval_at(test_sc, test_tp, thr_n, n_img, n_gt)
                    e_l = S.eval_at(test_sc, test_tp, thr_l, n_img, n_gt)
                    phi = S.completeness(vis_c, t, hist_cal)
                    rows.append({"mode": mode, "p": p, "t": t, "phi": phi,
                                 "seed": suf or "_s0", "rho": round(rho, 3),
                                 "naive": e_n["f1"], "lag": e_l["f1"], "oracle": f1_o,
                                 "fp_naive": e_n["fp_per_img"], "fp_lag": e_l["fp_per_img"],
                                 "gap": round(e_l["f1"] - e_n["f1"], 4)})

    g = defaultdict(lambda: defaultdict(list))
    for r in rows:
        g[(r["mode"], r["p"], r["t"])][r["seed"]] = r
    summ = []
    print(f"{'mode':9s} {'p':>4s} {'t':>3s} {'phi':>5s} {'n':>2s} "
          f"{'naive':>6s} {'lag':>6s} {'oracl':>6s} {'gap mean':>9s} {'sd':>6s} {'min':>6s} {'max':>6s}")
    for (mode, p, t), by in sorted(g.items()):
        vals = list(by.values())
        def m(k): return st.mean([v[k] for v in vals])
        def sd(k): return st.stdev([v[k] for v in vals]) if len(vals) > 1 else 0.0
        gaps = [v["gap"] for v in vals]
        rec = {"mode": mode, "p": p, "t": t, "phi": round(m("phi"), 3), "n": len(vals),
               "naive": round(m("naive"), 4), "lag": round(m("lag"), 4),
               "oracle": round(m("oracle"), 4),
               "gap_mean": round(st.mean(gaps), 4), "gap_sd": round(sd("gap"), 4),
               "gap_min": round(min(gaps), 4), "gap_max": round(max(gaps), 4)}
        summ.append(rec)
        print(f"{mode:9s} {p:4.2f} {t:3d} {rec['phi']:5.3f} {rec['n']:2d} "
              f"{rec['naive']:6.3f} {rec['lag']:6.3f} {rec['oracle']:6.3f} "
              f"{rec['gap_mean']:+9.4f} {rec['gap_sd']:6.4f} {rec['gap_min']:+6.3f} {rec['gap_max']:+6.3f}")

    (ROOT / "runs/sens_confirm_neus.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    (ROOT / "runs/sens_confirm_neus_summary.json").write_text(
        json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n-> runs/sens_confirm_neus.json")
    print("-> runs/sens_confirm_neus_summary.json")


if __name__ == "__main__":
    main()
