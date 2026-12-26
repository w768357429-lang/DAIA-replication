# -*- coding: utf-8 -*-
"""Count-space correction prototype: estimate U(tau), the number of true positives miscounted as false alarms, from paired complete/masked backlog data, then choose the largest threshold satisfying FP_vis(tau) - U(tau) <= B * N."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
import daia_eval as E
import eval_seeds as S

K = 0.16
BK_N = 200


def measure(dataset, mode="longtail", rd=0, seed_suffix=""):
    c = S.CFG[dataset]
    split_cfg = json.loads((ROOT / c["split"]).read_text(encoding="utf-8")) if c.get("split") else None
    sched = json.loads((ROOT / c["sched"]).read_text(encoding="utf-8"))
    days, vis = sched["days"], sched["visible"]
    t = days[rd]

    gt = {k: S.load_gt(ROOT / c["data"] / f"labels/{k}", c["scale"]) for k in ("test", "cal", "stream")}
    n_img, n_gt = len(gt["test"]), sum(len(v) for v in gt["test"].values())
    budget = K * n_gt / n_img

    cal_sorted = sorted(gt["cal"])
    hist_cal = set(split_cfg["cal_hist"]) if (split_cfg and split_cfg.get("cal_hist")) \
        else set(cal_sorted[:max(1, int(round(len(cal_sorted) * c["hist_frac"])))])
    p = json.loads((ROOT / c["preds"] / f"{mode}_naive_r{rd}{seed_suffix}.json").read_text(encoding="utf-8"))


    cal_vis = S.gt_at(gt["cal"], vis[mode]["cal"], hist_cal, t)
    s_cal, tp_cal, _ = S.arrays(E.mark_tp_fp(p["cal"], cal_vis))
    s_cal_o, tp_cal_o, _ = S.arrays(E.mark_tp_fp(p["cal"], gt["cal"]))


    bk_all = p["backlog"]
    if split_cfg:
        bk_keys = [s for s in split_cfg["stream"] if s in bk_all][:BK_N]
        hist_bk = set(split_cfg.get("backlog_hist", [])) & set(bk_keys)
    else:
        bk_keys = sorted(bk_all)[:BK_N]
        hist_bk = set(sorted(bk_keys)[:max(1, int(round(len(cal_sorted) * c["hist_frac"])))])
    bk = {s: bk_all[s] for s in bk_keys}
    gt_bk = {s: gt["stream"][s] for s in bk}
    s_bkm, tp_bkm, st_bkm = S.arrays(E.mark_tp_fp(bk, S.gt_at(gt_bk, vis[mode]["stream"], hist_bk, t)))
    s_bkf, tp_bkf, st_bkf = S.arrays(E.mark_tp_fp(bk, gt_bk))
    assert np.allclose(s_bkm, s_bkf), "prediction order mismatch"

    def corrected_thr():
        """Find the largest threshold on the calibration score grid satisfying (FP_vis(tau) - U(tau) * scale) / N_cal <= B."""
        order = np.argsort(-s_cal)
        sc = s_cal[order]; tpv = tp_cal[order]
        cfp = np.cumsum((tpv == 0).astype(int))

        ob = np.argsort(-s_bkm)
        sb = s_bkm[ob]
        um = (tp_bkm[ob] == 0).astype(int)
        uf = (tp_bkf[ob] == 1).astype(int)
        cu = np.cumsum(um * uf)
        scale = len(gt["cal"]) / len(gt_bk)
        ok = []
        for i in range(len(sc)):
            tau = sc[i]
            j = np.searchsorted(-sb, -tau, side="right")
            u = cu[j - 1] if j > 0 else 0
            if (cfp[i] - scale * u) / len(gt["cal"]) <= budget:
                ok.append(i)
        return float(sc[ok[-1]]) if ok else 1.0

    thr_cnt = corrected_thr()

    thr_n = S.pick_thr(s_cal, (tp_cal == 0).astype(int), len(gt["cal"]), budget)
    thr_full = S.pick_thr(s_bkf, (tp_bkf == 0).astype(int), len(gt_bk), budget)
    q_full = S.q_of(s_bkf, thr_full)
    thr_m = S.pick_thr(s_bkm, (tp_bkm == 0).astype(int), len(gt_bk), budget)
    q_m = S.q_of(s_bkm, thr_m)
    rho = q_full / q_m if q_m > 0 else 1.0
    thr_rho = S.thr_at_q(s_cal, min(1.0, S.q_of(s_cal, thr_n) * rho))


    s_te, tp_te, st_te = S.arrays(E.mark_tp_fp(p["test"], gt["test"]))
    rng0 = np.random.RandomState(20261214)
    aud = set(rng0.choice(sorted(set(st_te)), 50, replace=False).tolist())
    keep = ~np.array([s in aud for s in st_te])
    stems = sorted(set(st_te[keep]))
    n_i = len(stems); n_g = sum(len(gt["test"].get(s, [])) for s in stems)
    out = {"budget": round(budget, 3), "thr_naive": thr_n, "thr_rho": thr_rho, "thr_cnt": thr_cnt}
    for name, thr in (("naive", thr_n), ("rho", thr_rho), ("count", thr_cnt)):
        m = S.eval_at(s_te[keep], tp_te[keep], thr, n_i, n_g)
        out[name] = m

    thr_bt = S.pick_thr(s_te[keep], (tp_te[keep] == 0).astype(int), n_i, budget)
    out["budget_on_test"] = S.eval_at(s_te[keep], tp_te[keep], thr_bt, n_i, n_g)
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="dp")
    ap.add_argument("--seeds", nargs="+", default=[""])
    ap.add_argument("--rounds", default="0,4")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    allr = []
    for rd in [int(x) for x in a.rounds.split(",")]:
        for sfx in a.seeds:
            r = measure(a.dataset, rd=rd, seed_suffix=sfx)
            r.update({"dataset": a.dataset, "round": rd, "seed": sfx or "_s0"})
            allr.append(r)
            print(f"\n=== {a.dataset} r{rd} seed={sfx or '_s0'}  budget={r['budget']} ===")
            for k in ("naive", "rho", "count", "budget_on_test"):
                v = r[k]
                print(f"  {k:15s} F1={v['f1']:.3f}  FP/img={v['fp_per_img']:.3f}  "
                      f"P={v['precision']:.3f} R={v['recall']:.3f} thr={v['thr']:.3f}")
    if a.out:
        (ROOT / a.out).write_text(json.dumps(allr, indent=1), encoding="utf-8")
        print("\n->", a.out)
