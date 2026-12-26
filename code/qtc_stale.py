# -*- coding: utf-8 -*-
"""Information-matched stale QTC baseline: use only the calibration subset already complete before deployment (cal_hist) to fit the threshold and acceptance rate."""
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
import eval_seeds as S

CFG = S.CFG


def run(dataset, suffixes):
    c = CFG[dataset]
    sys.path.insert(0, str(ROOT / ("code" if dataset == "dp" else "code/code_neu")))
    import daia_eval as E

    sched = json.loads((ROOT / c["sched"]).read_text(encoding="utf-8"))
    days, vis_all = sched["days"], sched["visible"]

    gt = {"test": S.load_gt(ROOT / c["data"] / "labels/test", c["scale"]),
          "cal": S.load_gt(ROOT / c["data"] / "labels/cal", c["scale"]),
          "stream": S.load_gt(ROOT / c["data"] / "labels/stream", c["scale"])}

    cal_sorted = sorted(gt["cal"])
    n_hist = max(1, int(round(len(cal_sorted) * c["hist_frac"])))
    hist_cal = set(cal_sorted[:n_hist])
    split_cfg = json.loads((ROOT / c["split"]).read_text(encoding="utf-8")) if c.get("split") else None
    if split_cfg and split_cfg.get("cal_hist"):
        hist_cal = set(split_cfg["cal_hist"])

    n_img_test = len(gt["test"])
    n_gt_test = sum(len(v) for v in gt["test"].values())
    budget = S.K_BUDGET * n_gt_test / n_img_test

    rows = []
    for mode in ["longtail", "uniform"]:
        vis = vis_all[mode]
        for r in [0, 2, 4]:
            t = days[r]
            for suf in suffixes:
                fp = ROOT / c["preds"] / f"{mode}_naive_r{r}{suf}.json"
                if not fp.exists():
                    continue
                p = json.loads(fp.read_text(encoding="utf-8"))

                test_sc, test_tp, test_st = S.arrays(E.mark_tp_fp(p["test"], gt["test"]))
                all_stems = sorted(set(test_st))
                rng0 = np.random.RandomState(20261214)
                aud0 = set(rng0.choice(all_stems, 50, replace=False).tolist())
                keep = ~np.array([s in aud0 for s in test_st])
                hold = sorted(set(test_st[keep]))
                n_img = len(hold)
                n_gt = sum(len(gt["test"].get(s, [])) for s in hold)
                t_sc, t_tp = test_sc[keep], test_tp[keep]
                v_sc = test_sc[keep]


                gt_cal_t = S.gt_at(gt["cal"], vis["cal"], hist_cal, t)
                cal_sc, cal_tp, _ = S.arrays(E.mark_tp_fp(p["cal"], gt_cal_t))
                thr_naive = S.pick_thr(cal_sc, (cal_tp == 0).astype(int), len(gt_cal_t), budget)

                cal_sc_o, cal_tp_o, _ = S.arrays(E.mark_tp_fp(p["cal"], gt["cal"]))
                thr_oracle = S.pick_thr(cal_sc_o, (cal_tp_o == 0).astype(int), len(gt["cal"]), budget)

                def qtc(thr_src):
                    q = S.q_of(cal_sc if thr_src is thr_naive else cal_sc_o, thr_src)
                    return S.thr_at_q(v_sc, min(1.0, q))

                thr_qn = qtc(thr_naive)
                thr_qo = qtc(thr_oracle)


                hist_stems = [s for s in sorted(hist_cal) if s in p["cal"]]
                gt_hist = {s: gt["cal"][s] for s in hist_stems}
                hist_sc, hist_tp, _ = S.arrays(E.mark_tp_fp({s: p["cal"][s] for s in hist_stems}, gt_hist))
                thr_stale_src = S.pick_thr(hist_sc, (hist_tp == 0).astype(int), len(gt_hist), budget)
                q_stale = S.q_of(hist_sc, thr_stale_src)
                thr_qs = S.thr_at_q(v_sc, min(1.0, q_stale))


                if split_cfg:
                    bk_keys = [s for s in split_cfg["stream"] if s in p["backlog"]][:200]
                    bk = {s: p["backlog"][s] for s in bk_keys}
                    hist_bk = set(split_cfg.get("backlog_hist", [])) & set(bk_keys)
                else:
                    bk = {s: p["backlog"][s] for s in sorted(p["backlog"])[:200]}
                    hist_bk = set(sorted(bk)[:n_hist])
                gt_bk = {s: gt["stream"][s] for s in bk}
                sc_bk, tp_bk, _ = S.arrays(E.mark_tp_fp(bk, gt_bk))
                thr_full = S.pick_thr(sc_bk, (tp_bk == 0).astype(int), len(gt_bk), budget)
                q_full = S.q_of(sc_bk, thr_full)
                _, tp_m, _ = S.arrays(E.mark_tp_fp(bk, S.gt_at(gt_bk, vis["stream"], hist_bk, t)))
                thr_m = S.pick_thr(sc_bk, (tp_m == 0).astype(int), len(gt_bk), budget)
                q_m = S.q_of(sc_bk, thr_m)
                rho = (q_full / q_m) if q_m > 0 else 1.0
                thr_lag = S.thr_at_q(cal_sc, min(1.0, S.q_of(cal_sc, thr_naive) * rho))

                for name, thr in [("naive", thr_naive), ("lag(ours)", thr_lag),
                                  ("oracle", thr_oracle), ("qtc_oracle", thr_qo),
                                  ("qtc_naive", thr_qn), ("qtc_stale", thr_qs)]:
                    m = S.eval_at(t_sc, t_tp, thr, n_img, n_gt)
                    m.update({"dataset": dataset, "mode": mode, "round": r,
                              "seed": suf or "_s0", "strategy": name,
                              "thr_src_stale": round(float(thr_stale_src), 4),
                              "q_stale": round(float(q_stale), 4)})
                    rows.append(m)
    return rows


def main():
    out = {}
    for ds, suf in [("dp", ["", "_s1", "_s2", "_y8s", "_y8s_s1", "_y8s_s2"]),
                    ("neus", ["", "_s1", "_s2", "_y8s", "_y8s_s1", "_y8s_s2"])]:
        rows = run(ds, suf)
        out[ds] = rows
        (ROOT / f"runs/qtc_stale_{ds}.json").write_text(
            json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
        g = defaultdict(list)
        for r in rows:
            g[(r["mode"], r["round"])].append(r)
        print(f"=== {ds} ===")
        for k, v in sorted(g.items()):
            d = defaultdict(list)
            for r in v:
                d[r["strategy"]].append(r["f1"])
            print(f"  {k[0]:9s} r{k[1]} | " + " ".join(
                f"{s}={st.mean(d[s]):.3f}" for s in
                ["naive", "lag(ours)", "oracle", "qtc_oracle", "qtc_naive", "qtc_stale"]))

        print("  -- round means (all configs) --")
        d2 = defaultdict(dict)
        for r in rows:
            d2[(r["mode"], r["round"], r["seed"])][r["strategy"]] = r["f1"]
        for r_ in [0, 4]:
            vals = defaultdict(list)
            for (mo, rr, sd), v in d2.items():
                if rr == r_:
                    for s in ["naive", "lag(ours)", "oracle", "qtc_oracle", "qtc_naive", "qtc_stale"]:
                        if s in v:
                            vals[s].append(v[s])
            print(f"  r{r_}: " + " ".join(f"{s}={st.mean(vals[s]):.4f}(n={len(vals[s])})"
                                          for s in ["naive", "lag(ours)", "oracle", "qtc_oracle", "qtc_naive", "qtc_stale"]))


if __name__ == "__main__":
    main()
