# -*- coding: utf-8 -*-
"""QTC baseline: transfer a threshold from the calibration set to the deployment batch score distribution."""
import json
import sys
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

                thr_combo = S.thr_at_q(v_sc, min(1.0, S.q_of(cal_sc, thr_lag)))

                for name, thr in [("naive", thr_naive), ("lag(ours)", thr_lag),
                                  ("lag+qtc", thr_combo),
                                  ("oracle", thr_oracle), ("qtc_oracle", thr_qo),
                                  ("qtc_naive", thr_qn)]:
                    m = S.eval_at(t_sc, t_tp, thr, n_img, n_gt)
                    m.update({"dataset": dataset, "mode": mode, "round": r,
                              "seed": suf or "_s0", "strategy": name})
                    rows.append(m)
    return rows


def main():
    all_rows = []
    all_rows += run("neus", ["", "_s1", "_s2", "_y8s", "_y8s_s1", "_y8s_s2"])
    (ROOT / "runs/qtc_baseline_neus.json").write_text(
        json.dumps(all_rows, ensure_ascii=False, indent=1), encoding="utf-8")

    import statistics as st
    from collections import defaultdict
    g = defaultdict(list)
    for r in all_rows:
        g[(r["dataset"], r["mode"], r["round"])].append(r)
    print(f"{'dataset':8s} {'mode':9s} {'r':>2s} | {'naive':>6s} {'lag':>6s} {'l+q':>6s} "
          f"{'oracl':>6s} {'qtc_o':>6s} {'qtc_n':>6s}")
    for k, v in sorted(g.items()):
        d = defaultdict(list)
        for r in v:
            d[r["strategy"]].append(r["f1"])
        print(f"{k[0]:8s} {k[1]:9s} {k[2]:2d} | "
              + " ".join(f"{st.mean(d[s]):6.3f}" for s in
                         ["naive", "lag(ours)", "lag+qtc", "oracle", "qtc_oracle", "qtc_naive"]))


    print("\n--- mean improvement over naive across seeds (cells with both complete and partial arms)---")
    for ds in ["neus"]:
        sub = [r for r in all_rows if r["dataset"] == ds]
        d = defaultdict(dict)
        for r in sub:
            d[(r["mode"], r["round"], r["seed"])][r["strategy"]] = r["f1"]
        for s in ["lag(ours)", "lag+qtc", "qtc_oracle", "qtc_naive", "oracle"]:
            diffs = [v[s] - v["naive"] for v in d.values() if s in v and "naive" in v]
            print(f"  {ds:4s} {s:11s}: {st.mean(diffs):+.3f} (n={len(diffs)})")


if __name__ == "__main__":
    main()
