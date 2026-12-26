# -*- coding: utf-8 -*-
"""Delayed-feedback conformal risk-control baseline (DF-CRC) on the same operating-point task.

What is implemented (adapted from ACI / online conformal risk control under delayed feedback):
  - For each protocol-B round r, the detector is the round-r naive model (same predictions as
    eval_seeds / QTC tables).  A scalar acceptance rate q_d is maintained over that model's
    calibration score distribution, starting from the day-0 naive threshold.
  - Threshold at day d: tau_d = empirical quantile at acceptance rate q_d (day 0 = naive thr).
  - After labels confirmed on day d arrive, the controller observes
        R_d = (# predictions above tau_d not matched to any confirmed GT box) / n_cal_images
    on the confirmed-label snapshot visible at day d (not-yet-confirmed defects are counted as
    false alarms, exactly what a delayed-feedback label channel sees).
  - ACI-style update: q_{d+1} = clip(q_d - gamma * (R_d - B) / B, 0, 1), gamma = 0.05.
  - Evaluated at round r's day (0, 14, 28) on the same held-out test split as eval_seeds.py.

This is an approximate baseline: it targets the per-image false-alarm budget B rather than
marginal coverage, and non-confirmation breaks the eventual-outcome assumption.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
import eval_seeds as S

GAMMA = 0.05
ROUNDS = [0, 2, 4]
SUFFIXES = ["", "_s1", "_s2", "_y8s", "_y8s_s1", "_y8s_s2", "_tv", "_tv_s1", "_tv_s2"]


def thr_at_q_emp(sc, q):
    """Empirical quantile matching q_of(): return the score at the q-acceptance boundary."""
    if len(sc) == 0:
        return 1.0
    if q <= 0:
        return float(np.max(sc)) + 1e-6
    if q >= 1.0:
        return float(np.min(sc))
    s = np.sort(sc)[::-1]
    k = int(np.floor(q * len(s)))
    k = max(1, min(k, len(s)))
    return float(s[k - 1])


def run_dataset(ds):
    c = S.CFG[ds]
    sys.path.insert(0, str(ROOT / ("code" if ds == "dp" else "code/code_neu")))
    import daia_eval as E

    sched = json.loads((ROOT / c["sched"]).read_text(encoding="utf-8"))
    days, vis_all = sched["days"], sched["visible"]
    split_cfg = json.loads((ROOT / c["split"]).read_text(encoding="utf-8")) if c.get("split") else None

    gt = {"test": S.load_gt(ROOT / c["data"] / "labels/test", c["scale"]),
          "cal": S.load_gt(ROOT / c["data"] / "labels/cal", c["scale"]),
          "stream": S.load_gt(ROOT / c["data"] / "labels/stream", c["scale"])}
    cal_sorted = sorted(gt["cal"])
    n_hist = max(1, int(round(len(cal_sorted) * c["hist_frac"])))
    hist_cal = set(split_cfg["cal_hist"]) if split_cfg and split_cfg.get("cal_hist") else set(cal_sorted[:n_hist])
    n_cal_img = len(gt["cal"])

    n_img_test = len(gt["test"])
    n_gt_test = sum(len(v) for v in gt["test"].values())
    budget = S.K_BUDGET * n_gt_test / n_img_test

    rows = []
    for r in ROUNDS:
        t_target = days[r]
        for mode in ["longtail", "uniform"]:
            vis = vis_all[mode]
            for suf in SUFFIXES:
                fp = ROOT / c["preds"] / f"{mode}_naive_r{r}{suf}.json"
                if not fp.exists():
                    continue
                p = json.loads(fp.read_text(encoding="utf-8"))

                cal_scores, _, _ = S.arrays(E.mark_tp_fp(p["cal"], gt["cal"]))

                # fixed test holdout identical to eval_seeds.py (exclude audit@25)
                test_sc, test_tp, test_st = S.arrays(E.mark_tp_fp(p["test"], gt["test"]))
                all_stems = sorted(set(test_st))
                rng0 = np.random.RandomState(20261214)
                aud0 = set(rng0.choice(all_stems, 50, replace=False).tolist())
                keep = ~np.array([s in aud0 for s in test_st])
                hold = sorted(set(test_st[keep]))
                n_img = len(hold)
                n_gt = sum(len(gt["test"].get(s, [])) for s in hold)
                t_sc, t_tp = test_sc[keep], test_tp[keep]

                # day-0 visible snapshot (same as naive at cold start for this round's model)
                gt_cal_0 = S.gt_at(gt["cal"], vis["cal"], hist_cal, 0)
                cal_sc0, cal_tp0, _ = S.arrays(E.mark_tp_fp(p["cal"], gt_cal_0))
                thr0 = S.pick_thr(cal_sc0, (cal_tp0 == 0).astype(int), len(gt_cal_0), budget)
                q = S.q_of(cal_sc0, thr0)

                tau = thr0
                for d in range(0, t_target + 1):
                    tau = thr0 if d == 0 else thr_at_q_emp(cal_scores, q)
                    gt_cal_d = S.gt_at(gt["cal"], vis["cal"], hist_cal, d)
                    _, cal_tp_d, _ = S.arrays(E.mark_tp_fp(p["cal"], gt_cal_d))
                    above = cal_scores >= tau
                    risk = float((cal_tp_d[above] == 0).sum()) / n_cal_img
                    if d == t_target:
                        m = S.eval_at(t_sc, t_tp, tau, n_img, n_gt)
                        m.update({"dataset": ds, "mode": mode, "round": r, "t": d,
                                  "seed": suf or "_s0", "strategy": "df_crc",
                                  "q": round(float(q), 4),
                                  "phi": S.completeness(vis["cal"], d, hist_cal)})
                        rows.append(m)
                    if d < t_target:
                        q = float(np.clip(q - GAMMA * (risk - budget) / max(budget, 1e-6), 0.0, 1.0))

    out = ROOT / f"runs/conformal_baseline_{ds}.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n=== {ds}: {len(rows)} rows -> {out} ===")
    import statistics as st
    from collections import defaultdict
    g = defaultdict(list)
    for r in rows:
        g[(r["mode"], r["round"])].append(r)
    for k, v in sorted(g.items()):
        print(f"  {k[0]:9s} r{k[1]} t={v[0]['t']:2d} phi={st.mean(x['phi'] for x in v):.3f} "
              f"F1={st.mean(x['f1'] for x in v):.3f} fp/img={st.mean(x['fp_per_img'] for x in v):.3f} "
              f"(n={len(v)})")
    return rows


if __name__ == "__main__":
    for ds in ["dp", "neus"]:
        run_dataset(ds)