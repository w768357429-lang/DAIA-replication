# -*- coding: utf-8 -*-
"""Full two-branch QTC adaptation for score-side threshold transfer.

The published QTC procedure (Yilmaz and Heckel, 2023) estimates the source
miscoverage level beta from two unlabeled-target branches and takes their
minimum before recalibrating on the source scores:

    alpha = 1 - q_source
    tau_T = q(D_Q, alpha)
    beta_T = F_P(tau_T)
    beta_S = 1 - F_Q(q(D_P, 1 - alpha))
    beta = min(beta_T, beta_S)
    tau_QTC = q(D_P, beta)

Here q(D, c) is the empirical lower c-quantile of the pooled box-score
distribution (numpy linear quantile), and F is the empirical CDF evaluated
with a strict '<' comparison, following the published formula.  In our
threshold setting q_source is the acceptance rate induced by a threshold fitted
on the labeled source set; the source labels can be the current partial
calibration labels, the pre-deployment complete subset, or the full complete
calibration labels.  The final threshold is always applied unchanged to the
deployment test holdout used elsewhere (fixed 50-image audit holdout removed).

We also report the single-branch target-quantile variant used previously for
comparison.  No test labels enter the threshold; they are used only for
evaluation of F1 and realised false alarms.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import eval_seeds as ES  # noqa: E402

CFG = ES.CFG
SEEDS = {
    "dp": ["", "_s1", "_s2", "_y8s", "_y8s_s1", "_y8s_s2"],
    "neus": ["", "_s1", "_s2", "_y8s", "_y8s_s1", "_y8s_s2"],
}


def q_lower(scores, c):
    if len(scores) == 0:
        return 1.0
    c = float(min(1.0, max(0.0, c)))
    return float(np.quantile(scores, c))


def full_qtc_threshold(src_scores, tgt_scores, q_src):
    """Return threshold and the two branch estimates of beta."""
    alpha = float(min(1.0, max(0.0, 1.0 - q_src)))
    if len(src_scores) == 0 or len(tgt_scores) == 0:
        return 1.0, 0.0, 0.0, 0.0
    tau_t = q_lower(tgt_scores, alpha)
    beta_t = float(np.mean(src_scores < tau_t))
    tau_s = q_lower(src_scores, 1.0 - alpha)
    beta_s = float(1.0 - np.mean(tgt_scores < tau_s))
    beta = float(min(beta_t, beta_s))
    tau_final = q_lower(src_scores, beta)
    return tau_final, beta_t, beta_s, beta


def run(dataset, suffixes):
    c = CFG[dataset]
    code_dir = ROOT / ("code" if dataset == "dp" else "code/code_neu")
    sys.path.insert(0, str(code_dir))
    import daia_eval as E  # noqa: E402

    sched = json.loads((ROOT / c["sched"]).read_text(encoding="utf-8"))
    days, vis_all = sched["days"], sched["visible"]
    gt = {
        "test": ES.load_gt(ROOT / c["data"] / "labels/test", c["scale"]),
        "cal": ES.load_gt(ROOT / c["data"] / "labels/cal", c["scale"]),
        "stream": ES.load_gt(ROOT / c["data"] / "labels/stream", c["scale"]),
    }
    cal_sorted = sorted(gt["cal"])
    n_hist = max(1, int(round(len(cal_sorted) * c["hist_frac"])))
    hist_cal = set(cal_sorted[:n_hist])
    split_cfg = None
    if c.get("split"):
        split_cfg = json.loads((ROOT / c["split"]).read_text(encoding="utf-8"))
        if split_cfg.get("cal_hist"):
            hist_cal = set(split_cfg["cal_hist"])

    n_img_test = len(gt["test"])
    n_gt_test = sum(len(v) for v in gt["test"].values())
    budget = ES.K_BUDGET * n_gt_test / n_img_test

    rows = []
    for mode in ["longtail", "uniform"]:
        vis = vis_all[mode]
        for rnd in [0, 2, 4]:
            t = days[rnd]
            for suf in suffixes:
                fp = ROOT / c["preds"] / f"{mode}_naive_r{rnd}{suf}.json"
                if not fp.exists():
                    continue
                p = json.loads(fp.read_text(encoding="utf-8"))

                test_sc, test_tp, test_st = ES.arrays(E.mark_tp_fp(p["test"], gt["test"]))
                all_stems = sorted(set(test_st))
                rng0 = np.random.RandomState(20261214)
                aud0 = set(rng0.choice(all_stems, 50, replace=False).tolist())
                keep = ~np.array([s in aud0 for s in test_st])
                hold = sorted(set(test_st[keep]))
                n_img = len(hold)
                n_gt = sum(len(gt["test"].get(s, [])) for s in hold)
                t_sc, t_tp = test_sc[keep], test_tp[keep]
                v_sc = test_sc[keep]  # unlabeled deployment score pool

                # Current calibration batch with partial labels.
                gt_cal_t = ES.gt_at(gt["cal"], vis["cal"], hist_cal, t)
                cal_sc, cal_tp, _ = ES.arrays(E.mark_tp_fp(p["cal"], gt_cal_t))
                thr_naive = ES.pick_thr(cal_sc, (cal_tp == 0).astype(int),
                                        len(gt_cal_t), budget)

                # Complete pre-deployment calibration subset (stale reference).
                hist_stems = [s for s in sorted(hist_cal) if s in p["cal"]]
                hist_preds = {s: p["cal"][s] for s in hist_stems}
                hist_gt = {s: gt["cal"][s] for s in hist_stems}
                hist_sc, hist_tp, _ = ES.arrays(E.mark_tp_fp(hist_preds, hist_gt))
                thr_hist = ES.pick_thr(hist_sc, (hist_tp == 0).astype(int),
                                       max(1, len(hist_preds)), budget)

                # Full complete calibration labels (upper-side reference).
                cal_sc_o, cal_tp_o, _ = ES.arrays(E.mark_tp_fp(p["cal"], gt["cal"]))
                thr_oracle = ES.pick_thr(cal_sc_o, (cal_tp_o == 0).astype(int),
                                         len(gt["cal"]), budget)

                variants = {}
                for tag, src_sc, src_thr in [
                    ("partial", cal_sc, thr_naive),
                    ("stale", hist_sc, thr_hist),
                    ("complete", cal_sc_o, thr_oracle),
                ]:
                    q_src = ES.q_of(src_sc, src_thr)
                    # Single-branch target quantile (previous implementation).
                    thr_single = q_lower(v_sc, 1.0 - q_src)
                    variants[f"single_{tag}"] = (thr_single, {})
                    # Full two-branch QTC calibrated back on source scores.
                    thr_full, bt, bs, beta = full_qtc_threshold(src_sc, v_sc, q_src)
                    variants[f"full_{tag}"] = (thr_full, {
                        "q_src": round(float(q_src), 4),
                        "beta_t": round(float(bt), 4),
                        "beta_s": round(float(bs), 4),
                        "beta": round(float(beta), 4),
                    })

                for name, thr in [
                    ("naive", thr_naive),
                    ("oracle", thr_oracle),
                ]:
                    m = ES.eval_at(t_sc, t_tp, thr, n_img, n_gt)
                    m.update({"dataset": dataset, "mode": mode, "round": rnd,
                              "seed": suf or "_s0", "strategy": name})
                    rows.append(m)
                for name, (thr, meta) in variants.items():
                    m = ES.eval_at(t_sc, t_tp, thr, n_img, n_gt)
                    m.update({"dataset": dataset, "mode": mode, "round": rnd,
                              "seed": suf or "_s0", "strategy": name})
                    m.update(meta)
                    rows.append(m)

                # Existing label-side arm (same computation as qtc_stale.py).
                if split_cfg:
                    bk_keys = [s for s in split_cfg["stream"] if s in p["backlog"]][:200]
                    bk = {s: p["backlog"][s] for s in bk_keys}
                    hist_bk = set(split_cfg.get("backlog_hist", [])) & set(bk_keys)
                else:
                    bk = {s: p["backlog"][s] for s in sorted(p["backlog"])[:200]}
                    hist_bk = set(sorted(bk)[:n_hist])
                gt_bk = {s: gt["stream"][s] for s in bk}
                sc_bk, tp_bk, _ = ES.arrays(E.mark_tp_fp(bk, gt_bk))
                thr_full_bk = ES.pick_thr(sc_bk, (tp_bk == 0).astype(int),
                                          len(gt_bk), budget)
                q_full_bk = ES.q_of(sc_bk, thr_full_bk)
                _, tp_m, _ = ES.arrays(E.mark_tp_fp(
                    bk, ES.gt_at(gt_bk, vis["stream"], hist_bk, t)))
                thr_m = ES.pick_thr(sc_bk, (tp_m == 0).astype(int), len(gt_bk), budget)
                q_m = ES.q_of(sc_bk, thr_m)
                rho = (q_full_bk / q_m) if q_m > 0 else 1.0
                thr_lag = ES.thr_at_q(cal_sc, min(1.0, ES.q_of(cal_sc, thr_naive) * rho))
                m = ES.eval_at(t_sc, t_tp, thr_lag, n_img, n_gt)
                m.update({"dataset": dataset, "mode": mode, "round": rnd,
                          "seed": suf or "_s0", "strategy": "lag"})
                rows.append(m)
    return rows


def main():
    all_rows = []
    for ds in ["dp", "neus"]:
        all_rows += run(ds, SEEDS[ds])
    (ROOT / "runs/qtc_full.json").write_text(
        json.dumps(all_rows, ensure_ascii=False, indent=1), encoding="utf-8")

    strategies = ["naive", "lag", "oracle", "single_partial", "full_partial",
                  "single_stale", "full_stale", "single_complete", "full_complete"]
    groups = defaultdict(list)
    for r in all_rows:
        groups[(r["dataset"], r["round"])].append(r)
    print(f"{'data':6s} {'r':>2s} " + " ".join(f"{s[:12]:>12s}" for s in strategies))
    for k in sorted(groups):
        vals = groups[k]
        line = []
        for s in strategies:
            xs = [x["f1"] for x in vals if x["strategy"] == s]
            line.append(f"{np.mean(xs):12.3f}" if xs else f"{'-':>12s}")
        print(f"{k[0]:6s} {k[1]:2d} " + " ".join(line))

    summary = {}
    for (ds, rnd), vals in sorted(groups.items()):
        by = {}
        for s in strategies:
            xs = [x["f1"] for x in vals if x["strategy"] == s]
            if xs:
                by[s] = round(float(np.mean(xs)), 4)
        summary[f"{ds}_r{rnd}"] = {"n": len(vals), "mean_f1": by}
    (ROOT / "runs/qtc_full_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print("-> runs/qtc_full.json")


if __name__ == "__main__":
    main()