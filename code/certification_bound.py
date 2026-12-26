# -*- coding: utf-8 -*-
"""Finite-sample certification boundary for complete-history calibration.

For an image i, let X_i(tau) be the number of false-positive boxes at a fixed
threshold tau.  With 0 <= X_i <= M and i.i.d. complete images, the one-sided
empirical Bernstein inequality (Maurer and Pontil, 2009) gives, with
probability at least 1 - delta,

    E[X(tau)] <= mean(X) + sqrt(2 * var(X) * log(1/delta) / n)
                    + 7 * M * log(1/delta) / (3 * (n - 1)).

The threshold selected on the complete-history subset H is fixed before the
certification sample (the remaining complete calibration images) is read, so
the bound applies to that independent holdout.  We also report the optimistic
in-sample bound on H itself for comparison.

The script reports:
  * whether the complete-history sample n=80 (DP) / 144 (NEU) or the independent
    calibration holdout can certify the false-alarm budget at delta=0.05/0.10;
  * the sample size required by Hoeffding and empirical Bernstein to certify a
    10% budget margin and the observed margin B - mean(X), using the observed
    optimistic support cap M.
"""

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import eval_seeds as ES  # noqa: E402
import eval_baselines as EB  # noqa: E402

ROUNDS = [0, 4]
MODES = ["longtail", "uniform"]
DELTAS = [0.05, 0.10]


def per_image_fp(preds, gt, stems, thr, mark_tp_fp):
    """Return false-positive counts per image at one frozen threshold."""
    counts = []
    for stem in stems:
        rows = preds.get(stem, [])
        g = gt.get(stem, [])
        marked = mark_tp_fp({stem: rows}, {stem: g})
        n_fp = 0
        for score, is_tp, _ in marked:
            if score >= thr and is_tp == 0:
                n_fp += 1
        counts.append(float(n_fp))
    return np.asarray(counts, dtype=float)


def empirical_bernstein_upper(mean, var, n, cap, delta):
    if n < 2:
        return float("inf")
    log_term = math.log(1.0 / delta)
    rad = math.sqrt(max(0.0, 2.0 * var * log_term / n))
    penalty = 7.0 * cap * log_term / (3.0 * (n - 1.0))
    return float(mean + rad + penalty)


def hoeffding_upper(mean, n, cap, delta):
    return float(mean + cap * math.sqrt(math.log(1.0 / delta) / (2.0 * n)))


def required_n_hoeffding(margin, cap, delta):
    if margin <= 0:
        return None
    return int(math.ceil(cap * cap * math.log(1.0 / delta) / (2.0 * margin * margin)))


def required_n_empirical_bernstein(margin, var, cap, delta):
    if margin <= 0:
        return None
    log_term = math.log(1.0 / delta)

    def bound(n):
        return (math.sqrt(2.0 * var * log_term / n)
                + 7.0 * cap * log_term / (3.0 * (n - 1.0)))

    if bound(2) <= margin:
        return 2
    lo, hi = 2, 2
    while hi < 10**12 and bound(hi) > margin:
        hi *= 2
    if hi >= 10**12:
        return None
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if bound(mid) <= margin:
            hi = mid
        else:
            lo = mid
    return int(hi)


def main():
    rows = []
    for dataset in ["dp", "neus"]:
        spec = EB.GROUPS[dataset]
        c = ES.CFG[dataset]
        code_dir = ROOT / ("code" if dataset == "dp" else "code/code_neu")
        sys.path.insert(0, str(code_dir))
        import daia_eval as E  # noqa: E402

        split_cfg = None
        if c.get("split"):
            split_cfg = json.loads((ROOT / c["split"]).read_text(encoding="utf-8"))
        sched = json.loads((ROOT / c["sched"]).read_text(encoding="utf-8"))
        days = sched["days"]

        gt = {
            "test": ES.load_gt(ROOT / c["data"] / "labels/test", c["scale"]),
            "cal": ES.load_gt(ROOT / c["data"] / "labels/cal", c["scale"]),
            "stream": ES.load_gt(ROOT / c["data"] / "labels/stream", c["scale"]),
        }
        cal_sorted = sorted(gt["cal"].keys())
        n_hist_target = max(1, int(round(len(cal_sorted) * c["hist_frac"])))
        hist_cal = set(cal_sorted[:n_hist_target])
        if split_cfg and split_cfg.get("cal_hist"):
            hist_cal = set(split_cfg["cal_hist"])
        hist_stems = sorted(hist_cal)
        holdout_stems = sorted(s for s in cal_sorted if s not in hist_cal)

        n_img_test = len(gt["test"])
        n_gt_test = sum(len(v) for v in gt["test"].values())
        budget = ES.K_BUDGET * n_gt_test / n_img_test

        for model, seeds in spec["models"].items():
            for mode in MODES:
                for rnd in ROUNDS:
                    t = days[rnd]
                    for suffix in seeds:
                        fp = ROOT / c["preds"] / f"{mode}_naive_r{rnd}{suffix}.json"
                        if not fp.exists():
                            print(f"[miss] {fp.name}")
                            continue
                        preds = json.loads(fp.read_text(encoding="utf-8"))
                        cal_preds = preds["cal"]
                        hist_preds = {s: cal_preds[s] for s in hist_stems if s in cal_preds}
                        hist_gt = {s: gt["cal"][s] for s in hist_preds}
                        h_sc, h_tp, _ = ES.arrays(E.mark_tp_fp(hist_preds, hist_gt))
                        thr_hist = ES.pick_thr(h_sc, (h_tp == 0).astype(int),
                                               max(1, len(hist_preds)), budget)

                        counts_in = per_image_fp(hist_preds, hist_gt, sorted(hist_preds),
                                                 thr_hist, E.mark_tp_fp)
                        counts_hold = per_image_fp(
                            {s: cal_preds[s] for s in holdout_stems if s in cal_preds},
                            {s: gt["cal"][s] for s in holdout_stems if s in cal_preds},
                            holdout_stems, thr_hist, E.mark_tp_fp)

                        cap = float(max(len(v) for v in cal_preds.values()))
                        rec = {
                            "dataset": dataset,
                            "model": model,
                            "seed": suffix or "_s0",
                            "mode": mode,
                            "round": rnd,
                            "t": t,
                            "budget": round(float(budget), 4),
                            "thr_hist": round(float(thr_hist), 6),
                            "n_hist": int(len(counts_in)),
                            "n_holdout": int(len(counts_hold)),
                            "cap_M": int(round(cap)),
                            "mean_in": round(float(counts_in.mean()), 4),
                            "sd_in": round(float(counts_in.std(ddof=1)), 4),
                            "max_in": int(round(float(counts_in.max()))),
                            "mean_hold": round(float(counts_hold.mean()), 4),
                            "sd_hold": round(float(counts_hold.std(ddof=1)), 4),
                            "max_hold": int(round(float(counts_hold.max()))),
                        }
                        for delta, tag in [(0.05, "005"), (0.10, "010")]:
                            rec[f"ub_in_d{tag}"] = round(float(empirical_bernstein_upper(
                                rec["mean_in"], rec["sd_in"] ** 2, rec["n_hist"],
                                cap, delta)), 4)
                            rec[f"ub_hold_d{tag}"] = round(float(empirical_bernstein_upper(
                                rec["mean_hold"], rec["sd_hold"] ** 2, rec["n_holdout"],
                                cap, delta)), 4)
                            rec[f"dir_hold_d{tag}"] = bool(rec[f"ub_hold_d{tag}"] <= budget)
                            rec[f"dir_in_d{tag}"] = bool(rec[f"ub_in_d{tag}"] <= budget)

                        margin = max(0.0, budget - rec["mean_hold"])
                        margin10 = 0.10 * budget
                        rec["margin_hold"] = round(float(margin), 4)
                        rec["n_req_hoeffding_margin10"] = required_n_hoeffding(
                            margin10, cap, 0.05)
                        rec["n_req_eb_margin10"] = required_n_empirical_bernstein(
                            margin10, rec["sd_hold"] ** 2, cap, 0.05)
                        rec["n_req_hoeffding_obs"] = required_n_hoeffding(
                            margin, cap, 0.05) if margin > 0 else None
                        rec["n_req_eb_obs"] = required_n_empirical_bernstein(
                            margin, rec["sd_hold"] ** 2, cap, 0.05) if margin > 0 else None
                        rec["over_budget_point"] = bool(rec["mean_hold"] > budget)
                        rows.append(rec)

    # Summary over all 72 cells.
    def summarize(key):
        vals = [r[key] for r in rows if r.get(key) is not None]
        if not vals:
            return None
        vals = sorted(vals)
        return {
            "n": len(vals),
            "median": float(np.median(vals)),
            "min": float(min(vals)),
            "max": float(max(vals)),
            "q25": float(np.percentile(vals, 25)),
            "q75": float(np.percentile(vals, 75)),
        }

    summary = {
        "n_cells": len(rows),
        "budget_dp": 1.0048,
        "budget_neus": 0.3657,
        "n_hist_dp": 80,
        "n_hist_neus": 144,
        "n_holdout_dp": 120,
        "n_holdout_neus": 215,
        "delta_0.05": {
            "n_direct_holdout": int(sum(r["dir_hold_d005"] for r in rows)),
            "n_direct_in_sample": int(sum(r["dir_in_d005"] for r in rows)),
            "frac_over_budget_point_holdout": round(
                float(np.mean([r["over_budget_point"] for r in rows])), 3),
        },
        "delta_0.10": {
            "n_direct_holdout": int(sum(r["dir_hold_d010"] for r in rows)),
            "n_direct_in_sample": int(sum(r["dir_in_d010"] for r in rows)),
        },
        "median_cap_M": float(np.median([r["cap_M"] for r in rows])),
        "median_ub_hold_d005": float(np.median([r["ub_hold_d005"] for r in rows])),
        "median_ub_in_d005": float(np.median([r["ub_in_d005"] for r in rows])),
        "median_n_req_hoeffding_margin10": summarize("n_req_hoeffding_margin10")["median"],
        "median_n_req_eb_margin10": summarize("n_req_eb_margin10")["median"],
        "median_n_req_eb_obs_positive_margin": (
            None if summarize("n_req_eb_obs") is None
            else summarize("n_req_eb_obs")["median"]),
        "n_cells_with_positive_margin": int(sum(r["margin_hold"] > 0 for r in rows)),
    }

    out = {"description": __doc__.strip(), "summary": summary, "rows": rows}
    (ROOT / "runs/certification_bound.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"cells={len(rows)} budget_dp={summary['budget_dp']} budget_neus={summary['budget_neus']}")
    print(f"direct holdout certifiable at delta=0.05: {summary['delta_0.05']['n_direct_holdout']}/{len(rows)}")
    print(f"direct in-sample certifiable at delta=0.05: {summary['delta_0.05']['n_direct_in_sample']}/{len(rows)}")
    print(f"median cap M={summary['median_cap_M']:.1f}; median UB hold={summary['median_ub_hold_d005']:.2f}; in-sample={summary['median_ub_in_d005']:.2f}")
    print(f"median required n (EB, 10% budget margin)={summary['median_n_req_eb_margin10']}")
    print("-> runs/certification_bound.json")


if __name__ == "__main__":
    main()