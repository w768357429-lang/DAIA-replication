# -*- coding: utf-8 -*-
"""Cache-only simulation of a rolling deployment false-alarm guardrail.

Primary setting: round-4 cached predictions, t=28, 36 setting-runs
(DeepPCB + NEU-DET stratified; 3 detectors x 3 seeds x 2 delay modes).
The held-out test set (fixed 50-image audit holdout removed, as in the main
tables) is split into 10 sequential deployment batches.  After each batch is
scored its labels are assumed confirmed before the next batch, so the
guardrail has a one-batch confirmation latency.  We average over 20
deterministic batch-order permutations to avoid relying on one arbitrary
deployment order.

Guardrail rule (pre-specified): after each confirmed batch, accumulate
realised false alarms and trigger a fallback to the naive threshold on the
next batch if cumulative FP/image exceeds tau * budget.  Primary tau = 1.5;
tau = 1.25 and 2.0 are reported as sensitivity.

Scenarios:
  matched        original confirmation schedule in the backlog
  faster/slower/higher_confirm/lower_confirm  as in confirmation_shift.py

Everything is computed from cached predictions and labels; no retraining.
Outputs:
  runs/rolling_guardrail.json (per-run rows at primary tau, averaged over orders)
  runs/rolling_guardrail_summary.json (pooled summary + tau sensitivity)
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import eval_seeds as ES  # noqa: E402
import eval_baselines as EB  # noqa: E402
import confirmation_shift as CS  # noqa: E402

DATASETS = ["dp", "neus"]
MODES = ["longtail", "uniform"]
SCENARIOS = ["matched", "faster", "slower", "higher_confirm", "lower_confirm"]
TAU_GRID = [1.25, 1.5, 2.0]
TAU_PRIMARY = 1.5
N_BATCHES = 10
N_ORDERS = 20
T = 28


def make_batches(stems, dataset, order_idx):
    stems = sorted(stems)
    rng = np.random.RandomState(20261224 + (0 if dataset == "dp" else 1000) + order_idx)
    order = list(stems)
    rng.shuffle(order)
    return [list(x) for x in np.array_split(np.asarray(order, dtype=object), N_BATCHES)
            if len(x) > 0]


def per_image_marked(records, stems):
    """Return dict stem -> (scores, is_tp) arrays from mark_tp_fp records."""
    by = defaultdict(list)
    want = set(stems)
    for sc, tp, stem in records:
        if stem in want:
            by[stem].append((float(sc), int(tp)))
    out = {}
    for s in stems:
        rows = by.get(s, [])
        out[s] = (np.asarray([r[0] for r in rows], dtype=float),
                  np.asarray([r[1] for r in rows], dtype=int))
    return out


def threshold_image_map(arrs, thr):
    """dict stem -> (tp_count, fp_count) at one fixed threshold."""
    out = {}
    for s, (sc, y) in arrs.items():
        if sc.size == 0:
            out[s] = (0, 0)
        else:
            m = sc >= thr
            out[s] = (int((y[m] == 1).sum()), int((y[m] == 0).sum()))
    return out


def batch_counts(img_map, batches):
    tp_b, fp_b, n_img = [], [], []
    for b in batches:
        tp = fp = 0
        for s in b:
            a, c = img_map.get(s, (0, 0))
            tp += a
            fp += c
        tp_b.append(tp)
        fp_b.append(fp)
        n_img.append(len(b))
    return (np.asarray(tp_b, dtype=float), np.asarray(fp_b, dtype=float),
            np.asarray(n_img, dtype=float))


def f1_from_counts(tp, fp, ngt):
    den = 2.0 * tp + fp + (ngt - tp)
    return float(2.0 * tp / den) if den > 0 else 0.0


def simulate_guardrail(tp_lag_b, fp_lag_b, tp_naive_b, fp_naive_b,
                       n_img_b, budget, tau):
    k = len(n_img_b)
    triggered = False
    trigger_after = None
    cum_fp = 0.0
    cum_img = 0.0
    total_tp = 0.0
    total_fp = 0.0
    lag_batches = 0
    for j in range(k):
        if triggered:
            tp_b, fp_b = tp_naive_b[j], fp_naive_b[j]
        else:
            tp_b, fp_b = tp_lag_b[j], fp_lag_b[j]
            lag_batches += 1
        total_tp += tp_b
        total_fp += fp_b
        cum_fp += fp_b
        cum_img += n_img_b[j]
        if (not triggered) and (j < k - 1):
            if cum_fp > tau * budget * cum_img:
                triggered = True
                trigger_after = j + 1
    return {
        "triggered": bool(triggered),
        "trigger_after_batches": trigger_after,
        "lag_batches": int(lag_batches),
        "fraction_batches_lag": round(lag_batches / k, 3),
        "total_tp": float(total_tp),
        "total_fp": float(total_fp),
        "total_fp_per_img": round(float(total_fp / np.sum(n_img_b)), 4),
    }


def run():
    per_run_primary = []
    per_run_all = []
    for dataset in DATASETS:
        spec = EB.GROUPS[dataset]
        c = ES.CFG[dataset]
        code_dir = ROOT / ("code" if dataset == "dp" else "code/code_neu")
        sys.path.insert(0, str(code_dir))
        import daia_eval as E

        split_cfg = None
        if c.get("split"):
            split_cfg = json.loads((ROOT / c["split"]).read_text(encoding="utf-8"))
        sched = json.loads((ROOT / c["sched"]).read_text(encoding="utf-8"))
        vis_all = sched["visible"]
        gt = {
            "test": ES.load_gt(ROOT / c["data"] / "labels/test", c["scale"]),
            "cal": ES.load_gt(ROOT / c["data"] / "labels/cal", c["scale"]),
            "stream": ES.load_gt(ROOT / c["data"] / "labels/stream", c["scale"]),
        }
        cal_sorted = sorted(gt["cal"].keys())
        n_hist = max(1, int(round(len(cal_sorted) * c["hist_frac"])))
        hist_cal = set(cal_sorted[:n_hist])
        if split_cfg and split_cfg.get("cal_hist"):
            hist_cal = set(split_cfg["cal_hist"])
        n_img_test = len(gt["test"])
        n_gt_test = sum(len(v) for v in gt["test"].values())
        budget = ES.K_BUDGET * (n_gt_test / n_img_test)

        stream_sorted = sorted(gt["stream"].keys())
        hist_stream = set(stream_sorted[:max(1, int(round(len(stream_sorted) * c["hist_frac"])))])
        if split_cfg and split_cfg.get("stream_hist"):
            hist_stream = set(split_cfg["stream_hist"])

        for model, seeds in spec["models"].items():
            for mode in MODES:
                vis = vis_all[mode]
                sched_stream = vis["stream"]
                med_delay = CS.median_confirmed_delay(sched_stream)
                shifted_scheds = {
                    sc: CS.shift_schedule(sched_stream, sc, med_delay) for sc in SCENARIOS[1:]
                }
                schedules = {"matched": sched_stream, **shifted_scheds}
                for suffix in seeds:
                    fp = ROOT / c["preds"] / f"{mode}_naive_r4{suffix}.json"
                    if not fp.exists():
                        print(f"[miss] {fp}")
                        continue
                    preds = json.loads(fp.read_text(encoding="utf-8"))
                    bk_all = preds["backlog"]
                    bk_sorted = sorted(bk_all.keys())
                    if split_cfg:
                        bk_keys = [s for s in split_cfg["stream"] if s in bk_all][:200]
                    else:
                        bk_keys = bk_sorted[:200]
                    bk = {s: bk_all[s] for s in bk_keys}
                    gt_bk_full = {s: gt["stream"][s] for s in bk}
                    hist_bk = set(bk_sorted[:n_hist])
                    if split_cfg and split_cfg.get("backlog_hist"):
                        hist_bk = set(split_cfg["backlog_hist"]) & set(bk)
                    sc_bk, tp_bk_full, _ = ES.arrays(E.mark_tp_fp(bk, gt_bk_full))
                    n_bk = len(gt_bk_full)
                    thr_full = ES.pick_thr(sc_bk, (tp_bk_full == 0).astype(int), n_bk, budget)
                    q_full = ES.q_of(sc_bk, thr_full)

                    test_sc, test_tp, test_st = ES.arrays(E.mark_tp_fp(preds["test"], gt["test"]))
                    rng0 = np.random.RandomState(20261214)
                    aud0 = set(rng0.choice(sorted(set(test_st)), 50, replace=False).tolist())
                    keep0 = ~np.array([s in aud0 for s in test_st])
                    hold0 = sorted(set(test_st[keep0]))
                    n_img0 = len(hold0)
                    n_gt0 = sum(len(gt["test"].get(s, [])) for s in hold0)
                    hold_batches = [make_batches(hold0, dataset, o) for o in range(N_ORDERS)]

                    marked_test = E.mark_tp_fp(preds["test"], gt["test"])
                    arrs = per_image_marked(marked_test, hold0)

                    t = T
                    phi = ES.completeness(vis["stream"], t, hist_stream)
                    gt_cal_t = ES.gt_at(gt["cal"], vis["cal"], hist_cal, t)
                    cal_sc, cal_tp, _ = ES.arrays(E.mark_tp_fp(preds["cal"], gt_cal_t))
                    thr_naive = ES.pick_thr(cal_sc, (cal_tp == 0).astype(int),
                                            len(gt_cal_t), budget)
                    q_cal = ES.q_of(cal_sc, thr_naive)
                    naive_map = threshold_image_map(arrs, thr_naive)
                    tp_naive_b, fp_naive_b, n_img_b = batch_counts(naive_map, hold_batches[0])

                    for scenario in SCENARIOS:
                        gt_bk_mask = ES.gt_at(gt_bk_full, schedules[scenario], hist_bk, t)
                        _, tp_mask, _ = ES.arrays(E.mark_tp_fp(bk, gt_bk_mask))
                        thr_mask = ES.pick_thr(sc_bk, (tp_mask == 0).astype(int), n_bk, budget)
                        q_mask = ES.q_of(sc_bk, thr_mask)
                        rho = (q_full / q_mask) if q_mask > 0 else 1.0
                        thr_lag = ES.thr_at_q(cal_sc, min(1.0, q_cal * rho))
                        lag_map = threshold_image_map(arrs, thr_lag)

                        # Order-independent no-guardrail metrics.
                        tp_lag_0, fp_lag_0, _ = batch_counts(lag_map, hold_batches[0])
                        f1_lag = f1_from_counts(tp_lag_0.sum(), fp_lag_0.sum(), n_gt0)
                        fp_lag = float(fp_lag_0.sum() / n_img0)
                        f1_naive = f1_from_counts(tp_naive_b.sum(), fp_naive_b.sum(), n_gt0)
                        fp_naive = float(fp_naive_b.sum() / n_img0)

                        for tau in TAU_GRID:
                            sims = []
                            for batches in hold_batches:
                                tp_lb, fp_lb, nb = batch_counts(lag_map, batches)
                                tp_nb, fp_nb, _ = batch_counts(naive_map, batches)
                                sim = simulate_guardrail(tp_lb, fp_lb, tp_nb, fp_nb,
                                                         nb, budget, tau)
                                sim["f1_guard"] = f1_from_counts(
                                    sim["total_tp"], sim["total_fp"], n_gt0)
                                sims.append(sim)
                            trig = [s for s in sims if s["triggered"]]
                            row = {
                                "dataset": dataset, "model": model,
                                "seed": suffix or "_s0", "mode": mode,
                                "t": T, "phi": phi, "scenario": scenario,
                                "tau": tau, "budget": round(budget, 4),
                                "n_images": int(n_img0), "n_gt": int(n_gt0),
                                "n_batch_orders": N_ORDERS,
                                "rho": round(rho, 4),
                                "thr_naive": round(thr_naive, 4),
                                "thr_lag": round(thr_lag, 4),
                                "f1_naive": round(f1_naive, 4),
                                "f1_lag_no_guard": round(f1_lag, 4),
                                "fp_naive": round(fp_naive, 4),
                                "fp_lag_no_guard": round(fp_lag, 4),
                                "over_budget_naive": bool(fp_naive_b.sum() > budget * n_img0),
                                "over_budget_lag_no_guard": bool(fp_lag_0.sum() > budget * n_img0),
                                "trigger_rate_orders": round(len(trig) / N_ORDERS, 3),
                                "mean_trigger_after_batches": round(float(np.mean(
                                    [s["trigger_after_batches"] for s in trig])), 2) if trig else None,
                                "mean_lag_batches": round(float(np.mean(
                                    [s["lag_batches"] for s in sims])), 2),
                                "mean_f1_guard": round(float(np.mean([s["f1_guard"] for s in sims])), 4),
                                "mean_fp_guard": round(float(np.mean(
                                    [s["total_fp_per_img"] for s in sims])), 4),
                                "triggered_any_order": bool(trig),
                                "over_budget_guard_any_order": bool(any(
                                    s["total_fp"] > budget * n_img0 for s in sims)),
                                "over_budget_guard_frac_orders": round(float(np.mean(
                                    [s["total_fp"] > budget * n_img0 for s in sims])), 3),
                            }
                            per_run_all.append(row)
                            if abs(tau - TAU_PRIMARY) < 1e-9:
                                per_run_primary.append(row)
    return per_run_primary, per_run_all


def summarize(rows, tau):
    out = []
    groups = defaultdict(list)
    for r in rows:
        if abs(r["tau"] - tau) < 1e-9:
            groups[r["scenario"]].append(r)
    for sc, rs in sorted(groups.items()):
        n = len(rs)
        out.append({
            "scenario": sc, "tau": tau, "n": n,
            "trigger_rate": round(float(np.mean([r["trigger_rate_orders"] for r in rs])), 3),
            "mean_trigger_after_batches": round(float(np.mean([
                r["mean_trigger_after_batches"] for r in rs
                if r["mean_trigger_after_batches"] is not None])), 2) if any(
                    r["mean_trigger_after_batches"] is not None for r in rs) else None,
            "mean_f1_lag_no_guard": round(float(np.mean([r["f1_lag_no_guard"] for r in rs])), 4),
            "mean_f1_guard": round(float(np.mean([r["mean_f1_guard"] for r in rs])), 4),
            "mean_f1_naive": round(float(np.mean([r["f1_naive"] for r in rs])), 4),
            "mean_f1_gain_vs_lag": round(float(np.mean(
                [r["mean_f1_guard"] - r["f1_lag_no_guard"] for r in rs])), 4),
            "mean_f1_gain_vs_naive": round(float(np.mean(
                [r["mean_f1_guard"] - r["f1_naive"] for r in rs])), 4),
            "mean_fp_lag_no_guard": round(float(np.mean([r["fp_lag_no_guard"] for r in rs])), 3),
            "mean_fp_guard": round(float(np.mean([r["mean_fp_guard"] for r in rs])), 3),
            "mean_fp_naive": round(float(np.mean([r["fp_naive"] for r in rs])), 3),
            "over_budget_frac_lag_no_guard": round(float(np.mean(
                [r["over_budget_lag_no_guard"] for r in rs])), 3),
            "over_budget_frac_guard": round(float(np.mean(
                [r["over_budget_guard_any_order"] for r in rs])), 3),
            "mean_lag_batches": round(float(np.mean([r["mean_lag_batches"] for r in rs])), 2),
        })
    return out


def main():
    primary, all_rows = run()
    tau_summary = []
    for tau in TAU_GRID:
        tau_summary.extend(summarize(all_rows, tau))
    by_ds = []
    for ds in DATASETS:
        for sc in SCENARIOS:
            rs = [r for r in primary if r["dataset"] == ds and r["scenario"] == sc]
            if not rs:
                continue
            by_ds.append({
                "dataset": ds, "scenario": sc, "n": len(rs),
                "trigger_rate": round(float(np.mean([r["trigger_rate_orders"] for r in rs])), 3),
                "mean_f1_lag_no_guard": round(float(np.mean([r["f1_lag_no_guard"] for r in rs])), 4),
                "mean_f1_guard": round(float(np.mean([r["mean_f1_guard"] for r in rs])), 4),
                "mean_fp_lag_no_guard": round(float(np.mean([r["fp_lag_no_guard"] for r in rs])), 3),
                "mean_fp_guard": round(float(np.mean([r["mean_fp_guard"] for r in rs])), 3),
                "over_budget_frac_lag_no_guard": round(float(np.mean(
                    [r["over_budget_lag_no_guard"] for r in rs])), 3),
                "over_budget_frac_guard": round(float(np.mean(
                    [r["over_budget_guard_any_order"] for r in rs])), 3),
            })
    (ROOT / "runs/rolling_guardrail.json").write_text(
        json.dumps(primary, ensure_ascii=False, indent=2), encoding="utf-8")
    (ROOT / "runs/rolling_guardrail_summary.json").write_text(
        json.dumps({"primary_tau": TAU_PRIMARY, "n_orders": N_ORDERS,
                    "pooled": tau_summary, "by_dataset_primary": by_ds},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"rows_primary={len(primary)} rows_all={len(all_rows)}")
    print("\n=== primary tau=%.2f (mean over %d batch orders) ===" % (TAU_PRIMARY, N_ORDERS))
    for s in tau_summary:
        if abs(s["tau"] - TAU_PRIMARY) < 1e-9:
            print(f"{s['scenario']:14s} n={s['n']} trig={s['trigger_rate']:.2f} "
                  f"F1 lag/guard/naive={s['mean_f1_lag_no_guard']:.3f}/"
                  f"{s['mean_f1_guard']:.3f}/{s['mean_f1_naive']:.3f} "
                  f"FP={s['mean_fp_lag_no_guard']:.2f}/{s['mean_fp_guard']:.2f}/"
                  f"{s['mean_fp_naive']:.2f} over={s['over_budget_frac_lag_no_guard']:.2f}->"
                  f"{s['over_budget_frac_guard']:.2f}")
    print("\n=== tau sensitivity (pooled) ===")
    for s in tau_summary:
        print(f"tau={s['tau']:.2f} {s['scenario']:14s} trig={s['trigger_rate']:.2f} "
              f"dF1={s['mean_f1_gain_vs_lag']:+.4f} over={s['over_budget_frac_guard']:.2f}")


if __name__ == "__main__":
    main()