# -*- coding: utf-8 -*-
"""Stress test: backlog confirmation policy differs from deployment.

Uses cached round-4 predictions for the two main datasets (DeepPCB and
NEU-DET stratified), three detectors, three seeds, two delay modes.  The
deployment calibration snapshot keeps the original schedule; the historical
backlog used to estimate rho(t) gets a shifted confirmation mechanism:

  faster         confirmed delays multiplied by 0.5
  slower         confirmed delays multiplied by 2.0
  higher_confirm every second never-confirmed box is treated as confirmed at
                 the mode's median confirmed delay
  lower_confirm  every third confirmed box is treated as never confirmed

For each snapshot time t in {0, 7, 14, 21, 28}, the script records the change
in rho, threshold, deployment F1 and realised false alarms relative to the
matched schedule.  No model is retrained and no test label enters any fit.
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

DATASETS = ["dp", "neus"]
MODES = ["longtail", "uniform"]
TIMES = [0, 7, 14, 21, 28]
SCENARIOS = ["faster", "slower", "higher_confirm", "lower_confirm"]


def median_confirmed_delay(sched_mode):
    vals = []
    for ent in sched_mode.values():
        for _, confirmed, delay in ent:
            if confirmed:
                vals.append(float(delay))
    return float(np.median(vals)) if vals else 7.0


def shift_schedule(sched_mode, scenario, med_delay):
    out = {}
    never_counter = 0
    conf_counter = 0
    for stem in sorted(sched_mode.keys()):
        rows = []
        for idx, confirmed, delay in sched_mode[stem]:
            if scenario == "faster":
                rows.append([idx, confirmed, float(delay) * 0.5 if confirmed else delay])
            elif scenario == "slower":
                rows.append([idx, confirmed, float(delay) * 2.0 if confirmed else delay])
            elif scenario == "higher_confirm":
                if not confirmed:
                    take = (never_counter % 2 == 0)
                    never_counter += 1
                    rows.append([idx, True, med_delay] if take else [idx, False, delay])
                else:
                    rows.append([idx, confirmed, delay])
            elif scenario == "lower_confirm":
                if confirmed:
                    drop = (conf_counter % 3 == 2)
                    conf_counter += 1
                    rows.append([idx, False, 0.0] if drop else [idx, confirmed, delay])
                else:
                    rows.append([idx, confirmed, delay])
            else:
                raise ValueError(scenario)
        out[stem] = rows
    return out




def run():
    rows = []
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

        # Test holdout identical to main tables
        test_stems_all = sorted(gt["test"].keys())

        for model, seeds in spec["models"].items():
            for mode in MODES:
                vis = vis_all[mode]
                sched_stream = vis["stream"]
                med_delay = median_confirmed_delay(sched_stream)
                shifted_scheds = {
                    sc: shift_schedule(sched_stream, sc, med_delay) for sc in SCENARIOS
                }
                for suffix in seeds:
                    # Round-4 checkpoints provide a stable detector across snapshot times.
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

                    for t in TIMES:
                        phi = ES.completeness(vis["stream"], t, hist_stream)
                        gt_cal_t = ES.gt_at(gt["cal"], vis["cal"], hist_cal, t)
                        cal_sc, cal_tp, _ = ES.arrays(E.mark_tp_fp(preds["cal"], gt_cal_t))
                        thr_naive = ES.pick_thr(cal_sc, (cal_tp == 0).astype(int),
                                                len(gt_cal_t), budget)
                        q_cal = ES.q_of(cal_sc, thr_naive)
                        naive_m = ES.eval_at(test_sc[keep0], test_tp[keep0],
                                             thr_naive, n_img0, n_gt0)

                        # Matched backlog (original schedule)
                        gt_bk_mask = ES.gt_at(gt_bk_full, sched_stream, hist_bk, t)
                        _, tp_mask, _ = ES.arrays(E.mark_tp_fp(bk, gt_bk_mask))
                        thr_mask = ES.pick_thr(sc_bk, (tp_mask == 0).astype(int), n_bk, budget)
                        q_mask = ES.q_of(sc_bk, thr_mask)
                        rho_matched = (q_full / q_mask) if q_mask > 0 else 1.0
                        thr_lag = ES.thr_at_q(cal_sc, min(1.0, q_cal * rho_matched))
                        matched_m = ES.eval_at(test_sc[keep0], test_tp[keep0],
                                               thr_lag, n_img0, n_gt0)

                        for scenario in SCENARIOS:
                            gt_shift = ES.gt_at(gt_bk_full, shifted_scheds[scenario], hist_bk, t)
                            _, tp_shift, _ = ES.arrays(E.mark_tp_fp(bk, gt_shift))
                            thr_mask_s = ES.pick_thr(sc_bk, (tp_shift == 0).astype(int),
                                                    n_bk, budget)
                            q_mask_s = ES.q_of(sc_bk, thr_mask_s)
                            rho_shift = (q_full / q_mask_s) if q_mask_s > 0 else 1.0
                            thr_lag_s = ES.thr_at_q(cal_sc, min(1.0, q_cal * rho_shift))
                            shift_m = ES.eval_at(test_sc[keep0], test_tp[keep0],
                                                 thr_lag_s, n_img0, n_gt0)
                            rows.append({
                                "dataset": dataset, "model": model,
                                "seed": suffix or "_s0", "mode": mode,
                                "t": t, "phi_cal": phi,
                                "scenario": scenario,
                                "rho_matched": round(rho_matched, 4),
                                "rho_shift": round(rho_shift, 4),
                                "rho_ratio": round(rho_shift / rho_matched, 4),
                                "thr_naive": round(thr_naive, 4),
                                "thr_lag_matched": round(thr_lag, 4),
                                "thr_lag_shift": round(thr_lag_s, 4),
                                "f1_naive": naive_m["f1"],
                                "f1_matched": matched_m["f1"],
                                "f1_shift": shift_m["f1"],
                                "delta_f1": round(shift_m["f1"] - matched_m["f1"], 4),
                                "fp_matched": matched_m["fp_per_img"],
                                "fp_shift": shift_m["fp_per_img"],
                                "delta_fp": round(shift_m["fp_per_img"] - matched_m["fp_per_img"], 3),
                                "shift_over_budget": bool(shift_m["fp_per_img"] > budget),
                                "budget": round(budget, 4),
                            })
    return rows


def summarize(rows):
    # Pooled across datasets for compact reporting
    pooled = []
    for t in TIMES:
        for sc in SCENARIOS:
            rs = [r for r in rows if r["t"] == t and r["scenario"] == sc]
            pooled.append({
                "t": t, "scenario": sc, "n": len(rs),
                "phi_mean": round(float(np.mean([r["phi_cal"] for r in rs])), 4),
                "rho_matched_mean": round(float(np.mean([r["rho_matched"] for r in rs])), 4),
                "rho_shift_mean": round(float(np.mean([r["rho_shift"] for r in rs])), 4),
                "rho_ratio_mean": round(float(np.mean([r["rho_ratio"] for r in rs])), 4),
                "f1_matched_mean": round(float(np.mean([r["f1_matched"] for r in rs])), 4),
                "f1_shift_mean": round(float(np.mean([r["f1_shift"] for r in rs])), 4),
                "delta_f1_mean": round(float(np.mean([r["delta_f1"] for r in rs])), 4),
                "delta_f1_min": round(float(np.min([r["delta_f1"] for r in rs])), 4),
                "delta_f1_absmean": round(float(np.mean([abs(r["delta_f1"]) for r in rs])), 4),
                "fp_matched_mean": round(float(np.mean([r["fp_matched"] for r in rs])), 3),
                "fp_shift_mean": round(float(np.mean([r["fp_shift"] for r in rs])), 3),
                "over_budget_frac_matched": round(float(np.mean([r["fp_matched"] > r["budget"] for r in rs])), 3),
                "over_budget_frac_shift": round(float(np.mean([r["shift_over_budget"] for r in rs])), 3),
            })
    by_ds = []
    for ds in DATASETS:
        for t in TIMES:
            for sc in SCENARIOS:
                rs = [r for r in rows if r["dataset"] == ds and r["t"] == t and r["scenario"] == sc]
                if not rs:
                    continue
                by_ds.append({
                    "dataset": ds, "t": t, "scenario": sc, "n": len(rs),
                    "rho_ratio_mean": round(float(np.mean([r["rho_ratio"] for r in rs])), 4),
                    "delta_f1_mean": round(float(np.mean([r["delta_f1"] for r in rs])), 4),
                    "f1_matched_mean": round(float(np.mean([r["f1_matched"] for r in rs])), 4),
                    "f1_shift_mean": round(float(np.mean([r["f1_shift"] for r in rs])), 4),
                    "over_budget_frac_shift": round(float(np.mean([r["shift_over_budget"] for r in rs])), 3),
                })
    return pooled, by_ds


def main():
    rows = run()
    pooled, by_ds = summarize(rows)
    (ROOT / "runs/confirmation_shift.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    (ROOT / "runs/confirmation_shift_summary.json").write_text(
        json.dumps({"pooled": pooled, "by_dataset": by_ds}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print(f"rows={len(rows)}")
    for p in pooled:
        if p["t"] in (0, 14, 28):
            print(f"t={p['t']:2d} {p['scenario']:14s} n={p['n']} "
                  f"rho_ratio={p['rho_ratio_mean']:.3f} "
                  f"dF1={p['delta_f1_mean']:+.4f} "
                  f"F1(m/s)={p['f1_matched_mean']:.3f}/{p['f1_shift_mean']:.3f} "
                  f"over_budget {p['over_budget_frac_matched']:.2f}->{p['over_budget_frac_shift']:.2f}")


if __name__ == "__main__":
    main()