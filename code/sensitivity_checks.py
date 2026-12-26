# -*- coding: utf-8 -*-
"""Recompute backlog-size, delay-law, and IoU-threshold sensitivity checks.

Uses the current canonical main protocol: three seeds per detector, cached
predictions, and the fixed 50-image audit holdout.  Writes a summary and
per-setting/per-draw rows to runs/sensitivity_checks.json.
"""
import argparse
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sensitivity_lib as L  # noqa: E402

ROOT = L.ROOT
DATASETS = ("dp", "neus")
DETECTORS = ("v8n", "v8s", "frcnn")
MODES = ("longtail", "uniform")


def _mean_eta(rows):
    vals = [x["eta"] for x in rows if x["eta"] == x["eta"]]
    return st.mean(vals) if vals else float("nan")


def delay_law():
    out = {"by_t": {}, "per_setting": []}
    max_abs_all = 0.0
    for t in (7, 14, 28):
        t_override = None if t == 28 else t
        rows = []
        for ds in DATASETS:
            for det in DETECTORS:
                for mode in MODES:
                    other = "uniform" if mode == "longtail" else "longtail"
                    ms, xs = [], []
                    for seed in L.DET_SEEDS[det]:
                        ms.append(
                            L.run_one(
                                ds, det, mode, seed, 4,
                                rho_mode=mode, t_override=t_override,
                            )
                        )
                        xs.append(
                            L.run_one(
                                ds, det, mode, seed, 4,
                                rho_mode=other, t_override=t_override,
                            )
                        )

                    def sm(rs):
                        nz = st.mean(x["naive"]["f1"] for x in rs)
                        lf = st.mean(x["lag"]["f1"] for x in rs)
                        of = st.mean(x["oracle"]["f1"] for x in rs)
                        g = lf - nz
                        h = of - nz
                        return lf, g, (g / h * 100 if abs(h) > 1e-12 else float("nan"))

                    a, b = sm(ms), sm(xs)
                    row = {
                        "t": t,
                        "dataset": ds,
                        "detector": det,
                        "mode": mode,
                        "n_seeds": len(ms),
                        "matched_lagF1": round(a[0], 6),
                        "mismatch_lagF1": round(b[0], 6),
                        "dF1": round(b[0] - a[0], 6),
                        "matched_gain": round(a[1], 6),
                        "mismatch_gain": round(b[1], 6),
                        "matched_eta_pct": None if a[2] != a[2] else round(a[2], 3),
                        "mismatch_eta_pct": None if b[2] != b[2] else round(b[2], 3),
                    }
                    rows.append(row)
                    out["per_setting"].append(row)

        diffs = [r["dF1"] for r in rows]
        max_abs = max(abs(x) for x in diffs)
        max_abs_all = max(max_abs_all, max_abs)
        out["by_t"][str(t)] = {
            "matched_lagF1_mean": round(st.mean(r["matched_lagF1"] for r in rows), 6),
            "mismatch_lagF1_mean": round(st.mean(r["mismatch_lagF1"] for r in rows), 6),
            "dF1_mean": round(st.mean(diffs), 6),
            "dF1_min": round(min(diffs), 6),
            "dF1_max": round(max(diffs), 6),
            "max_abs_dF1": round(max_abs, 6),
            "n_worse": sum(1 for d in diffs if d < 0),
            "n_settings": len(diffs),
            "matched_eta_mean_pct": round(st.mean(r["matched_eta_pct"] for r in rows), 2),
            "mismatch_eta_mean_pct": round(st.mean(r["mismatch_eta_pct"] for r in rows), 2),
        }
    out["max_abs_dF1_overall"] = round(max_abs_all, 6)
    return out


def _backlog_prep(ds, det, mode, seed, rd):
    P = L.prep(ds)
    c = P["c"]
    sched = P["sched"]
    gt = P["gt"]
    t = sched["days"][rd]
    preds = L.jload(ROOT / c["preds"] / f"{mode}_naive_r{rd}{L.SUFFIX[seed]}.json")
    bk_all = preds["backlog"]
    bk_sorted = sorted(bk_all.keys())
    if P["split_cfg"]:
        main_keys = [s for s in P["split_cfg"]["stream"] if s in bk_all][:200]
        hist_pool = set(P["split_cfg"]["backlog_hist"]) & set(main_keys)
    else:
        main_keys = bk_sorted[:200]
        hist_pool = set(bk_sorted[:P["n_hist"]]) & set(main_keys)
    nonhist_pool = set(main_keys) - hist_pool
    test_sc, test_tp, test_st = L.arrays(L.mark_tp_fp(preds["test"], gt["test"], 0.33))
    keep0 = np.array([s in P["hold0"] for s in test_st])
    n_img0 = len(P["hold0"])
    n_gt0 = sum(len(gt["test"][s]) for s in P["hold0"])
    vis = sched["visible"][mode]
    gt_cal_t = L.gt_at(gt["cal"], vis["cal"], P["hist_cal"], t)
    cal_sc, cal_tp, _ = L.arrays(L.mark_tp_fp(preds["cal"], gt_cal_t, 0.33))
    thr_naive = L.pick_thr(cal_sc, (cal_tp == 0).astype(int), len(gt_cal_t), P["budget"])
    q_cal = L.q_of(cal_sc, thr_naive)
    nf = L.eval_at(test_sc[keep0], test_tp[keep0], thr_naive, n_img0, n_gt0)["f1"]
    cal_sc_o, cal_tp_o, _ = L.arrays(L.mark_tp_fp(preds["cal"], gt["cal"], 0.33))
    thr_o = L.pick_thr(cal_sc_o, (cal_tp_o == 0).astype(int), len(gt["cal"]), P["budget"])
    of = L.eval_at(test_sc[keep0], test_tp[keep0], thr_o, n_img0, n_gt0)["f1"]
    return (
        P, preds, gt, vis, t, main_keys, hist_pool, nonhist_pool,
        test_sc, test_tp, keep0, n_img0, n_gt0, cal_sc, q_cal, nf, of,
    )


def _rho_for_subset(P, gt, preds, vis, sched_t, subset, hist_sub):
    bk = {s: preds["backlog"][s] for s in subset}
    gt_bk = {s: gt["stream"][s] for s in subset}
    a = L.arrays(L.mark_tp_fp(bk, gt_bk, 0.33))
    sc, tpf = a[0], a[1]
    thr_full = L.pick_thr(sc, (tpf == 0).astype(int), len(gt_bk), P["budget"])
    q_full = L.q_of(sc, thr_full)
    gt_m = L.gt_at(gt_bk, vis["stream"], hist_sub, sched_t)
    _, tpm, _ = L.arrays(L.mark_tp_fp(bk, gt_m, 0.33))
    thr_m = L.pick_thr(sc, (tpm == 0).astype(int), len(gt_bk), P["budget"])
    q_m = L.q_of(sc, thr_m)
    return q_full / q_m if q_m > 0 else 1.0


def backlog():
    raw = []
    for rd, label in ((0, "cold"), (4, "near")):
        for ds in DATASETS:
            for det in DETECTORS:
                for mode in MODES:
                    for seed in L.DET_SEEDS[det]:
                        try:
                            (
                                P, preds, gt, vis, t, main_keys, hist_pool,
                                nonhist_pool, test_sc, test_tp, keep0, n_img0,
                                n_gt0, cal_sc, q_cal, nf, of,
                            ) = _backlog_prep(ds, det, mode, seed, rd)
                        except FileNotFoundError:
                            continue
                        sets = {200: [(main_keys, hist_pool)]}
                        frac = len(hist_pool) / max(1, len(main_keys))
                        for n in (25, 50, 100):
                            nlist = []
                            n_h = int(round(frac * n))
                            n_h = min(n_h, len(hist_pool))
                            n_h = max(n_h, n - len(nonhist_pool), 0)
                            for d in range(5):
                                rng = np.random.RandomState(20261216 + 1000 * n + d)
                                hs = list(rng.choice(sorted(hist_pool), n_h, replace=False)) if n_h > 0 else []
                                ns = list(rng.choice(sorted(nonhist_pool), n - n_h, replace=False)) if n - n_h > 0 else []
                                nlist.append((hs + ns, set(hs)))
                            sets[n] = nlist
                        for n in (25, 50, 100, 200):
                            for d, (sub, hs) in enumerate(sets[n]):
                                rho = _rho_for_subset(P, gt, preds, vis, t, sub, hs)
                                thr_l = L.thr_at_q(cal_sc, min(1.0, q_cal * rho))
                                lf = L.eval_at(test_sc[keep0], test_tp[keep0], thr_l, n_img0, n_gt0)["f1"]
                                gain = lf - nf
                                head = of - nf
                                eta = gain / head * 100 if abs(head) > 1e-9 else float("nan")
                                raw.append(
                                    {
                                        "regime": label,
                                        "round": rd,
                                        "dataset": ds,
                                        "detector": det,
                                        "mode": mode,
                                        "seed_suffix": seed,
                                        "n_backlog": n,
                                        "draw": d,
                                        "lagF1": round(lf, 6),
                                        "naiveF1": round(nf, 6),
                                        "oracleF1": round(of, 6),
                                        "gain": round(gain, 6),
                                        "eta_pct": None if eta != eta else round(eta, 3),
                                        "rho": round(rho, 6),
                                    }
                                )

    by_n = {}
    for regime, rd in (("cold", 0), ("near", 4)):
        rows_reg = [r for r in raw if r["regime"] == regime]
        base = {}
        setting_rows = defaultdict(list)
        for r in rows_reg:
            setting_rows[(r["n_backlog"], r["dataset"], r["detector"], r["mode"])].append(r)
        for (n, ds, det, mode), vals in setting_rows.items():
            if n == 200:
                base[(ds, det, mode)] = {
                    "lagF1": st.mean(v["lagF1"] for v in vals),
                    "rho": st.mean(v["rho"] for v in vals),
                }
        for n in (25, 50, 100, 200):
            per_setting = []
            diffs, relrho = [], []
            for ds in DATASETS:
                for det in DETECTORS:
                    for mode in MODES:
                        vals = setting_rows.get((n, ds, det, mode), [])
                        if not vals:
                            continue
                        lf = st.mean(v["lagF1"] for v in vals)
                        g = st.mean(v["gain"] for v in vals)
                        eta_vals = [v["eta_pct"] for v in vals if v["eta_pct"] is not None]
                        eta = st.mean(eta_vals) if eta_vals else None
                        rho1 = st.mean(v["rho"] for v in vals)
                        b = base[(ds, det, mode)]
                        d_f1 = lf - b["lagF1"]
                        rr = abs(rho1 - b["rho"]) / b["rho"] * 100 if b["rho"] else 0.0
                        diffs.append(d_f1)
                        relrho.append(rr)
                        per_setting.append(
                            {
                                "dataset": ds,
                                "detector": det,
                                "mode": mode,
                                "n_rows": len(vals),
                                "lagF1": round(lf, 6),
                                "gain": round(g, 6),
                                "eta_pct": None if eta is None else round(eta, 3),
                                "rho": round(rho1, 6),
                                "dF1_vs_200": round(d_f1, 6),
                                "rel_rho_pct": round(rr, 3),
                            }
                        )
            by_n.setdefault(regime, {})[str(n)] = {
                "setting_mean_lagF1": round(st.mean(x["lagF1"] for x in per_setting), 6),
                "setting_mean_gain": round(st.mean(x["gain"] for x in per_setting), 6),
                "setting_mean_eta_pct": round(
                    st.mean(x["eta_pct"] for x in per_setting if x["eta_pct"] is not None), 2
                ),
                "mean_abs_dF1": round(st.mean(np.abs(diffs)), 6),
                "max_abs_dF1": round(max(np.abs(diffs)), 6),
                "mean_rel_rho_pct": round(st.mean(relrho), 3),
                "max_rel_rho_pct": round(max(relrho), 3),
                "n_settings": len(per_setting),
                "per_setting": per_setting,
            }
    return {"by_regime": by_n, "raw_rows": raw}


def iou_sensitivity(iou_thrs=(0.33, 0.50)):
    out = {"by_regime": {}, "per_setting": []}
    for rd, regime in ((0, "cold"), (4, "near")):
        rows = []
        # compute all thresholds per setting once
        for ds in DATASETS:
            for det in DETECTORS:
                by_thr = {thr: L.agg_setting(ds, det, rd, iou_thr=thr) for thr in iou_thrs}
                for mode in MODES:
                    for thr in iou_thrs:
                        if mode not in by_thr[thr]:
                            continue
                        rec = by_thr[thr][mode]
                        eta_pct = rec["eta"] * 100 if rec["eta"] == rec["eta"] else None
                        row = {
                            "regime": regime,
                            "round": rd,
                            "iou_thr": thr,
                            "dataset": ds,
                            "detector": det,
                            "mode": mode,
                            "naiveF1": round(rec["naive"]["f1"], 6),
                            "lagF1": round(rec["lag"]["f1"], 6),
                            "oracleF1": round(rec["oracle"]["f1"], 6),
                            "gain": round(rec["gain"], 6),
                            "eta_pct": None if eta_pct is None else round(eta_pct, 3),
                            "fp_lag": round(rec["lag"]["fp_per_img"], 6),
                            "fp_oracle": round(rec["oracle"]["fp_per_img"], 6),
                            "headroom": round(rec["oracle"]["f1"] - rec["naive"]["f1"], 6),
                            "nseed": rec["nseed"],
                        }
                        rows.append(row)
                        out["per_setting"].append(row)
        for thr in iou_thrs:
            vals = [r for r in rows if r["iou_thr"] == thr]
            etas = [r["eta_pct"] for r in vals if r["eta_pct"] is not None]
            gains = [r["gain"] for r in vals]
            out["by_regime"].setdefault(regime, {})[str(thr)] = {
                "mean_lagF1": round(st.mean(r["lagF1"] for r in vals), 6),
                "mean_naiveF1": round(st.mean(r["naiveF1"] for r in vals), 6),
                "mean_oracleF1": round(st.mean(r["oracleF1"] for r in vals), 6),
                "mean_gain": round(st.mean(gains), 6),
                "min_gain": round(min(gains), 6),
                "max_gain": round(max(gains), 6),
                "mean_eta_pct": round(st.mean(etas), 2) if etas else None,
                "median_eta_pct": round(st.median(etas), 2) if etas else None,
                "min_eta_pct": round(min(etas), 2) if etas else None,
                "max_eta_pct": round(max(etas), 2) if etas else None,
                "mean_fp_lag": round(st.mean(r["fp_lag"] for r in vals), 6),
                "mean_fp_oracle": round(st.mean(r["fp_oracle"] for r in vals), 6),
                "n_nonpositive_headroom": sum(1 for r in vals if r["headroom"] <= 0),
                "n_settings": len(vals),
            }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/sensitivity_checks.json")
    ap.add_argument("--iou-thrs", default="0.33,0.50")
    args = ap.parse_args()
    iou_thrs = tuple(float(x) for x in args.iou_thrs.split(","))
    out = {
        "config": "canonical",
        "config_label": "three-seed v8s (current canonical main protocol)",
        "det_seeds": {k: list(v) for k, v in L.DET_SEEDS.items()},
        "iou_thrs": list(iou_thrs),
    }
    out["delay_law"] = delay_law()
    print("delay-law:")
    for t, s in out["delay_law"]["by_t"].items():
        print(
            f"  t={t}: dF1 mean={s['dF1_mean']:+.4f} min={s['dF1_min']:+.4f} "
            f"max={s['dF1_max']:+.4f} n_worse={s['n_worse']}/{s['n_settings']}"
        )
    out["backlog"] = backlog()
    print("backlog:")
    for reg in ("cold", "near"):
        for n in ("25", "50", "100", "200"):
            s = out["backlog"]["by_regime"][reg][n]
            print(
                f"  {reg} n={n}: mean|dF1|={s['mean_abs_dF1']:.4f} "
                f"max|dF1|={s['max_abs_dF1']:.4f} rel_rho={s['mean_rel_rho_pct']:.1f}% "
                f"max={s['max_rel_rho_pct']:.1f}%"
            )
    out["iou"] = iou_sensitivity(iou_thrs)
    print("iou:")
    for reg in ("cold", "near"):
        for thr in iou_thrs:
            s = out["iou"]["by_regime"][reg][str(thr)]
            print(
                f"  {reg} thr={thr}: mean_gain={s['mean_gain']:+.4f} "
                f"range=[{s['min_gain']:+.3f},{s['max_gain']:+.3f}] "
                f"eta={s['mean_eta_pct']}% (median {s['median_eta_pct']}) "
                f"fp_lag={s['mean_fp_lag']:.3f} nonpos_head={s['n_nonpositive_headroom']}"
            )
    outp = (ROOT / args.out).resolve()
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {outp}")


if __name__ == "__main__":
    main()