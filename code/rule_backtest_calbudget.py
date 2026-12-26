# -*- coding: utf-8 -*-
"""Zero-retraining validation of the threshold-source decision rule.

For every main-protocol setting (DeepPCB and NEU-DET stratified, three
detectors, three seeds, two delay modes, rounds 0 and 4), split the 200-image
complete historical backlog into disjoint learning and held-out backtest
halves, preserving the historical/post-deployment composition.

The learning half estimates rho(t).  The three candidate thresholds are frozen
before the held-out half is read:

  naive        threshold on the current masked calibration batch
  lag          calibration acceptance rate multiplied by rho(t)
  backlog_only threshold fitted on the complete learning half

On the held-out backlog half, an image bootstrap gives 95% CIs for
F1(lag)-F1(naive), F1(lag)-F1(backlog_only), and F1(backlog_only)-F1(naive).
The decision rule chooses lag only if its lower CI beats both alternatives;
otherwise backlog_only if it beats naive; otherwise naive.

The chosen threshold is then evaluated on the deployment test split (minus the
fixed 50-image audit holdout, as in eval_seeds.py).  No test labels are used in
the choice.  This variant normalises the FP budget by calibration-split defect
density.  Results are written to runs/rule_backtest_calbudget.json and
runs/rule_backtest_calbudget_summary.json.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import eval_seeds as ES  # noqa: E402
import eval_baselines as EB  # noqa: E402

N_BOOT = 1000
N_AUDIT_HOLDOUT = 50
ROUNDS = [0, 4]
DATASETS = ["dp", "neus"]
MODES = ["longtail", "uniform"]


def f1_from_counts(tp, fp, ngt):
    fn = ngt - tp
    denom = 2 * tp + fp + fn
    return float(2 * tp / denom) if denom > 0 else 0.0


def image_counts(preds, gt, stems, thr, mark_tp_fp):
    """Per-image TP, FP, GT counts at one fixed threshold."""
    tp_rows, fp_rows, ngt_rows = [], [], []
    for s in stems:
        # Mark matches once, then count at the frozen threshold.
        marked = mark_tp_fp({s: preds.get(s, [])}, {s: gt.get(s, [])})
        sc, y, _ = ES.arrays(marked)
        m = sc >= thr
        tp_rows.append(int((y[m] == 1).sum()))
        fp_rows.append(int((y[m] == 0).sum()))
        ngt_rows.append(len(gt.get(s, [])))
    return (np.asarray(tp_rows, dtype=float),
            np.asarray(fp_rows, dtype=float),
            np.asarray(ngt_rows, dtype=float))


def bootstrap_gain_ci(counts_a, counts_b, seed):
    """Pairwise image bootstrap for mean F1 difference A - B."""
    tp_a, fp_a, ngt = counts_a
    tp_b, fp_b, _ = counts_b
    n = len(ngt)
    if n == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, n, size=(N_BOOT, n))
    def f1s(tp, fp):
        t = tp[idx].sum(axis=1)
        f = fp[idx].sum(axis=1)
        g = ngt[idx].sum(axis=1)
        den = 2 * t + f + (g - t)
        return np.divide(2 * t, den, out=np.zeros_like(t, dtype=float), where=den > 0)
    diff = f1s(tp_a, fp_a) - f1s(tp_b, fp_b)
    point = f1_from_counts(tp_a.sum(), fp_a.sum(), ngt.sum()) - \
            f1_from_counts(tp_b.sum(), fp_b.sum(), ngt.sum())
    return float(point), float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))


def split_backlog(keys, hist_bk, dataset, mode):
    """Deterministic 50/50 split stratified by historical/post membership."""
    hist = sorted([k for k in keys if k in hist_bk])
    post = sorted([k for k in keys if k not in hist_bk])
    seed = 20261223 + (0 if dataset == "dp" else 100) + (0 if mode == "longtail" else 10)
    rng = np.random.RandomState(seed)
    rng.shuffle(hist)
    rng.shuffle(post)
    train = set(hist[::2] + post[::2])
    test = set(hist[1::2] + post[1::2])
    # Guard against an odd-sized stratum leaving one key unused.
    allk = set(keys)
    train, test = set(sorted(train)), set(sorted(test))
    leftover = allk - train - test
    if leftover:
        train |= leftover if len(train) <= len(test) else set()
        test |= leftover if len(test) < len(train) else set()
    train &= allk
    test = allk - train
    return sorted(train), sorted(test)


def run():
    rows = []
    for dataset in DATASETS:
        spec = EB.GROUPS[dataset]
        c = ES.CFG[dataset]
        code_dir = ROOT / ("code" if dataset == "dp" else "code/code_neu")
        sys.path.insert(0, str(code_dir))
        import daia_eval as E  # local helper; same API for both datasets

        split_cfg = None
        if c.get("split"):
            split_cfg = json.loads((ROOT / c["split"]).read_text(encoding="utf-8"))
        sched = json.loads((ROOT / c["sched"]).read_text(encoding="utf-8"))
        days, vis_all = sched["days"], sched["visible"]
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
        n_img_test = len(gt["cal"])
        n_gt_test = sum(len(v) for v in gt["cal"].values())
        budget = ES.K_BUDGET * (n_gt_test / n_img_test)

        stream_sorted = sorted(gt["stream"].keys())
        hist_stream = set(stream_sorted[:max(1, int(round(len(stream_sorted) * c["hist_frac"])))])
        if split_cfg and split_cfg.get("stream_hist"):
            hist_stream = set(split_cfg["stream_hist"])

        # Same fixed audit holdout as eval_seeds.py / eval_baselines.py.
        test_stems_all = sorted(gt["test"].keys())

        for model, seeds in spec["models"].items():
            for mode in MODES:
                vis = vis_all[mode]
                for rnd in ROUNDS:
                    t = days[rnd]
                    phi = ES.completeness(vis["stream"], t, hist_stream)
                    for suffix in seeds:
                        tag = f"{mode}_naive_r{rnd}"
                        fp = ROOT / c["preds"] / f"{tag}{suffix}.json"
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
                        train_keys, test_keys = split_backlog(bk_keys, hist_bk, dataset, mode)
                        bk_train = {s: bk[s] for s in train_keys}
                        bk_test = {s: bk[s] for s in test_keys}
                        gt_tr_full = {s: gt_bk_full[s] for s in train_keys}
                        gt_te_full = {s: gt_bk_full[s] for s in test_keys}
                        gt_tr_mask = ES.gt_at(gt_tr_full, vis["stream"], hist_bk, t)
                        sc_tr, tp_tr_full, _ = ES.arrays(E.mark_tp_fp(bk_train, gt_tr_full))
                        _, tp_tr_mask, _ = ES.arrays(E.mark_tp_fp(bk_train, gt_tr_mask))
                        n_tr = len(train_keys)
                        thr_backlog = ES.pick_thr(sc_tr, (tp_tr_full == 0).astype(int), n_tr, budget)
                        q_full_tr = ES.q_of(sc_tr, thr_backlog)
                        thr_mask_tr = ES.pick_thr(sc_tr, (tp_tr_mask == 0).astype(int), n_tr, budget)
                        q_mask_tr = ES.q_of(sc_tr, thr_mask_tr)
                        rho_train = (q_full_tr / q_mask_tr) if q_mask_tr > 0 else 1.0

                        # Deployment-side thresholds from the current calibration snapshot.
                        gt_cal_t = ES.gt_at(gt["cal"], vis["cal"], hist_cal, t)
                        cal_sc, cal_tp, _ = ES.arrays(E.mark_tp_fp(preds["cal"], gt_cal_t))
                        thr_naive = ES.pick_thr(cal_sc, (cal_tp == 0).astype(int),
                                                len(gt_cal_t), budget)
                        q_cal = ES.q_of(cal_sc, thr_naive)
                        thr_lag = ES.thr_at_q(cal_sc, min(1.0, q_cal * rho_train))

                        # Complete-history threshold (Tier-1 reference).
                        hist_preds = {s: preds["cal"][s] for s in hist_cal if s in preds["cal"]}
                        hist_gt = {s: gt["cal"][s] for s in hist_preds}
                        h_sc, h_tp, _ = ES.arrays(E.mark_tp_fp(hist_preds, hist_gt))
                        thr_hist = ES.pick_thr(h_sc, (h_tp == 0).astype(int),
                                               max(1, len(hist_preds)), budget)

                        # Backtest on the held-out backlog half (complete labels).
                        counts_naive = image_counts(bk_test, gt_te_full, sorted(test_keys), thr_naive, E.mark_tp_fp)
                        counts_lag = image_counts(bk_test, gt_te_full, sorted(test_keys), thr_lag, E.mark_tp_fp)
                        counts_backlog = image_counts(bk_test, gt_te_full, sorted(test_keys), thr_backlog, E.mark_tp_fp)
                        g_ln, lo_ln, hi_ln = bootstrap_gain_ci(
                            counts_lag, counts_naive, 20261223 + rnd)
                        g_lb, lo_lb, hi_lb = bootstrap_gain_ci(
                            counts_lag, counts_backlog, 20261223 + 10 + rnd)
                        g_bn, lo_bn, hi_bn = bootstrap_gain_ci(
                            counts_backlog, counts_naive, 20261223 + 20 + rnd)

                        if lo_ln > 0 and lo_lb > 0:
                            chosen = "lag"
                        elif lo_bn > 0:
                            chosen = "backlog_only"
                        else:
                            chosen = "naive"
                        chosen_thr = {"lag": thr_lag, "backlog_only": thr_backlog,
                                      "naive": thr_naive}[chosen]

                        # Deployment test evaluation, same holdout as main tables.
                        test_sc, test_tp, test_st = ES.arrays(E.mark_tp_fp(preds["test"], gt["test"]))
                        rng0 = np.random.RandomState(20261214)
                        aud0 = set(rng0.choice(sorted(set(test_st)), N_AUDIT_HOLDOUT,
                                               replace=False).tolist())
                        keep0 = ~np.array([s in aud0 for s in test_st])
                        hold0 = sorted(set(test_st[keep0]))
                        n_img0 = len(hold0)
                        n_gt0 = sum(len(gt["test"].get(s, [])) for s in hold0)
                        eval_policies = {
                            "naive": thr_naive,
                            "lag": thr_lag,
                            "backlog_only": thr_backlog,
                            "complete_history": thr_hist,
                            "selected": chosen_thr,
                        }
                        f1s = {}
                        for name, thr in eval_policies.items():
                            mm = ES.eval_at(test_sc[keep0], test_tp[keep0], thr, n_img0, n_gt0)
                            f1s[name] = mm["f1"]
                            if name == "selected":
                                fp_sel = mm["fp_per_img"]
                        avail = ["naive", "lag", "backlog_only"]
                        best_avail = max(f1s[k] for k in avail)
                        oracle_all = max(f1s[k] for k in eval_policies if k != "selected")
                        regret = best_avail - f1s["selected"]
                        rows.append({
                            "dataset": dataset, "model": model, "seed": suffix or "_s0",
                            "mode": mode, "round": rnd, "t": t, "phi": phi,
                            "n_backlog_train": len(train_keys), "n_backlog_test": len(test_keys),
                            "rho_train": round(rho_train, 4),
                            "budget": round(budget, 4),
                            "backtest_gain_lag_naive": round(g_ln, 4),
                            "backtest_ci_lag_naive": [round(lo_ln, 4), round(hi_ln, 4)],
                            "backtest_gain_lag_backlog": round(g_lb, 4),
                            "backtest_ci_lag_backlog": [round(lo_lb, 4), round(hi_lb, 4)],
                            "backtest_gain_backlog_naive": round(g_bn, 4),
                            "backtest_ci_backlog_naive": [round(lo_bn, 4), round(hi_bn, 4)],
                            "chosen": chosen,
                            "f1": {k: round(v, 4) for k, v in f1s.items()},
                            "best_available": round(best_avail, 4),
                            "oracle_all": round(oracle_all, 4),
                            "regret": round(regret, 4),
                            "chosen_fp_per_img": fp_sel,
                            "chosen_over_budget": bool(fp_sel > budget),
                        })
    return rows


def summarize(rows):
    out = []
    groups = defaultdict(list)
    for r in rows:
        groups[(r["dataset"], r["round"])].append(r)
    for (ds, rnd), rs in sorted(groups.items()):
        cnt = Counter(r["chosen"] for r in rs)
        n = len(rs)
        out.append({
            "dataset": ds, "round": rnd, "n": n,
            "phi_mean": round(float(np.mean([r["phi"] for r in rs])), 4),
            "chosen": {k: cnt.get(k, 0) for k in ["lag", "backlog_only", "naive"]},
            "f1_naive": round(float(np.mean([r["f1"]["naive"] for r in rs])), 4),
            "f1_lag": round(float(np.mean([r["f1"]["lag"] for r in rs])), 4),
            "f1_backlog_only": round(float(np.mean([r["f1"]["backlog_only"] for r in rs])), 4),
            "f1_complete_history": round(float(np.mean([r["f1"]["complete_history"] for r in rs])), 4),
            "f1_selected": round(float(np.mean([r["f1"]["selected"] for r in rs])), 4),
            "f1_oracle_available": round(float(np.mean([r["best_available"] for r in rs])), 4),
            "mean_regret": round(float(np.mean([r["regret"] for r in rs])), 4),
            "max_regret": round(float(np.max([r["regret"] for r in rs])), 4),
            "selected_exact_best": sum(1 for r in rs if r["regret"] <= 1e-9),
            "selected_within_005": sum(1 for r in rs if r["regret"] <= 0.005),
            "selected_over_budget": sum(1 for r in rs if r["chosen_over_budget"]),
            "mean_fp_selected": round(float(np.mean([r["chosen_fp_per_img"] for r in rs])), 3),
        })
    # Also pool by dataset mode/round for appendix-style detail in JSON.
    by_mode = []
    for (ds, mode, rnd), rs in sorted(defaultdict(list, {
            (d, m, round_): [r for r in rows if r["dataset"] == d and r["mode"] == m
                             and r["round"] == round_]
            for d in DATASETS for m in MODES for round_ in ROUNDS}).items()):
        if not rs:
            continue
        by_mode.append({
            "dataset": ds, "mode": mode, "round": rnd, "n": len(rs),
            "chosen": dict(Counter(r["chosen"] for r in rs)),
            "f1_selected": round(float(np.mean([r["f1"]["selected"] for r in rs])), 4),
            "f1_oracle_available": round(float(np.mean([r["best_available"] for r in rs])), 4),
            "mean_regret": round(float(np.mean([r["regret"] for r in rs])), 4),
        })
    return out, by_mode


def main():
    rows = run()
    summary, by_mode = summarize(rows)
    outdir = ROOT / "runs"
    (outdir / "rule_backtest_calbudget.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    (outdir / "rule_backtest_calbudget_summary.json").write_text(
        json.dumps({"pooled": summary, "by_mode": by_mode}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print(f"rows={len(rows)}")
    for s in summary:
        print(f"{s['dataset']} r{s['round']} phi={s['phi_mean']:.3f} "
              f"chosen={s['chosen']} F1 naive={s['f1_naive']:.3f} lag={s['f1_lag']:.3f} "
              f"backlog={s['f1_backlog_only']:.3f} hist={s['f1_complete_history']:.3f} "
              f"selected={s['f1_selected']:.3f} oracle={s['f1_oracle_available']:.3f} "
              f"regret={s['mean_regret']:.3f} over_budget={s['selected_over_budget']}/{s['n']}")


if __name__ == "__main__":
    main()