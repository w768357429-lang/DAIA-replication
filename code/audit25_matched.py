# -*- coding: utf-8 -*-
"""Matched same-image comparison of Audit@25 against the lag threshold.

Audit@25 fits a threshold on 25 audited images drawn from the 450/328 test
pool (after the fixed 50-image audit holdout) and evaluates on the remaining
425/303 images.  For each draw and seed this script evaluates the lag
threshold from Table 1 on the identical 425/303 images, so the difference is
paired by draw, training seed, detector, dataset and delay distribution.

Outputs runs/audit25_matched.json with per-cell means, paired differences,
paired-difference SD and win counts.
"""
from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import daia_eval
import eval_seeds as S

CFG = {
    "DP": dict(data="data/yolo", preds="runs/preds", scale=640.0,
               suffixes={"v8n": ["", "_s1", "_s2"],
                         "v8s": ["_y8s", "_y8s_s1", "_y8s_s2"],
                         "frcnn": ["_tv", "_tv_s1", "_tv_s2"]}),
    "NEU": dict(data="data/neu", preds="runs/neu_s_preds", scale=1.0,
                suffixes={"v8n": ["", "_s1", "_s2"],
                          "v8s": ["_y8s", "_y8s_s1", "_y8s_s2"],
                          "frcnn": ["_tv", "_tv_s1", "_tv_s2"]}),
}
RES_FILES = {
    "DP": {"v8n": "seed_eval_dp.json", "v8s": "seed_eval_dp_y8s.json",
           "frcnn": "seed_eval_dp_tv.json"},
    "NEU": {"v8n": "seed_eval_neus.json", "v8s": "seed_eval_neus_y8s.json",
            "frcnn": "seed_eval_neus_tv.json"},
}


def f1_at(sc, tp, thr, n_gt):
    m = sc >= thr
    tp_ = int((tp[m] == 1).sum())
    fp_ = int((tp[m] == 0).sum())
    rec = tp_ / n_gt if n_gt else 0.0
    prec = tp_ / max(tp_ + fp_, 1)
    return 2 * prec * rec / max(prec + rec, 1e-9)


def main():
    recs = []
    for ds, c in CFG.items():
        gt_test = S.load_gt(ROOT / c["data"] / "labels/test", c["scale"])
        n_gt_all = sum(len(v) for v in gt_test.values())
        budget = 0.16 * (n_gt_all / len(gt_test))
        for det, sufs in c["suffixes"].items():
            rows = json.loads((ROOT / "runs" / RES_FILES[ds][det]).read_text(encoding="utf-8"))
            for mode in ("longtail", "uniform"):
                for suf in sufs:
                    seed = suf or "_s0"
                    row = next(r for r in rows if r["round"] == 0 and r["mode"] == mode
                               and r["seed"] == seed and r["strategy"] == "lag")
                    lthr = row["thr"]
                    preds = json.loads((ROOT / c["preds"] / f"{mode}_naive_r0{suf}.json").read_text(encoding="utf-8"))
                    sc, tp, stems = S.arrays(daia_eval.mark_tp_fp(preds["test"], gt_test))
                    all_stems = sorted(set(stems))
                    aud0 = set(np.random.RandomState(20261214).choice(all_stems, 50, replace=False).tolist())
                    pool = [s for s in all_stems if s not in aud0]
                    in0 = np.array([s in aud0 for s in stems])
                    # Check that the lag threshold reproduces Table 1 on the full 450/328 holdout.
                    keep0 = ~in0
                    hold0 = sorted(set(stems[keep0]))
                    f1_full = f1_at(sc[keep0], tp[keep0], lthr,
                                    sum(len(gt_test.get(s, [])) for s in hold0))
                    for d in range(5):
                        rng = np.random.RandomState(20261214 + d)
                        aud = set(rng.choice(pool, 25, replace=False).tolist())
                        in_a = np.array([s in aud for s in stems])
                        keep = (~in_a) & (~in0)
                        hold = sorted(set(stems[keep]))
                        n_gt = sum(len(gt_test.get(s, [])) for s in hold)
                        thr = S.pick_thr(sc[in_a], (tp[in_a] == 0).astype(int), 25, budget)
                        fa = f1_at(sc[keep], tp[keep], thr, n_gt)
                        fl = f1_at(sc[keep], tp[keep], lthr, n_gt)
                        recs.append(dict(dataset=ds, detector=det, mode=mode, seed=seed, draw=d,
                                         audit=fa, lag_same=fl, lag_full=f1_full,
                                         row_f1=row["f1"]))

    cells = []
    for ds in ("DP", "NEU"):
        for det in ("v8n", "v8s", "frcnn"):
            sub = [r for r in recs if r["dataset"] == ds and r["detector"] == det]
            diff = [r["audit"] - r["lag_same"] for r in sub]
            by_mode = {}
            for mode in ("longtail", "uniform"):
                sm = [r for r in sub if r["mode"] == mode]
                by_mode[mode] = round(st.mean(r["audit"] - r["lag_same"] for r in sm), 4)
            cells.append(dict(
                dataset=ds, detector=det, n=len(sub),
                audit_mean=round(st.mean(r["audit"] for r in sub), 4),
                audit_sd=round(st.stdev(r["audit"] for r in sub), 4),
                lag_same_mean=round(st.mean(r["lag_same"] for r in sub), 4),
                mean_diff=round(st.mean(diff), 4),
                diff_sd=round(st.stdev(diff), 4),
                audit_wins=sum(x > 0 for x in diff),
                audit_ties=sum(x == 0 for x in diff),
                by_mode_diff=by_mode,
            ))

    out = dict(
        description="Audit@25 versus the Table 1 lag threshold on the identical 425/303 remaining images, paired by draw, training seed, delay distribution and detector; five draws x three seeds x two delay distributions per cell (n=30).",
        budget=dict(k=0.16, dp=round(0.16 * (sum(len(v) for v in S.load_gt(ROOT / 'data/yolo/labels/test', 640.0).values()) / 500), 6), neu=round(0.16 * (sum(len(v) for v in S.load_gt(ROOT / 'data/neu/labels/test', 1.0).values()) / 378), 6)),
        max_abs_lag_full_minus_table1=round(max(abs(r["lag_full"] - r["row_f1"]) for r in recs), 6),
        cells=cells,
    )
    dest = ROOT / "runs/audit25_matched.json"
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()