# -*- coding: utf-8 -*-
"""Audit@25 six-cell table from cached test predictions.

Protocol:
- Exclude a fixed 50-image audit holdout drawn with RandomState(20261214).
- For each training seed (3 seeds per detector) and each delay mode, draw five
  25-image audit sets with RandomState(20261214 + d), fit the naive threshold on
  the 25 audit images under the test-density budget, and evaluate F1 on the
  remaining 425 (DeepPCB) or 303 (NEU-DET) images.
- Report mean and sample SD over 5 draws x 3 seeds x 2 delay modes (n=30).
"""
import argparse
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import daia_eval  # noqa: E402
import eval_seeds as S  # noqa: E402

CFG = {
    "DP": dict(
        data="data/yolo",
        preds="runs/preds",
        scale=640.0,
        suffixes={
            "v8n": ["", "_s1", "_s2"],
            "v8s": ["_y8s", "_y8s_s1", "_y8s_s2"],
            "frcnn": ["_tv", "_tv_s1", "_tv_s2"],
        },
    ),
    "NEU": dict(
        data="data/neu",
        preds="runs/neu_s_preds",
        scale=1.0,
        suffixes={
            "v8n": ["", "_s1", "_s2"],
            "v8s": ["_y8s", "_y8s_s1", "_y8s_s2"],
            "frcnn": ["_tv", "_tv_s1", "_tv_s2"],
        },
    ),
}


def eval_f1(sc, tp, thr, n_img, n_gt):
    m = sc >= thr
    tp_ = int((tp[m] == 1).sum())
    fp_ = int((tp[m] == 0).sum())
    recall = tp_ / n_gt if n_gt else 0.0
    prec = tp_ / max(tp_ + fp_, 1)
    return 2 * prec * recall / max(prec + recall, 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/audit25.json")
    args = ap.parse_args()

    records = []
    meta = {}
    for ds, c in CFG.items():
        gt = {"test": S.load_gt(ROOT / c["data"] / "labels/test", c["scale"])}
        n_gt_all = sum(len(v) for v in gt["test"].values())
        n_img_all = len(gt["test"])
        density = n_gt_all / n_img_all
        budget = 0.16 * density
        meta[ds] = {
            "n_test_images": n_img_all,
            "n_test_gt": n_gt_all,
            "test_density": round(density, 6),
            "budget": round(budget, 6),
        }
        for det, sufs in c["suffixes"].items():
            for mode in ("longtail", "uniform"):
                for suf in sufs:
                    fp = ROOT / c["preds"] / f"{mode}_naive_r0{suf}.json"
                    if not fp.exists():
                        raise FileNotFoundError(fp)
                    preds = json.loads(fp.read_text(encoding="utf-8"))
                    sc, tp, stems = S.arrays(
                        daia_eval.mark_tp_fp(preds["test"], gt["test"])
                    )
                    all_stems = sorted(set(stems))
                    rng0 = np.random.RandomState(20261214)
                    aud0 = set(rng0.choice(all_stems, 50, replace=False).tolist())
                    pool = [s for s in all_stems if s not in aud0]
                    for d in range(5):
                        rng = np.random.RandomState(20261214 + d)
                        aud = set(rng.choice(pool, 25, replace=False).tolist())
                        in_a = np.array([s in aud for s in stems])
                        in_hold0 = np.array([s in aud0 for s in stems])
                        keep = (~in_a) & (~in_hold0)
                        hold = sorted(set(stems[keep]))
                        n_img_h = len(hold)
                        n_gt_h = sum(len(gt["test"].get(s, [])) for s in hold)
                        thr = S.pick_thr(
                            sc[in_a], (tp[in_a] == 0).astype(int), 25, budget
                        )
                        f1 = eval_f1(sc[keep], tp[keep], thr, n_img_h, n_gt_h)
                        records.append(
                            {
                                "dataset": ds,
                                "detector": det,
                                "mode": mode,
                                "seed_suffix": suf or "_s0",
                                "draw": d,
                                "n_pool": len(pool),
                                "n_audit": len(aud),
                                "n_eval_images": n_img_h,
                                "n_eval_gt": n_gt_h,
                                "threshold": round(float(thr), 6),
                                "f1": round(float(f1), 6),
                            }
                        )

    cells = {}
    for ds in ("DP", "NEU"):
        for det in ("v8n", "v8s", "frcnn"):
            vals = [
                r["f1"]
                for r in records
                if r["dataset"] == ds and r["detector"] == det
            ]
            mean = st.mean(vals)
            sd = st.stdev(vals)
            cells[f"{ds}:{det}"] = {
                "n": len(vals),
                "mean": round(mean, 6),
                "sd": round(sd, 6),
                "mean_3dp": f"{mean:.3f}",
                "sd_3dp": f"{sd:.3f}",
                "min": round(min(vals), 6),
                "max": round(max(vals), 6),
            }
    overall = {}
    for ds in ("DP", "NEU"):
        overall[ds] = round(
            st.mean(cells[f"{ds}:{d}"]["mean"] for d in ("v8n", "v8s", "frcnn")), 6
        )

    out = {
        "protocol": (
            "hold0 pool after fixed 50-image audit; 5 draws of 25 audit images "
            "per seed and mode; 3 seeds; 2 delay modes; evaluate on remaining "
            "425 (DP) or 303 (NEU) images; n=30"
        ),
        "dataset_meta": meta,
        "cells": cells,
        "overall_by_dataset": overall,
        "records": records,
    }
    outp = (ROOT / args.out).resolve()
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, v in cells.items():
        print(f"{k}: mean={v['mean']:.6f} sd={v['sd']:.6f} n={v['n']}")
    print("overall:", overall)
    print(f"wrote {outp} ({len(records)} records)")


if __name__ == "__main__":
    main()