# -*- coding: utf-8 -*-
"""Paired complete-history minus lag comparison at cold start.

Reads the frozen per-run records in runs/baseline_heuristics.json (round 0,
protocol B datasets dp and neus) and reports the paired difference on the
18 reported setting-runs, plus a sensitivity restricted to the 15 independent
runs after dropping the duplicated Faster R-CNN delay-law copy.

Output: runs/baseline_paired.json
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "runs" / "baseline_heuristics.json"
OUT = ROOT / "runs" / "baseline_paired.json"

SEED_MAP = {
    "yolov8n": ["_s0", "_s1", "_s2"],
    "yolov8s": ["_y8s", "_y8s_s1", "_y8s_s2"],
    "frcnn": ["_tv", "_tv_s1", "_tv_s2"],
}


def summarise(diffs):
    d = np.asarray(diffs, dtype=float)
    return {
        "n": int(len(d)),
        "mean_diff": round(float(d.mean()), 6),
        "sd_diff": round(float(d.std(ddof=1)), 6),
        "min_diff": round(float(d.min()), 6),
        "max_diff": round(float(d.max()), 6),
        "n_positive": int((d > 0).sum()),
        "n_negative": int((d < 0).sum()),
    }


def main():
    rows = json.loads(SRC.read_text(encoding="utf-8"))
    by = {(r["dataset"], r["model"], r["mode"], r["seed"], r["strategy"]): r
          for r in rows
          if r["round"] == 0 and r["dataset"] in ("dp", "neus")
          and r["strategy"] in ("hist_only", "lag")}

    out = {}
    for ds in ("dp", "neus"):
        all_diffs = []
        dedup_diffs = []
        unique_diffs = []
        seen_pairs = set()
        hist_all, lag_all = [], []
        for model in ("yolov8n", "yolov8s", "frcnn"):
            for mode in ("longtail", "uniform"):
                for seed in SEED_MAP[model]:
                    h = by[(ds, model, mode, seed, "hist_only")]["f1"]
                    l = by[(ds, model, mode, seed, "lag")]["f1"]
                    all_diffs.append(h - l)
                    hist_all.append(h)
                    lag_all.append(l)
                    if model != "frcnn" or mode == "longtail":
                        dedup_diffs.append(h - l)
                    pair_key = (round(h, 8), round(l, 8))
                    if pair_key not in seen_pairs:
                        seen_pairs.add(pair_key)
                        unique_diffs.append(h - l)
        out[ds] = {
            "reported_18_runs": {
                **summarise(all_diffs),
                "mean_hist": round(float(np.mean(hist_all)), 6),
                "mean_lag": round(float(np.mean(lag_all)), 6),
            },
            "independent_15_runs": summarise(dedup_diffs),
            "unique_value_pairs": summarise(unique_diffs),
        }

    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()