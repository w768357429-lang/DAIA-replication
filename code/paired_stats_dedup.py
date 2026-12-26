# -*- coding: utf-8 -*-
"""Cold-start pooled statistics after removing the shared Faster R-CNN cell.

At cold start the two Faster R-CNN delay-law cells share one day-0 model and
one calibration snapshot, so the twelve detector-dataset-delay cells contain
ten independent runs.  This script deduplicates exact repeated cold-start
records from runs/paired_stats.json and re-computes the pooled summaries and
tests over the ten independent runs.  The near-completion block is untouched:
its two Faster R-CNN cells are distinct.

Output: runs/paired_stats_dedup.json
"""
import json
from itertools import product
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "runs" / "paired_stats.json"
OUT = ROOT / "runs" / "paired_stats_dedup.json"


def bootstrap_ci(vals, n_boot=10000, seed=20261217):
    vals = np.asarray(vals, dtype=float)
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(vals), size=(n_boot, len(vals)))
    means = vals[idx].mean(axis=1)
    return [round(float(np.percentile(means, 2.5)), 6),
            round(float(np.percentile(means, 97.5)), 6)]


def exact_sign_test(k_pos, n):
    tail = sum(comb(n, k) for k in range(max(k_pos, n - k_pos), n + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def exact_sign_flip(means):
    means = np.asarray(means, dtype=float)
    obs = abs(means.mean())
    n = len(means)
    count = 0
    for signs in product((1, -1), repeat=n):
        if abs(np.mean(means * np.array(signs))) >= obs - 1e-12:
            count += 1
    return count / (2 ** n)


def mc_seed_sign_flip(gains, n_perm=100000, seed=20261217):
    g = np.asarray(gains, dtype=float)
    obs = abs(g.mean())
    rng = np.random.RandomState(seed)
    cnt = 0
    for _ in range(n_perm):
        signs = rng.choice([-1.0, 1.0], size=len(g))
        if abs((g * signs).mean()) >= obs - 1e-12:
            cnt += 1
    return (cnt + 1) / (n_perm + 1)


def main():
    src = json.loads(SRC.read_text(encoding="utf-8"))
    cold = src["cold_start"]["settings"]
    seen = set()
    unique = []
    dropped = []
    for s in cold:
        key = (s["dataset"], s["model"], tuple(round(x, 6) for x in s["gains"]),
               round(s["naive_mean"], 6), round(s["lag_mean"], 6),
               round(s["oracle_mean"], 6))
        if key in seen:
            dropped.append(s["setting"])
            continue
        seen.add(key)
        unique.append(s)

    means = [s["gain_mean"] for s in unique]
    etas = [s["eta_mean"] for s in unique if s["eta_mean"] is not None]
    all_gains = [g for s in unique for g in s["gains"]]
    k_pos = sum(1 for m in means if m > 0)

    out = {
        "description": "Cold-start pooled statistics over independent runs; exact repeated cells from one shared model/snapshot are counted once.",
        "n_cells_reported": len(cold),
        "n_independent_runs": len(unique),
        "dropped_shared_cells": dropped,
        "kept_settings": [s["setting"] for s in unique],
        "mean_gain": round(float(np.mean(means)), 6),
        "sd_across_runs": round(float(np.std(means, ddof=1)), 6),
        "min_gain": round(float(np.min(means)), 6),
        "max_gain": round(float(np.max(means)), 6),
        "bootstrap_ci95_over_runs": bootstrap_ci(means),
        "n_positive_runs": k_pos,
        "sign_test_two_sided_p": round(exact_sign_test(k_pos, len(means)), 8),
        "sign_flip_permutation_two_sided_p": round(exact_sign_flip(means), 8),
        "seed_level_sign_flip_mc_p": round(mc_seed_sign_flip(all_gains), 8),
        "n_seed_level_gains": len(all_gains),
        "mean_eta": round(float(np.mean(etas)), 6),
        "median_eta": round(float(np.median(etas)), 6),
        "eta_min": round(float(np.min(etas)), 6),
        "eta_max": round(float(np.max(etas)), 6),
        "eta_bootstrap_ci95_over_runs": bootstrap_ci(etas),
        "gain_over_seed_sd_min": round(float(min(s["gain_mean"] / s["gain_sd"] for s in unique)), 4),
        "gain_over_seed_sd_max": round(float(max(s["gain_mean"] / s["gain_sd"] for s in unique)), 4),
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()