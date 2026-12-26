# -*- coding: utf-8 -*-
"""Descriptive regime map for the three-tier threshold-source rule.

Uses the 72 cached per-seed setting cells from runs/rule_backtest.json and adds
two score-side coordinates computed from the cached predictions:

  * score-shift: total-variation distance between the calibration and the
    deployment score distributions (50 fixed bins on [0, 1]);
  * headroom: best candidate source on test minus the naive threshold.

The script is descriptive: it counts which source wins in each cell and
summarises the distribution of score-shift, completeness and headroom by
dataset, round and selected source.  No significance test is attached.
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import eval_seeds as ES  # noqa: E402

BINS = np.linspace(0.0, 1.0, 51)


def score_tv(preds_cal, preds_test):
    """TV distance between empirical box-score distributions."""
    cal_scores = np.asarray([r[5] for rows in preds_cal.values() for r in rows], dtype=float)
    test_scores = np.asarray([r[5] for rows in preds_test.values() for r in rows], dtype=float)
    if len(cal_scores) == 0 or len(test_scores) == 0:
        return 0.0
    h_cal, _ = np.histogram(cal_scores, bins=BINS)
    h_test, _ = np.histogram(test_scores, bins=BINS)
    p = h_cal / h_cal.sum()
    q = h_test / h_test.sum()
    return float(0.5 * np.abs(p - q).sum())


def main():
    rows_in = json.loads((ROOT / "runs/rule_backtest.json").read_text(encoding="utf-8"))
    out_rows = []

    for row in rows_in:
        c = ES.CFG[row["dataset"]]
        seed_tag = "" if (row["model"] == "yolov8n" and row["seed"] == "_s0") else row["seed"]
        fp = (ROOT / c["preds"] /
              f"{row['mode']}_naive_r{row['round']}{seed_tag}.json")
        preds = json.loads(fp.read_text(encoding="utf-8"))
        f1 = row["f1"]
        tier2 = {k: f1[k] for k in ["naive", "lag", "backlog_only"]}
        all4 = dict(tier2)
        all4["complete_history"] = f1["complete_history"]
        best_tier2 = max(tier2, key=tier2.get)
        best_all = max(all4, key=all4.get)
        best_tier2_f1 = tier2[best_tier2]
        best_all_f1 = all4[best_all]
        tv = score_tv(preds["cal"], preds["test"])
        regime = f"{row['dataset']}_{'cold' if row['round'] == 0 else 'near'}"
        rec = {
            "dataset": row["dataset"],
            "model": row["model"],
            "seed": row["seed"],
            "mode": row["mode"],
            "round": row["round"],
            "phi": row["phi"],
            "budget": row["budget"],
            "density": round(float(row["budget"] / ES.K_BUDGET), 4),
            "tv_shift": round(tv, 4),
            "naive_f1": f1["naive"],
            "lag_f1": f1["lag"],
            "backlog_f1": f1["backlog_only"],
            "complete_history_f1": f1["complete_history"],
            "selected_f1": f1["selected"],
            "best_source_tier2": best_tier2,
            "best_source_all": best_all,
            "best_tier2_f1": best_tier2_f1,
            "best_all_f1": best_all_f1,
            "selected_source": row["chosen"],
            "headroom_tier2": round(float(best_tier2_f1 - f1["naive"]), 4),
            "headroom_all": round(float(best_all_f1 - f1["naive"]), 4),
            "gain_lag": round(float(f1["lag"] - f1["naive"]), 4),
            "gain_backlog": round(float(f1["backlog_only"] - f1["naive"]), 4),
            "complete_history_minus_best_tier2": round(
                float(f1["complete_history"] - best_tier2_f1), 4),
        }
        out_rows.append(rec)

    def agg(key_fn, keys):
        groups = defaultdict(list)
        for r in out_rows:
            groups[key_fn(r)].append(r)
        out = []
        for k in sorted(groups):
            vals = groups[k]
            rec = {"group": k, "n": len(vals)}
            rec["selected_counts"] = dict(Counter(v["selected_source"] for v in vals))
            rec["best_tier2_counts"] = dict(Counter(v["best_source_tier2"] for v in vals))
            rec["best_all_counts"] = dict(Counter(v["best_source_all"] for v in vals))
            for key in keys:
                arr = [v[key] for v in vals]
                rec[f"{key}_mean"] = round(float(np.mean(arr)), 4)
                rec[f"{key}_min"] = round(float(np.min(arr)), 4)
                rec[f"{key}_max"] = round(float(np.max(arr)), 4)
            out.append(rec)
        return out

    metrics = ["phi", "tv_shift", "headroom_tier2", "headroom_all",
               "gain_lag", "gain_backlog", "complete_history_minus_best_tier2"]
    by_regime = agg(lambda r: f"{r['dataset']}_{'cold' if r['round'] == 0 else 'near'}", metrics)
    by_dataset = agg(lambda r: r["dataset"], metrics)
    by_round = agg(lambda r: str(r["round"]), metrics)

    # Cross-tab: which source wins by dataset/round and by shift/headroom median split.
    tv_med = float(np.median([r["tv_shift"] for r in out_rows]))
    head_med = float(np.median([r["headroom_all"] for r in out_rows]))
    quad = defaultdict(Counter)
    for r in out_rows:
        q = ("high_shift" if r["tv_shift"] >= tv_med else "low_shift") + "_" + \
            ("high_headroom" if r["headroom_all"] >= head_med else "low_headroom")
        quad[q][r["best_source_all"]] += 1
    quadrant_counts = {k: dict(v) for k, v in sorted(quad.items())}

    selected_total = dict(Counter(r["selected_source"] for r in out_rows))
    tier2_best_total = dict(Counter(r["best_source_tier2"] for r in out_rows))
    all_best_total = dict(Counter(r["best_source_all"] for r in out_rows))
    lag_selected = [r for r in out_rows if r["selected_source"] == "lag"]
    backlog_selected = [r for r in out_rows if r["selected_source"] == "backlog_only"]

    summary = {
        "n_cells": len(out_rows),
        "selected_total": selected_total,
        "tier2_oracle_best_total": tier2_best_total,
        "all_source_best_total": all_best_total,
        "tv_shift_median": round(tv_med, 4),
        "headroom_all_median": round(head_med, 4),
        "lag_selected_mean": {
            "tv_shift": round(float(np.mean([r["tv_shift"] for r in lag_selected])), 4),
            "headroom_all": round(float(np.mean([r["headroom_all"] for r in lag_selected])), 4),
            "phi": round(float(np.mean([r["phi"] for r in lag_selected])), 4),
            "n": len(lag_selected),
        },
        "backlog_selected_mean": {
            "tv_shift": round(float(np.mean([r["tv_shift"] for r in backlog_selected])), 4),
            "headroom_all": round(float(np.mean([r["headroom_all"] for r in backlog_selected])), 4),
            "phi": round(float(np.mean([r["phi"] for r in backlog_selected])), 4),
            "n": len(backlog_selected),
        },
        "by_regime": by_regime,
        "by_dataset": by_dataset,
        "by_round": by_round,
        "shift_headroom_quadrants": quadrant_counts,
    }

    out = {"description": __doc__.strip(), "summary": summary, "rows": out_rows}
    (ROOT / "runs/regime_map.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    print("selected:", selected_total)
    print("tier2 best:", tier2_best_total, "| all best:", all_best_total)
    print("tv median", summary["tv_shift_median"], "headroom median", summary["headroom_all_median"])
    for g in by_regime:
        print(g["group"], "n=", g["n"], "selected=", g["selected_counts"],
              "tv=", g["tv_shift_mean"], "head=", g["headroom_all_mean"])
    print("-> runs/regime_map.json")


if __name__ == "__main__":
    main()