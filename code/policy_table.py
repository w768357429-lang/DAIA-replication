# -*- coding: utf-8 -*-
"""Build the unified retrospective three-tier policy table from rule_backtest.json.

All policies are scored on the same 72 cached setting-runs (two datasets, three
detectors, three seeds, two delay laws, two rounds). Tier-1 is the
complete-history-first policy, Tier-2 is the held-out backlog selector, Tier-3
is the naive fallback, and Oracle is the best of the four evaluated sources.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
rows = json.loads((ROOT / "runs/rule_backtest.json").read_text(encoding="utf-8"))

OUT = []
for dataset in ["dp", "neus"]:
    for rnd in [0, 4]:
        rs = [r for r in rows if r["dataset"] == dataset and r["round"] == rnd]
        oracle = np.array([r["oracle_all"] for r in rs])
        ch = np.array([r["f1"]["complete_history"] for r in rs])
        sel = np.array([r["f1"]["selected"] for r in rs])
        naive = np.array([r["f1"]["naive"] for r in rs])
        best2 = np.array([r["best_available"] for r in rs])
        reg_ch = oracle - ch
        reg_sel_all = oracle - sel
        reg_sel_t2 = best2 - sel
        reg_naive = oracle - naive
        OUT.append({
            "dataset": dataset,
            "round": rnd,
            "n": len(rs),
            "phi_mean": round(float(np.mean([r["phi"] for r in rs])), 3),
            "tier1_complete_history": round(float(ch.mean()), 4),
            "tier2_selected": round(float(sel.mean()), 4),
            "tier3_naive": round(float(naive.mean()), 4),
            "oracle_best_four": round(float(oracle.mean()), 4),
            "tier2_selected_minus_tier1": round(float(sel.mean() - ch.mean()), 4),
            "tier1_regret_vs_oracle": round(float(reg_ch.mean()), 4),
            "tier1_max_regret": round(float(reg_ch.max()), 4),
            "tier1_within_005": int((reg_ch <= 0.005).sum()),
            "tier2_regret_vs_tier2_oracle": round(float(reg_sel_t2.mean()), 4),
            "tier2_regret_vs_oracle": round(float(reg_sel_all.mean()), 4),
            "tier2_max_regret": round(float(reg_sel_all.max()), 4),
            "tier2_within_005": int((reg_sel_all <= 0.005).sum()),
            "tier3_regret_vs_oracle": round(float(reg_naive.mean()), 4),
            "chosen": {k: sum(1 for r in rs if r["chosen"] == k)
                       for k in ["lag", "backlog_only", "naive"]},
        })

# pooled over all 72
oracle = np.array([r["oracle_all"] for r in rows])
ch = np.array([r["f1"]["complete_history"] for r in rows])
sel = np.array([r["f1"]["selected"] for r in rows])
naive = np.array([r["f1"]["naive"] for r in rows])
best2 = np.array([r["best_available"] for r in rows])
OUT.append({
    "dataset": "all",
    "round": "both",
    "n": len(rows),
    "phi_mean": round(float(np.mean([r["phi"] for r in rows])), 3),
    "tier1_complete_history": round(float(ch.mean()), 4),
    "tier2_selected": round(float(sel.mean()), 4),
    "tier3_naive": round(float(naive.mean()), 4),
    "oracle_best_four": round(float(oracle.mean()), 4),
    "tier2_selected_minus_tier1": round(float(sel.mean() - ch.mean()), 4),
    "tier1_regret_vs_oracle": round(float((oracle - ch).mean()), 4),
    "tier1_max_regret": round(float((oracle - ch).max()), 4),
    "tier1_within_005": int(((oracle - ch) <= 0.005).sum()),
    "tier2_regret_vs_tier2_oracle": round(float((best2 - sel).mean()), 4),
    "tier2_regret_vs_oracle": round(float((oracle - sel).mean()), 4),
    "tier2_max_regret": round(float((oracle - sel).max()), 4),
    "tier2_within_005": int(((oracle - sel) <= 0.005).sum()),
    "tier3_regret_vs_oracle": round(float((oracle - naive).mean()), 4),
    "chosen": {k: sum(1 for r in rows if r["chosen"] == k)
               for k in ["lag", "backlog_only", "naive"]},
})

(ROOT / "runs/policy_table.json").write_text(
    json.dumps(OUT, ensure_ascii=False, indent=2), encoding="utf-8")

for o in OUT:
    print(o)