# -*- coding: utf-8 -*-
"""Assemble realised deployment false alarms for auxiliary arms and policies.

Reads only existing cached result files:
  runs/baseline_heuristics.json, runs/rule_backtest_summary.json,
  runs/conformal_baseline_{dp,neus}.json, runs/qtc_stale_{dp,neus}.json
and writes runs/fp_accounting.json used by the appendix-style accounting table.
"""
from __future__ import annotations

import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    return json.loads((ROOT / "runs" / name).read_text(encoding="utf-8"))


def mean(rows, key):
    return round(st.mean(r[key] for r in rows), 3)


def frac_over(rows, budget):
    return f"{sum(r['fp_per_img'] > budget for r in rows)}/{len(rows)}"


def main():
    base = load("baseline_heuristics.json")
    rule = {(r["dataset"], r["round"]): r for r in load("rule_backtest_summary.json")["pooled"]}
    crc = {"DP": load("conformal_baseline_dp.json"), "NEU": load("conformal_baseline_neus.json")}
    qtc = {"DP": load("qtc_stale_dp.json"), "NEU": load("qtc_stale_neus.json")}
    table = []
    for ds, code in (("DP", "dp"), ("NEU", "neus")):
        for rnd, regime in ((0, "cold start"), (4, "near complete")):
            bsub = [r for r in base if r["dataset"] == code and r["round"] == rnd]
            budget = bsub[0]["budget"]
            hist = [r for r in bsub if r["strategy"] == "hist_only"]
            backlog = [r for r in bsub if r["strategy"] == "backlog_only"]
            df = [r for r in crc[ds] if r["round"] == rnd]
            qp = [r for r in qtc[ds] if r["round"] == rnd and r["strategy"] == "qtc_naive"]
            qs = [r for r in qtc[ds] if r["round"] == rnd and r["strategy"] == "qtc_stale"]
            qc = [r for r in qtc[ds] if r["round"] == rnd and r["strategy"] == "qtc_oracle"]
            rs = rule[(code, rnd)]
            table.append(dict(
                dataset=ds, round=rnd, regime=regime, budget=round(budget, 4),
                n_baseline=len(hist), n_rule=rs["n"], n_crc=len(df), n_qtc=len(qp),
                fp_backlog_only=mean(backlog, "fp_per_img"),
                over_backlog_only=frac_over(backlog, budget),
                fp_complete_history=mean(hist, "fp_per_img"),
                over_complete_history=frac_over(hist, budget),
                fp_tier2_selected=round(rs["mean_fp_selected"], 3),
                over_tier2_selected=f"{rs['selected_over_budget']}/{rs['n']}",
                fp_df_crc=mean(df, "fp_per_img"),
                fp_qtc_partial=mean(qp, "fp_per_img"),
                fp_qtc_stale=mean(qs, "fp_per_img"),
                fp_qtc_complete=mean(qc, "fp_per_img"),
            ))
    # Additional full precision/recall values quoted in the text for DF-CRC.
    crc_detail = {}
    for ds in ("DP", "NEU"):
        for rnd in (0, 4):
            rows = [r for r in crc[ds] if r["round"] == rnd]
            crc_detail[f"{ds}_r{rnd}"] = dict(
                n=len(rows), f1=mean(rows, "f1"), fp=mean(rows, "fp_per_img"),
                precision=mean(rows, "precision"), recall=mean(rows, "recall"))
    out = dict(
        description="Realised deployment false alarms per image from cached runs; budget B is from the held-out test density. Over-budget counts are runs whose realised FP/image exceeds B.",
        table=table, df_crc_detail=crc_detail,
    )
    dest = ROOT / "runs/fp_accounting.json"
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()