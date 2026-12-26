# -*- coding: utf-8 -*-
"""Recovery ratio: the percentage of the naive-to-oracle gap recovered by lag. The ratio is comparable across dataset difficulty, detector strength and absolute F1 level."""
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SRC = [
    ("DeepPCB", "yolov8n", "runs/seed_eval_dp.json",        ["", "_s1", "_s2"]),
    ("DeepPCB", "yolov8s", "runs/seed_eval_dp_y8s.json",   ["_y8s", "_y8s_s1", "_y8s_s2"]),
    ("NEU-DET", "yolov8n", "runs/seed_eval_neus.json",     ["", "_s1", "_s2"]),
    ("NEU-DET", "yolov8s", "runs/seed_eval_neus_y8s.json", ["_y8s", "_y8s_s1", "_y8s_s2"]),
    ("DeepPCB", "frcnn",   "runs/seed_eval_dp_tv.json",    ["_tv", "_tv_s1", "_tv_s2"]),
    ("NEU-DET", "frcnn",   "runs/seed_eval_neus_tv.json",  ["_tv", "_tv_s1", "_tv_s2"]),
]


def main():
    cells = defaultdict(lambda: defaultdict(dict))   # (ds, det, mode, round) -> seed -> f1 dict
    for ds, det, path, _ in SRC:
        for r in json.loads((ROOT / path).read_text(encoding="utf-8")):
            k = (ds, det, r["mode"], r["round"])
            cells[k][r["seed"]][r["strategy"]] = r["f1"]

    print(f"{'dataset':9s} {'det':8s} {'mode':9s} {'r':>2s} {'phi':>5s} | "
          f"{'naive':>6s} {'lag':>6s} {'oracle':>6s} {'headroom':>8s} {'gain':>6s} {'recovery':>8s}")
    all_ratio = []
    per_cell = {}
    for (ds, det, mode, rd), by in sorted(cells.items()):
        ratios, phis = [], []
        for s, d in by.items():
            if not {"naive", "lag", "oracle"} <= set(d):
                continue
            head = d["oracle"] - d["naive"]
            if head < 0.03:
                continue
            ratios.append((d["lag"] - d["naive"]) / head)
        if not ratios:
            continue
        base = next(iter(by.values()))
        naive = st.mean([d["naive"] for d in by.values() if "naive" in d])
        lag = st.mean([d["lag"] for d in by.values() if "lag" in d])
        orc = st.mean([d["oracle"] for d in by.values() if "oracle" in d])
        phi = st.mean([r["phi"] for r in json.loads((ROOT / dict((x[0] + x[1], x[2]) for x in SRC)[(ds, det)]).read_text(encoding="utf-8"))
                       if r["mode"] == mode and r["round"] == rd]) if False else None
        print(f"{ds:9s} {det:8s} {mode:9s} {rd:2d} {'':5s} | "
              f"{naive:6.3f} {lag:6.3f} {orc:6.3f} {orc-naive:+8.3f} {lag-naive:+6.3f} "
              f"{st.mean(ratios):7.1%}")
        all_ratio += ratios
        per_cell[f"{ds}|{det}|{mode}|r{rd}"] = {"ratio_mean": round(st.mean(ratios), 3),
                                                "ratio_std": round(st.stdev(ratios), 3) if len(ratios) > 1 else 0.0,
                                                "n": len(ratios),
                                                "headroom": round(orc - naive, 3),
                                                "gain": round(lag - naive, 3)}

    by_round = defaultdict(list)
    for key, v in per_cell.items():
        if v["ratio_mean"] == 0 and v["n"] == 0:
            continue
        by_round[key.rsplit("|", 1)[1]].append(v["ratio_mean"])
    for rd, v in sorted(by_round.items()):
        print(f"  {rd}: mean recovery {st.mean(v):.1%}  range {min(v):.1%}–{max(v):.1%}  (n={len(v)} cells)")

    print(f"\ntotal {len(all_ratio)}  (dataset x detector x delay x seed) cells:"
          f"recovery median {st.median(all_ratio):.1%}  mean {st.mean(all_ratio):.1%}  "
          f"range {min(all_ratio):.1%}–{max(all_ratio):.1%}")
    (ROOT / "runs/recovery_ratio.json").write_text(
        json.dumps({"cells": per_cell, "pooled_mean": round(st.mean(all_ratio), 3),
                    "pooled_median": round(st.median(all_ratio), 3),
                    "pooled_min": round(min(all_ratio), 3), "pooled_max": round(max(all_ratio), 3),
                    "n": len(all_ratio)}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
