# -*- coding: utf-8 -*-
"""Recompute calibration-snapshot accounting at cold start (Table tab:snapshot)."""
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
import eval_seeds as S


def ds_cfg(tag):
    table = {
        "dp": ("dp", ["", "_s1", "_s2"], "dp"),
        "dp_y8s": ("dp", ["_y8s", "_y8s_s1", "_y8s_s2"], "dp_y8s"),
        "dp_tv": ("dp", ["_tv", "_tv_s1", "_tv_s2"], "dp_tv"),
        "neus": ("neus", ["", "_s1", "_s2"], "neus"),
        "neus_y8s": ("neus", ["_y8s", "_y8s_s1", "_y8s_s2"], "neus_y8s"),
        "neus_tv": ("neus", ["_tv", "_tv_s1", "_tv_s2"], "neus_tv"),
    }
    ds, suffixes, json_name = table[tag]
    return ds, S.CFG[ds], suffixes, json_name


def run(tag):
    ds, c, suffixes, ds_json = ds_cfg(tag)
    sys.path.insert(0, str(ROOT / ("code" if ds == "dp" else "code/code_neu")))
    import daia_eval as E

    rows_eval = json.loads((ROOT / f"runs/seed_eval_{ds_json}.json").read_text(encoding="utf-8"))
    by = {}
    for r in rows_eval:
        by[(r["mode"], r["round"], r["seed"], r["strategy"])] = r

    sched = json.loads((ROOT / c["sched"]).read_text(encoding="utf-8"))
    vis_all = sched["visible"]
    gt = {"test": S.load_gt(ROOT / c["data"] / "labels/test", c["scale"]),
          "cal": S.load_gt(ROOT / c["data"] / "labels/cal", c["scale"]),
          "stream": S.load_gt(ROOT / c["data"] / "labels/stream", c["scale"])}
    cal_sorted = sorted(gt["cal"])
    split_cfg = json.loads((ROOT / c["split"]).read_text(encoding="utf-8")) if c.get("split") else None
    hist_cal = set(split_cfg["cal_hist"]) if split_cfg and split_cfg.get("cal_hist") else set(cal_sorted[:max(1, int(round(len(cal_sorted) * c["hist_frac"])))])
    n_cal = len(gt["cal"])

    out = []
    for mode in ["longtail", "uniform"]:
        vis = vis_all[mode]
        for suf in suffixes:
            if not (ROOT / c["preds"] / f"{mode}_naive_r0{suf}.json").exists():
                continue
            p = json.loads((ROOT / c["preds"] / f"{mode}_naive_r0{suf}.json").read_text(encoding="utf-8"))
            # cold-start visible labels for protocol-B round 0 (t=0); for NEU-S protocol S same schedule
            gt_cal_vis = S.gt_at(gt["cal"], vis["cal"], hist_cal, 0)
            sc_vis, tp_vis, _ = S.arrays(E.mark_tp_fp(p["cal"], gt_cal_vis))
            sc_full, tp_full, _ = S.arrays(E.mark_tp_fp(p["cal"], gt["cal"]))
            test_sc, test_tp, test_st = S.arrays(E.mark_tp_fp(p["test"], gt["test"]))
            all_stems = sorted(set(test_st))
            rng0 = np.random.RandomState(20261214)
            aud0 = set(rng0.choice(all_stems, 50, replace=False).tolist())
            keep = ~np.array([s in aud0 for s in test_st])
            hold = sorted(set(test_st[keep]))
            n_img = len(hold)
            n_gt = sum(len(gt["test"].get(s, [])) for s in hold)
            t_sc, t_tp = test_sc[keep], test_tp[keep]

            for arm in ["naive", "lag", "oracle"]:
                r = by.get((mode, 0, suf or "_s0", arm))
                if r is None:
                    continue
                thr = r["thr"]
                def fp_rate(sc, tp):
                    above = sc >= thr
                    return float((tp[above] == 0).sum()) / n_cal
                test_m = S.eval_at(t_sc, t_tp, thr, n_img, n_gt)
                out.append({"tag": tag, "mode": mode, "seed": suf or "_s0", "arm": arm,
                            "vis": fp_rate(sc_vis, tp_vis), "full": fp_rate(sc_full, tp_full),
                            "test": test_m["fp_per_img"]})
    return out


if __name__ == "__main__":
    allrows = []
    for tag in ["dp", "dp_tv", "dp_y8s", "neus", "neus_tv", "neus_y8s"]:
        allrows += run(tag)
    (ROOT / "runs/snapshot_accounting.json").write_text(json.dumps(allrows, ensure_ascii=False, indent=1), encoding="utf-8")
    g = defaultdict(lambda: defaultdict(list))
    for r in allrows:
        g[(r["tag"], r["arm"])][(r["mode"], r["seed"])].append(r)
    print(f"{'tag':9s} {'arm':7s} {'vis':>6s} {'full':>6s} {'test':>6s} n")
    for k, by in sorted(g.items()):
        rs = [x for v in by.values() for x in v]
        rs = [v[0] for v in by.values()]
        print(f"{k[0]:9s} {k[1]:7s} {st.mean(r['vis'] for r in rs):6.2f} {st.mean(r['full'] for r in rs):6.2f} {st.mean(r['test'] for r in rs):6.2f} {len(rs)}")