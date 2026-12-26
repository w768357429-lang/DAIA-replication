# -*- coding: utf-8 -*-
"""Cache-only baseline comparison for label-side threshold calibration.

Runs on the cached prediction JSONs already used by eval_seeds.py.  Adds four
simple alternatives to naive / lag / oracle:

  fixed_p     : correct acceptance rate by the known non-confirmation rate
                p = 0.7 (q_adj = min(1, q_cal / 0.7)), ignoring the snapshot.
  hist_only   : fit the threshold only on the pre-deployment calibration subset
                whose labels are known complete (40% of calibration images);
                no post-deployment label is assumed complete.
  backlog_only: fit the threshold directly on the 200-image complete backlog
                batch scored by the current model (no transfer onto cal).
  clean       : diagnostic oracle-identified complete subset (includes any
                post-deployment image whose true labels happen to be complete).
                Not deployable without knowing the full label set; kept only as
                a diagnostic of the value of complete labels.
  phi_oracle  : scalar completeness correction using the true stream
                completeness phi(t) (q_adj = min(1, q_cal / phi)).
  frozen_rho  : learn rho from the backlog once at t=0 and reuse it at all
                later rounds (tests whether per-snapshot re-learning matters).

No training and no new prediction inference is performed.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import eval_seeds as ES  # noqa: E402

K_BUDGET = ES.K_BUDGET
P_FIXED = 0.7

GROUPS = {
    "dp": {
        "models": {
            "yolov8n": ["", "_s1", "_s2"],
            "yolov8s": ["_y8s", "_y8s_s1", "_y8s_s2"],
            "frcnn": ["_tv", "_tv_s1", "_tv_s2"],
        },
    },
    "neus": {
        "models": {
            "yolov8n": ["", "_s1", "_s2"],
            "yolov8s": ["_y8s", "_y8s_s1", "_y8s_s2"],
            "frcnn": ["_tv", "_tv_s1", "_tv_s2"],
        },
    },
    "neu": {
        "models": {
            "yolov8n": ["", "_s1", "_s2"],
            "yolov8s": ["_y8s"],
            "frcnn": ["_tv", "_tv_s1", "_tv_s2"],
        },
    },
}


def run(dataset, model, seeds):
    c = ES.CFG[dataset]
    code_dir = ROOT / ("code" if dataset == "dp" else "code/code_neu")
    sys.path.insert(0, str(code_dir))
    import daia_eval as E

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

    n_img_test = len(gt["test"])
    n_gt_test = sum(len(v) for v in gt["test"].values())
    density = n_gt_test / n_img_test
    budget = K_BUDGET * density

    stream_sorted = sorted(gt["stream"].keys())
    hist_stream = set(stream_sorted[:max(1, int(round(len(stream_sorted) * c["hist_frac"])))])
    if split_cfg and split_cfg.get("stream_hist"):
        hist_stream = set(split_cfg["stream_hist"])

    rows = []
    for mode in ["longtail", "uniform"]:
        vis = vis_all[mode]
        # Learn rho(t) once per (mode, seed) from the backlog at each round.
        rho_cache = {}
        for r in [0, 4]:
            t = days[r]
            rho_tab = None
            for suffix in seeds:
                tag = f"{mode}_naive_r{r}"
                fp = ROOT / c["preds"] / f"{tag}{suffix}.json"
                if not fp.exists():
                    print(f"[miss] {fp.name}")
                    continue
                preds = json.loads(fp.read_text(encoding="utf-8"))
                bk_all = preds["backlog"]
                bk_sorted = sorted(bk_all.keys())
                if split_cfg:
                    bk_keys = [s for s in split_cfg["stream"] if s in bk_all][:200]
                else:
                    bk_keys = bk_sorted[:200]
                bk = {s: bk_all[s] for s in bk_keys}
                gt_bk = {s: gt["stream"][s] for s in bk}
                hist_bk = set(bk_sorted[:n_hist])
                if split_cfg and split_cfg.get("backlog_hist"):
                    hist_bk = set(split_cfg["backlog_hist"]) & set(bk)
                sc_bk, tp_bk, _ = ES.arrays(E.mark_tp_fp(bk, gt_bk))
                n_img_bk = len(gt_bk)
                thr_full = ES.pick_thr(sc_bk, (tp_bk == 0).astype(int), n_img_bk, budget)
                q_full = ES.q_of(sc_bk, thr_full)
                rho_tab = {}
                for tt in ES.LAG_TS:
                    _, tp_m, _ = ES.arrays(E.mark_tp_fp(bk, ES.gt_at(gt_bk, vis["stream"], hist_bk, tt)))
                    thr_m = ES.pick_thr(sc_bk, (tp_m == 0).astype(int), n_img_bk, budget)
                    q_m = ES.q_of(sc_bk, thr_m)
                    rho_tab[tt] = (q_full / q_m) if q_m > 0 else 1.0
                rho_cache[(r, suffix)] = rho_tab

                phi = ES.completeness(vis["stream"], t, hist_stream)
                rho = rho_tab[t]
                rho0 = rho_cache.get((0, suffix), rho_tab)[0]

                test_sc, test_tp, test_st = ES.arrays(E.mark_tp_fp(preds["test"], gt["test"]))
                all_stems = sorted(set(test_st))

                gt_cal_t = ES.gt_at(gt["cal"], vis["cal"], hist_cal, t)
                cal_sc, cal_tp, _ = ES.arrays(E.mark_tp_fp(preds["cal"], gt_cal_t))
                thr_naive = ES.pick_thr(cal_sc, (cal_tp == 0).astype(int), len(gt_cal_t), budget)
                q_cal = ES.q_of(cal_sc, thr_naive)
                thr_lag = ES.thr_at_q(cal_sc, min(1.0, q_cal * rho))

                # fixed-p correction: p = 0.7 known non-confirmation rate
                thr_fixed_p = ES.thr_at_q(cal_sc, min(1.0, q_cal / P_FIXED))

                # scalar oracle-phi correction (uses true stream completeness)
                thr_phi = ES.thr_at_q(cal_sc, min(1.0, q_cal / max(phi, 1e-6)))

                # frozen-rho correction: rho learned at t=0 and reused
                thr_frozen = ES.thr_at_q(cal_sc, min(1.0, q_cal * rho0))

                # known-complete historical calibration subset (deployable: pre-deployment labels are closed)
                hist_preds = {s: preds["cal"][s] for s in hist_cal if s in preds["cal"]}
                hist_gt = {s: gt["cal"][s] for s in hist_preds}
                h_sc, h_tp, _ = ES.arrays(E.mark_tp_fp(hist_preds, hist_gt))
                thr_hist = ES.pick_thr(h_sc, (h_tp == 0).astype(int),
                                       max(1, len(hist_preds)), budget)

                # complete-subset calibration (diagnostic: uses oracle knowledge of completeness)
                complete_stems = []
                for s in sorted(gt["cal"].keys()):
                    if len(gt_cal_t.get(s, [])) == len(gt["cal"][s]):
                        complete_stems.append(s)
                sub_preds = {s: preds["cal"][s] for s in complete_stems if s in preds["cal"]}
                sub_gt = {s: gt["cal"][s] for s in sub_preds}
                sub_sc, sub_tp, _ = ES.arrays(E.mark_tp_fp(sub_preds, sub_gt))
                thr_clean = ES.pick_thr(sub_sc, (sub_tp == 0).astype(int),
                                        max(1, len(sub_preds)), budget)

                cal_sc_o, cal_tp_o, _ = ES.arrays(E.mark_tp_fp(preds["cal"], gt["cal"]))
                thr_oracle = ES.pick_thr(cal_sc_o, (cal_tp_o == 0).astype(int), len(gt["cal"]), budget)

                # direct calibration on the complete backlog (no correction)
                thr_backlog = ES.pick_thr(sc_bk, (tp_bk == 0).astype(int), n_img_bk, budget)

                rng0 = np.random.RandomState(20261214)
                aud0 = set(rng0.choice(all_stems, 50, replace=False).tolist())
                keep0 = ~np.array([s in aud0 for s in test_st])
                hold0 = sorted(set(test_st[keep0]))
                n_img0 = len(hold0)
                n_gt0 = sum(len(gt["test"].get(s, [])) for s in hold0)

                for name, thr in [
                    ("naive", thr_naive),
                    ("lag", thr_lag),
                    ("oracle", thr_oracle),
                    ("fixed_p", thr_fixed_p),
                    ("hist_only", thr_hist),
                    ("backlog_only", thr_backlog),
                    ("clean", thr_clean),
                    ("phi_oracle", thr_phi),
                    ("frozen_rho", thr_frozen),
                ]:
                    m = ES.eval_at(test_sc[keep0], test_tp[keep0], thr, n_img0, n_gt0)
                    m.update({
                        "dataset": dataset, "model": model, "mode": mode,
                        "round": r, "t": t,
                        "seed": "_s0" if suffix == "" else suffix,
                        "strategy": name,
                        "phi": phi, "rho": round(rho, 3), "rho0": round(rho0, 3),
                        "n_cal_full": len(complete_stems),
                        "n_cal_hist": len(hist_preds),
                        "budget": round(budget, 3),
                    })
                    rows.append(m)
    print(f"done {dataset} {model}: {len(rows)} rows")
    return rows


def summarize(rows):
    agg = defaultdict(list)
    for r in rows:
        key = (r["dataset"], r["model"], r["mode"], r["round"], r["strategy"])
        agg[key].append(r)
    out = []
    for key, rs in sorted(agg.items()):
        ds, model, mode, rnd, strat = key
        out.append({
            "dataset": ds, "model": model, "mode": mode, "round": rnd,
            "strategy": strat, "n": len(rs),
            "f1_mean": round(sum(x["f1"] for x in rs) / len(rs), 4),
            "f1_sd": round(float((sum((x["f1"] - sum(y["f1"] for y in rs) / len(rs)) ** 2 for x in rs) / max(1, len(rs) - 1)) ** 0.5), 4) if len(rs) > 1 else None,
            "phi": rs[0]["phi"], "rho": rs[0]["rho"],
            "n_cal_full": rs[0]["n_cal_full"],
        })
    return out


def main():
    all_rows = []
    for dataset, spec in GROUPS.items():
        for model, seeds in spec["models"].items():
            all_rows.extend(run(dataset, model, seeds))
    out = ROOT / "runs/baseline_heuristics.json"
    out.write_text(json.dumps(all_rows, ensure_ascii=False, indent=1), encoding="utf-8")
    summ = summarize(all_rows)
    (ROOT / "runs/baseline_heuristics_summary.json").write_text(
        json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"-> {out} ({len(all_rows)} rows); summary {len(summ)} rows")


if __name__ == "__main__":
    main()