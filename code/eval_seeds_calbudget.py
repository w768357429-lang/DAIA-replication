# -*- coding: utf-8 -*-
"""Calibration-split budget variant of eval_seeds.py.

Identical to eval_seeds.py except that the FP budget is normalised by the
defect density of the calibration split instead of the test split.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
K_BUDGET = 0.16
N_DRAW, AUDIT_NS = 5, [25]
LAG_TS = [0, 7, 14, 21, 28]

CFG = {
    "dp":  {"data": "data/yolo", "preds": "runs/preds",     "sched": "runs/schedule.json",
            "scale": 640.0, "hist_frac": 0.40},
    "neu": {"data": "data/neu",  "preds": "runs/neu_preds", "sched": "runs/neu_schedule.json",
            "scale": 1.0,   "hist_frac": 0.40},
    "neus": {"data": "data/neu", "preds": "runs/neu_s_preds", "sched": "runs/neu_s_schedule.json",
             "scale": 1.0, "hist_frac": 0.40, "split": "data/neu_s/split.json"},
}


def load_gt(lbl_dir, scale):
    gt = {}
    for f in Path(lbl_dir).glob("*.txt"):
        rows = []
        for line in f.read_text(encoding="utf-8").splitlines():
            p = line.split()
            if len(p) < 5:
                continue
            cls = int(p[0]); cx, cy, w, h = [float(v) for v in p[1:5]]
            rows.append([cls, (cx - w / 2) * scale, (cy - h / 2) * scale,
                         (cx + w / 2) * scale, (cy + h / 2) * scale])
        gt[f.stem] = rows
    return gt


def mask_rows(rows, ent, t):
    keep = []
    for i, b in enumerate(rows):
        if ent is None or i >= len(ent):
            keep.append(b)
        elif ent[i][1] and ent[i][2] <= t:
            keep.append(b)
    return keep


def gt_at(gt_full, sched, hist_stems, t):
    return {s: (rows if s in hist_stems else mask_rows(rows, sched.get(s), t))
            for s, rows in gt_full.items()}


def arrays(r):
    return (np.array([x[0] for x in r], dtype=float),
            np.array([x[1] for x in r], dtype=int),
            np.array([x[2] for x in r], dtype=object))


def pick_thr(sc, is_fp, n_img, budget):
    if len(sc) == 0:
        return 1.0
    order = np.argsort(-sc)
    cfp = np.cumsum(is_fp[order])
    ok = np.where(cfp <= budget * n_img)[0]
    return float(sc[order][ok[-1]]) if len(ok) else 1.0


def eval_at(sc, tp, thr, n_img, n_gt):
    m = sc >= thr
    tp_ = int((tp[m] == 1).sum()); fp_ = int((tp[m] == 0).sum())
    recall = tp_ / n_gt if n_gt else 0.0
    prec = tp_ / max(tp_ + fp_, 1)
    return {"f1": round(float(2 * prec * recall / max(prec + recall, 1e-9)), 4),
            "recall": round(float(recall), 4), "precision": round(float(prec), 4),
            "fp_per_img": round(fp_ / n_img, 3), "thr": round(float(thr), 4)}


def q_of(sc, thr):
    return float((sc >= thr).mean()) if len(sc) else 0.0


def thr_at_q(sc, q):
    if len(sc) == 0:
        return 1.0
    if q >= 1.0:
        return float(sc.min())
    return float(np.quantile(sc, 1.0 - q))


def completeness(vis_stream, t, hist_stems):
    """Overall label completeness at time t: the initial historical batch plus the delayed portion that has arrived by t."""
    tot = hit = 0
    for s, ent in vis_stream.items():
        tot += len(ent)
        if s in hist_stems:
            hit += len(ent)
        else:
            hit += sum(1 for e in ent if e[1] and e[2] <= t)
    return round(hit / tot, 3) if tot else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["dp", "neu", "neus"], required=True)
    ap.add_argument("--seeds", nargs="+", default=[""])
    ap.add_argument("--rounds", default="0,2,4")
    ap.add_argument("--modes", default="longtail,uniform")
    ap.add_argument("--arm", default="naive")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    c = CFG[args.dataset]
    code_dir = ROOT / ("code" if args.dataset == "dp" else "code/code_neu")
    sys.path.insert(0, str(code_dir))
    import daia_eval as E

    split_cfg = None
    if c.get("split"):
        split_cfg = json.loads((ROOT / c["split"]).read_text(encoding="utf-8"))

    sched = json.loads((ROOT / c["sched"]).read_text(encoding="utf-8"))
    days, vis_all = sched["days"], sched["visible"]

    gt = {"test": load_gt(ROOT / c["data"] / "labels/test", c["scale"]),
          "cal": load_gt(ROOT / c["data"] / "labels/cal", c["scale"]),
          "stream": load_gt(ROOT / c["data"] / "labels/stream", c["scale"])}

    cal_sorted = sorted(gt["cal"].keys())
    n_hist = max(1, int(round(len(cal_sorted) * c["hist_frac"])))
    hist_cal = set(cal_sorted[:n_hist])
    if split_cfg and split_cfg.get("cal_hist"):
        hist_cal = set(split_cfg["cal_hist"])

    n_img_cal = len(gt["cal"])
    n_gt_cal = sum(len(v) for v in gt["cal"].values())
    density = n_gt_cal / n_img_cal
    budget = K_BUDGET * density

    rows = []
    stream_sorted = sorted(gt["stream"].keys())
    hist_stream = set(stream_sorted[:max(1, int(round(len(stream_sorted) * c["hist_frac"])))])
    if split_cfg and split_cfg.get("stream_hist"):
        hist_stream = set(split_cfg["stream_hist"])
    for mode in args.modes.split(","):
        vis = vis_all[mode]
        for r in [int(x) for x in args.rounds.split(",")]:
            t = days[r]
            phi = completeness(vis["stream"], t, hist_stream)
            for suffix in args.seeds:
                tag = f"{mode}_{args.arm}_r{r}"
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
                sc_bk, tp_bk, _ = arrays(E.mark_tp_fp(bk, gt_bk))
                n_img_bk = len(gt_bk)
                thr_full = pick_thr(sc_bk, (tp_bk == 0).astype(int), n_img_bk, budget)
                q_full = q_of(sc_bk, thr_full)
                rho_tab = {}
                for tt in LAG_TS:
                    _, tp_m, _ = arrays(E.mark_tp_fp(bk, gt_at(gt_bk, vis["stream"], hist_bk, tt)))
                    thr_m = pick_thr(sc_bk, (tp_m == 0).astype(int), n_img_bk, budget)
                    q_m = q_of(sc_bk, thr_m)
                    rho_tab[tt] = (q_full / q_m) if q_m > 0 else 1.0
                rho = rho_tab[t]

                test_sc, test_tp, test_st = arrays(E.mark_tp_fp(preds["test"], gt["test"]))
                all_stems = sorted(set(test_st))

                gt_cal_t = gt_at(gt["cal"], vis["cal"], hist_cal, t)
                cal_sc, cal_tp, _ = arrays(E.mark_tp_fp(preds["cal"], gt_cal_t))
                thr_naive = pick_thr(cal_sc, (cal_tp == 0).astype(int), len(gt_cal_t), budget)
                q_cal = q_of(cal_sc, thr_naive)
                thr_lag = thr_at_q(cal_sc, min(1.0, q_cal * rho))

                cal_sc_o, cal_tp_o, _ = arrays(E.mark_tp_fp(preds["cal"], gt["cal"]))
                thr_oracle = pick_thr(cal_sc_o, (cal_tp_o == 0).astype(int), len(gt["cal"]), budget)

                rng0 = np.random.RandomState(20261214)
                aud0 = set(rng0.choice(all_stems, 50, replace=False).tolist())
                keep0 = ~np.array([s in aud0 for s in test_st])
                hold0 = sorted(set(test_st[keep0]))
                n_img0 = len(hold0)
                n_gt0 = sum(len(gt["test"].get(s, [])) for s in hold0)

                for name, thr in [("naive", thr_naive), ("lag", thr_lag), ("oracle", thr_oracle)]:
                    m = eval_at(test_sc[keep0], test_tp[keep0], thr, n_img0, n_gt0)
                    m.update({"dataset": args.dataset, "mode": mode, "round": r, "t": t,
                              "seed": suffix or "_s0", "strategy": name, "phi": phi,
                              "rho": round(rho, 3), "budget": round(budget, 3)})
                    rows.append(m)
                print(f"{args.dataset} {mode} r{r} seed{suffix or '_s0'}: "
                      f"phi={phi} rho={rho:.3f} "
                      + "  ".join(f"{x['strategy']}={x['f1']:.3f}" for x in rows[-3:]))

    out = ROOT / (args.out or f"runs/seed_eval_{args.dataset}_calbudget.json")
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
