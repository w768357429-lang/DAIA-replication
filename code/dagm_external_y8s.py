# -*- coding: utf-8 -*-
"""Small external check on DAGM 2007 Class1: threshold sources under simulated cold-start delay.

This is deliberately a reduced protocol: one detector family (YOLOv8s; companion to the YOLOv8n DAGM check), three
training seeds, threshold calibration only (the detector is trained once per
seed on 425 labeled training images; delay is applied to calibration/backlog
labels).  It is not a replacement for the two main protocols.
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import daia_eval as E
import eval_seeds as ES

DAGM = ROOT / "data" / "dagm"
SEEDS = [0, 1, 2]
P_CONFIRM = 0.7
HIST_FRAC = 0.40
K_BUDGET = 0.16
ROUNDS = {"r0": 0.0, "r4": 21.0}


def load_gt(lbl_dir: Path, size=512):
    gt = {}
    for f in sorted(Path(lbl_dir).glob("*.txt")):
        rows = []
        for line in f.read_text(encoding="utf-8").splitlines():
            p = line.split()
            if len(p) < 5:
                continue
            cls = int(p[0]); cx, cy, w, h = [float(v) for v in p[1:5]]
            rows.append([cls, (cx - w / 2) * size, (cy - h / 2) * size,
                         (cx + w / 2) * size, (cy + h / 2) * size])
        gt[f.stem] = rows
    return gt


def mask_gt(gt, vis):
    """vis: stem -> list[bool] of visible boxes."""
    out = {}
    for s, rows in gt.items():
        flags = vis.get(s, [])
        out[s] = [r for r, f in zip(rows, flags) if f]
    return out


def eval_preds(model, img_dir: Path, imgsz=512):
    preds = {}
    for r in model.predict(source=str(img_dir), imgsz=imgsz, conf=0.001, iou=0.5,
                           device=0, verbose=False, stream=True):
        stem = Path(r.path).stem
        rows = []
        if r.boxes is not None and len(r.boxes) > 0:
            xyxy = r.boxes.xyxy.cpu().numpy()
            sc = r.boxes.conf.cpu().numpy()
            cl = r.boxes.cls.cpu().numpy().astype(int)
            for b, s, c in zip(xyxy, sc, cl):
                rows.append([int(c), float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(s)])
        preds[stem] = rows
    return preds


def simulate_vis(gt_split, hist_stems, t, mode, rng):
    vis = {}
    for s, rows in gt_split.items():
        if s in hist_stems:
            vis[s] = [True] * len(rows)
            continue
        flags = []
        for row in rows:
            x1, y1, x2, y2 = row[1:5]
            area = max(1.0, (x2 - x1) * (y2 - y1))
            if mode == "uniform":
                delay = rng.uniform(0.0, 14.0)
            else:
                med = 8.0 * (1.0 + 0.5 * (1.0 - min(area / 800.0, 1.0)))
                delay = rng.lognormvariate(float(np.log(med)), 0.45)
            flags.append((rng.random() < P_CONFIRM) and (delay <= t))
        vis[s] = flags
    return vis


def fit_thr(preds, gt_vis, n_img, budget):
    sc, tp, _ = ES.arrays(E.mark_tp_fp(preds, gt_vis))
    thr = ES.pick_thr(sc, (tp == 0).astype(int), n_img, budget)
    return thr, sc, tp


def eval_test(preds_test, gt_test, thr):
    sc, tp, _ = ES.arrays(E.mark_tp_fp(preds_test, gt_test))
    n_gt = sum(len(v) for v in gt_test.values())
    return ES.eval_at(sc, tp, thr, len(gt_test), n_gt)


def run_seed(seed, meta, budget):
    from ultralytics import YOLO
    yaml_path = DAGM / "data.yaml"
    yaml_path.write_text(
        f"path: {str(DAGM).replace(chr(92), '/')}\ntrain: images/train\n"
        f"val: images/test\nnc: 1\nnames: [defect]\n", encoding="utf-8")
    model = YOLO(str(ROOT / "yolov8s.pt"))
    train_dir = ROOT / "runs" / "dagm_train_y8s"
    model.train(data=str(yaml_path), epochs=30, imgsz=512, batch=16, device=0, workers=2,
                seed=seed, deterministic=True, project=str(train_dir), name=f"y8s_s{seed}",
                exist_ok=True, plots=False, val=False, verbose=False)
    # evaluate on calibration, test, and a 200-image backlog from the detector-training split
    preds_cal = eval_preds(model, DAGM / "images" / "cal")
    preds_test = eval_preds(model, DAGM / "images" / "test")
    train_stems = sorted(meta["train_stems"])[:200]
    preds_bk_all = eval_preds(model, DAGM / "images" / "train")
    preds_bk = {s: preds_bk_all[s] for s in train_stems if s in preds_bk_all}

    gt_cal = load_gt(DAGM / "labels" / "cal")
    gt_test = load_gt(DAGM / "labels" / "test")
    gt_train = load_gt(DAGM / "labels" / "train")
    gt_bk = {s: gt_train[s] for s in train_stems if s in gt_train}

    cal_stems = sorted(gt_cal)
    hist_cal = set(cal_stems[: int(round(len(cal_stems) * HIST_FRAC))])
    hist_bk = set(sorted(gt_bk.keys())[: int(round(len(gt_bk) * HIST_FRAC))])

    rows = []
    for mode in ["longtail", "uniform"]:
        for rname, t in ROUNDS.items():
            rng = random.Random(seed * 1009 + (0 if mode == "longtail" else 17) +
                                (0 if rname == "r0" else 29))
            vis_cal = simulate_vis(gt_cal, hist_cal, t, mode, rng)
            vis_bk = simulate_vis(gt_bk, hist_bk, t, mode, rng)
            gt_cal_t = mask_gt(gt_cal, vis_cal)
            gt_bk_t = mask_gt(gt_bk, vis_bk)

            thr_naive, cal_sc, _ = fit_thr(preds_cal, gt_cal_t, len(gt_cal), budget)
            thr_oracle, _, _ = fit_thr(preds_cal, gt_cal, len(gt_cal), budget)

            # lag: rho from paired backlog snapshots
            sc_bk, tp_bk, _ = ES.arrays(E.mark_tp_fp(preds_bk, gt_bk))
            thr_bk_full = ES.pick_thr(sc_bk, (tp_bk == 0).astype(int), len(gt_bk), budget)
            q_full = ES.q_of(sc_bk, thr_bk_full)
            sc_bk_m, tp_bk_m, _ = ES.arrays(E.mark_tp_fp(preds_bk, gt_bk_t))
            thr_bk_mask = ES.pick_thr(sc_bk_m, (tp_bk_m == 0).astype(int), len(gt_bk), budget)
            q_mask = ES.q_of(sc_bk_m, thr_bk_mask)
            rho = q_full / q_mask if q_mask > 0 else 1.0
            q_cal = ES.q_of(cal_sc, thr_naive)
            thr_lag = ES.thr_at_q(cal_sc, min(1.0, q_cal * rho))

            # complete-history baseline: 40% historical calibration subset, always complete
            hist_preds = {s: preds_cal[s] for s in hist_cal if s in preds_cal}
            hist_gt = {s: gt_cal[s] for s in hist_cal if s in gt_cal}
            thr_hist, _, _ = fit_thr(hist_preds, hist_gt, max(1, len(hist_preds)), budget)

            # backlog-only baseline: 200-image complete backlog
            thr_bk_only = thr_bk_full

            n_def = sum(len(v) for v in gt_cal_t.values())
            n_tot = sum(len(v) for v in gt_cal.values())
            phi_cal = n_def / max(n_tot, 1)
            rec = {"seed": seed, "mode": mode, "round": rname, "t": t,
                   "phi_cal": round(phi_cal, 3), "rho": round(rho, 3),
                   "budget": round(budget, 4),
                   "n_cal_hist": len(hist_cal), "n_bk": len(gt_bk)}
            for arm, thr in [("naive", thr_naive), ("lag", thr_lag), ("oracle", thr_oracle),
                             ("hist_only", thr_hist), ("backlog_only", thr_bk_only)]:
                m = eval_test(preds_test, gt_test, thr)
                m.update({"arm": arm})
                rec[arm] = m
            rows.append(rec)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2")
    args = ap.parse_args()
    meta = json.loads((DAGM / "meta.json").read_text(encoding="utf-8"))
    budget = K_BUDGET * meta["test"]["density"]
    all_rows = []
    out = ROOT / "runs" / "dagm_external_y8s.jsonl"
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                all_rows.append(json.loads(line))
    done_seeds = {r["seed"] for r in all_rows}
    for sd in [int(x) for x in args.seeds.split(",")]:
        if sd in done_seeds:
            print(f"seed {sd} already present, skipping", flush=True)
            continue
        rows = run_seed(sd, meta, budget)
        all_rows.extend(rows)
        with out.open("a", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"seed {sd} done", flush=True)
    # aggregate
    agg = {}
    for mode in ["longtail", "uniform"]:
        for rname in ROUNDS:
            agg.setdefault(mode, {}).setdefault(rname, {})
            for arm in ["naive", "lag", "oracle", "hist_only", "backlog_only"]:
                vals = [r[arm]["f1"] for r in all_rows if r["mode"] == mode and r["round"] == rname]
                fps = [r[arm]["fp_per_img"] for r in all_rows if r["mode"] == mode and r["round"] == rname]
                agg[mode][rname][arm] = {"f1_mean": round(float(np.mean(vals)), 4),
                                         "f1_sd": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4),
                                         "fp_mean": round(float(np.mean(fps)), 3)}
    summary = {"budget": round(budget, 4), "test_density": meta["test"]["density"],
               "seeds": sorted(done_seeds | {int(x) for x in args.seeds.split(",")}), "agg": agg}
    (ROOT / "runs" / "dagm_external_y8s_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
