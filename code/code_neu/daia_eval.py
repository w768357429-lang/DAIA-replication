# -*- coding: utf-8 -*-
"""Operating-point evaluation: F1@FAR, recall@FAR, threshold drift and AP50. Matching follows the DeepPCB official benchmark (same class, IoU >= 0.33); the false-alarm budget is per image: FP / N_images <= B."""
import json
from pathlib import Path

import numpy as np

IOU_THR = 0.33


def load_gt_dir(lbl_dir: Path, img_dir: Path, size: int = 640):
    from PIL import Image
    gt = {}
    for f in Path(lbl_dir).glob("*.txt"):
        rows = []
        for line in f.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            cls = int(parts[0])
            cx, cy, w, h = [float(v) for v in parts[1:5]]
            rows.append([cls, cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
        gt[f.stem] = rows
    return gt


def iou(a, b):
    x1 = max(a[1], b[1]); y1 = max(a[2], b[2])
    x2 = min(a[3], b[3]); y2 = min(a[4], b[4])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    ua = (a[3] - a[1]) * (a[4] - a[2]) + (b[3] - b[1]) * (b[4] - b[2]) - inter
    return inter / ua if ua > 0 else 0.0


def predict(model, img_dir: Path, imgsz: int = 640, conf: float = 0.001, device: int = 0):
    preds = {}
    for r in model.predict(source=str(img_dir), imgsz=imgsz, conf=conf, iou=0.5,
                           device=device, verbose=False, stream=True):
        stem = Path(r.path).stem
        rows = []
        if r.boxes is not None and len(r.boxes) > 0:
            h0, w0 = r.orig_shape
            xyxy = r.boxes.xyxy.cpu().numpy().copy()
            xyxy[:, [0, 2]] /= w0
            xyxy[:, [1, 3]] /= h0
            sc = r.boxes.conf.cpu().numpy()
            cl = r.boxes.cls.cpu().numpy().astype(int)
            for b, s, c in zip(xyxy, sc, cl):
                rows.append([int(c), float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(s)])
        preds[stem] = rows
    return preds


def mark_tp_fp(preds, gt):
    records = []
    for stem, rows in preds.items():
        rows_sorted = sorted(rows, key=lambda r: -r[5])
        g = gt.get(stem, [])
        used = [False] * len(g)
        for r in rows_sorted:
            best, best_iou = -1, 0.0
            for i, gb in enumerate(g):
                if used[i] or gb[0] != r[0]:
                    continue
                v = iou(gb, r)
                if v > best_iou:
                    best, best_iou = i, v
            if best_iou >= IOU_THR:
                used[best] = True
                records.append((r[5], 1, stem))
            else:
                records.append((r[5], 0, stem))
    return records


def curve(records):
    records = sorted(records, key=lambda x: -x[0])
    conf = np.array([r[0] for r in records], dtype=float)
    tp = np.array([r[1] for r in records], dtype=int)
    ctp = np.cumsum(tp)
    cfp = np.cumsum(1 - tp)
    return conf, ctp, cfp


def ap50(conf, ctp, cfp, n_gt):
    if len(conf) == 0 or n_gt == 0:
        return 0.0
    precision = ctp / np.maximum(ctp + cfp, 1)
    recall = ctp / n_gt

    mrec = np.concatenate([[0.0], recall, [1.0]])
    mpre = np.concatenate([[0.0], precision, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.linspace(0, 1, 101)
    return float(np.sum(np.interp(idx, mrec, mpre)) / 101)


def metrics(records, n_img, n_gt, budgets=(1.0, 0.5)):
    out = {"n_gt": n_gt, "n_pred": len(records)}
    if n_gt == 0 or len(records) == 0:
        for b in budgets:
            out[f"f1@far{b}"] = 0.0
        out["ap50"] = 0.0
        return out
    conf, ctp, cfp = curve(records)
    out["ap50"] = round(ap50(conf, ctp, cfp, n_gt), 4)
    for b in budgets:
        allowed = b * n_img
        ok = np.where(cfp <= allowed)[0]
        if len(ok) == 0:
            out[f"f1@far{b}"] = 0.0
            out[f"recall@far{b}"] = 0.0
            out[f"thr@far{b}"] = 1.0
            out[f"fp_per_img@far{b}"] = 0.0
            continue
        i = ok[-1]
        tp_, fp_ = ctp[i], cfp[i]
        rec = tp_ / n_gt
        pre = tp_ / max(tp_ + fp_, 1)
        out[f"f1@far{b}"] = round(float(2 * pre * rec / max(pre + rec, 1e-9)), 4)
        out[f"recall@far{b}"] = round(float(rec), 4)
        out[f"precision@far{b}"] = round(float(pre), 4)
        out[f"thr@far{b}"] = round(float(conf[i]), 4)
        out[f"fp_per_img@far{b}"] = round(float(fp_ / n_img), 3)
    return out


def evaluate_model(model, test_img_dir: Path, test_lbl_dir: Path, imgsz=640, device=0):
    gt = load_gt_dir(test_lbl_dir, test_img_dir, size=imgsz)
    preds = predict(model, test_img_dir, imgsz=imgsz, device=device)
    records = mark_tp_fp(preds, gt)
    n_gt = sum(len(v) for v in gt.values())
    return metrics(records, n_img=len(gt), n_gt=n_gt)


def metrics_at_thr(records, n_img, n_gt, thr):
    tp = sum(1 for r in records if r[1] == 1 and r[0] >= thr)
    fp = sum(1 for r in records if r[1] == 0 and r[0] >= thr)
    rec = tp / n_gt if n_gt else 0.0
    pre = tp / max(tp + fp, 1)
    return {"f1": round(float(2 * pre * rec / max(pre + rec, 1e-9)), 4),
            "recall": round(float(rec), 4), "precision": round(float(pre), 4),
            "fp_per_img": round(float(fp / max(n_img, 1)), 3), "thr": round(float(thr), 4)}


def calibrate_threshold(model, cal_img_dir: Path, cal_lbl_dir: Path, budget: float = 1.0,
                        imgsz: int = 640, device: int = 0, only_stems=None, fallback: float = 0.25,
                        pu: bool = False, hi: float = 0.5):
    """Select the largest threshold satisfying the FP budget using only the arm's available calibration labels, including delay noise."""
    gt = load_gt_dir(cal_lbl_dir, cal_img_dir, size=imgsz)
    preds = predict(model, cal_img_dir, imgsz=imgsz, device=device)
    if only_stems is not None:
        keep = set(only_stems)
        gt = {k: v for k, v in gt.items() if k in keep}
        preds = {k: v for k, v in preds.items() if k in keep}
    if not gt:
        return fallback
    records = mark_tp_fp(preds, gt)
    if not records:
        return fallback

    if pu:
        hi_tp = sum(1 for r in records if r[0] >= hi and r[1] == 1)
        hi_fp = sum(1 for r in records if r[0] >= hi and r[1] == 0)
        c = hi_tp / max(hi_tp + hi_fp, 1)
        c = min(max(c, 0.2), 0.95)
        conf, ctp, cfp = curve(records)
        w = np.array([c if r[1] == 0 else 1.0 for r in sorted(records, key=lambda x: -x[0])])
        weighted_fp = np.cumsum(w * (1 - np.array([r[1] for r in sorted(records, key=lambda x: -x[0])])))
        allowed = budget * len(gt)
        ok = np.where(weighted_fp <= allowed)[0]
        return float(conf[ok[-1]]) if len(ok) else 1.0

    conf, ctp, cfp = curve(records)
    allowed = budget * len(gt)
    ok = np.where(cfp <= allowed)[0]
    if len(ok) == 0:
        return 1.0
    return float(conf[ok[-1]])


def evaluate_at_calibrated(model, test_img_dir: Path, test_lbl_dir: Path, cal_img_dir: Path,
                           cal_lbl_dir: Path, budget: float = 1.0, imgsz: int = 640,
                           device: int = 0, only_stems=None, pu: bool = False):
    thr = calibrate_threshold(model, cal_img_dir, cal_lbl_dir, budget, imgsz, device, only_stems, pu=pu)
    gt = load_gt_dir(test_lbl_dir, test_img_dir, size=imgsz)
    preds = predict(model, test_img_dir, imgsz=imgsz, device=device)
    records = mark_tp_fp(preds, gt)
    n_gt = sum(len(v) for v in gt.values())
    out = metrics_at_thr(records, len(gt), n_gt, thr)
    out["ap50"] = round(ap50(*curve(records), n_gt), 4) if records else 0.0
    return out


if __name__ == "__main__":
    import sys
    from ultralytics import YOLO
    root = Path(__file__).resolve().parents[2]
    weights = sys.argv[1] if len(sys.argv) > 1 else str(root / "yolov8n.pt")
    res = evaluate_model(YOLO(weights), root / "data/neu/images/test", root / "data/neu/labels/test")
    print(json.dumps(res, ensure_ascii=False, indent=2))
