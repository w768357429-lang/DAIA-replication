# -*- coding: utf-8 -*-
"""Cache per-arm, per-round predictions on disk so daia_v2.py can test calibration strategies offline: test (500 test images with complete labels), cal (the arm's 200-image calibration set with labels visible at time t), and backlog (pre-deployment stream[:320] with complete labels)."""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import daia_eval as E

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs" / "preds"
CONFIGS = [(m, a, r) for m in ["longtail", "uniform"]
           for a in ["upper", "naive", "daia"] for r in [0, 2, 4]]


def dump(d):
    return {k: [[float(x) for x in row] for row in v] for k, v in d.items()}


def main(only=None):
    OUT.mkdir(parents=True, exist_ok=True)
    split = json.loads((ROOT / "data/yolo/split.json").read_text(encoding="utf-8"))
    backlog_stems = split["stream"][:320]

    from ultralytics import YOLO
    for mode, arm, r in CONFIGS:
        tag = f"{mode}_{arm}_r{r}"
        if only and tag not in only:
            continue
        dst = OUT / f"{tag}.json"
        if dst.exists():
            print(f"[skip] {tag}")
            continue
        w = ROOT / f"runs/train/{tag}/weights/best.pt"
        if not w.exists():
            print(f"[miss] {w}")
            continue
        t0 = time.time()
        model = YOLO(str(w))
        ds = ROOT / f"runs/ds/{tag}"
        preds = {
            "test": dump(E.predict(model, ROOT / "data/yolo/images/test", device=0)),
            "cal": dump(E.predict(model, ds / "cal_images", device=0)),
        }
        all_pred = E.predict(model, ROOT / "data/yolo/images/stream", device=0)
        preds["backlog"] = dump({k: v for k, v in all_pred.items() if k in set(backlog_stems)})
        dst.write_text(json.dumps(preds), encoding="utf-8")
        print(f"[ok] {tag} in {time.time()-t0:.0f}s  test={len(preds['test'])} "
              f"cal={len(preds['cal'])} backlog={len(preds['backlog'])}")


if __name__ == "__main__":
    main(sys.argv[1:] or None)
