# -*- coding: utf-8 -*-
"""Prepare DAGM 2007 Class1 for the small external threshold-source check.

Split: 575 official Train images -> 425 detector-train + 150 calibration;
575 official Test images -> held-out test. Defect masks are converted to one
bounding box per defective image (Class1 has a single defect per defective image).
"""
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "raw" / "dagm" / "extracted" / "Class1"
OUT = ROOT / "data" / "dagm"


def mask_box(mask_path: Path):
    arr = np.array(Image.open(mask_path).convert("L"))
    ys, xs = np.where(arr > 0)
    if len(xs) == 0:
        return None
    h, w = arr.shape
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    # clip and require non-degenerate box
    x1, x2 = max(0, x1), min(w, x2)
    y1, y2 = max(0, y1), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return None
    return [(x1 + x2) / 2.0 / w, (y1 + y2) / 2.0 / h, (x2 - x1) / w, (y2 - y1) / h]


def prepare_split(items, dst_names, mask_dir: Path):
    boxes = {}
    for img_path, split_name in zip(items, dst_names):
        stem = img_path.stem
        img = Image.open(img_path).convert("RGB")
        img.save(OUT / "images" / split_name / f"{stem}.jpg", quality=95)
        lbl_path = mask_dir / f"{stem}_label.PNG"
        lines = []
        if lbl_path.exists():
            box = mask_box(lbl_path)
            if box is not None:
                lines.append("0 " + " ".join(f"{v:.6f}" for v in box))
        (OUT / "labels" / split_name / f"{stem}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        boxes[stem] = lines
    return boxes


def main():
    for sub in ["images/train", "images/cal", "images/test", "labels/train", "labels/cal", "labels/test"]:
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    train_imgs = sorted((SRC / "Train").glob("*.PNG"))
    test_imgs = sorted((SRC / "Test").glob("*.PNG"))
    rng = random.Random(20261217)
    shuffled = train_imgs[:]
    rng.shuffle(shuffled)
    cal_imgs, det_train_imgs = shuffled[:150], shuffled[150:]
    # keep deterministic sorted order inside each split
    cal_imgs = sorted(cal_imgs)
    det_train_imgs = sorted(det_train_imgs)
    assert len(det_train_imgs) == 425 and len(cal_imgs) == 150 and len(test_imgs) == 575

    boxes = {}
    for items, split_name in [(det_train_imgs, "train"), (cal_imgs, "cal"), (test_imgs, "test")]:
        mask_dir = SRC / ("Train/Label" if split_name in ("train", "cal") else "Test/Label")
        b = prepare_split(items, [split_name] * len(items), mask_dir)
        boxes.update({f"{split_name}/{s}": v for s, v in b.items()})

    def density(prefix):
        keys = [k for k in boxes if k.startswith(prefix + "/")]
        n_def = sum(1 for k in keys if boxes[k])
        n_boxes = sum(len(boxes[k]) for k in keys)
        return {"images": len(keys), "defect_images": n_def,
                "boxes": n_boxes, "density": round(n_boxes / max(len(keys), 1), 4)}

    meta = {
        "source": "DAGM 2007 Class1 (Zenodo record 8086136)",
        "split_note": "official Train 575 -> 425 detector-train + 150 calibration; official Test 575 held out",
        "train": density("train"), "cal": density("cal"), "test": density("test"),
        "train_stems": [p.stem for p in det_train_imgs],
        "cal_stems": [p.stem for p in cal_imgs],
        "test_stems": [p.stem for p in test_imgs],
        "boxes": boxes,
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps({k: meta[k] for k in ["train", "cal", "test"]}, indent=1))


if __name__ == "__main__":
    main()