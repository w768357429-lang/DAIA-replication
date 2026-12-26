# -*- coding: utf-8 -*-
"""Convert DeepPCB to YOLO format."""
import argparse
import json
import random
import shutil
from pathlib import Path

import cv2

CLASS_NAMES = ["open", "short", "mousebite", "spur", "copper", "pin_hole"]


def read_pairs(list_path: Path):
    pairs = []
    for line in list_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        pairs.append((parts[0], parts[1]))
    return pairs


def convert_label(lbl_path: Path, w: int, h: int):
    out, meta = [], []
    if not lbl_path.exists():
        return out, meta
    for line in lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        vals = [v for v in line.replace(" ", ",").split(",") if v]
        if len(vals) < 5:
            continue
        x1, y1, x2, y2, t = [float(v) for v in vals[:5]]
        x1, x2 = sorted((max(0.0, x1), min(float(w), x2)))
        y1, y2 = sorted((max(0.0, y1), min(float(h), y2)))
        if x2 - x1 <= 0 or y2 - y1 <= 0:
            continue
        cls = int(t) - 1
        if cls < 0 or cls > 5:
            continue
        cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
        bw, bh = (x2 - x1) / w, (y2 - y1) / h
        out.append(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        meta.append({"cls": cls, "box": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                     "area": round((x2 - x1) * (y2 - y1), 2)})
    return out, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(Path(__file__).resolve().parent.parent / "data" / "raw" / "DeepPCB-master" / "PCBData"))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "data" / "yolo"))
    ap.add_argument("--seed", type=int, default=20261214)
    ap.add_argument("--n_cal", type=int, default=200)
    args = ap.parse_args()

    raw = Path(args.raw)
    out = Path(args.out)
    for split in ["stream", "cal", "test"]:
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    train = read_pairs(raw / "trainval.txt")
    test = read_pairs(raw / "test.txt")
    rng = random.Random(args.seed)
    rng.shuffle(train)
    cal, stream = train[: args.n_cal], train[args.n_cal:]
    print(f"trainval={len(train)}  -> cal={len(cal)} stream={len(stream)}  test={len(test)}")

    meta, split_idx = {}, {"cal": [], "stream": [], "test": []}
    for split, pairs in [("cal", cal), ("stream", stream), ("test", test)]:
        for rel_img, rel_lbl in pairs:
            src_img = raw / rel_img
            if not src_img.exists():

                cand = src_img.with_name(src_img.stem + "_test" + src_img.suffix)
                src_img = cand if cand.exists() else None
            if src_img is None or not src_img.exists():
                continue
            img = cv2.imread(str(src_img), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            h, w = img.shape[:2]
            stem = src_img.stem
            dst_img = out / "images" / split / src_img.name
            shutil.copy2(src_img, dst_img)
            lines, m = convert_label(raw / rel_lbl, w, h)
            (out / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""),
                                                               encoding="utf-8")
            meta[f"{split}/{stem}"] = m
            split_idx[split].append(stem)

    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    (out / "split.json").write_text(json.dumps(split_idx, ensure_ascii=False), encoding="utf-8")
    (out / "data.yaml").write_text(
        "path: " + str(out).replace("\\", "/") + "\n"
        "train: images/stream\nval: images/test\n"
        "nc: 6\nnames: " + json.dumps(CLASS_NAMES) + "\n", encoding="utf-8")

    n_train = sum(len(meta[k]) for k in meta if k.startswith("stream/"))
    n_cal = sum(len(meta[k]) for k in meta if k.startswith("cal/"))
    n_test = sum(len(meta[k]) for k in meta if k.startswith("test/"))
    print(f"boxes: stream={n_train} cal={n_cal} test={n_test}")


if __name__ == "__main__":
    main()
