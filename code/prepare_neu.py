# -*- coding: utf-8 -*-
"""Convert NEU-DET (VOC format) to YOLO format and build splits."""
import json
import random
import shutil
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parent.parent
ZIP = ROOT / "data/raw/neudet.zip"
RAW = ROOT / "data/raw/neu"
OUT = ROOT / "data/neu"
SEED = 20261214

CLASSES = ["crazing", "inclusion", "patches", "pitted_surface",
           "rolled_in_scale", "scratches"]
ALIAS = {
    "crazing": 0,
    "inclusion": 1, "inclusions": 1,
    "patches": 2, "patch": 2, "patched": 2, "pitted": 2,
    "pitted_surface": 3, "pittedsurface": 3, "pitted_surfaces": 3,
    "rolled_in_scale": 4, "rolledinscale": 4, "rolledin_scale": 4,
    "scratches": 5, "scratch": 5,
}


def norm(s: str) -> str:
    return s.strip().lower().replace("-", "_").replace(" ", "_")


def extract():
    if (RAW / "IMAGES").exists() or (RAW / "IMAGES".lower()).exists():
        print("[skip] already extracted")
        return
    RAW.mkdir(parents=True, exist_ok=True)
    keep = ("ANNOTATIONS", "IMAGES", "Validation_Annotations", "Validation_Images")
    with zipfile.ZipFile(ZIP) as z:
        names = [n for n in z.namelist() if n.split("/")[1] in keep and not n.endswith("/")]
        print(f"extracting {len(names)} files ...")
        for n in names:
            tgt = RAW / "/".join(n.split("/")[1:])
            tgt.parent.mkdir(parents=True, exist_ok=True)
            with z.open(n) as src, open(tgt, "wb") as dst:
                shutil.copyfileobj(src, dst)
    print("extracted")


def parse_xml(p: Path):
    try:
        root = ET.parse(p).getroot()
    except ET.ParseError:
        return None, []
    size = root.find("size")
    w = float(size.findtext("width", "200")) if size is not None else 200.0
    h = float(size.findtext("height", "200")) if size is not None else 200.0
    rows = []
    for obj in root.findall("object"):
        nm = norm(obj.findtext("name", ""))
        if nm not in ALIAS:
            continue
        cls = ALIAS[nm]
        bb = obj.find("bndbox")
        x1, y1 = float(bb.findtext("xmin")), float(bb.findtext("ymin"))
        x2, y2 = float(bb.findtext("xmax")), float(bb.findtext("ymax"))
        x1, x2 = max(0.0, min(x1, w)), max(0.0, min(x2, w))
        y1, y2 = max(0.0, min(y1, h)), max(0.0, min(y2, h))
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        rows.append([cls, ((x1 + x2) / 2) / w, ((y1 + y2) / 2) / h,
                     (x2 - x1) / w, (y2 - y1) / h])
    return (w, h), rows


def main():
    extract()
    ann_dirs = [RAW / "ANNOTATIONS", RAW / "Validation_Annotations"]
    img_dirs = [RAW / "IMAGES", RAW / "Validation_Images"]
    img_map = {}
    for d in img_dirs:
        if d.exists():
            for f in d.glob("*.jpg"):
                img_map[f.stem] = f
    print("images found:", len(img_map))

    for sub in ["images/all", "labels/all", "images/stream", "labels/stream",
                "images/cal", "labels/cal", "images/test", "labels/test"]:
        (OUT / sub).mkdir(parents=True, exist_ok=True)

    meta, ok, bad, nobox = {}, 0, 0, 0
    for d in ann_dirs:
        if not d.exists():
            continue
        for x in d.glob("*.xml"):
            stem = x.stem
            if stem not in img_map:
                bad += 1
                continue
            size, rows = parse_xml(x)
            if not rows:
                nobox += 1
                continue
            shutil.copy2(img_map[stem], OUT / "images/all" / f"{stem}.jpg")
            (OUT / "labels/all" / f"{stem}.txt").write_text(
                "\n".join(" ".join([str(int(r[0]))] + [f"{v:.6f}" for v in r[1:5]]) for r in rows) + "\n",
                encoding="utf-8")
            meta[stem] = [{"cls": int(r[0]),
                           "box": [round(r[1] * size[0], 1), round(r[2] * size[1], 1),
                                   round(r[3] * size[0], 1), round(r[4] * size[1], 1)],
                           "area": round(r[3] * size[0] * r[4] * size[1], 1)} for r in rows]
            ok += 1
    print(f"converted={ok} missing_img={bad} empty={nobox} boxes={sum(len(v) for v in meta.values())}")


    by_cls = defaultdict(list)
    for stem, boxes in meta.items():
        c = Counter(b["cls"] for b in boxes).most_common(1)[0][0]
        by_cls[c].append(stem)
    rng = random.Random(SEED)
    cal, test, stream = [], [], []
    for c in sorted(by_cls):
        lst = sorted(by_cls[c])
        rng.shuffle(lst)
        n = len(lst)
        n_cal = max(1, round(n * 0.20))
        n_test = max(1, round(n * 0.21))
        cal += lst[:n_cal]
        test += lst[n_cal:n_cal + n_test]
        stream += lst[n_cal + n_test:]
    print(f"stream={len(stream)} cal={len(cal)} test={len(test)}")

    for sp, stems in [("stream", stream), ("cal", cal), ("test", test)]:
        for s in stems:
            shutil.copy2(OUT / "images/all" / f"{s}.jpg", OUT / f"images/{sp}/{s}.jpg")
            shutil.copy2(OUT / "labels/all" / f"{s}.txt", OUT / f"labels/{sp}/{s}.txt")

    packed = {}
    for sp, stems_ in [("stream", stream), ("cal", cal), ("test", test)]:
        for s in stems_:
            packed[f"{sp}/{s}"] = meta[s]
    (OUT / "meta.json").write_text(json.dumps(packed, ensure_ascii=False), encoding="utf-8")

    (OUT / "split.json").write_text(json.dumps(
        {"stream": stream, "cal": cal, "test": test}, ensure_ascii=False), encoding="utf-8")

    (OUT / "data.yaml").write_text(
        f"path: {str(OUT).replace(chr(92), '/')}\n"
        "train: images/stream\n"
        "val: images/test\n"
        "nc: 6\n"
        f"names: [{', '.join(CLASSES)}]\n", encoding="utf-8")
    cc = Counter(b["cls"] for v in meta.values() for b in v)
    print("per-class boxes:", {CLASSES[k]: cc[k] for k in sorted(cc)})


if __name__ == "__main__":
    main()
