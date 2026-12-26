# -*- coding: utf-8 -*-
"""Convert pixel-coordinate predictions in runs/neu_s_preds/*_tv*.json to normalized coordinates using image dimensions, matching the YOLO caches."""
import json
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
IMG = ROOT / "data/neu/images"
size_cache = {}


def size_of(stem):
    if stem not in size_cache:
        for sub in ("test", "cal", "stream"):
            p = IMG / sub / f"{stem}.jpg"
            if p.exists():
                size_cache[stem] = Image.open(p).size
                break
        else:
            raise FileNotFoundError(stem)
    return size_cache[stem]


for fp in sorted((ROOT / "runs/neu_s_preds").glob("*_tv*.json")):
    d = json.loads(fp.read_text(encoding="utf-8"))
    mx = 0.0
    for split, table in d.items():
        for stem, rows in table.items():
            w, h = size_of(stem)
            for r in rows:
                r[1] /= w; r[3] /= w
                r[2] /= h; r[4] /= h
                mx = max(mx, r[1], r[2], r[3], r[4])
    fp.write_text(json.dumps(d), encoding="utf-8")
    print("normalised", fp.name, "imgs", len(d["test"]), "max_coord", round(mx, 3), "sizes", set(size_cache.values()))
