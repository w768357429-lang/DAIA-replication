# -*- coding: utf-8 -*-
"""Third detector (non-YOLO): torchvision Faster R-CNN with MobileNetV3-FPN."""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

ROOT = Path(__file__).resolve().parent.parent
N_CLASSES = 6
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CFG = {
    "dp": dict(data=ROOT / "data/yolo", arms=ROOT / "runs/ds",
               preds=ROOT / "runs/preds", w=ROOT / "runs/tv",
               lr={0: 0.005, 4: 0.005}),
    "neu": dict(data=ROOT / "data/neu", arms=ROOT / "runs/neu_ds",
                preds=ROOT / "runs/neu_preds", w=ROOT / "runs/tv_neu",
                lr={0: 0.002, 4: 0.002}),
    "neus": dict(data=ROOT / "data/neu", arms=ROOT / "runs/neu_s_ds",
                 preds=ROOT / "runs/neu_s_preds", w=ROOT / "runs/tv_neus",
                 lr={0: 0.002, 4: 0.002}),
}


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class PcbDet(Dataset):
    def __init__(self, img_dir: Path, lbl_dir: Path):
        self.img_dir, self.lbl_dir = Path(img_dir), Path(lbl_dir)
        self.stems = sorted(p.stem for p in self.img_dir.glob("*.jpg"))

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, i):
        stem = self.stems[i]
        img = Image.open(self.img_dir / f"{stem}.jpg").convert("RGB")
        w, h = img.size
        boxes, labels = [], []
        lp = self.lbl_dir / f"{stem}.txt"
        if lp.exists():
            for line in lp.read_text(encoding="utf-8").splitlines():
                p = line.split()
                if len(p) < 5:
                    continue
                cls = int(p[0]); cx, cy, bw, bh = [float(v) for v in p[1:5]]
                x1 = (cx - bw / 2) * w; y1 = (cy - bh / 2) * h
                x2 = (cx + bw / 2) * w; y2 = (cy + bh / 2) * h
                if x2 - x1 < 1 or y2 - y1 < 1:
                    continue
                boxes.append([x1, y1, x2, y2]); labels.append(cls + 1)
        no_obj = not boxes
        if no_obj:
            boxes = [[0.0, 0.0, 1.0, 1.0]]; labels = [0]
        t = {
            "image": torchvision.transforms.functional.pil_to_tensor(img).float() / 255.0,
            "boxes": torch.tensor(boxes, dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.int64),
        }
        if no_obj:
            t["_no_obj"] = torch.tensor([1])
        return t, stem


def collate(batch):
    imgs, boxes, labels, noobj = [], [], [], []
    for t, _ in batch:
        imgs.append(t["image"]); boxes.append(t["boxes"]); labels.append(t["labels"])
        noobj.append(bool(t.get("_no_obj")))
    return imgs, boxes, labels, noobj


def build_model(n_cls=N_CLASSES):
    m = torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn(
        weights="DEFAULT", weights_backbone="DEFAULT")
    m.transform.min_size = (640,)
    m.transform.max_size = 640
    in_f = m.roi_heads.box_predictor.cls_score.in_features
    m.roi_heads.box_predictor = FastRCNNPredictor(in_f, n_cls + 1)
    return m.to(DEVICE)


def train_one(img_dir, lbl_dir, epochs, lr, seed, wpath):
    set_seed(seed)
    ds = PcbDet(img_dir, lbl_dir)
    dl = DataLoader(ds, batch_size=4, shuffle=True, collate_fn=collate,
                    num_workers=2, drop_last=True)
    model = build_model()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, epochs // 3), gamma=0.3)
    print(f"[train] {img_dir.parent.name} n={len(ds)} lr={lr} seed={seed}", flush=True)
    for ep in range(1, epochs + 1):
        model.train(); t0 = time.time(); tot = 0.0; n = 0
        for imgs, boxes, labels, noobj in dl:
            tgts = [{"boxes": b.to(DEVICE), "labels": l.to(DEVICE)}
                    for b, l in zip(boxes, labels)]
            imgs = [i.to(DEVICE) for i in imgs]
            loss = sum(v for v in model(imgs, tgts).values())
            if not torch.isfinite(loss):
                opt.zero_grad(); continue
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.grad is not None], 5.0)
            opt.step()
            tot += float(loss); n += 1
        sched.step()
        print(f"  epoch {ep}/{epochs} loss={tot/max(n,1):.4f} {time.time()-t0:.0f}s", flush=True)
        torch.save(model.state_dict(), wpath)
    return wpath


@torch.no_grad()
def predict(model, stems, img_dir, norm=False, score_thresh=0.001, per_img=300):
    model.eval()
    res = {}
    for i in range(0, len(stems), 8):
        chunk = stems[i:i + 8]
        imgs, sizes = [], []
        for s in chunk:
            im = Image.open(Path(img_dir) / f"{s}.jpg").convert("RGB")
            sizes.append(im.size)
            imgs.append(torchvision.transforms.functional.pil_to_tensor(im).float().to(DEVICE) / 255.0)
        outs = model(imgs)
        for s, o, (w, h) in zip(chunk, outs, sizes):
            b = o["boxes"].cpu().numpy(); sc = o["scores"].cpu().numpy()
            lb = o["labels"].cpu().numpy()
            keep = sc >= score_thresh
            b, sc, lb = b[keep], sc[keep], lb[keep]
            if len(sc) > per_img:
                idx = np.argsort(-sc)[:per_img]; b, sc, lb = b[idx], sc[idx], lb[idx]
            rows = []
            for (x1, y1, x2, y2), p, c in zip(b, sc, lb):
                if norm:
                    x1, x2 = x1 / w, x2 / w
                    y1, y2 = y1 / h, y2 / h
                rows.append([int(c) - 1, float(x1), float(y1), float(x2), float(y2), float(p)])
            res[s] = rows
    return res


def do_arm(ds_name, rd, mode, seed, epochs, skip_train, test_pkg=None, w_from=None):
    cfg = CFG[ds_name]
    suffix = "_tv" if seed == 0 else f"_tv_s{seed}"
    norm = ds_name in ("neu", "neus")
    arm = cfg["arms"] / f"{mode}_naive_r{rd}"
    wdir = cfg["w"]; wdir.mkdir(parents=True, exist_ok=True)
    wpath = Path(w_from) if w_from else wdir / f"{ds_name}_r{rd}_{mode}_s{seed}.pt"

    if not skip_train:
        train_one(arm / "images", arm / "labels", epochs,
                  cfg["lr"][rd], seed, wpath)

    model = build_model()
    model.load_state_dict(torch.load(wpath, map_location=DEVICE))

    if test_pkg is None:
        split = json.loads((cfg["data"] / "split.json").read_text(encoding="utf-8"))
        bk_stems = split["stream"][:320]
        test_dir = cfg["data"] / "images/test"
        test_stems = sorted(p.stem for p in test_dir.glob("*.jpg"))
        p_test = predict(model, test_stems, test_dir, norm)
        p_bk = predict(model, bk_stems, cfg["data"] / "images/stream", norm)
        test_pkg = (p_test, p_bk)

    p_test, p_bk = test_pkg
    cal_stems = sorted(p.stem for p in (arm / "cal_images").glob("*.jpg"))
    p_cal = predict(model, cal_stems, arm / "cal_images", norm)

    dst = cfg["preds"] / f"{mode}_naive_r{rd}{suffix}.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps({"test": p_test, "cal": p_cal, "backlog": p_bk}),
                   encoding="utf-8")
    print(f"  -> {dst.name}", flush=True)
    return test_pkg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--dataset", default="dp", choices=["dp", "neu", "neus"])
    ap.add_argument("--round", type=int, default=0, choices=[0, 4])
    ap.add_argument("--mode", default="longtail", choices=["longtail", "uniform"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--skip-train", action="store_true")
    args = ap.parse_args()

    if not args.all:
        do_arm(args.dataset, args.round, args.mode, args.seed,
               args.epochs, args.skip_train)
        return

    for ds_name in [args.dataset]:
        for seed in [0, 1, 2]:
            print(f"\n=== {ds_name} r0 seed {seed} ===", flush=True)
            pkg = do_arm(ds_name, 0, "longtail", seed, args.epochs, args.skip_train)

            do_arm(ds_name, 0, "uniform", seed, args.epochs, True, test_pkg=pkg,
                   w_from=CFG[ds_name]["w"] / f"{ds_name}_r0_longtail_s{seed}.pt")
            for mode in ["longtail", "uniform"]:
                print(f"\n=== {ds_name} r4 {mode} seed {seed} ===", flush=True)
                do_arm(ds_name, 4, mode, seed, args.epochs, args.skip_train)


if __name__ == "__main__":
    main()
