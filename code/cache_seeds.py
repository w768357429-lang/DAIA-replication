# -*- coding: utf-8 -*-
"""Cache predictions for multi-seed replication. Each output file has the same test/cal/backlog structure as cache_preds.py."""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CFG = {
    "dp":  {"data": "data/yolo", "preds": "runs/preds",     "train": "runs/train",
            "sched": "runs/schedule.json",    "ds": "runs/ds"},
    "neu": {"data": "data/neu",  "preds": "runs/neu_preds", "train": "runs/neu_train",
            "sched": "runs/neu_schedule.json", "ds": "runs/neu_ds"},
    "neus": {"data": "data/neu", "preds": "runs/neu_s_preds", "train": "runs/neu_s_train",
             "sched": "runs/neu_s_schedule.json", "ds": "runs/neu_s_ds",
             "split": "data/neu_s/split.json"},
}


def dump(d):
    return {k: [[float(x) for x in row] for row in v] for k, v in d.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["dp", "neu", "neus"], required=True)
    ap.add_argument("--suffix", default="")
    ap.add_argument("--rounds", default="0,4")
    ap.add_argument("--modes", default="longtail,uniform")
    ap.add_argument("--arm", default="naive")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    c = CFG[args.dataset]
    code_dir = ROOT / ("code" if args.dataset == "dp" else "code/code_neu")
    sys.path.insert(0, str(code_dir))
    import daia_eval as E

    out_dir = ROOT / c["preds"]
    out_dir.mkdir(parents=True, exist_ok=True)
    split = json.loads((ROOT / c.get("split", c["data"] + "/split.json")).read_text(encoding="utf-8"))
    backlog_stems = set(split["stream"][:320])

    from ultralytics import YOLO
    for mode in args.modes.split(","):
        for r in [int(x) for x in args.rounds.split(",")]:
            tag = f"{mode}_{args.arm}_r{r}"
            dst = out_dir / f"{tag}{args.suffix}.json"
            if dst.exists() and not args.force:
                print(f"[skip] {dst.name}")
                continue
            w = ROOT / c["train"] / f"{tag}{args.suffix}" / "weights" / "best.pt"
            if not w.exists():
                print(f"[miss] {w}")
                continue
            t0 = time.time()
            model = YOLO(str(w))
            preds = {
                "test": dump(E.predict(model, ROOT / c["data"] / "images/test", device=0)),
                "cal": dump(E.predict(model, ROOT / c["ds"] / tag / "cal_images", device=0)),
            }
            all_pred = E.predict(model, ROOT / c["data"] / "images/stream", device=0)
            preds["backlog"] = dump({k: v for k, v in all_pred.items() if k in backlog_stems})
            dst.write_text(json.dumps(preds), encoding="utf-8")
            print(f"[ok] {dst.name} in {time.time()-t0:.0f}s  test={len(preds['test'])} "
                  f"cal={len(preds['cal'])} backlog={len(preds['backlog'])}")


if __name__ == "__main__":
    main()
