# -*- coding: utf-8 -*-
"""Kill-test driver: four arms x two delay distributions x rounds, with each arm's threshold calibrated on its own available labels."""
import argparse
import json
import time
from pathlib import Path

from ultralytics import YOLO

from daia_eval import evaluate_at_calibrated, evaluate_model

ROOT = Path(__file__).resolve().parents[2]


def train_one(mode, arm, r, epochs, device, cache, seed=0, suffix="", model_path="yolov8n.pt", tag="neu"):
    ds = ROOT / "runs" / f"{tag}_ds" / f"{mode}_{arm}_r{r}"
    model = YOLO(str(ROOT / model_path))
    t0 = time.time()
    model.train(data=str(ds / "data.yaml"), epochs=epochs, imgsz=640, batch=16, device=device,
                workers=2, seed=seed, deterministic=True, project=str(ROOT / "runs" / f"{tag}_train"),
                name=f"{mode}_{arm}_r{r}{suffix}", exist_ok=True, plots=False, val=False,
                verbose=False, cache=cache)
    return model, time.time() - t0


def eval_both(model, ds, device, no_pu=False):
    test_img = ROOT / "data/neu/images/test"
    test_lbl = ROOT / "data/neu/labels/test"
    oracle = evaluate_model(model, test_img, test_lbl, device=device)
    res = {"oracle": oracle}
    stems = None
    is_daia = ("_daia_" in str(ds)) and not no_pu
    for b in (1.0, 0.5):
        res[f"cal{b}"] = evaluate_at_calibrated(
            model, test_img, test_lbl, ds / "cal_images", ds / "cal_labels",
            budget=b, device=device, only_stems=None, pu=is_daia)
    res["cal_clean_n"] = "all"
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default="uniform,longtail")
    ap.add_argument("--arms", default="upper,naive,daia")
    ap.add_argument("--rounds", default="0,1,2,3,4")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--cache", action="store_true")
    ap.add_argument("--out", default="runs/results.jsonl")
    ap.add_argument("--no_pu", action="store_true", help="disable PU calibration (ablation: keep training-side weighting only)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--suffix", default="", help="training output directory suffix, e.g. _s1; also written to the results record")
    ap.add_argument("--model", default="yolov8n.pt", help="pretrained weights; change this to switch detectors")
    ap.add_argument("--tag", default="neu", help="dataset alias: neu / neu_s")
    args = ap.parse_args()

    modes = [m for m in args.modes.split(",") if m]
    arms = [a for a in args.arms.split(",") if a]
    rounds = [int(x) for x in args.rounds.split(",") if x]
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for mode in modes:
        for arm in arms:
            if arm == "noupdate":
                model, ttrain = train_one(mode, arm, 0, args.epochs, args.device, args.cache,
                                          args.seed, args.suffix, args.model, args.tag)
                res = eval_both(model, ROOT / ("runs/" + args.tag + "_ds") / f"{mode}_{arm}_r0", args.device, args.no_pu)
                for rr in rounds:
                    rec = {"mode": mode, "arm": arm, "round": rr, "train_round": 0,
                           "seed": args.seed, "train_sec": round(ttrain, 1), "eval": res}
                    out_path.open("a", encoding="utf-8").write(json.dumps(rec, ensure_ascii=False) + "\n")
                    print(json.dumps(rec, ensure_ascii=False))
                continue
            for r in rounds:
                model, ttrain = train_one(mode, arm, r, args.epochs, args.device, args.cache,
                                          args.seed, args.suffix, args.model, args.tag)
                res = eval_both(model, ROOT / ("runs/" + args.tag + "_ds") / f"{mode}_{arm}_r{r}", args.device, args.no_pu)
                rec = {"mode": mode, "arm": arm, "round": r, "train_round": r,
                       "seed": args.seed, "train_sec": round(ttrain, 1), "eval": res}
                out_path.open("a", encoding="utf-8").write(json.dumps(rec, ensure_ascii=False) + "\n")
                print(json.dumps(rec, ensure_ascii=False))


if __name__ == "__main__":
    main()
