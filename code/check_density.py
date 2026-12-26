# -*- coding: utf-8 -*-
"""Calibration-split defect densities used by the calibration-budget sensitivity."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import eval_seeds as ES  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/calibration_density.json")
    args = ap.parse_args()
    out = {}
    for ds in ("dp", "neus"):
        c = ES.CFG[ds]
        gt = {
            k: ES.load_gt(ROOT / c["data"] / "labels" / k, c["scale"])
            for k in ("test", "cal", "stream")
        }
        split_cfg = (
            json.loads((ROOT / c["split"]).read_text(encoding="utf-8"))
            if c.get("split")
            else None
        )
        ds_out = {}
        for k, v in gt.items():
            n_img = len(v)
            n_gt = sum(len(x) for x in v.values())
            ds_out[k] = {
                "n_images": n_img,
                "n_gt": n_gt,
                "density": round(n_gt / n_img, 4),
            }
        cal_sorted = sorted(gt["cal"].keys())
        n_hist = max(1, int(round(len(cal_sorted) * c["hist_frac"])))
        hist_cal = (
            set(split_cfg["cal_hist"])
            if split_cfg and split_cfg.get("cal_hist")
            else set(cal_sorted[:n_hist])
        )
        hgt = sum(len(gt["cal"][s]) for s in hist_cal)
        ds_out["cal_hist"] = {
            "n_images": len(hist_cal),
            "n_gt": hgt,
            "density": round(hgt / len(hist_cal), 4),
        }
        stream_sorted = sorted(gt["stream"].keys())
        bk_keys = (
            [s for s in split_cfg["stream"] if s in gt["stream"]][:200]
            if split_cfg
            else stream_sorted[:200]
        )
        bgt = sum(len(gt["stream"][s]) for s in bk_keys)
        ds_out["backlog200"] = {
            "n_images": len(bk_keys),
            "n_gt": bgt,
            "density": round(bgt / len(bk_keys), 4),
        }
        out[ds] = ds_out

    outp = (ROOT / args.out).resolve()
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for ds, v in out.items():
        print(ds, "test_density", v["test"]["density"], "cal_density", v["cal"]["density"])
    print(f"wrote {outp}")


if __name__ == "__main__":
    main()