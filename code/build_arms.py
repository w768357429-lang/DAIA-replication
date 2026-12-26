# -*- coding: utf-8 -*-
"""Build delayed-confirmation training and calibration arms for the four comparison lines. Timeline: round 0 at day 0 (initial 40% historical data already complete), rounds 1-4 at days 7/14/21/28 adding 15% of images to the pending pool. Confirmation: each defect is eventually confirmed with probability 0.7 and delay d ~ LogNormal(median=class base * size factor); at round r a defect is visible iff confirmed and d <= T_r. Arms: upper (all ground truth), naive (visible defects only, others as background), daia (visible defects plus inverse-probability duplication, calibration only on the complete subset), noupdate (train only at round 0)."""
import argparse
import json
import math
import os
import random
import shutil
from pathlib import Path

CLASS_SCALE = {0: 4.0, 1: 5.0, 2: 9.0, 3: 9.0, 4: 7.0, 5: 11.0}
ROUND_DAYS = [0, 7, 14, 21, 28]
P_CONFIRM = 0.7


def size_factor(area: float) -> float:
    return 1.0 + 0.5 * (1.0 - min(area / 800.0, 1.0))


def sample_delay(mode: str, cls: int, area: float, rng: random.Random) -> float:
    if mode == "uniform":
        return rng.uniform(0.0, 14.0)
    median = CLASS_SCALE[cls] * size_factor(area)
    return rng.lognormvariate(math.log(median), 0.45)


def p_visible(mode, cls, area, t, n=300, seed=0):
    rng = random.Random(seed * 7919 + cls * 131 + int(area))
    hit = sum(1 for _ in range(n) if sample_delay(mode, cls, area, rng) <= t)
    return P_CONFIRM * hit / n


def load_boxes(lbl: Path):
    rows = []
    for line in lbl.read_text(encoding="utf-8").splitlines():
        p = line.split()
        if len(p) >= 5:
            rows.append([int(p[0])] + [float(v) for v in p[1:5]])
    return rows


def write_label(path: Path, rows):
    path.write_text("\n".join(" ".join([str(int(r[0]))] + [f"{v:.6f}" for v in r[1:5]]) for r in rows) + "\n",
                    encoding="utf-8")


def link_or_copy(src: Path, dst: Path):
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def build_rows(yolo, meta, mode, arm, sp, stem, vis_entry, t, initial_n, idx, seed):
    gt = load_boxes(yolo / "labels" / sp / f"{stem}.txt")
    rows = []
    for i, b in enumerate(gt):
        cls, cx, cy, w, h = b[0], b[1], b[2], b[3], b[4]
        if arm == "upper" or (sp == "stream" and idx < initial_n):
            rows.append([cls, cx, cy, w, h])
            continue
        conf_flag, delay = vis_entry[i][1], vis_entry[i][2]
        if not (conf_flag and delay <= t):
            continue
        rows.append([cls, cx, cy, w, h])
        if arm == "daia":
            pv = max(p_visible(mode, int(cls), meta[f"{sp}/{stem}"][i]["area"], t, seed=seed + i), 0.05)
            k = min(3, max(1, int(math.ceil(1.0 / pv))))
            rows.extend([[cls, cx, cy, w, h]] * (k - 1))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path(__file__).resolve().parent.parent))
    ap.add_argument("--init_frac", type=float, default=0.40)
    ap.add_argument("--step_frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=20261214)
    args = ap.parse_args()

    root = Path(args.root)
    yolo = root / "data" / "yolo"
    ds_root = root / "runs" / "ds"
    meta = json.loads((yolo / "meta.json").read_text(encoding="utf-8"))
    split = json.loads((yolo / "split.json").read_text(encoding="utf-8"))

    stream = split["stream"]
    cal = split["cal"]
    n0 = int(round(len(stream) * args.init_frac))
    nstep = int(round(len(stream) * args.step_frac))
    rounds = [min(n0 + i * nstep, len(stream)) for i in range(len(ROUND_DAYS))]
    print("images per round:", rounds, "| initial:", n0, "| cal:", len(cal))

    schedule = {}
    for mode in ["uniform", "longtail"]:
        rng = random.Random(args.seed)
        vis = {"stream": {}, "cal": {}}
        for sp in ["stream", "cal"]:
            for stem in split[sp]:
                defects = meta[f"{sp}/{stem}"]
                vis[sp][stem] = [(i, rng.random() < P_CONFIRM,
                                  sample_delay(mode, d["cls"], d["area"], rng)) for i, d in enumerate(defects)]
        schedule[mode] = vis

    made = []
    for mode, vis in schedule.items():
        for arm in ["upper", "naive", "daia", "noupdate"]:
            r_rounds = [0] if arm == "noupdate" else list(range(len(ROUND_DAYS)))
            for r in r_rounds:
                t = ROUND_DAYS[r]
                name = f"{mode}_{arm}_r{r}"
                d_dir = ds_root / name
                for sub in ["images", "labels", "cal_images", "cal_labels"]:
                    (d_dir / sub).mkdir(parents=True, exist_ok=True)

                for idx, stem in enumerate(stream[: rounds[r]]):
                    link_or_copy(yolo / "images/stream" / f"{stem}.jpg", d_dir / "images" / f"{stem}.jpg")
                    rows = build_rows(yolo, meta, mode, arm, "stream", stem, vis["stream"][stem], t,
                                      n0, idx, args.seed)
                    write_label(d_dir / "labels" / f"{stem}.txt", rows)

                clean = []
                for stem in cal:
                    link_or_copy(yolo / "images/cal" / f"{stem}.jpg", d_dir / "cal_images" / f"{stem}.jpg")
                    rows = build_rows(yolo, meta, mode, arm, "cal", stem, vis["cal"][stem], t,
                                      0, 0, args.seed)
                    write_label(d_dir / "cal_labels" / f"{stem}.txt", rows)
                    if all(cf and d <= t for _, cf, d in vis["cal"][stem]):
                        clean.append(stem)
                (d_dir / "cal_clean.txt").write_text("\n".join(clean) + ("\n" if clean else ""), encoding="utf-8")

                (d_dir / "data.yaml").write_text(
                    f"path: {str(d_dir).replace(chr(92), '/')}\n"
                    "train: images\n"
                    f"val: {str(yolo / 'images' / 'test').replace(chr(92), '/')}\n"
                    "nc: 6\nnames: [open, short, mousebite, spur, copper, pin_hole]\n", encoding="utf-8")
                made.append(name)
                print(f"{name}: train={len(list((d_dir/'labels').glob('*.txt')))} imgs, cal_clean={len(clean)}")

    (root / "runs" / "schedule.json").write_text(
        json.dumps({"rounds": rounds, "days": ROUND_DAYS,
                    "visible": {m: {sp: {s: v for s, v in vis[sp].items()} for sp in ["stream", "cal"]}
                                for m, vis in schedule.items()}}, ensure_ascii=False), encoding="utf-8")
    print(f"built {len(made)} datasets")


if __name__ == "__main__":
    main()
