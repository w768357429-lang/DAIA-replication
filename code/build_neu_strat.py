# -*- coding: utf-8 -*-
"""Protocol S: build a class-stratified stream order and history set for NEU-DET, stored in data/neu_s/split.json with explicit stream_hist and cal_hist fields plus a meta.json copy. The first 40% of the stream guarantees a minimum number of images per class and the remaining 60% round-robins by dominant class; the calibration history 40% is stratified similarly."""
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "neu"
DST = ROOT / "data" / "neu_s"
SEED = 20261214
MIN_PER_CLASS = 15
INIT_FRAC = 0.40
CAL_HIST_FRAC = 0.40

CLASS_NAMES = {0: "crazing", 1: "inclusion", 2: "patches", 3: "pitted", 4: "rolled", 5: "scratches"}


def classes_of(lbl: Path):
    out = []
    if lbl.exists():
        for line in lbl.read_text(encoding="utf-8").splitlines():
            p = line.split()
            if len(p) >= 5:
                out.append(int(p[0]))
    return out


def dominant(cls_list, per_img):
    c = Counter(cls_list)
    return c.most_common(1)[0][0]


def stratified_pick(stems, cls_map, k, rng, min_per_class=12):
    """Sample images by class-box prevalence with a minimum quota per class; classes are nearly mutually exclusive across images, so draw by class quota then fill or trim to exactly k images."""
    per_class = {c: [s for s in stems if c in cls_map[s]] for c in CLASS_NAMES}
    N = len(stems)
    targets = {c: max(min_per_class, int(round(k * len(per_class[c]) / N))) for c in CLASS_NAMES}
    chosen = []
    for c in sorted(CLASS_NAMES, key=lambda c: -targets[c]):
        pool = [s for s in per_class[c] if s not in chosen]
        rng.shuffle(pool)
        need = targets[c] - sum(1 for s in chosen if c in cls_map[s])
        chosen.extend(pool[:max(0, need)])
    rest = [s for s in stems if s not in chosen]
    rng.shuffle(rest)
    while len(chosen) < k and rest:
        chosen.append(rest.pop(0))

    while len(chosen) > k:
        cnt = Counter(c for s in chosen for c in set(cls_map[s]))
        cand = [s for s in chosen
                if all(cnt[c] - 1 >= min_per_class for c in set(cls_map[s]) if cls_map[s])]
        if not cand:
            break
        cand.sort(key=lambda s: -len(set(cls_map[s])))
        chosen.remove(cand[0])
        rest.append(cand[0])
    rng.shuffle(chosen)
    return chosen, [s for s in stems if s not in chosen]


def interleave(rest, cls_map, rng):
    """Round-robin by dominant class so that classes arrive alternately in the stream."""
    by_cls = defaultdict(list)
    for s in rest:
        by_cls[dominant(cls_map[s], None)].append(s)
    for v in by_cls.values():
        rng.shuffle(v)
    order, keys = [], sorted(by_cls)
    while any(by_cls[k] for k in keys):
        for k in keys:
            if by_cls[k]:
                order.append(by_cls[k].pop(0))
    return order


def main():
    split = json.loads((SRC / "split.json").read_text(encoding="utf-8"))
    meta = json.loads((SRC / "meta.json").read_text(encoding="utf-8"))
    rng = random.Random(SEED)

    cls_map = {s: classes_of(SRC / "labels/stream" / f"{s}.txt") for s in split["stream"]}
    cal_map = {s: classes_of(SRC / "labels/cal" / f"{s}.txt") for s in split["cal"]}

    n0 = int(round(len(split["stream"]) * INIT_FRAC))
    hist, rest = stratified_pick(split["stream"], cls_map, n0, rng)
    stream_new = hist + interleave(rest, cls_map, rng)

    n_cal_hist = int(round(len(split["cal"]) * CAL_HIST_FRAC))
    cal_hist, cal_rest = stratified_pick(split["cal"], cal_map, n_cal_hist, rng)

    print("[stream] initial set class coverage (box counts):")
    for c in sorted(CLASS_NAMES):
        n = sum(classes_of(SRC / "labels/stream" / f"{s}.txt").count(c) for s in hist)
        tot = sum(classes_of(SRC / "labels/stream" / f"{s}.txt").count(c) for s in split["stream"])
        print(f"   {CLASS_NAMES[c]:12s} {n:5d} / {tot:5d}")
    print("[cal] history set class coverage (box counts):")
    for c in sorted(CLASS_NAMES):
        n = sum(cal_map[s].count(c) for s in cal_hist)
        tot = sum(cal_map[s].count(c) for s in split["cal"])
        print(f"   {CLASS_NAMES[c]:12s} {n:5d} / {tot:5d}")


    nstep = int(round(len(split["stream"]) * 0.15))
    rounds = [min(n0 + i * nstep, len(stream_new)) for i in range(5)]
    print("[rounds] cumulative images:", rounds)
    for r, end in enumerate(rounds):
        cc = Counter()
        for s in stream_new[:end]:
            cc.update(cls_map[s])
        print(f"   r{r} (n={end}): " + " ".join(f"{CLASS_NAMES[c]}={cc[c]}" for c in sorted(CLASS_NAMES)))

    DST.mkdir(parents=True, exist_ok=True)

    bk_pool = stream_new[:320]
    bk_hist, _ = stratified_pick(bk_pool, cls_map, int(round(320 * 0.25)), rng, min_per_class=8)
    bk_hist = bk_hist[:80]
    print("[backlog] class box counts in the 80-image history subset:",
          {CLASS_NAMES[c]: sum(cls_map[s].count(c) for s in bk_hist) for c in sorted(CLASS_NAMES)})
    out = {"stream": stream_new, "cal": cal_hist + cal_rest, "test": split["test"],
           "stream_hist": hist, "cal_hist": cal_hist, "backlog_hist": bk_hist,
           "protocol": "S: class-stratified history and arrival order", "seed": SEED}
    (DST / "split.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    (DST / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    print(f"-> {DST/'split.json'}")


if __name__ == "__main__":
    main()
