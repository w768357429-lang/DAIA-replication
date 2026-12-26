# -*- coding: utf-8 -*-
"""DAIA-v2: keep a detection operating point accurate under confirmation delay. Two inference-only mechanisms: (1) lag-bias learning estimates rho in quantile space from a complete pre-deployment history batch; (2) audit correction fully confirms n images and gives a direct operating-point estimate. Strategies: naive / lag / audit@n / lag+audit@n / oracle, evaluated on the held-out test set after removing audited images and averaged over N_DRAW draws."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import daia_eval as E

ROOT = Path(__file__).resolve().parents[2]
BUDGET = 1.0
HIST_FRAC = 0.40
BK_N = 200
_CAL_N = len(list((ROOT / "data/neu/labels/cal").glob("*.txt")))
HIST_CAL = max(1, int(round(_CAL_N * HIST_FRAC)))
N_DRAW = 5
AUDIT_NS = [10, 25, 50, 100]
ROUNDS = [0, 2, 4]
LAG_TS = [0, 7, 14, 21, 28]


def load_gt(lbl_dir: Path):
    gt = {}
    for f in Path(lbl_dir).glob("*.txt"):
        rows = []
        for line in f.read_text(encoding="utf-8").splitlines():
            p = line.split()
            if len(p) < 5:
                continue
            cls = int(p[0]); cx, cy, w, h = [float(v) for v in p[1:5]]
            rows.append([cls, cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
        gt[f.stem] = rows
    return gt


def mask_rows(rows, ent, t):
    keep = []
    for i, b in enumerate(rows):
        if ent is None or i >= len(ent):
            keep.append(b)
        elif ent[i][1] and ent[i][2] <= t:
            keep.append(b)
    return keep


def gt_at(gt_full, sched, hist_stems, t):
    """Keep the historical part complete and mask the rest according to confirmation status at time t."""
    out = {}
    for stem, rows in gt_full.items():
        out[stem] = rows if stem in hist_stems else mask_rows(rows, sched.get(stem), t)
    return out


def rec(preds, gt):
    return E.mark_tp_fp(preds, gt)


def arrays(r):
    return (np.array([x[0] for x in r], dtype=float),
            np.array([x[1] for x in r], dtype=int),
            np.array([x[2] for x in r], dtype=object))


def pick_thr(sc, is_fp, n_img, budget=BUDGET):
    if len(sc) == 0:
        return 1.0
    order = np.argsort(-sc)
    cfp = np.cumsum(is_fp[order])
    ok = np.where(cfp <= budget * n_img)[0]
    return float(sc[order][ok[-1]]) if len(ok) else 1.0


def eval_at(sc, tp, thr, n_img, n_gt):
    m = sc >= thr
    tp_ = int((tp[m] == 1).sum()); fp_ = int((tp[m] == 0).sum())
    recall = tp_ / n_gt if n_gt else 0.0
    prec = tp_ / max(tp_ + fp_, 1)
    return {"f1": round(float(2 * prec * recall / max(prec + recall, 1e-9)), 4),
            "recall": round(float(recall), 4), "precision": round(float(prec), 4),
            "fp_per_img": round(fp_ / n_img, 3), "thr": round(thr, 4)}


def q_of(sc, thr):
    return float((sc >= thr).mean()) if len(sc) else 0.0


def thr_at_q(sc, q):
    if len(sc) == 0:
        return 1.0
    if q >= 1.0:
        return float(sc.min())
    return float(np.quantile(sc, 1.0 - q))


def learn_rho(preds_bk, gt_bk, sched_bk, hist_stems, ts):
    """Learn rho(t) = complete-label quantile / partial-label quantile on a history batch with the same composition as the calibration set."""
    sc, tp, _ = arrays(rec(preds_bk, gt_bk))
    n_img = len(gt_bk)
    thr_full = pick_thr(sc, (tp == 0).astype(int), n_img)
    q_full = q_of(sc, thr_full)
    out = {}
    for t in ts:
        gt_m = gt_at(gt_bk, sched_bk, hist_stems, t)
        _, tp_m, _ = arrays(rec(preds_bk, gt_m))
        thr_m = pick_thr(sc, (tp_m == 0).astype(int), n_img)
        q_m = q_of(sc, thr_m)
        out[t] = {"rho": (q_full / q_m) if q_m > 0 else 1.0,
                  "q_full": q_full, "q_mask": q_m}
    return out


def run_mode(mode, arm="naive"):
    sched_all = json.loads((ROOT / "runs/neu_schedule.json").read_text(encoding="utf-8"))
    days = sched_all["days"]
    vis = sched_all["visible"][mode]

    gt = {"test": load_gt(ROOT / "data/neu/labels/test"),
          "cal": load_gt(ROOT / "data/neu/labels/cal"),
          "stream": load_gt(ROOT / "data/neu/labels/stream")}

    cal_sorted = sorted(gt["cal"].keys())
    hist_cal = set(cal_sorted[:HIST_CAL])

    rows = []
    for r in ROUNDS:
        tag = f"{mode}_{arm}_r{r}"
        preds = json.loads((ROOT / "runs/neu_preds" / f"{tag}.json").read_text(encoding="utf-8"))
        t = days[r]


        bk_all = preds["backlog"]
        bk_sorted = sorted(bk_all.keys())
        bk = {s: bk_all[s] for s in bk_sorted[:BK_N]}
        bk_set = set(bk)
        gt_bk = {s: gt["stream"][s] for s in bk_set}
        hist_bk = set(bk_sorted[:max(1, int(round(BK_N * HIST_FRAC)))])
        rho_tab = learn_rho(bk, gt_bk, vis["stream"], hist_bk, LAG_TS)
        rho = rho_tab[t]["rho"]


        test_sc, test_tp, test_st = arrays(rec(preds["test"], gt["test"]))
        all_test_stems = sorted(set(test_st))


        gt_cal_t = gt_at(gt["cal"], vis["cal"], hist_cal, t)
        cal_sc, cal_tp, _ = arrays(rec(preds["cal"], gt_cal_t))
        n_img_cal = len(gt_cal_t)
        thr_naive = pick_thr(cal_sc, (cal_tp == 0).astype(int), n_img_cal)
        q_cal = q_of(cal_sc, thr_naive)
        thr_lag = thr_at_q(cal_sc, min(1.0, q_cal * rho))


        cal_sc_o, cal_tp_o, _ = arrays(rec(preds["cal"], gt["cal"]))
        thr_oracle = pick_thr(cal_sc_o, (cal_tp_o == 0).astype(int), len(gt["cal"]))

        base = {}
        for n in AUDIT_NS:
            acc = {"audit": [], "lag+audit": []}
            for d in range(N_DRAW):
                rng = np.random.RandomState(20261214 + d)
                aud = set(rng.choice(all_test_stems, n, replace=False).tolist())
                in_a = np.array([s in aud for s in test_st])
                keep = ~in_a
                hold = sorted(set(test_st[keep]))
                n_img_h = len(hold)
                n_gt_h = sum(len(gt["test"].get(s, [])) for s in hold)

                a_sc, a_tp = test_sc[in_a], test_tp[in_a]
                thr_a = pick_thr(a_sc, (a_tp == 0).astype(int), n)
                q_a = q_of(cal_sc, thr_a)
                q_b = min(1.0, float(np.sqrt(max(q_cal * rho, 1e-9) * max(q_a, 1e-9))))
                thr_b = thr_at_q(cal_sc, q_b)

                for key, thr in [("audit", thr_a), ("lag+audit", thr_b)]:
                    m = eval_at(test_sc[keep], test_tp[keep], thr, n_img_h, n_gt_h)
                    acc[key].append(m)
            for key in acc:
                ms = acc[key]
                base[f"{key}@{n}"] = {k: round(float(np.mean([m[k] for m in ms])), 4)
                                      for k in ["f1", "recall", "precision", "fp_per_img"]}
                base[f"{key}@{n}"]["thr"] = round(float(np.mean([m["thr"] for m in ms])), 4)



        rng0 = np.random.RandomState(20261214)
        aud0 = set(rng0.choice(all_test_stems, 50, replace=False).tolist())
        in_a0 = np.array([s in aud0 for s in test_st])
        keep0 = ~in_a0
        hold0 = sorted(set(test_st[keep0]))
        n_img0 = len(hold0)
        n_gt0 = sum(len(gt["test"].get(s, [])) for s in hold0)

        for name, thr in [("naive", thr_naive), ("lag", thr_lag), ("oracle", thr_oracle)]:
            m = eval_at(test_sc[keep0], test_tp[keep0], thr, n_img0, n_gt0)
            m.update({"mode": mode, "round": r, "strategy": name, "rho": round(rho, 3)})
            rows.append(m)
        for name, m in base.items():
            mm = dict(m)
            mm.update({"mode": mode, "round": r, "strategy": name, "rho": round(rho, 3)})
            rows.append(mm)
    return rows


def fmt(rows):
    lines = [f"{'mode':9s} {'r':>2s} {'strategy':13s} {'F1':>6s} {'recall':>7s} "
             f"{'prec':>6s} {'fp/img':>7s} {'thr':>6s} {'rho':>6s}"]
    for m in rows:
        lines.append(f"{m['mode']:9s} {m['round']:2d} {m['strategy']:13s} "
                     f"{m['f1']:6.3f} {m['recall']:7.3f} {m['precision']:6.3f} "
                     f"{m['fp_per_img']:7.3f} {m['thr']:6.3f} {m['rho']:6.3f}")
    return "\n".join(lines)


if __name__ == "__main__":
    all_rows = []
    for mode in ["longtail", "uniform"]:
        all_rows += run_mode(mode)
    print(fmt(all_rows))
    (ROOT / "runs/neu_daia_v2_results.json").write_text(
        json.dumps(all_rows, ensure_ascii=False, indent=1), encoding="utf-8")
