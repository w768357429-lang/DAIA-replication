# -*- coding: utf-8 -*-
"""Setting-level paired tests, bootstrap CI and near-completion MDE.

Primary family: 12 protocol B settings = 2 datasets (DeepPCB, NEU-DET S)
x 3 detectors (YOLOv8n, YOLOv8s, Faster R-CNN) x 2 delay laws.
Per-seed paired gain = F1(lag) - F1(naive); setting value = mean over 3 seeds.

Reports:
  - exact two-sided sign test across the 12 setting-level mean gains;
  - exact sign-flip permutation test across the 12 setting means;
  - Monte Carlo sign-flip permutation over the 36 paired per-seed gains;
  - percentile bootstrap 95% CI over settings for the mean gain and mean eta;
  - near-completion (r4) per-setting MDE at 80% power (two-sided alpha=0.05,
    one-sample t-test on n=3 paired seed gains, noncentral t) and post-hoc power
    at the observed mean gain; sign-test consistency threshold at n=12.
"""
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
from scipy.stats import nct, t as tdist

ROOT = Path(__file__).resolve().parents[1]
ROWS = json.loads((ROOT / "runs/baseline_heuristics.json").read_text(encoding="utf-8"))

DATASETS = ["dp", "neus"]
MODELS = ["yolov8n", "yolov8s", "frcnn"]
MODES = ["longtail", "uniform"]
SEEDS = ["_s0", "_s1", "_s2"]


SEED_MAP = {
    "yolov8n": ["_s0", "_s1", "_s2"],
    "yolov8s": ["_y8s", "_y8s_s1", "_y8s_s2"],
    "frcnn": ["_tv", "_tv_s1", "_tv_s2"],
}


def setting_rows(ds, model, mode, rnd):
    out = {}
    for r in ROWS:
        if (r["dataset"] == ds and r["model"] == model and r["mode"] == mode
                and r["round"] == rnd and r["strategy"] in ("naive", "lag", "oracle")
                and r["seed"] in SEED_MAP[model]):
            out.setdefault(r["strategy"], {})[r["seed"]] = r
    return out


def build_level(rnd):
    settings = []
    for ds, model, mode in product(DATASETS, MODELS, MODES):
        d = setting_rows(ds, model, mode, rnd)
        seeds = SEED_MAP[model]
        if len(d.get("naive", {})) != 3:
            continue
        gains, etas = [], []
        for s in seeds:
            n = d["naive"][s]["f1"]; l = d["lag"][s]["f1"]; o = d["oracle"][s]["f1"]
            gains.append(l - n)
            if rnd == 0 and (o - n) > 1e-9:
                etas.append((l - n) / (o - n))
        settings.append({
            "setting": f"{ds}|{model}|{mode}",
            "dataset": ds, "model": model, "mode": mode,
            "phi": d["lag"][seeds[0]]["phi"],
            "naive_mean": float(np.mean([d["naive"][s]["f1"] for s in seeds])),
            "lag_mean": float(np.mean([d["lag"][s]["f1"] for s in seeds])),
            "oracle_mean": float(np.mean([d["oracle"][s]["f1"] for s in seeds])),
            "gains": [round(float(g), 6) for g in gains],
            "gain_mean": round(float(np.mean(gains)), 6),
            "gain_sd": round(float(np.std(gains, ddof=1)), 6),
            "eta_mean": round(float(np.mean(etas)), 6) if etas else None,
        })
    return settings


def exact_sign_test(k_pos, n):
    # two-sided exact binomial p under p=0.5
    from math import comb
    tail = sum(comb(n, k) for k in range(max(k_pos, n - k_pos), n + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def exact_sign_flip(means):
    means = np.asarray(means, dtype=float)
    obs = abs(means.mean())
    n = len(means)
    count = 0
    total = 2 ** n
    for signs in product((1, -1), repeat=n):
        val = abs(np.mean(means * np.array(signs)))
        if val >= obs - 1e-12:
            count += 1
    return count / total


def mc_seed_sign_flip(gains, n_perm=100000, seed=20261217):
    """Sign-flip permutation over the 36 paired seed-level gains."""
    g = np.asarray(gains, dtype=float)
    obs = abs(g.mean())
    rng = np.random.RandomState(seed)
    cnt = 0
    for _ in range(n_perm):
        signs = rng.choice([-1.0, 1.0], size=len(g))
        if abs((g * signs).mean()) >= obs - 1e-12:
            cnt += 1
    return (cnt + 1) / (n_perm + 1)


def bootstrap_ci(vals, n_boot=10000, seed=20261217):
    vals = np.asarray(vals, dtype=float)
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(vals), size=(n_boot, len(vals)))
    means = vals[idx].mean(axis=1)
    return [round(float(np.percentile(means, 2.5)), 6),
            round(float(np.percentile(means, 97.5)), 6)]


def mde_t(n, sd, alpha=0.05, power=0.80):
    df = n - 1
    crit = tdist.ppf(1 - alpha / 2, df)
    # power(nc) = P(|T|>crit) = sf(crit)+cdf(-crit) for noncentral t
    lo, hi = 0.0, 50.0
    for _ in range(80):
        mid = (lo + hi) / 2
        pw = nct.sf(crit, df, mid) + nct.cdf(-crit, df, mid)
        if pw < power:
            lo = mid
        else:
            hi = mid
    lam = (lo + hi) / 2
    return lam * sd / np.sqrt(n)


def power_at(delta, n, sd, alpha=0.05):
    df = n - 1
    crit = tdist.ppf(1 - alpha / 2, df)
    lam = delta * np.sqrt(n) / sd if sd > 0 else 0.0
    if lam > 50:
        return 1.0
    val = nct.sf(crit, df, lam) + nct.cdf(-crit, df, lam)
    if np.isnan(val):
        val = nct.sf(crit, df, lam)
        if np.isnan(val):
            return 1.0
    return float(min(1.0, max(0.0, val)))


def main():
    out = {}
    for rnd, name in [(0, "cold_start"), (4, "near_completion")]:
        settings = build_level(rnd)
        means = [s["gain_mean"] for s in settings]
        all_gains = [g for s in settings for g in s["gains"]]
        k_pos = sum(1 for m in means if m > 0)
        res = {
            "n_settings": len(settings),
            "mean_gain": round(float(np.mean(means)), 6),
            "sd_across_settings": round(float(np.std(means, ddof=1)), 6),
            "min_gain": round(float(np.min(means)), 6),
            "max_gain": round(float(np.max(means)), 6),
            "bootstrap_ci95_over_settings": bootstrap_ci(means),
            "n_positive_settings": k_pos,
            "sign_test_two_sided_p": round(exact_sign_test(k_pos, len(means)), 8),
            "sign_flip_permutation_two_sided_p": round(exact_sign_flip(means), 8),
            "seed_level_sign_flip_mc_p": round(mc_seed_sign_flip(all_gains), 8),
            "settings": settings,
        }
        if rnd == 0:
            etas = [s["eta_mean"] for s in settings if s["eta_mean"] is not None]
            res["mean_eta"] = round(float(np.mean(etas)), 6)
            res["eta_min"] = round(float(np.min(etas)), 6)
            res["eta_max"] = round(float(np.max(etas)), 6)
            res["eta_bootstrap_ci95_over_settings"] = bootstrap_ci(etas)
            res["gain_ci_by_setting_oracle"] = None
        else:
            # MDE per setting from per-seed paired gain SD (n=3)
            mdes = []
            for s in settings:
                sd = s["gain_sd"]
                mde = mde_t(3, sd)
                mdes.append({
                    "setting": s["setting"], "gain_mean": s["gain_mean"],
                    "gain_sd": sd, "mde_80": round(float(mde), 6),
                    "posthoc_power_at_observed": round(power_at(abs(s["gain_mean"]), 3, sd), 4),
                    "p_two_sided_t": round(float(2 * tdist.sf(abs(s["gain_mean"]) / (sd / np.sqrt(3)), 2)), 4) if sd > 0 else 1.0,
                })
            res["mde_cells"] = mdes
            res["mde_range"] = [min(x["mde_80"] for x in mdes), max(x["mde_80"] for x in mdes)]
            # Sign-test consistency threshold at n=12, alpha=.05 two-sided
            sign_threshold = None
            for k in range(12, 0, -1):
                if exact_sign_test(k, 12) < 0.05:
                    sign_threshold = k
                else:
                    break
            res["sign_test_min_positive_settings_for_p05"] = sign_threshold
            res["sign_test_power_if_p_positive_0.8"] = round(
                sum(__import__("math").comb(12, k) * 0.8 ** k * 0.2 ** (12 - k)
                    for k in range(sign_threshold, 13)), 4)
            res["sign_test_power_if_p_positive_0.9"] = round(
                sum(__import__("math").comb(12, k) * 0.9 ** k * 0.1 ** (12 - k)
                    for k in range(sign_threshold, 13)), 4)
        out[name] = res

    (ROOT / "runs/paired_stats.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk not in ("settings", "mde_cells")} for k, v in out.items()},
                     ensure_ascii=False, indent=1))
    print("\nMDE cells r4:")
    for c in out["near_completion"]["mde_cells"]:
        print(c)


if __name__ == "__main__":
    main()