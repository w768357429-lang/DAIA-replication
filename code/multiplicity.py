# -*- coding: utf-8 -*-
"""Multiplicity sensitivity check for the twelve near-completion cells.

Reads the unadjusted two-sided paired-t p-values stored in
runs/paired_stats.json and reports:
- Holm step-down over the eight cells with unadjusted p < 0.05;
- Holm step-down and Benjamini-Hochberg over all twelve cells as one family.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALPHA = 0.05


def holm(pvals):
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    m = len(pvals)
    adj = [0.0] * m
    running = 0.0
    rejected = 0
    stopped = False
    for rank, i in enumerate(order, start=1):
        raw = min(1.0, pvals[i] * (m - rank + 1))
        running = max(running, raw)
        adj[i] = round(running, 6)
        if not stopped and pvals[i] <= ALPHA / (m - rank + 1):
            rejected += 1
        else:
            stopped = True
    return {"adjusted_p": adj, "retained": rejected, "max_adjusted_p": round(max(adj), 6)}


def bh(pvals):
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    m = len(pvals)
    adj = [0.0] * m
    running = 1.0
    for rank in range(m, 0, -1):
        i = order[rank - 1]
        running = min(running, pvals[i] * m / rank)
        adj[i] = round(min(1.0, running), 6)
    retained = sum(1 for v in adj if v <= ALPHA)
    return {"adjusted_p": adj, "retained": retained, "max_adjusted_p": round(max(adj), 6)}


def main():
    stats = json.loads((ROOT / "runs" / "paired_stats.json").read_text(encoding="utf-8"))
    cells = stats["near_completion"]["mde_cells"]
    p = [c["p_two_sided_t"] for c in cells]
    names = [c["setting"] for c in cells]
    idx8 = [i for i, v in enumerate(p) if v < ALPHA]
    p8 = [p[i] for i in idx8]
    out = {
        "source": "runs/paired_stats.json:near_completion.mde_cells[].p_two_sided_t",
        "alpha": ALPHA,
        "n_cells": len(p),
        "cells": names,
        "unadjusted_p": p,
        "family_eight": {
            "definition": "cells with unadjusted two-sided p < 0.05",
            "cells": [names[i] for i in idx8],
            "p": p8,
            "holm": holm(p8),
        },
        "family_twelve": {
            "definition": "all twelve near-completion settings as one family",
            "p": p,
            "holm": holm(p),
            "benjamini_hochberg": bh(p),
        },
    }
    outpath = ROOT / "runs" / "multiplicity.json"
    outpath.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("family eight Holm:", out["family_eight"]["holm"]["retained"], "max adj p =", out["family_eight"]["holm"]["max_adjusted_p"])
    print("family twelve Holm:", out["family_twelve"]["holm"]["retained"], "| BH:", out["family_twelve"]["benjamini_hochberg"]["retained"])
    print("wrote", outpath)


if __name__ == "__main__":
    main()