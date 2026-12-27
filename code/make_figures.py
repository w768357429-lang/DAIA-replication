# -*- coding: utf-8 -*-
"""Generate the paper figures from saved result files. All numbers come from runs/*.json; none are handwritten."""
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("pgf")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "manuscript" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "legend.fontsize": 7.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.linewidth": 0.8, "grid.linewidth": 0.5,
    "pgf.texsystem": "pdflatex", "pgf.rcfonts": False,
    "text.usetex": True, "font.family": "serif",
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})

SRC = {
    ("DeepPCB", "YOLOv8n"): "runs/seed_eval_dp.json",
    ("DeepPCB", "YOLOv8s"): "runs/seed_eval_dp_y8s.json",
    ("NEU-DET", "YOLOv8n"): "runs/seed_eval_neus.json",
    ("NEU-DET", "YOLOv8s"): "runs/seed_eval_neus_y8s.json",
    ("DeepPCB", "frcnn"): "runs/seed_eval_dp_tv.json",
    ("NEU-DET", "frcnn"): "runs/seed_eval_neus_tv.json",
}
COLS = {"naive": "#c44e52", "lag": "#2c6fbb", "oracle": "#4c4c4c"}


def load(p):
    return json.loads((ROOT / p).read_text(encoding="utf-8"))


def cell_stats():
    """(ds, det, mode, round) -> {strategy: (mean, sd), phi}"""
    out = {}
    for (ds, det), path in SRC.items():
        rows = load(path)
        g = defaultdict(lambda: defaultdict(list))
        for r in rows:
            g[(r["mode"], r["round"])][r["strategy"]].append(r["f1"])
            g[(r["mode"], r["round"])].setdefault("_phi", []).append(r["phi"])
        for (mode, rd), d in g.items():
            rec = {"phi": st.mean(d["_phi"]), "mode": mode, "round": rd}
            for s in ["naive", "lag", "oracle"]:
                v = d[s]
                rec[s] = (st.mean(v), st.stdev(v) if len(v) > 1 else 0.0)
            out[(ds, det, mode, rd)] = rec
    return out



def fig_problem():
    fig, ax = plt.subplots(figsize=(3.3, 1.5))
    xs = np.linspace(0, 9, 200)
    phi = 0.42 + 0.44 * (1 - np.exp(-xs / 2.2))
    ax.fill_between(xs, 0, phi, color="#cfe0f3", lw=0, zorder=1)
    ax.plot(xs, phi, color="#2c6fbb", lw=1.5, zorder=3)
    ax.fill_between(xs, phi, 1.0, color="#f4d6d7", lw=0, zorder=1)
    ax.axhline(1.0, color="#444444", lw=0.9, zorder=2)
    # gap arrow
    xg = 3.4
    pg = 0.42 + 0.44 * (1 - np.exp(-xg / 2.2))
    ax.annotate("", xy=(xg, 1.0), xytext=(xg, pg),
                arrowprops=dict(arrowstyle="<->", lw=0.9, color="#8a2f33"))
    ax.text(1.60, 0.865, "unconfirmed\ndefects count as\nfalse alarms",
            fontsize=7.6, linespacing=1.12, va="center", ha="center", color="#8a2f33")
    ax.text(0.12, 1.035, "all defects", fontsize=8.2, color="#444444")
    ax.text(5.0, 0.50, r"visible labels  $\varphi(t)$", fontsize=8.2, color="#1f4e85")
    ax.set_xlim(0, 9); ax.set_ylim(0, 1.12)
    ax.set_xticks([0, 2, 4, 6, 8])
    ax.set_xticklabels(["$t=0$d", "$t=7$d", "$t=14$d", "$t=21$d", "$t=28$d"], fontsize=8.5)
    ax.set_yticks([0, 0.5, 1.0]); ax.set_yticklabels(["0", "0.5", "1"], fontsize=8.5)
    ax.set_xlabel("deployment day", fontsize=9.5)
    ax.set_ylabel("fraction of labels visible", fontsize=9.5)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.tick_params(length=2.5, pad=2)
    fig.savefig(OUT / "fig1_problem.pdf"); plt.close(fig)



def fig_main(cells):
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 4.8), sharey=False)
    datasets = ["DeepPCB", "NEU-DET"]
    detectors = ["YOLOv8n", "YOLOv8s", "frcnn"]
    det_label = {"YOLOv8n": "YOLOv8n", "YOLOv8s": "YOLOv8s", "frcnn": "Faster R-CNN"}
    handles = []
    for i, ds in enumerate(datasets):
        for j, det in enumerate(detectors):
            ax = axes[i, j]
            key = (ds, det)
            sub = {k: v for k, v in cells.items() if (k[0], k[1]) == key and k[2] == "longtail"}
            if not sub:
                ax.set_visible(False)
                continue
            items = sorted(sub.items(), key=lambda kv: kv[1]["phi"])
            xs = [v["phi"] for _, v in items]
            for s, label in [("naive", "naive"), ("lag", "lag-corrected"), ("oracle", "oracle cal.")]:
                ys = [v[s][0] for _, v in items]
                es = [v[s][1] for _, v in items]
                ln = ax.errorbar(xs, ys, yerr=es, marker="o", ms=3.2, lw=1.2, capsize=2,
                                 color=COLS[s], label=label)
                if i == 0 and j == 0:
                    handles.append(ln)
            ax.set_title(f"{ds} / {det_label[det]}", fontsize=8.5)
            ax.set_xlabel(r"label completeness $\varphi$", fontsize=8)
            ax.grid(alpha=0.3, ls=":")
            if i == 0 and det == "frcnn":
                ax.set_xlim(0.34, 0.92)
            if j == 0:
                ax.set_ylabel("F1 at FP budget", fontsize=8)
    fig.legend(handles, ["naive", "lag-corrected", "oracle cal."],
               loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=3,
               frameon=False, fontsize=7.5, handlelength=1.8, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.97), h_pad=1.1, w_pad=0.8)
    fig.savefig(OUT / "fig2_main.pdf"); plt.close(fig)



def fig_recovery(cells):
    rows = []
    for (ds, det, mode, rd), v in cells.items():
        head = v["oracle"][0] - v["naive"][0]
        gain = v["lag"][0] - v["naive"][0]
        if head < 0.05:
            continue
        ds_s = "DP" if ds.startswith("Deep") else "NEU"
        if det == "frcnn":
            if rd == 0 and mode != "longtail":
                continue
            det_s = "R"
            mode_s = "both" if rd == 0 else ("long" if mode.startswith("long") else "unif")
        else:
            det_s = "v8n" if det.endswith("8n") else "v8s"
            mode_s = "long" if mode.startswith("long") else "unif"
        rows.append((f"{ds_s}\n{det_s}\n{mode_s}", gain / head, rd, det, ds_s, det_s))
    order = {"v8n": 0, "v8s": 1, "R": 2}
    rows.sort(key=lambda t: (t[2], t[4], order[t[5]]))
    fig, ax = plt.subplots(figsize=(7.0, 2.85))
    xs = np.arange(len(rows))
    cols = []
    hatches = []
    for r in rows:
        if r[2] == 0:
            cols.append("#2c6fbb")
        else:
            cols.append("#9ecae1")
        hatches.append("///" if r[3] == "frcnn" else "")
    bars = ax.bar(xs, [r[1] * 100 for r in rows], color=cols, width=0.65,
                  edgecolor=["#333333" if r[3] == "frcnn" else "none" for r in rows],
                  linewidth=0.5)
    for b, h in zip(bars, hatches):
        b.set_hatch(h)
    ax.axhline(100, color="#4c4c4c", ls="--", lw=0.8)
    ax.set_xticks(xs)
    ax.set_xticklabels([r[0] for r in rows], fontsize=6.6, linespacing=0.95)
    ax.set_ylabel("headroom recovered (%)")
    maxval = max([r[1] * 100 for r in rows] + [100])
    ax.set_ylim(0, max(112, maxval + 8))
    ax.grid(axis="y", alpha=0.3, ls=":")
    from matplotlib.patches import Patch
    handles = [Patch(facecolor="#2c6fbb", edgecolor="none",
                     label=r"cold start ($\varphi\approx0.40$--$0.42$)"),
               Patch(facecolor="#9ecae1", edgecolor="none",
                     label=r"near-complete ($\varphi\approx0.83$)"),
               Patch(facecolor="white", edgecolor="#333333", hatch="///",
                     label="Faster R-CNN (hatched)")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.01),
              ncol=3, frameon=False, fontsize=6.4, handlelength=1.4,
              columnspacing=0.9)
    fig.savefig(OUT / "fig3_recovery.pdf"); plt.close(fig)



def fig_budget():
    d = load("runs/neus_budget_sweep.json")
    g = defaultdict(list)
    for r in d:
        g[(r["k"], r["t"])].append(r["gap"])
    ks = sorted({k for k, _ in g})
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    for t, mk, lab in [(0, "o", "t=0 (cold start)"), (14, "s", "t=14d")]:
        ys = [st.mean(g[(k, t)]) * 100 for k in ks]
        ax.plot(ks, ys, marker=mk, ms=3.5, lw=1.2, label=lab)
    ax.axhline(0, color="#666666", lw=0.8, ls="--")
    ax.axvline(0.16, color="#c44e52", lw=1.0, ls=":")
    ax.text(0.172, 38, "equivalent\noperating point", fontsize=6.8, color="#c44e52",
            ha="left", va="center", linespacing=1.05)
    ax.set_xlabel("budget scaling $k$  ($B=k\\cdot$defects/image)")
    ax.set_ylabel("gain of lag over naive (F1 pts)")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(alpha=0.3, ls=":")
    fig.savefig(OUT / "fig4_budget.pdf"); plt.close(fig)



def fig_rule(cells):
    d = load("runs/sens_confirm.json")
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for mode, mk, lab in [("longtail", "o", "long-tailed delay"), ("uniform", "s", "uniform delay")]:
        sub = sorted([r for r in d if r["mode"] == mode], key=lambda r: r["phi"])
        ax.plot([r["phi"] for r in sub], [r["gap"] * 100 for r in sub],
                marker=mk, ms=3.2, lw=1.2, label=lab)
    ax.axhline(0, color="#666666", lw=0.8, ls="--")
    ax.axvspan(0.85, 1.0, color="#f2d0d2", alpha=0.55, lw=0)
    ax.set_xlabel(r"label completeness $\varphi$")
    ax.set_ylabel("gain of lag over naive (F1 pts)")
    ax.legend(frameon=False, fontsize=6.8, loc="upper right")
    ax.grid(alpha=0.3, ls=":")
    fig.savefig(OUT / "fig5_rule.pdf"); plt.close(fig)


# ---------------- Fig 6: QTC comparison ----------------
def fig_qtc():
    d = load("runs/qtc_full.json")
    g = defaultdict(lambda: defaultdict(list))
    for r in d:
        if r["round"] != 0:
            continue
        g[r["dataset"]][r["strategy"]].append(r["f1"])
    base = {ds: st.mean(g[ds]["naive"]) for ds in g}
    strategies = [("lag", "lag (ours)", "#2c6fbb"),
                  ("full_partial", "QTC full (partial)", "#c44e52"),
                  ("full_stale", "QTC full (stale)", "#dd8452"),
                  ("full_complete", "QTC full (complete)", "#b0b0b0")]
    fig, ax = plt.subplots(figsize=(3.3, 1.95))
    w = 0.2
    for i, (s, nm, col) in enumerate(strategies):
        for j, ds in enumerate(["dp", "neus"]):
            x = j + (i - 1.5) * w
            val = (st.mean(g[ds][s]) - base[ds]) * 100
            ax.bar(x, val, width=w * 0.95, color=col, label=nm if j == 0 else None)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["DeepPCB", "NEU-DET (S)"], fontsize=8.5)
    ax.tick_params(axis="y", labelsize=8.5)
    ax.set_ylim(0, 52)
    ax.set_ylabel("F1 gain over naive (pts)", fontsize=9.5)
    ax.grid(axis="y", alpha=0.3, ls=":")
    ax.legend(fontsize=6.4, frameon=False, ncol=2, loc="upper center",
              bbox_to_anchor=(0.5, 1.26), handlelength=1.1, columnspacing=0.7)
    fig.savefig(OUT / "fig6_qtc.pdf"); plt.close(fig)


# ---------------- Fig 7: source-selection regime map ----------------
def fig_regime():
    d = load("runs/regime_map.json")
    rows = d["rows"]
    src_color = {
        "complete_history": "#7f7f7f",
        "lag": "#2c6fbb",
        "backlog_only": "#dd8452",
        "naive": "#c44e52",
    }
    src_label = {
        "complete_history": "complete history",
        "lag": "lag",
        "backlog_only": "backlog only",
        "naive": "naive",
    }
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.0, 3.05),
                                   gridspec_kw={"width_ratios": [1.50, 1.0]})
    seen = set()
    for ds, marker, mname in [("dp", "o", "DeepPCB"), ("neus", "s", "NEU-DET")]:
        for src in ["complete_history", "lag", "backlog_only", "naive"]:
            sub = [r for r in rows if r["dataset"] == ds and r["best_source_all"] == src]
            if not sub:
                continue
            label = src_label[src] if src not in seen else None
            seen.add(src)
            ax0.scatter([r["tv_shift"] for r in sub],
                        [r["headroom_all"] * 100 for r in sub],
                        marker=marker, s=24, color=src_color[src],
                        edgecolor="white", linewidth=0.45, label=label, alpha=0.95)
    tv_med = d["summary"]["tv_shift_median"]
    hd_med = d["summary"]["headroom_all_median"] * 100
    ax0.axvline(tv_med, color="#888888", lw=0.7, ls="--")
    ax0.axhline(hd_med, color="#888888", lw=0.7, ls="--")
    ax0.set_xlabel("calibration-deployment score shift (TV)", fontsize=8.8)
    ax0.set_ylabel("headroom over naive (F1 pts)", fontsize=8.8)
    ax0.tick_params(labelsize=8.3)
    ax0.grid(alpha=0.25, ls=":")
    from matplotlib.lines import Line2D
    legend_handles, legend_labels = [], []
    for src in ["complete_history", "lag", "backlog_only", "naive"]:
        legend_handles.append(Line2D([], [], marker="o", ls="", color=src_color[src],
                                     ms=4.0, label=src_label[src]))
        legend_labels.append(src_label[src])
    legend_handles += [Line2D([], [], marker="o", ls="", color="#555555", ms=4.0, label="DeepPCB"),
                       Line2D([], [], marker="s", ls="", color="#555555", ms=4.0, label="NEU-DET")]
    legend_labels += ["DeepPCB", "NEU-DET"]

    import numpy as np
    groups = ["dp_cold", "dp_near", "neus_cold", "neus_near"]
    labels = ["DP\ncold", "DP\nnear", "NEU\ncold", "NEU\nnear"]
    bottom = np.zeros(len(groups))
    for src in ["lag", "backlog_only", "naive"]:
        vals = []
        for g in groups:
            rec = next(x for x in d["summary"]["by_regime"] if x["group"] == g)
            vals.append(rec["selected_counts"].get(src, 0))
        vals = np.asarray(vals)
        ax1.bar(range(len(groups)), vals, bottom=bottom, width=0.64,
                color=src_color[src], label=src_label[src])
        for i, v in enumerate(vals):
            if v > 0:
                ax1.text(i, bottom[i] + v / 2.0, str(int(v)), ha="center",
                         va="center", fontsize=8.0,
                         color="white" if src != "naive" else "white")
        bottom += vals
    ax1.set_xticks(range(len(groups)))
    ax1.set_xticklabels(labels, fontsize=8.1)
    ax1.set_ylim(0, 18)
    ax1.set_ylabel("selected source (cells)", fontsize=8.8)
    ax1.tick_params(axis="y", labelsize=8.3)
    ax1.grid(axis="y", alpha=0.25, ls=":")
    fig.legend(legend_handles, legend_labels, frameon=False, fontsize=8.0,
               ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.025),
               handlelength=1.0, columnspacing=1.0)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.88], w_pad=1.2)
    fig.savefig(OUT / "fig7_regime.pdf"); plt.close(fig)


if __name__ == "__main__":
    cells = cell_stats()
    (ROOT / "runs" / "figure_source_cells.json").write_text(
        json.dumps({f"{k[0]}|{k[1]}|{k[2]}|{k[3]}": v for k, v in cells.items()},
                   ensure_ascii=False, indent=1), encoding="utf-8")
    fig_problem()
    fig_main(cells)
    fig_recovery(cells)
    fig_budget()
    fig_rule(cells)
    fig_qtc()
    fig_regime()
    for f in sorted(OUT.glob("*.pdf")):
        print(f"{f.name}  {f.stat().st_size//1024} KB")
