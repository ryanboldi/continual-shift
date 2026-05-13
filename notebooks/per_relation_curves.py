"""Per-relation belief-shift curves with 5 datapoints per line.

A 2x3 grid: regime (LoRA / Full-Parameter) x method (ICL / SFT / Distill).
Each panel has 8 lines (one per relation) showing mean p_round2 at 5 evidence
levels:
  - ICL: N in {0, 1, 3, 10, 30}.
  - SFT / Distill: step in {0, 5, 25, 50, 100} (subsampled to 5 to match ICL).

Shared axes: x = Round 2 paraphrase exposures on log scale; y = mean p_round2.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "results"
DATA = REPO / "data"
OUT = REPO / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 7,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

RELATIONS = ["color", "habitat", "size", "diet", "sound", "lifespan", "motion", "sociality"]
RELATION_COLORS = dict(zip(RELATIONS, plt.cm.tab10.colors))
EXPOSURES_PER_STEP = 2

ICL_N_VALUES = [0, 1, 3, 10, 30]
WT_STEPS = [0, 5, 25, 50, 100]
XLIM = (0.5, 220.0)


def load(p):
    if not p.exists():
        return []
    return [json.loads(l) for l in open(p) if l.strip()]


def per_rel_at(rows, xkey, x, facts_meta):
    out = defaultdict(list)
    for r in rows:
        if int(r[xkey]) != x:
            continue
        rel = facts_meta.get(r["fact_id"], {}).get("relation")
        if rel is None:
            continue
        out[rel].append(r["p_round2"])
    return {rel: float(np.mean(out[rel])) if out.get(rel) else float("nan") for rel in RELATIONS}


def plot_panel(ax, rows, xkey, x_values, exposures_per_x, facts_meta, title):
    if not rows:
        ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title)
        return
    series = {rel: [] for rel in RELATIONS}
    for x in x_values:
        means = per_rel_at(rows, xkey, x, facts_meta)
        for rel in RELATIONS:
            series[rel].append(means[rel])

    xs_plot = [(x * exposures_per_x) if x > 0 else 0.5 for x in x_values]
    for rel in RELATIONS:
        ax.plot(xs_plot, series[rel], "-o", color=RELATION_COLORS[rel], lw=1.3, ms=3.5, label=rel)

    ax.set_xscale("log")
    ax.set_xlim(*XLIM)
    ax.set_ylim(-0.03, 1.05)
    ax.set_title(title)
    ax.grid(alpha=0.25, lw=0.5)


def main():
    facts_meta = {f["id"]: f for f in json.load(open(DATA / "facts.json"))["facts"]}
    e1 = load(RES / "exp1.jsonl"); e2 = load(RES / "exp2.jsonl"); e3 = load(RES / "exp3.jsonl")
    e1ft = load(RES / "exp1_ft.jsonl"); e2ft = load(RES / "exp2_ft.jsonl"); e3ft = load(RES / "exp3_ft.jsonl")

    fig, axes = plt.subplots(2, 3, figsize=(11.0, 5.4), sharex=True, sharey=True)

    # Row 0: LoRA
    plot_panel(axes[0, 0], e2,   "N",    ICL_N_VALUES, 1,                  facts_meta, "(a) LoRA  --  ICL")
    plot_panel(axes[0, 1], e1,   "step", WT_STEPS,     EXPOSURES_PER_STEP, facts_meta, "(b) LoRA  --  SFT")
    plot_panel(axes[0, 2], e3,   "step", WT_STEPS,     EXPOSURES_PER_STEP, facts_meta, "(c) LoRA  --  Distill")
    # Row 1: Full-parameter
    plot_panel(axes[1, 0], e2ft, "N",    ICL_N_VALUES, 1,                  facts_meta, "(d) Full-Param  --  ICL")
    plot_panel(axes[1, 1], e1ft, "step", WT_STEPS,     EXPOSURES_PER_STEP, facts_meta, "(e) Full-Param  --  SFT")
    plot_panel(axes[1, 2], e3ft, "step", WT_STEPS,     EXPOSURES_PER_STEP, facts_meta, "(f) Full-Param  --  Distill")

    # Axis labels (shared)
    for ax in axes[1, :]:
        ax.set_xlabel("Round 2 paraphrase exposures")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"mean $p_{\mathrm{round2}}$")

    # One legend across all panels, placed below
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=8, frameon=False, bbox_to_anchor=(0.5, -0.02))

    fig.tight_layout(pad=0.7, w_pad=0.8, h_pad=0.9, rect=[0, 0.04, 1, 1])
    fig.savefig(OUT / "fig_per_relation_curves.pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig_per_relation_curves.png", bbox_inches="tight", dpi=200)
    print(f"wrote {OUT / 'fig_per_relation_curves.pdf'}")


if __name__ == "__main__":
    main()
