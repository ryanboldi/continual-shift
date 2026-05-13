"""Replace the depth-of-knowledge bar chart with a violin plot.

Two side-by-side panels (LoRA, Full-Parameter), four violins per panel
(training probe + 3 held-out probes). Y axis = p_round2 in [0, 1] across
n=30 facts per condition.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "results"
OUT = REPO / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

PROBES = ["training", "hop1", "hop2", "hop3"]
LABELS = ["training\nprobe", "Q\\&A\n(hop1)", "rel.\\ clause\n(hop2)", "indirect\n(hop3)"]


def load(name):
    p = RES / f"exp_depth_{name}.jsonl"
    if not p.exists():
        return []
    return [json.loads(l) for l in open(p) if l.strip()]


def grouped(rows):
    by_probe = defaultdict(list)
    for r in rows:
        by_probe[r["probe"]].append(r["p_round2"])
    return [np.array(by_probe[p]) for p in PROBES]


def panel(ax, rows, title, color):
    if not rows:
        ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title)
        return
    data = grouped(rows)
    positions = np.arange(len(PROBES))
    parts = ax.violinplot(
        data, positions=positions, widths=0.7, showmeans=False, showmedians=True, showextrema=False,
    )
    for body in parts["bodies"]:
        body.set_facecolor(color)
        body.set_edgecolor("black")
        body.set_linewidth(0.7)
        body.set_alpha(0.55)
    if "cmedians" in parts:
        parts["cmedians"].set_color("black")
        parts["cmedians"].set_linewidth(1.2)

    # Overlay individual fact dots
    rng = np.random.RandomState(0)
    for xi, g in zip(positions, data):
        jitter = rng.uniform(-0.06, 0.06, size=len(g))
        ax.scatter(xi + jitter, g, s=8, alpha=0.55, color="black", zorder=3)

    # Mean as a small horizontal tick
    for xi, g in zip(positions, data):
        ax.plot([xi - 0.18, xi + 0.18], [g.mean(), g.mean()], "-", color="white", lw=2.0, zorder=4)
        ax.plot([xi - 0.18, xi + 0.18], [g.mean(), g.mean()], "-", color=color, lw=1.4, zorder=5)

    ax.set_xticks(positions); ax.set_xticklabels(LABELS)
    ax.set_ylim(-0.03, 1.05); ax.set_title(title)
    ax.grid(axis="y", alpha=0.25, lw=0.5)


def main():
    lora_rows = load("lora"); ft_rows = load("ft")
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.2), sharey=True)
    panel(axes[0], lora_rows, "(a) LoRA", "#1f77b4")
    panel(axes[1], ft_rows,   "(b) Full-Parameter", "#d62728")
    axes[0].set_ylabel(r"$p_{\mathrm{round2}}$ at end of training  ($n=30$ facts)")

    # Legend explaining the marks
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor="#888888", edgecolor="black", alpha=0.55, label="distribution (violin)"),
        Line2D([0], [0], marker="o", color="black", linestyle="None", markersize=4, label="individual fact"),
        Line2D([0], [0], color="black", lw=1.2, label="median"),
        Line2D([0], [0], color="#888888", lw=1.4, label="mean"),
    ]
    axes[1].legend(handles=legend_handles, loc="lower left", frameon=False, fontsize=7)

    fig.tight_layout(pad=0.6, w_pad=1.0)
    fig.savefig(OUT / "fig_depth.pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig_depth.png", bbox_inches="tight", dpi=200)
    print(f"wrote {OUT / 'fig_depth.pdf'}")


if __name__ == "__main__":
    main()
