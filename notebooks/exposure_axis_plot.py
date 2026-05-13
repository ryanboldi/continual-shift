"""Cross-experiment figure on a shared 'Round-2 paraphrase exposures' x-axis.

ICL exposures = N. SFT/Distill exposures = 2 * step (two paraphrase samples per
micro-batch with c4_mix_ratio=0.5 and micro_batch_size=4).
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "results"
MEDIA = REPO / "figures"
MEDIA.mkdir(parents=True, exist_ok=True)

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
    "figure.dpi": 150,
})

C_ICL = "#888888"
C_SFT_LORA = "#1f77b4"
C_DIS_LORA = "#d62728"
C_SFT_FT = "#2ca02c"
C_DIS_FT = "#9467bd"


def load(p):
    if not p.exists():
        return []
    return [json.loads(l) for l in open(p) if l.strip()]


def median_traj(rows, xkey, exposures_per_x):
    by_x = defaultdict(list)
    for r in rows:
        by_x[int(r[xkey])].append(r["p_round2"])
    xs = sorted(by_x)
    expo = [x * exposures_per_x for x in xs]
    med = [float(np.median(by_x[x])) for x in xs]
    lo = [float(np.quantile(by_x[x], 0.25)) for x in xs]
    hi = [float(np.quantile(by_x[x], 0.75)) for x in xs]
    return expo, med, lo, hi


def plot(panels):
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.0), sharey=True)

    e1 = load(RES / "exp1.jsonl")
    e2 = load(RES / "exp2.jsonl")
    e3 = load(RES / "exp3.jsonl")
    e1ft = load(RES / "exp1_ft.jsonl")
    e2ft = load(RES / "exp2_ft.jsonl")
    e3ft = load(RES / "exp3_ft.jsonl")

    for ax, (icl, sft, dis, label) in zip(axes, panels):
        if icl:
            xs, m, l, h = median_traj(icl, "N", 1)
            ax.fill_between(xs, l, h, color=C_ICL, alpha=0.18, lw=0)
            ax.plot(xs, m, "-o", color=C_ICL, ms=4, lw=1.4, label="ICL")
        if sft:
            xs, m, l, h = median_traj(sft, "step", 2)
            ax.fill_between(xs, l, h, color=C_SFT_LORA if "LoRA" in label else C_SFT_FT, alpha=0.18, lw=0)
            ax.plot(xs, m, "-s", color=C_SFT_LORA if "LoRA" in label else C_SFT_FT, ms=3, lw=1.4, label="SFT")
        if dis:
            xs, m, l, h = median_traj(dis, "step", 2)
            ax.fill_between(xs, l, h, color=C_DIS_LORA if "LoRA" in label else C_DIS_FT, alpha=0.18, lw=0)
            ax.plot(xs, m, "-^", color=C_DIS_LORA if "LoRA" in label else C_DIS_FT, ms=3, lw=1.4, label="Distill (1 unique str)")
        ax.set_xlabel("Round 2 paraphrase exposures")
        ax.set_xscale("log")
        ax.set_ylim(-0.03, 1.05)
        ax.set_title(label)
        ax.grid(alpha=0.25, lw=0.5)
        ax.legend(frameon=False, loc="lower right")

    axes[0].set_ylabel(r"median $p_{\mathrm{round2}}$")

    fig.tight_layout(pad=0.6, w_pad=1.0)
    fig.savefig(MEDIA / "fig_exposures_axis.pdf", bbox_inches="tight")
    fig.savefig(MEDIA / "fig_exposures_axis.png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"wrote {MEDIA / 'fig_exposures_axis.pdf'}")


def main():
    panels = [
        (load(RES / "exp2.jsonl"), load(RES / "exp1.jsonl"), load(RES / "exp3.jsonl"), "(a) LoRA"),
        (load(RES / "exp2_ft.jsonl"), load(RES / "exp1_ft.jsonl"), load(RES / "exp3_ft.jsonl"), "(b) Full-Parameter"),
    ]
    plot(panels)


if __name__ == "__main__":
    main()
