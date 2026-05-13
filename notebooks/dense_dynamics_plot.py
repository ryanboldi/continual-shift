"""Dense-eval headline figure showing what happens between exposure 1 and 10.

Combines the dense-eval data (eval_every=1, 30 facts) for SFT and Distill with
the existing ICL sweep. Same visual style as the main headline figure but with
intermediate datapoints filled in.

Writes figures/fig_dense_dynamics.{pdf,png}.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "notebooks"))
from paper_style import COLORS, apply_style, panel_setup

RES = REPO / "results"
MEDIA = REPO / "figures"

apply_style()

EXPOSURES_PER_STEP = 2
XLIM = (0.7, 80.0)  # zoomed to where the action is
YLIM = (-0.03, 1.05)


def load(p):
    if not p.exists():
        return []
    return [json.loads(l) for l in open(p) if l.strip()]


def med(rows, xkey, mult):
    by_x = defaultdict(list)
    for r in rows:
        by_x[int(r[xkey])].append(r["p_round2"])
    xs = sorted(by_x)
    expo, m, lo, hi = [], [], [], []
    for x in xs:
        ex = (x * mult) if x > 0 else 0.7
        v = np.array(by_x[x])
        expo.append(ex); m.append(float(np.median(v)))
        lo.append(float(np.quantile(v, 0.25))); hi.append(float(np.quantile(v, 0.75)))
    return expo, m, lo, hi


def panel(ax, icl, sft_dense, distill_dense, title):
    panel_setup(ax)
    for rows, xkey, mult, color, marker, label in [
        (icl,           "N",    1,                  COLORS["ICL"],    "o", "ICL"),
        (sft_dense,     "step", EXPOSURES_PER_STEP, COLORS["SFT"],    "s", "SFT  (dense)"),
        (distill_dense, "step", EXPOSURES_PER_STEP, COLORS["ARGMAX"], "^", "Distill  (dense)"),
    ]:
        if not rows: continue
        xs, m, lo, hi = med(rows, xkey, mult)
        ax.fill_between(xs, lo, hi, color=color, alpha=0.18, linewidth=0)
        ax.plot(xs, m, marker=marker, color=color, linewidth=5, markersize=10, label=label)
    ax.set_xscale("log"); ax.set_xlim(*XLIM); ax.set_ylim(*YLIM)
    ax.set_xlabel("Round 2 paraphrase exposures")
    ax.set_title(title); ax.legend(loc="lower right", frameon=False)


def main():
    # ICL data is from the main run (no dense version needed; N already has 5 points)
    e2 = load(RES / "exp2.jsonl")
    e2ft = load(RES / "exp2_ft.jsonl")
    # Dense SFT and Distill (30 facts, eval_every=1, max_steps=20 -> exposures 0,2,4,...,40)
    sft_lora_d  = load(RES / "exp1_dense_lora.jsonl")
    sft_ft_d    = load(RES / "exp1_dense_ft.jsonl")
    dis_lora_d  = load(RES / "exp3_dense_lora.jsonl")
    dis_ft_d    = load(RES / "exp3_dense_ft.jsonl")

    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
    panel(axes[0], e2,   sft_lora_d, dis_lora_d, "(a) LoRA Round 1  (n=30 dense)")
    panel(axes[1], e2ft, sft_ft_d,   dis_ft_d,   "(b) Full-Parameter Round 1  (n=30 dense)")
    axes[0].set_ylabel(r"median $p_{\mathrm{round2}}$")

    fig.tight_layout(pad=1.0, w_pad=1.5)
    fig.savefig(MEDIA / "fig_dense_dynamics.pdf")
    fig.savefig(MEDIA / "fig_dense_dynamics.png", dpi=200)
    plt.close(fig)
    print(f"wrote {MEDIA / 'fig_dense_dynamics.pdf'}")


if __name__ == "__main__":
    main()
