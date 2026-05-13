"""Per-relation ease-of-change plot.

For each of the 8 relations, compute mean p_round2 at the first non-baseline
evidence level (N=1 for ICL; step 5 for SFT and Distill), grouped by method,
in both regimes. Saved to figures/fig_per_relation_ease.{pdf,png}.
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
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

C_ICL = "#888888"
C_SFT = "#1f77b4"
C_DIS = "#d62728"

RELATIONS = ["color", "habitat", "size", "diet", "sound", "lifespan", "motion", "sociality"]


def load(p):
    if not p.exists():
        return []
    return [json.loads(l) for l in open(p) if l.strip()]


def per_relation_at(rows, xkey, target_x, facts_meta, pkey="p_round2"):
    out = defaultdict(list)
    for r in rows:
        if int(r[xkey]) != target_x:
            continue
        rel = facts_meta.get(r["fact_id"], {}).get("relation")
        if rel is None:
            continue
        out[rel].append(r[pkey])
    return {rel: float(np.mean(out.get(rel, [0]))) if out.get(rel) else float("nan") for rel in RELATIONS}


def panel(ax, e1, e2, e3, facts_meta, title):
    icl = per_relation_at(e2, "N", 1, facts_meta)
    sft = per_relation_at(e1, "step", 5, facts_meta)
    dis = per_relation_at(e3, "step", 5, facts_meta)

    # Sort relations by ICL difficulty (worst-flipping first, so eye reads stubborn -> easy)
    order = sorted(RELATIONS, key=lambda r: icl[r])

    x = np.arange(len(order))
    width = 0.27
    ax.bar(x - width, [icl[r] for r in order], width, color=C_ICL, edgecolor="black", lw=0.4, label="ICL  (N=1)")
    ax.bar(x,         [sft[r] for r in order], width, color=C_SFT, edgecolor="black", lw=0.4, label="SFT  (step 5)")
    ax.bar(x + width, [dis[r] for r in order], width, color=C_DIS, edgecolor="black", lw=0.4, label="Distill  (step 5)")

    ax.set_xticks(x)
    ax.set_xticklabels(order, rotation=25, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(r"mean $p_{\mathrm{round2}}$ at first evidence point")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25, lw=0.5)
    ax.axhline(0.5, color="black", lw=0.6, ls="--", alpha=0.5)
    ax.legend(frameon=False, loc="lower right")


def main():
    facts_meta = {f["id"]: f for f in json.load(open(DATA / "facts.json"))["facts"]}
    e1 = load(RES / "exp1.jsonl"); e2 = load(RES / "exp2.jsonl"); e3 = load(RES / "exp3.jsonl")
    e1ft = load(RES / "exp1_ft.jsonl"); e2ft = load(RES / "exp2_ft.jsonl"); e3ft = load(RES / "exp3_ft.jsonl")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.6), sharey=True)
    panel(axes[0], e1, e2, e3, facts_meta, "(a) LoRA")
    panel(axes[1], e1ft, e2ft, e3ft, facts_meta, "(b) Full-Parameter")
    axes[1].set_ylabel("")

    fig.tight_layout(pad=0.6, w_pad=1.0)
    fig.savefig(OUT / "fig_per_relation_ease.pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig_per_relation_ease.png", bbox_inches="tight", dpi=200)
    print(f"wrote {OUT / 'fig_per_relation_ease.pdf'}")


if __name__ == "__main__":
    main()
