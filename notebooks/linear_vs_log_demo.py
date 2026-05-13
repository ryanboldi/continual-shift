"""Compare log-x vs linear-x for the unified headline figure."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "results"
OUT = REPO / "figures"

EXPOSURES_PER_STEP = 2
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def load(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def med(rows, xkey, mult, pkey="p_round2"):
    by_x = defaultdict(list)
    for r in rows:
        by_x[int(r[xkey])].append(r[pkey])
    xs = sorted(by_x)
    return [x * mult for x in xs], [float(np.median(by_x[x])) for x in xs], [float(np.quantile(by_x[x], 0.25)) for x in xs], [float(np.quantile(by_x[x], 0.75)) for x in xs]


def panel(ax, scale, title):
    e1 = load(RES / "exp1.jsonl"); e2 = load(RES / "exp2.jsonl"); e3 = load(RES / "exp3.jsonl")
    for rows, xkey, mult, color, marker, label in [
        (e2, "N", 1, "#888888", "-o", "ICL"),
        (e1, "step", EXPOSURES_PER_STEP, "#1f77b4", "-s", "SFT"),
        (e3, "step", EXPOSURES_PER_STEP, "#9467bd", "-^", "Distill"),
    ]:
        xs, m, lo, hi = med(rows, xkey, mult)
        ax.fill_between(xs, lo, hi, color=color, alpha=0.18, lw=0)
        ax.plot(xs, m, marker, color=color, lw=1.5, ms=4, label=label)
    ax.set_xlim(0, 220) if scale == "linear" else ax.set_xlim(0.7, 220)
    if scale == "log": ax.set_xscale("log")
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlabel("Round 2 paraphrase exposures")
    ax.set_ylabel(r"median $p_{\mathrm{round2}}$")
    ax.set_title(title)
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(frameon=False, loc="lower right")


fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.0))
panel(axes[0], "log", "(a) log x-axis  (current)")
panel(axes[1], "linear", "(b) linear x-axis  (alternative)")
fig.tight_layout(pad=0.6, w_pad=1.0)
fig.savefig(OUT / "fig_log_vs_linear_demo.png", bbox_inches="tight", dpi=200)
print("wrote", OUT / "fig_log_vs_linear_demo.png")
