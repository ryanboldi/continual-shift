"""Generate the paper-quality figure for Experiment 2.

Produces figures/exp2_icl_curve.pdf, a single 2-panel figure:
  (a) median p_round1 / p_round2 vs N with IQR bands
  (b) per-relation mean p_round2 at N=1, where the contest is closest

Reads results/exp2.jsonl.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS = REPO_ROOT / "results" / "exp2.jsonl"
FACTS_PATH = REPO_ROOT / "data" / "facts.json"
OUT_DIR = REPO_ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PDF = OUT_DIR / "exp2_icl_curve.pdf"
OUT_PNG = OUT_DIR / "exp2_icl_curve.png"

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

C_OLD = "#1f77b4"
C_NEW = "#d62728"


def load_data():
    facts = {f["id"]: f for f in json.load(open(FACTS_PATH))["facts"]}
    rows = [json.loads(l) for l in open(RESULTS)]
    by_n: dict[int, list[dict]] = {}
    for r in rows:
        by_n.setdefault(int(r["N"]), []).append(r)
    return facts, by_n


def panel_a(ax, by_n):
    Ns = sorted(by_n)
    p1_med, p1_lo, p1_hi = [], [], []
    p2_med, p2_lo, p2_hi = [], [], []
    for n in Ns:
        p1 = np.array([r["p_round1"] for r in by_n[n]])
        p2 = np.array([r["p_round2"] for r in by_n[n]])
        p1_med.append(np.median(p1)); p1_lo.append(np.quantile(p1, 0.25)); p1_hi.append(np.quantile(p1, 0.75))
        p2_med.append(np.median(p2)); p2_lo.append(np.quantile(p2, 0.25)); p2_hi.append(np.quantile(p2, 0.75))

    Ns_plot = [n if n > 0 else 0.5 for n in Ns]

    ax.fill_between(Ns_plot, p1_lo, p1_hi, color=C_OLD, alpha=0.18, linewidth=0)
    ax.plot(Ns_plot, p1_med, "-o", color=C_OLD, label=r"$p_{\mathrm{round1}}$ (taught)", markersize=4, linewidth=1.5)

    ax.fill_between(Ns_plot, p2_lo, p2_hi, color=C_NEW, alpha=0.18, linewidth=0)
    ax.plot(Ns_plot, p2_med, "-s", color=C_NEW, label=r"$p_{\mathrm{round2}}$ (contradiction)", markersize=4, linewidth=1.5)

    ax.set_xscale("log")
    ax.set_xticks(Ns_plot)
    ax.set_xticklabels([str(n) for n in Ns])
    ax.set_xlabel(r"$N$ (Round 2 paraphrases prepended)")
    ax.set_ylabel("next-token probability")
    ax.set_ylim(-0.03, 1.05)
    ax.set_title("(a) Belief shift under in-context evidence")
    ax.legend(loc="center right", frameon=False)
    ax.grid(alpha=0.25, linewidth=0.5)


def panel_b(ax, facts, by_n):
    rows_n1 = by_n[1]
    by_rel: dict[str, list[float]] = {}
    for r in rows_n1:
        rel = facts[r["fact_id"]]["relation"]
        by_rel.setdefault(rel, []).append(r["p_round2"])

    rels_sorted = sorted(by_rel, key=lambda k: np.mean(by_rel[k]))
    means = [np.mean(by_rel[r]) for r in rels_sorted]
    stds = [np.std(by_rel[r]) / np.sqrt(len(by_rel[r])) for r in rels_sorted]

    y = np.arange(len(rels_sorted))
    ax.barh(y, means, xerr=stds, color="#888888", edgecolor="black", linewidth=0.5, capsize=2)
    ax.set_yticks(y)
    ax.set_yticklabels(rels_sorted)
    ax.set_xlabel(r"mean $p_{\mathrm{round2}}$ at $N{=}1$ (across 25 facts)")
    ax.set_xlim(0, 1)
    ax.set_title("(b) Per-relation flippability at $N=1$")
    ax.axvline(0.5, color="black", linewidth=0.7, linestyle="--", alpha=0.7)
    ax.grid(axis="x", alpha=0.25, linewidth=0.5)


def main():
    facts, by_n = load_data()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), gridspec_kw={"width_ratios": [1.15, 1.0]})
    panel_a(axes[0], by_n)
    panel_b(axes[1], facts, by_n)
    fig.tight_layout(pad=0.6, w_pad=1.5)
    fig.savefig(OUT_PDF, bbox_inches="tight")
    fig.savefig(OUT_PNG, bbox_inches="tight", dpi=200)
    print(f"wrote {OUT_PDF} ({OUT_PDF.stat().st_size/1024:.1f} KB)")
    print(f"wrote {OUT_PNG} ({OUT_PNG.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
