"""Unified-axis figures for the restructured paper.

Every figure has:
  - x-axis = "Round 2 paraphrase exposures" (log scale), same range across panels.
    ICL exposure = N. SFT/Distill exposure = 2 * step (2 paraphrase samples per
    micro-batch with c4_mix_ratio=0.5 and micro_batch_size=4).
  - y-axis = p_round2 in [0, 1], same range across panels.

Outputs into figures/:
  fig_exp1_compare.{pdf,png}   Exp 1 LoRA vs FT (shared axes)
  fig_exp2_compare.{pdf,png}   Exp 2 LoRA vs FT (shared axes)
  fig_exp3_compare.{pdf,png}   Exp 3 LoRA vs FT (shared axes)
  fig_unified_headline.{pdf,png}  All three experiments, both regimes, on one set of axes
  fig_unified_difficulty.{pdf,png}  Per-fact difficulty across regimes (LoRA vs FT)
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "results"
MEDIA = REPO / "figures"
MEDIA.mkdir(parents=True, exist_ok=True)

EXPOSURES_PER_STEP = 2  # micro_batch=4, c4_mix=0.5 -> 2 paraphrase samples per step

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

C_LORA = "#1f77b4"
C_FT = "#d62728"
C_OLD = "#888888"
C_ICL_LORA = "#1f77b4"
C_ICL_FT = "#d62728"
C_SFT_LORA = "#1f77b4"
C_SFT_FT = "#d62728"
C_DIS_LORA = "#9467bd"
C_DIS_FT = "#e377c2"

# Paraphrase-exposure axis range (shared across all comparison figures).
XLIM = (0.7, 220.0)
YLIM = (-0.03, 1.05)


def load(p):
    if not p.exists():
        return []
    return [json.loads(l) for l in open(p) if l.strip()]


def by_x(rows, key):
    out = defaultdict(list)
    for r in rows:
        out[int(r[key])].append(r)
    return out


def med_iqr_traj(rows, xkey, exposures_per_x, pkey="p_round2"):
    bx = by_x(rows, xkey)
    xs = sorted(bx)
    expo = []
    med, lo, hi = [], [], []
    for x in xs:
        # Skip x=0 entirely on log axis; instead place baselines at exposure=0.7 (left edge)
        ex = x * exposures_per_x
        if ex <= 0:
            ex = 0.7  # snap to xlim left edge for visual baseline marker
        expo.append(ex)
        v = np.array([r[pkey] for r in bx[x] if pkey in r])
        med.append(float(np.median(v)))
        lo.append(float(np.quantile(v, 0.25)))
        hi.append(float(np.quantile(v, 0.75)))
    return expo, med, lo, hi


def plot_panel(ax, rows, xkey, exposures_per_step, color, label, marker="-o", show_p1=False):
    if not rows:
        return
    xs, m, lo, hi = med_iqr_traj(rows, xkey, exposures_per_step, "p_round2")
    ax.fill_between(xs, lo, hi, color=color, alpha=0.18, lw=0)
    ax.plot(xs, m, marker, color=color, lw=1.5, ms=4, label=label)
    if show_p1:
        xs1, m1, _, _ = med_iqr_traj(rows, xkey, exposures_per_step, "p_round1")
        ax.plot(xs1, m1, ":", color=color, lw=1.0, alpha=0.7, label=label.replace("$p_{\\mathrm{round2}}$", "$p_{\\mathrm{round1}}$"))


def style_axes(ax, title=None):
    ax.set_xscale("log")
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    ax.set_xlabel("Round 2 paraphrase exposures")
    ax.grid(alpha=0.25, lw=0.5)
    if title:
        ax.set_title(title)


def fig_exp_compare(name, rows_lora, rows_ft, xkey, exposures_per_x, title_a, title_b):
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.0), sharey=True)
    style_axes(axes[0], title_a); axes[0].set_ylabel(r"median $p_{\mathrm{round2}}$ (IQR shaded)")
    style_axes(axes[1], title_b)

    plot_panel(axes[0], rows_lora, xkey, exposures_per_x, C_LORA, "median $p_{\\mathrm{round2}}$")
    plot_panel(axes[1], rows_ft, xkey, exposures_per_x, C_FT, "median $p_{\\mathrm{round2}}$")
    axes[0].legend(frameon=False, loc="lower right")
    axes[1].legend(frameon=False, loc="lower right")

    fig.tight_layout(pad=0.6, w_pad=1.1)
    fig.savefig(MEDIA / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(MEDIA / f"{name}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"wrote {name}")


def fig_unified_headline():
    """Single figure: ICL + SFT + Distill, both regimes, all on a shared axis."""
    e1 = load(RES / "exp1.jsonl"); e2 = load(RES / "exp2.jsonl"); e3 = load(RES / "exp3.jsonl")
    e1ft = load(RES / "exp1_ft.jsonl"); e2ft = load(RES / "exp2_ft.jsonl"); e3ft = load(RES / "exp3_ft.jsonl")

    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.2), sharey=True)
    for ax in axes:
        style_axes(ax)
        ax.set_ylabel("")  # only left
    axes[0].set_ylabel(r"median $p_{\mathrm{round2}}$")

    # Panel (a): LoRA
    plot_panel(axes[0], e2, "N", 1, C_OLD, "ICL", marker="-o")
    plot_panel(axes[0], e1, "step", EXPOSURES_PER_STEP, C_SFT_LORA, "SFT", marker="-s")
    plot_panel(axes[0], e3, "step", EXPOSURES_PER_STEP, C_DIS_LORA, "Distill", marker="-^")
    axes[0].set_title("(a) LoRA Round 1")
    axes[0].legend(frameon=False, loc="lower right")

    # Panel (b): Full-Parameter
    plot_panel(axes[1], e2ft, "N", 1, C_OLD, "ICL", marker="-o")
    plot_panel(axes[1], e1ft, "step", EXPOSURES_PER_STEP, C_SFT_FT, "SFT", marker="-s")
    plot_panel(axes[1], e3ft, "step", EXPOSURES_PER_STEP, C_DIS_FT, "Distill", marker="-^")
    axes[1].set_title("(b) Full-Parameter Round 1")
    axes[1].legend(frameon=False, loc="lower right")

    fig.tight_layout(pad=0.6, w_pad=1.1)
    fig.savefig(MEDIA / "fig_unified_headline.pdf", bbox_inches="tight")
    fig.savefig(MEDIA / "fig_unified_headline.png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("wrote fig_unified_headline")


def fig_unified_difficulty():
    """LoRA-vs-FT per-fact final p_round2 scatter for SFT and Distill."""
    e1 = load(RES / "exp1.jsonl"); e1ft = load(RES / "exp1_ft.jsonl")
    e3 = load(RES / "exp3.jsonl"); e3ft = load(RES / "exp3_ft.jsonl")

    def per_fact_final(rows):
        out = defaultdict(list)
        for r in rows:
            out[r["fact_id"]].append(r)
        return {fid: max(rs, key=lambda r: r["step"])["p_round2"] for fid, rs in out.items()}

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.2), sharey=True, sharex=True)
    for ax in axes:
        ax.set_xlim(0.5, 1.02); ax.set_ylim(0.5, 1.02)
        ax.plot([0, 1], [0, 1], "k--", lw=0.7, alpha=0.5)
        ax.set_xlabel(r"final $p_{\mathrm{round2}}$  (LoRA)")
        ax.grid(alpha=0.25, lw=0.5)
    axes[0].set_ylabel(r"final $p_{\mathrm{round2}}$  (Full-Param)")

    pf1, pf1ft = per_fact_final(e1), per_fact_final(e1ft)
    common = sorted(set(pf1) & set(pf1ft))
    xs = [pf1[f] for f in common]; ys = [pf1ft[f] for f in common]
    axes[0].scatter(xs, ys, s=10, alpha=0.55, color=C_SFT_FT)
    if xs and len(set(xs)) > 1 and len(set(ys)) > 1:
        rho, _ = spearmanr(xs, ys)
        axes[0].set_title(f"(a) SFT  $\\rho={rho:.2f}$  n={len(xs)}")
    else:
        axes[0].set_title(f"(a) SFT  n={len(xs)}")

    pf3, pf3ft = per_fact_final(e3), per_fact_final(e3ft)
    common = sorted(set(pf3) & set(pf3ft))
    xs = [pf3[f] for f in common]; ys = [pf3ft[f] for f in common]
    axes[1].scatter(xs, ys, s=10, alpha=0.55, color=C_DIS_FT)
    if xs and len(set(xs)) > 1 and len(set(ys)) > 1:
        rho, _ = spearmanr(xs, ys)
        axes[1].set_title(f"(b) Distill  $\\rho={rho:.2f}$  n={len(xs)}")
    else:
        axes[1].set_title(f"(b) Distill  n={len(xs)}")

    fig.tight_layout(pad=0.6, w_pad=1.0)
    fig.savefig(MEDIA / "fig_unified_difficulty.pdf", bbox_inches="tight")
    fig.savefig(MEDIA / "fig_unified_difficulty.png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("wrote fig_unified_difficulty")


def main():
    e1 = load(RES / "exp1.jsonl"); e2 = load(RES / "exp2.jsonl"); e3 = load(RES / "exp3.jsonl")
    e1ft = load(RES / "exp1_ft.jsonl"); e2ft = load(RES / "exp2_ft.jsonl"); e3ft = load(RES / "exp3_ft.jsonl")

    fig_exp_compare("fig_exp1_compare", e1, e1ft, "step", EXPOSURES_PER_STEP, "(a) LoRA SFT", "(b) Full-Parameter SFT")
    fig_exp_compare("fig_exp2_compare", e2, e2ft, "N", 1, "(a) LoRA ICL", "(b) Full-Parameter ICL")
    fig_exp_compare("fig_exp3_compare", e3, e3ft, "step", EXPOSURES_PER_STEP, "(a) LoRA Distill", "(b) Full-Parameter Distill")

    fig_unified_headline()
    fig_unified_difficulty()


if __name__ == "__main__":
    main()
