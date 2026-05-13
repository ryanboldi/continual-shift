"""Regenerate every paper figure in the new visual style.

Writes to figures/:
  fig_unified_headline.{pdf,png}   joint analysis headline (ICL + SFT + argmax + KD, per regime)
  fig_unified_difficulty.{pdf,png} per-fact final p_round2 scatter (LoRA vs FT)
  fig_per_relation_curves.{pdf,png} 2x3 grid (regime x method, 8 relation lines each)
  fig_depth.{pdf,png}              depth-of-knowledge violin plot
  fig_exp1_compare.{pdf,png}       Exp 1 LoRA vs FT
  fig_exp2_compare.{pdf,png}       Exp 2 LoRA vs FT
  fig_selfdist.{pdf,png}           self-distillation (argmax + KD, N=1/5)

Run as:
    cd continual-shift
    source .venv/bin/activate
    python notebooks/regen_paper_figures.py
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "notebooks"))
from paper_style import COLORS, RELATION_COLORS, apply_style, panel_setup

RES = REPO / "results"
DATA = REPO / "data"
MEDIA = REPO / "figures"
MEDIA.mkdir(parents=True, exist_ok=True)

apply_style()

EXPOSURES_PER_STEP = 2
XLIM = (0.7, 220.0)
YLIM = (-0.03, 1.05)

RELATIONS = ["color", "habitat", "size", "diet", "sound", "lifespan", "motion", "sociality"]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load(p):
    if not p.exists():
        return []
    with open(p) as fh:
        return [json.loads(l) for l in fh if l.strip()]


def by_x(rows, key):
    out = defaultdict(list)
    for r in rows:
        out[int(r[key])].append(r)
    return out


def med_iqr(rows, xkey, mult, pkey="p_round2"):
    bx = by_x(rows, xkey)
    xs = sorted(bx)
    expo, med, lo, hi = [], [], [], []
    for x in xs:
        ex = x * mult if x > 0 else 0.7
        expo.append(ex)
        v = np.array([r[pkey] for r in bx[x] if pkey in r])
        med.append(float(np.median(v)))
        lo.append(float(np.quantile(v, 0.25)))
        hi.append(float(np.quantile(v, 0.75)))
    return expo, med, lo, hi


def per_fact(rows):
    out = defaultdict(list)
    for r in rows:
        out[r["fact_id"]].append(r)
    return out


# ---------------------------------------------------------------------------
# Figure 1: unified headline (joint analysis)
# ---------------------------------------------------------------------------

def fig_unified_headline():
    e1 = load(RES / "exp1.jsonl"); e2 = load(RES / "exp2.jsonl")
    e3 = load(RES / "exp3.jsonl"); e4 = load(RES / "exp4.jsonl")
    e1ft = load(RES / "exp1_ft.jsonl"); e2ft = load(RES / "exp2_ft.jsonl")
    e3ft = load(RES / "exp3_ft.jsonl"); e4ft = load(RES / "exp4_ft.jsonl")

    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)

    def panel(ax, e2_, e1_, e3_, e4_, title):
        panel_setup(ax)
        for rows, xkey, mult, color, marker, label in [
            (e2_, "N",    1,                  COLORS["ICL"],    "o", "ICL"),
            (e1_, "step", EXPOSURES_PER_STEP, COLORS["SFT"],    "s", "SFT"),
            (e3_, "step", EXPOSURES_PER_STEP, COLORS["ARGMAX"], "^", "Argmax distill"),
            (e4_, "step", EXPOSURES_PER_STEP, COLORS["KD"],     "D", "KD distill"),
        ]:
            if not rows:
                continue
            xs, m, lo, hi = med_iqr(rows, xkey, mult)
            ax.fill_between(xs, lo, hi, color=color, alpha=0.18, linewidth=0)
            ax.plot(xs, m, marker=marker, color=color, linewidth=5, markersize=10, label=label)
        ax.set_xscale("log")
        ax.set_xlim(*XLIM)
        ax.set_ylim(*YLIM)
        ax.set_xlabel("Round 2 paraphrase exposures")
        ax.set_title(title)
        ax.legend(loc="lower right", frameon=False)

    panel(axes[0], e2, e1, e3, e4, "(a) LoRA Round 1")
    panel(axes[1], e2ft, e1ft, e3ft, e4ft, "(b) Full-Parameter Round 1")
    axes[0].set_ylabel(r"median $p_{\mathrm{round2}}$")

    fig.tight_layout(pad=1.0, w_pad=1.5)
    fig.savefig(MEDIA / "fig_unified_headline.pdf")
    fig.savefig(MEDIA / "fig_unified_headline.png", dpi=200)
    plt.close(fig)
    print("wrote fig_unified_headline")


# ---------------------------------------------------------------------------
# Figure 2: unified per-fact difficulty scatter (LoRA vs FT)
# ---------------------------------------------------------------------------

def fig_unified_difficulty():
    e1 = load(RES / "exp1.jsonl"); e1ft = load(RES / "exp1_ft.jsonl")
    e3 = load(RES / "exp3.jsonl"); e3ft = load(RES / "exp3_ft.jsonl")

    def finals(rows):
        return {fid: max(rs, key=lambda r: r["step"])["p_round2"] for fid, rs in per_fact(rows).items()}

    fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharex=True, sharey=True)

    def panel(ax, pf_a, pf_b, color, label):
        panel_setup(ax)
        common = sorted(set(pf_a) & set(pf_b))
        xs = [pf_a[f] for f in common]; ys = [pf_b[f] for f in common]
        ax.plot([0, 1], [0, 1], linestyle="--", color=COLORS["GREY"], linewidth=2, alpha=0.7)
        ax.scatter(xs, ys, s=60, alpha=0.55, color=color, edgecolors="black", linewidth=0.4)
        ax.set_xlim(0.5, 1.02); ax.set_ylim(0.5, 1.02)
        if len(set(xs)) > 1 and len(set(ys)) > 1:
            rho, _ = spearmanr(xs, ys)
            ax.set_title(f"{label}  $\\rho={rho:.2f}$  n={len(xs)}")
        else:
            ax.set_title(f"{label}  n={len(xs)}")
        ax.set_xlabel(r"final $p_{\mathrm{round2}}$  (LoRA)")

    panel(axes[0], finals(e1), finals(e1ft), COLORS["SFT"],    "(a) SFT")
    panel(axes[1], finals(e3), finals(e3ft), COLORS["ARGMAX"], "(b) Distill")
    axes[0].set_ylabel(r"final $p_{\mathrm{round2}}$  (Full-Param)")

    fig.tight_layout(pad=1.0, w_pad=1.5)
    fig.savefig(MEDIA / "fig_unified_difficulty.pdf")
    fig.savefig(MEDIA / "fig_unified_difficulty.png", dpi=200)
    plt.close(fig)
    print("wrote fig_unified_difficulty")


# ---------------------------------------------------------------------------
# Figure 3: per-relation curves (2x3 grid, 8 lines x 5 points)
# ---------------------------------------------------------------------------

def fig_per_relation_curves():
    facts_meta = {f["id"]: f for f in json.load(open(DATA / "facts.json"))["facts"]}
    e1 = load(RES / "exp1.jsonl"); e2 = load(RES / "exp2.jsonl"); e3 = load(RES / "exp3.jsonl")
    e1ft = load(RES / "exp1_ft.jsonl"); e2ft = load(RES / "exp2_ft.jsonl"); e3ft = load(RES / "exp3_ft.jsonl")

    ICL_N = [0, 1, 3, 10, 30]
    WT_STEPS = [0, 5, 25, 50, 100]

    def per_rel_at(rows, xkey, target_x):
        out = defaultdict(list)
        for r in rows:
            if int(r[xkey]) != target_x:
                continue
            rel = facts_meta.get(r["fact_id"], {}).get("relation")
            if rel is None: continue
            out[rel].append(r["p_round2"])
        return {rel: float(np.mean(out[rel])) if out.get(rel) else float("nan") for rel in RELATIONS}

    def plot_panel(ax, rows, xkey, xs, mult, title):
        panel_setup(ax)
        if not rows:
            ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(title); return
        series = {rel: [] for rel in RELATIONS}
        for x in xs:
            m = per_rel_at(rows, xkey, x)
            for rel in RELATIONS:
                series[rel].append(m[rel])
        xs_plot = [(x * mult) if x > 0 else 0.7 for x in xs]
        for rel, color in zip(RELATIONS, RELATION_COLORS):
            ax.plot(xs_plot, series[rel], "-o", color=color, linewidth=3, markersize=6, label=rel)
        ax.set_xscale("log"); ax.set_xlim(*XLIM); ax.set_ylim(*YLIM)
        ax.set_title(title)

    fig, axes = plt.subplots(2, 3, figsize=(18, 10), sharex=True, sharey=True)
    plot_panel(axes[0, 0], e2,   "N",    ICL_N,    1,                  "(a) LoRA — ICL")
    plot_panel(axes[0, 1], e1,   "step", WT_STEPS, EXPOSURES_PER_STEP, "(b) LoRA — SFT")
    plot_panel(axes[0, 2], e3,   "step", WT_STEPS, EXPOSURES_PER_STEP, "(c) LoRA — Distill")
    plot_panel(axes[1, 0], e2ft, "N",    ICL_N,    1,                  "(d) FT — ICL")
    plot_panel(axes[1, 1], e1ft, "step", WT_STEPS, EXPOSURES_PER_STEP, "(e) FT — SFT")
    plot_panel(axes[1, 2], e3ft, "step", WT_STEPS, EXPOSURES_PER_STEP, "(f) FT — Distill")

    for ax in axes[1, :]:
        ax.set_xlabel("Round 2 paraphrase exposures")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"mean $p_{\mathrm{round2}}$")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=8, frameon=False, bbox_to_anchor=(0.5, -0.02))

    fig.tight_layout(pad=1.0, w_pad=1.0, h_pad=1.0, rect=[0, 0.04, 1, 1])
    fig.savefig(MEDIA / "fig_per_relation_curves.pdf")
    fig.savefig(MEDIA / "fig_per_relation_curves.png", dpi=200)
    plt.close(fig)
    print("wrote fig_per_relation_curves")


# ---------------------------------------------------------------------------
# Figure 4: depth-of-knowledge violin
# ---------------------------------------------------------------------------

def fig_depth():
    def load_depth(name):
        return load(RES / f"exp_depth_{name}.jsonl")

    PROBES = ["training", "hop1", "hop2", "hop3"]
    LABELS = ["training\nprobe", "Q&A\n(hop1)", "rel. clause\n(hop2)", "indirect\n(hop3)"]

    def grouped(rows):
        d = defaultdict(list)
        for r in rows:
            d[r["probe"]].append(r["p_round2"])
        return [np.array(d[p]) for p in PROBES]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)

    def panel(ax, rows, title, color):
        panel_setup(ax)
        if not rows:
            ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(title); return
        data = grouped(rows)
        positions = np.arange(len(PROBES))
        parts = ax.violinplot(data, positions=positions, widths=0.7,
                              showmeans=False, showmedians=True, showextrema=False)
        for body in parts["bodies"]:
            body.set_facecolor(color); body.set_edgecolor("black")
            body.set_linewidth(1.0); body.set_alpha(0.6)
        if "cmedians" in parts:
            parts["cmedians"].set_color("black"); parts["cmedians"].set_linewidth(2.0)
        rng = np.random.RandomState(0)
        for xi, g in zip(positions, data):
            jitter = rng.uniform(-0.07, 0.07, size=len(g))
            ax.scatter(xi + jitter, g, s=18, alpha=0.7, color="black", zorder=3, linewidth=0)
        # mean as bold white-bordered horizontal mark
        for xi, g in zip(positions, data):
            ax.plot([xi - 0.18, xi + 0.18], [g.mean(), g.mean()], "-", color="white", linewidth=4.5, zorder=4)
            ax.plot([xi - 0.18, xi + 0.18], [g.mean(), g.mean()], "-", color=color, linewidth=2.5, zorder=5)
        ax.set_xticks(positions); ax.set_xticklabels(LABELS)
        ax.set_ylim(*YLIM); ax.set_title(title)

    panel(axes[0], load_depth("lora"), "(a) LoRA",            COLORS["SFT"])
    panel(axes[1], load_depth("ft"),   "(b) Full-Parameter",  COLORS["KD"])
    axes[0].set_ylabel(r"$p_{\mathrm{round2}}$ at end of training  ($n=30$ facts)")

    fig.tight_layout(pad=1.0, w_pad=1.5)
    fig.savefig(MEDIA / "fig_depth.pdf")
    fig.savefig(MEDIA / "fig_depth.png", dpi=200)
    plt.close(fig)
    print("wrote fig_depth")


# ---------------------------------------------------------------------------
# Figures 5 + 6: per-experiment comparison panels (Exp 1, Exp 2)
# ---------------------------------------------------------------------------

def fig_exp_compare(name, rows_lora, rows_ft, xkey, exposures_per_x, title_a, title_b):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)

    def panel(ax, rows, color, title):
        panel_setup(ax)
        if not rows:
            ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)
            return
        xs, m, lo, hi = med_iqr(rows, xkey, exposures_per_x)
        ax.fill_between(xs, lo, hi, color=color, alpha=0.20, linewidth=0)
        ax.plot(xs, m, "-o", color=color, linewidth=5, markersize=10, label=r"median $p_{\mathrm{round2}}$")
        ax.set_xscale("log"); ax.set_xlim(*XLIM); ax.set_ylim(*YLIM)
        ax.set_title(title); ax.set_xlabel("Round 2 paraphrase exposures")
        ax.legend(loc="lower right", frameon=False)

    panel(axes[0], rows_lora, COLORS["SFT"], title_a)
    panel(axes[1], rows_ft,   COLORS["KD"],  title_b)
    axes[0].set_ylabel(r"median $p_{\mathrm{round2}}$ (IQR shaded)")

    fig.tight_layout(pad=1.0, w_pad=1.5)
    fig.savefig(MEDIA / f"{name}.pdf")
    fig.savefig(MEDIA / f"{name}.png", dpi=200)
    plt.close(fig)
    print(f"wrote {name}")


# ---------------------------------------------------------------------------
# Figure 7: self-distillation no-filter, two variants x two N
# ---------------------------------------------------------------------------

def fig_selfdist():
    RUNS = [
        ("argmax", 1, "argmax SFT, $N{=}1$",  COLORS["ARGMAX"], "--"),
        ("argmax", 5, "argmax SFT, $N{=}5$",  COLORS["ARGMAX"], "-"),
        ("kd",     1, "full-dist KD, $N{=}1$", COLORS["KD"],    "--"),
        ("kd",     5, "full-dist KD, $N{=}5$", COLORS["KD"],    "-"),
    ]

    def aggregate(rows):
        d = defaultdict(list)
        for r in rows:
            d[int(r["step"])].append(float(r["p_round2"]))
        xs = sorted(d)
        return xs, [float(np.median(d[x])) for x in xs], [float(np.quantile(d[x], 0.25)) for x in xs], [float(np.quantile(d[x], 0.75)) for x in xs]

    fig, ax = plt.subplots(figsize=(10, 6))
    panel_setup(ax)
    for variant, n, label, color, linestyle in RUNS:
        rows = load(RES / f"selfdist_{variant}_n{n}_ft.jsonl")
        if not rows: continue
        xs, m, lo, hi = aggregate(rows)
        ax.fill_between(xs, lo, hi, color=color, alpha=0.12, linewidth=0)
        ax.plot(xs, m, color=color, linestyle=linestyle, linewidth=5, label=label)
    ax.set_xlabel("student gradient step"); ax.set_ylabel(r"median $p_{\mathrm{round2}}$")
    ax.set_ylim(*YLIM); ax.legend(loc="lower right", frameon=False)
    fig.tight_layout(pad=1.0)
    fig.savefig(MEDIA / "fig_selfdist.pdf")
    fig.savefig(MEDIA / "fig_selfdist.png", dpi=200)
    plt.close(fig)
    print("wrote fig_selfdist")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    fig_unified_headline()
    fig_unified_difficulty()
    fig_per_relation_curves()
    fig_depth()

    e1 = load(RES / "exp1.jsonl"); e1ft = load(RES / "exp1_ft.jsonl")
    fig_exp_compare("fig_exp1_compare", e1, e1ft, "step", EXPOSURES_PER_STEP, "(a) LoRA SFT", "(b) Full-Parameter SFT")
    e2 = load(RES / "exp2.jsonl"); e2ft = load(RES / "exp2_ft.jsonl")
    fig_exp_compare("fig_exp2_compare", e2, e2ft, "N", 1, "(a) LoRA ICL", "(b) Full-Parameter ICL")

    fig_selfdist()


if __name__ == "__main__":
    main()
