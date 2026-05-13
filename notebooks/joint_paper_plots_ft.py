"""Cross-experiment paper plots for the FULL-PARAMETER fine-tuning runs.

Reads:
  results/exp1_ft.jsonl   (Exp 1 FT, full-parameter direct SFT)
  results/exp2_ft.jsonl   (Exp 2 FT, ICL on FT-Round-1 base)
  results/exp3_ft.jsonl   (Exp 3 FT, full-parameter context distillation)
  results/exp1.jsonl      (Exp 1 LoRA, for the contrast)
  results/exp2.jsonl      (Exp 2 LoRA)
  results/exp3.jsonl      (Exp 3 LoRA)
  data/facts.json
  data/teacher_data_ft.json

Writes (figures/):
  fig_headline_ft.pdf            cross-experiment headline figure (FT)
  fig_difficulty_scatter_ft.pdf  per-fact difficulty correlations (FT)
  fig_final_state_ft.pdf         final p_round2 histogram (FT vs LoRA)
  fig_exp1_ft.pdf                Exp 1 FT standalone curves panel
  fig_exp3_ft.pdf                Exp 3 FT standalone curves panel
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS = REPO_ROOT / "results"
DATA = REPO_ROOT / "data"
MEDIA = REPO_ROOT / "figures"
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

# Color scheme: LoRA = warm, FT = cool, plus shared "old"/"new" greys.
C_OLD = "#888888"

C_SFT_LORA = "#1f77b4"
C_DIS_LORA = "#d62728"
C_ICL_LORA = "#2ca02c"

C_SFT_FT = "#9467bd"   # purple
C_DIS_FT = "#8c564b"   # brown
C_ICL_FT = "#17becf"   # teal


def load_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    out = []
    with open(p) as fh:
        for ln in fh:
            ln = ln.strip()
            if not ln:
                continue
            try:
                out.append(json.loads(ln))
            except json.JSONDecodeError:
                continue
    return out


def by_step_or_n(rows, xkey):
    out = defaultdict(list)
    for r in rows:
        if xkey in r:
            out[int(r[xkey])].append(r)
    return out


def median_iqr(by_x, pkey):
    xs = sorted(by_x)
    med, lo, hi = [], [], []
    for x in xs:
        vals = np.array([r[pkey] for r in by_x[x] if pkey in r])
        med.append(float(np.median(vals)))
        lo.append(float(np.quantile(vals, 0.25)))
        hi.append(float(np.quantile(vals, 0.75)))
    return xs, med, lo, hi


def t_flip_step(rows_for_fact):
    rs = sorted(rows_for_fact, key=lambda r: r["step"])
    for r in rs:
        if r["p_round2"] > r["p_round1"]:
            return int(r["step"])
    return None


def t_flip_n(rows_for_fact):
    rs = sorted(rows_for_fact, key=lambda r: r["N"])
    for r in rs:
        if r["p_round2"] > r["p_round1"]:
            return int(r["N"])
    return None


def per_fact(rows):
    out = defaultdict(list)
    for r in rows:
        out[r["fact_id"]].append(r)
    return out


def write_stub(name: str, msg: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 2))
    ax.axis("off")
    ax.text(0.5, 0.5, msg, ha="center", va="center", fontsize=11)
    fig.savefig(MEDIA / name, bbox_inches="tight")
    plt.close(fig)


# ---------- Headline (FT) ----------

def plot_headline_ft(exp2_ft, exp1_ft, exp3_ft):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True)
    ax0, ax1 = axes

    if exp2_ft:
        by_n = by_step_or_n(exp2_ft, "N")
        xs, p1m, p1l, p1h = median_iqr(by_n, "p_round1")
        _, p2m, p2l, p2h = median_iqr(by_n, "p_round2")
        xs_plot = [n if n > 0 else 0.5 for n in xs]
        ax0.fill_between(xs_plot, p2l, p2h, color=C_DIS_LORA, alpha=0.18, lw=0)
        ax0.plot(xs_plot, p2m, "-s", color=C_DIS_LORA, lw=1.5, ms=4, label=r"$p_{\mathrm{round2}}$")
        ax0.fill_between(xs_plot, p1l, p1h, color=C_OLD, alpha=0.18, lw=0)
        ax0.plot(xs_plot, p1m, "-o", color=C_OLD, lw=1.5, ms=4, label=r"$p_{\mathrm{round1}}$")
        ax0.set_xscale("log")
        ax0.set_xticks(xs_plot)
        ax0.set_xticklabels([str(n) for n in xs])
        ax0.set_xlabel(r"$N$ (Round 2 paraphrases in context)")
    else:
        ax0.text(0.5, 0.5, "exp2_ft missing", ha="center", va="center", transform=ax0.transAxes)
    ax0.set_ylabel("median next-token probability")
    ax0.set_ylim(-0.03, 1.05)
    ax0.set_title("(a) In-context (Exp 2 FT)")
    ax0.legend(loc="center right", frameon=False)
    ax0.grid(alpha=0.25, lw=0.5)

    plotted_any = False
    if exp1_ft:
        by_step = by_step_or_n(exp1_ft, "step")
        xs, p2m, p2l, p2h = median_iqr(by_step, "p_round2")
        ax1.fill_between(xs, p2l, p2h, color=C_SFT_FT, alpha=0.18, lw=0)
        ax1.plot(xs, p2m, "-", color=C_SFT_FT, lw=1.7, label=r"FT-SFT (Exp 1 FT)  $p_{\mathrm{round2}}$")
        _, p1m, _, _ = median_iqr(by_step, "p_round1")
        ax1.plot(xs, p1m, ":", color=C_SFT_FT, lw=1.2, alpha=0.7, label=r"FT-SFT $p_{\mathrm{round1}}$")
        plotted_any = True
    if exp3_ft:
        by_step = by_step_or_n(exp3_ft, "step")
        xs, p2m, p2l, p2h = median_iqr(by_step, "p_round2")
        ax1.fill_between(xs, p2l, p2h, color=C_DIS_FT, alpha=0.18, lw=0)
        ax1.plot(xs, p2m, "-", color=C_DIS_FT, lw=1.7, label=r"FT-Distill (Exp 3 FT)  $p_{\mathrm{round2}}$")
        _, p1m, _, _ = median_iqr(by_step, "p_round1")
        ax1.plot(xs, p1m, ":", color=C_DIS_FT, lw=1.2, alpha=0.7, label=r"FT-Distill $p_{\mathrm{round1}}$")
        plotted_any = True
    if not plotted_any:
        ax1.text(0.5, 0.5, "exp1_ft / exp3_ft missing", ha="center", va="center", transform=ax1.transAxes)

    ax1.set_xlabel("training step")
    ax1.set_ylim(-0.03, 1.05)
    ax1.set_title("(b) Weight updates (full-parameter)")
    ax1.legend(loc="center right", frameon=False)
    ax1.grid(alpha=0.25, lw=0.5)

    fig.tight_layout(pad=0.5, w_pad=1.2)
    fig.savefig(MEDIA / "fig_headline_ft.pdf", bbox_inches="tight")
    fig.savefig(MEDIA / "fig_headline_ft.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


# ---------- Difficulty FT vs LoRA ----------

def plot_difficulty_ft(exp1_ft, exp1_lora, exp3_ft, exp3_lora):
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.2))

    e1f = per_fact(exp1_ft) if exp1_ft else {}
    e1l = per_fact(exp1_lora) if exp1_lora else {}
    e3f = per_fact(exp3_ft) if exp3_ft else {}
    e3l = per_fact(exp3_lora) if exp3_lora else {}

    # (a) Exp 1 LoRA t_flip vs Exp 1 FT t_flip
    ax = axes[0]
    if e1f and e1l:
        xs, ys = [], []
        for fid in sorted(set(e1f) & set(e1l)):
            tl = t_flip_step(e1l[fid])
            tf = t_flip_step(e1f[fid])
            if tl is None or tf is None:
                continue
            xs.append(tl); ys.append(tf)
        if len(xs) > 5:
            rho, _ = spearmanr(xs, ys)
            lim = max(max(xs), max(ys)) + 5
            ax.plot([0, lim], [0, lim], "k--", lw=0.7, alpha=0.5)
            ax.scatter(xs, ys, s=10, alpha=0.55, color=C_SFT_FT)
            ax.set_xlim(-2, lim); ax.set_ylim(-2, lim)
            ax.set_title(f"(a) Exp 1 LoRA vs FT  $\\rho={rho:.2f}$")
        else:
            ax.text(0.5, 0.5, "not enough overlap", ha="center", va="center", transform=ax.transAxes)
    else:
        ax.text(0.5, 0.5, "exp1_ft/lora missing", ha="center", va="center", transform=ax.transAxes)
    ax.set_xlabel(r"$t_{\text{flip}}$  Exp 1 LoRA")
    ax.set_ylabel(r"$t_{\text{flip}}$  Exp 1 FT (full)")
    ax.grid(alpha=0.25, lw=0.5)

    # (b) Exp 3 LoRA vs Exp 3 FT
    ax = axes[1]
    if e3f and e3l:
        xs, ys = [], []
        for fid in sorted(set(e3f) & set(e3l)):
            tl = t_flip_step(e3l[fid])
            tf = t_flip_step(e3f[fid])
            if tl is None or tf is None:
                continue
            xs.append(tl); ys.append(tf)
        if len(xs) > 5:
            rho, _ = spearmanr(xs, ys)
            lim = max(max(xs), max(ys)) + 5
            ax.plot([0, lim], [0, lim], "k--", lw=0.7, alpha=0.5)
            ax.scatter(xs, ys, s=10, alpha=0.55, color=C_DIS_FT)
            ax.set_xlim(-2, lim); ax.set_ylim(-2, lim)
            ax.set_title(f"(b) Exp 3 LoRA vs FT  $\\rho={rho:.2f}$")
        else:
            ax.text(0.5, 0.5, "not enough overlap", ha="center", va="center", transform=ax.transAxes)
    else:
        ax.text(0.5, 0.5, "exp3_ft/lora missing", ha="center", va="center", transform=ax.transAxes)
    ax.set_xlabel(r"$t_{\text{flip}}$  Exp 3 LoRA")
    ax.set_ylabel(r"$t_{\text{flip}}$  Exp 3 FT (full)")
    ax.grid(alpha=0.25, lw=0.5)

    fig.tight_layout(pad=0.6, w_pad=1.5)
    fig.savefig(MEDIA / "fig_difficulty_scatter_ft.pdf", bbox_inches="tight")
    fig.savefig(MEDIA / "fig_difficulty_scatter_ft.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


# ---------- Final state histograms (FT vs LoRA) ----------

def plot_final_state_ft(exp1_ft, exp3_ft, exp1_lora, exp3_lora):
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    bins = np.linspace(0, 1, 21)
    plotted = False
    for (rows, name, color) in [
        (exp1_lora, "Exp 1 LoRA", C_SFT_LORA),
        (exp3_lora, "Exp 3 LoRA", C_DIS_LORA),
        (exp1_ft, "Exp 1 FT (full)", C_SFT_FT),
        (exp3_ft, "Exp 3 FT (full)", C_DIS_FT),
    ]:
        if not rows:
            continue
        e = per_fact(rows)
        finals = [max(rs, key=lambda r: r["step"])["p_round2"] for rs in e.values()]
        ax.hist(finals, bins=bins, alpha=0.45, color=color,
                label=f"{name}  (n={len(finals)})", edgecolor="black", linewidth=0.4)
        plotted = True
    if not plotted:
        ax.text(0.5, 0.5, "no inputs", ha="center", va="center", transform=ax.transAxes)
    ax.set_xlabel(r"final $p_{\mathrm{round2}}$ at last training step")
    ax.set_ylabel("number of facts")
    ax.set_title("Final-state distribution: LoRA vs full-parameter FT")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(alpha=0.25, lw=0.5)
    fig.tight_layout()
    fig.savefig(MEDIA / "fig_final_state_ft.pdf", bbox_inches="tight")
    fig.savefig(MEDIA / "fig_final_state_ft.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


# ---------- Per-experiment standalone (FT) ----------

def plot_exp1_standalone_ft(exp1_ft, exp1_lora):
    if not exp1_ft:
        write_stub("fig_exp1_ft.png", "exp1_ft.jsonl missing")
        return
    e1f = per_fact(exp1_ft)
    by_step_ft = by_step_or_n(exp1_ft, "step")
    xs, p1m, p1l, p1h = median_iqr(by_step_ft, "p_round1")
    _, p2m, p2l, p2h = median_iqr(by_step_ft, "p_round2")

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.0))

    ax = axes[0]
    ax.fill_between(xs, p1l, p1h, color=C_OLD, alpha=0.18, lw=0)
    ax.plot(xs, p1m, "-o", color=C_OLD, ms=3, lw=1.5, label=r"FT $p_{\mathrm{round1}}$")
    ax.fill_between(xs, p2l, p2h, color=C_SFT_FT, alpha=0.18, lw=0)
    ax.plot(xs, p2m, "-s", color=C_SFT_FT, ms=3, lw=1.5, label=r"FT $p_{\mathrm{round2}}$")
    if exp1_lora:
        bs = by_step_or_n(exp1_lora, "step")
        xs2, m2l, _, _ = median_iqr(bs, "p_round2")
        ax.plot(xs2, m2l, "--", color=C_SFT_LORA, lw=1.0, alpha=0.7, label=r"LoRA $p_{\mathrm{round2}}$")
    ax.set_xlabel("training step")
    ax.set_ylabel("median next-token probability")
    ax.set_ylim(-0.03, 1.05)
    ax.set_title(f"(a) Full-parameter SFT  (n={len(e1f)} facts)")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25, lw=0.5)

    ax = axes[1]
    for fid, rs in e1f.items():
        rs_sorted = sorted(rs, key=lambda r: r["step"])
        xs2 = [r["step"] for r in rs_sorted]
        ys2 = [r["p_round2"] for r in rs_sorted]
        ax.plot(xs2, ys2, "-", color=C_SFT_FT, lw=0.4, alpha=0.18)
    ax.plot(xs, p2m, "-", color="black", lw=1.6, label="median")
    ax.set_xlabel("training step")
    ax.set_ylabel(r"$p_{\mathrm{round2}}$")
    ax.set_title("(b) Per-fact trajectories (full-FT)")
    ax.set_ylim(-0.03, 1.05)
    ax.legend(frameon=False)
    ax.grid(alpha=0.25, lw=0.5)

    ax = axes[2]
    tflips = []
    n_never = 0
    for fid, rs in e1f.items():
        tf = t_flip_step(rs)
        if tf is None:
            n_never += 1
        else:
            tflips.append(tf)
    if tflips:
        ax.hist(tflips, bins=range(0, 105, 5), color=C_SFT_FT, alpha=0.7,
                edgecolor="black", linewidth=0.4)
    ax.set_xlabel(r"$t_{\text{flip}}$  (full-parameter FT)")
    ax.set_ylabel("number of facts")
    ax.set_title(f"(c) $t_{{\\text{{flip}}}}$ distribution (never-flipped: {n_never})")
    ax.grid(alpha=0.25, lw=0.5)

    fig.tight_layout(pad=0.6, w_pad=1.4)
    fig.savefig(MEDIA / "fig_exp1_ft.pdf", bbox_inches="tight")
    fig.savefig(MEDIA / "fig_exp1_ft.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


def plot_exp3_standalone_ft(exp1_ft, exp3_ft, teacher_data_ft, exp3_lora):
    if not exp3_ft:
        write_stub("fig_exp3_ft.png", "exp3_ft.jsonl missing")
        return

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.0))

    ax = axes[0]
    if exp1_ft:
        by_step = by_step_or_n(exp1_ft, "step")
        xs, m, l, h = median_iqr(by_step, "p_round2")
        ax.fill_between(xs, l, h, color=C_SFT_FT, alpha=0.15, lw=0)
        ax.plot(xs, m, "-", color=C_SFT_FT, lw=1.5, label="Exp 1 FT (SFT)")
    by_step = by_step_or_n(exp3_ft, "step")
    xs, m, l, h = median_iqr(by_step, "p_round2")
    ax.fill_between(xs, l, h, color=C_DIS_FT, alpha=0.15, lw=0)
    ax.plot(xs, m, "-", color=C_DIS_FT, lw=1.5, label="Exp 3 FT (Distill)")
    if exp3_lora:
        bs = by_step_or_n(exp3_lora, "step")
        xs2, m2l, _, _ = median_iqr(bs, "p_round2")
        ax.plot(xs2, m2l, "--", color=C_DIS_LORA, lw=1.0, alpha=0.7, label="Exp 3 LoRA")
    ax.set_xlabel("training step")
    ax.set_ylabel(r"median $p_{\mathrm{round2}}$")
    ax.set_ylim(-0.03, 1.05)
    ax.set_title("(a) Full-parameter Distill vs SFT")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25, lw=0.5)

    ax = axes[1]
    e1f = per_fact(exp1_ft) if exp1_ft else {}
    e3f = per_fact(exp3_ft)
    xs2, ys2 = [], []
    for fid in sorted(set(e1f) & set(e3f)):
        ts = t_flip_step(e1f[fid])
        td = t_flip_step(e3f[fid])
        if ts is None or td is None:
            continue
        xs2.append(ts); ys2.append(td)
    if len(xs2) > 5:
        rho, _ = spearmanr(xs2, ys2)
        lim = max(max(xs2), max(ys2)) + 5
        ax.plot([0, lim], [0, lim], "k--", lw=0.7, alpha=0.5)
        ax.scatter(xs2, ys2, s=10, alpha=0.55, color=C_DIS_FT)
        ax.set_xlim(-2, lim); ax.set_ylim(-2, lim)
        ax.set_title(f"(b) FT per-fact $t_{{\\text{{flip}}}}$  $\\rho={rho:.2f}$")
    else:
        ax.text(0.5, 0.5, "not enough overlap", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("(b) FT per-fact t_flip")
    ax.set_xlabel(r"$t_{\text{flip}}$  (FT SFT)")
    ax.set_ylabel(r"$t_{\text{flip}}$  (FT Distill)")
    ax.grid(alpha=0.25, lw=0.5)

    ax = axes[2]
    if teacher_data_ft and "items" in teacher_data_ft:
        items = teacher_data_ft["items"]
        facts = json.load(open(DATA / "facts.json"))["facts"]
        rel_by_id = {f["id"]: f["relation"] for f in facts}
        rel_pass: dict[str, list[bool]] = defaultdict(list)
        for it in items:
            rel = rel_by_id.get(it["fact_id"], "?")
            rel_pass[rel].append(bool(it.get("teacher_passed", False)))
        rels = sorted(rel_pass)
        rates = [sum(rel_pass[r])/len(rel_pass[r]) for r in rels]
        y = np.arange(len(rels))
        ax.barh(y, rates, color=C_DIS_FT, edgecolor="black", linewidth=0.5)
        ax.set_yticks(y)
        ax.set_yticklabels(rels)
        ax.set_xlim(0, 1.02)
        overall = sum(sum(v) for v in rel_pass.values()) / max(1, sum(len(v) for v in rel_pass.values()))
        ax.set_title(f"(c) FT teacher pass-rate (overall {overall:.2f})")
        ax.axvline(0.7, color="black", lw=0.7, ls="--", alpha=0.5)
        ax.set_xlabel("pass rate")
        ax.grid(axis="x", alpha=0.25, lw=0.5)
    else:
        ax.text(0.5, 0.5, "teacher_data_ft.json missing", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("(c) FT teacher pass-rate")

    fig.tight_layout(pad=0.6, w_pad=1.4)
    fig.savefig(MEDIA / "fig_exp3_ft.pdf", bbox_inches="tight")
    fig.savefig(MEDIA / "fig_exp3_ft.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


def main():
    exp1_ft = load_jsonl(RESULTS / "exp1_ft.jsonl")
    exp2_ft = load_jsonl(RESULTS / "exp2_ft.jsonl")
    exp3_ft = load_jsonl(RESULTS / "exp3_ft.jsonl")
    exp1_lora = load_jsonl(RESULTS / "exp1.jsonl")
    exp2_lora = load_jsonl(RESULTS / "exp2.jsonl")
    exp3_lora = load_jsonl(RESULTS / "exp3.jsonl")

    teacher_data_ft = None
    tp = DATA / "teacher_data_ft.json"
    if tp.exists():
        try:
            teacher_data_ft = json.load(open(tp))
        except json.JSONDecodeError:
            teacher_data_ft = None

    print(f"loaded exp1_ft={len(exp1_ft)}, exp2_ft={len(exp2_ft)}, exp3_ft={len(exp3_ft)}, "
          f"exp1_lora={len(exp1_lora)}, exp3_lora={len(exp3_lora)}")

    plot_headline_ft(exp2_ft, exp1_ft, exp3_ft)
    plot_difficulty_ft(exp1_ft, exp1_lora, exp3_ft, exp3_lora)
    plot_final_state_ft(exp1_ft, exp3_ft, exp1_lora, exp3_lora)
    plot_exp1_standalone_ft(exp1_ft, exp1_lora)
    plot_exp3_standalone_ft(exp1_ft, exp3_ft, teacher_data_ft, exp3_lora)

    print(f"FT figures written to {MEDIA}")


if __name__ == "__main__":
    main()
