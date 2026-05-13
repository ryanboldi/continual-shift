"""Cross-experiment paper plots.

Reads:
  results/exp1.jsonl   (Exp 1, direct SFT — Han)
  results/exp2.jsonl   (Exp 2, ICL — Itamar)
  results/exp3.jsonl   (Exp 3, distillation — Ryan)
  data/facts.json      (relations and gold objects)
  data/teacher_data.json (teacher pass/fail per fact)

Writes (figures/):
  fig_headline.pdf            cross-experiment headline figure
  fig_difficulty_scatter.pdf  per-fact difficulty correlations
  fig_final_state.pdf         histogram of final p_round2 across SFT vs Distill
  fig_per_relation.pdf        small-multiples per-relation trajectories
  exp1_curves.pdf             Han's standalone curves panel (used in Exp 1 fig)
  exp1_per_fact.pdf           Han's per-fact spaghetti
  exp1_tflip_dist.pdf         Han's t_flip histogram
  exp3_curves.pdf             Ryan's curves alongside Exp 1

Robust to partial JSONL — if a fact only has the first few step-points the
plot still draws but uses what's available. If exp1.jsonl or exp3.jsonl is
missing the script writes a stub PNG announcing the missing input.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit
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

C_ICL = "#2ca02c"      # green
C_SFT = "#1f77b4"      # blue
C_DIS = "#d62728"      # red
C_OLD = "#888888"
C_NEW = "#d62728"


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


def by_step_or_n(rows: list[dict], xkey: str) -> dict[int, list[dict]]:
    out: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        if xkey in r:
            out[int(r[xkey])].append(r)
    return out


def median_iqr(by_x: dict[int, list[dict]], pkey: str) -> tuple[list[int], list[float], list[float], list[float]]:
    xs = sorted(by_x)
    med, lo, hi = [], [], []
    for x in xs:
        vals = np.array([r[pkey] for r in by_x[x] if pkey in r])
        med.append(float(np.median(vals)))
        lo.append(float(np.quantile(vals, 0.25)))
        hi.append(float(np.quantile(vals, 0.75)))
    return xs, med, lo, hi


def t_flip_step(rows_for_fact: list[dict]) -> int | None:
    rows_sorted = sorted(rows_for_fact, key=lambda r: r["step"])
    for r in rows_sorted:
        if r["p_round2"] > r["p_round1"]:
            return int(r["step"])
    return None


def t_flip_n(rows_for_fact: list[dict]) -> int | None:
    rows_sorted = sorted(rows_for_fact, key=lambda r: r["N"])
    for r in rows_sorted:
        if r["p_round2"] > r["p_round1"]:
            return int(r["N"])
    return None


def per_fact(rows: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        out[r["fact_id"]].append(r)
    return out


def write_stub(name: str, msg: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 2))
    ax.axis("off")
    ax.text(0.5, 0.5, msg, ha="center", va="center", fontsize=11)
    fig.savefig(MEDIA / name, bbox_inches="tight")
    plt.close(fig)


# ---------------- Plot 1: headline ----------------

def plot_headline(exp2_rows, exp1_rows, exp3_rows):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True)
    ax0, ax1 = axes

    if exp2_rows:
        by_n = by_step_or_n(exp2_rows, "N")
        xs, p1m, p1l, p1h = median_iqr(by_n, "p_round1")
        _, p2m, p2l, p2h = median_iqr(by_n, "p_round2")
        xs_plot = [n if n > 0 else 0.5 for n in xs]
        ax0.fill_between(xs_plot, p2l, p2h, color=C_NEW, alpha=0.18, lw=0)
        ax0.plot(xs_plot, p2m, "-s", color=C_NEW, lw=1.5, ms=4, label=r"$p_{\mathrm{round2}}$")
        ax0.fill_between(xs_plot, p1l, p1h, color=C_OLD, alpha=0.18, lw=0)
        ax0.plot(xs_plot, p1m, "-o", color=C_OLD, lw=1.5, ms=4, label=r"$p_{\mathrm{round1}}$")
        ax0.set_xscale("log")
        ax0.set_xticks(xs_plot)
        ax0.set_xticklabels([str(n) for n in xs])
        ax0.set_xlabel(r"$N$ (Round 2 paraphrases in context)")
    else:
        ax0.text(0.5, 0.5, "exp2 missing", ha="center", va="center", transform=ax0.transAxes)

    ax0.set_ylabel("median next-token probability")
    ax0.set_ylim(-0.03, 1.05)
    ax0.set_title("(a) In-context (Exp 2)")
    ax0.legend(loc="center right", frameon=False)
    ax0.grid(alpha=0.25, lw=0.5)

    plotted_any = False
    if exp1_rows:
        by_step = by_step_or_n(exp1_rows, "step")
        xs, p2m, p2l, p2h = median_iqr(by_step, "p_round2")
        ax1.fill_between(xs, p2l, p2h, color=C_SFT, alpha=0.18, lw=0)
        ax1.plot(xs, p2m, "-", color=C_SFT, lw=1.7, label=r"SFT (Exp 1)  $p_{\mathrm{round2}}$")
        _, p1m, _, _ = median_iqr(by_step, "p_round1")
        ax1.plot(xs, p1m, ":", color=C_SFT, lw=1.2, alpha=0.7, label=r"SFT $p_{\mathrm{round1}}$")
        plotted_any = True
    if exp3_rows:
        by_step = by_step_or_n(exp3_rows, "step")
        xs, p2m, p2l, p2h = median_iqr(by_step, "p_round2")
        ax1.fill_between(xs, p2l, p2h, color=C_DIS, alpha=0.18, lw=0)
        ax1.plot(xs, p2m, "-", color=C_DIS, lw=1.7, label=r"Distill (Exp 3)  $p_{\mathrm{round2}}$")
        _, p1m, _, _ = median_iqr(by_step, "p_round1")
        ax1.plot(xs, p1m, ":", color=C_DIS, lw=1.2, alpha=0.7, label=r"Distill $p_{\mathrm{round1}}$")
        plotted_any = True
    if not plotted_any:
        ax1.text(0.5, 0.5, "exp1 / exp3 missing", ha="center", va="center", transform=ax1.transAxes)

    ax1.set_xlabel("training step")
    ax1.set_ylim(-0.03, 1.05)
    ax1.set_title("(b) Weight updates (Exp 1, Exp 3)")
    ax1.legend(loc="center right", frameon=False)
    ax1.grid(alpha=0.25, lw=0.5)

    fig.tight_layout(pad=0.5, w_pad=1.2)
    fig.savefig(MEDIA / "fig_headline.pdf", bbox_inches="tight")
    fig.savefig(MEDIA / "fig_headline.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


# ---------------- Plot 2: difficulty scatters ----------------

def plot_difficulty(exp1_rows, exp2_rows, exp3_rows):
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.2))

    e1 = per_fact(exp1_rows) if exp1_rows else {}
    e2 = per_fact(exp2_rows) if exp2_rows else {}
    e3 = per_fact(exp3_rows) if exp3_rows else {}

    # Left: ICL N vs SFT step
    if e1 and e2:
        ax = axes[0]
        xs, ys = [], []
        for fid in sorted(set(e1) & set(e2)):
            tn = t_flip_n(e2[fid])
            ts = t_flip_step(e1[fid])
            if tn is None or ts is None:
                continue
            xs.append(tn); ys.append(ts)
        if len(xs) > 5:
            rho, _ = spearmanr(xs, ys)
            ax.scatter(xs, ys, s=10, alpha=0.55, color=C_SFT)
            ax.set_xlabel(r"$t_{\text{flip}}^{(N)}$  (ICL, paraphrases)")
            ax.set_ylabel(r"$t_{\text{flip}}^{(\text{step})}$  (SFT)")
            ax.set_title(f"(a) ICL vs SFT  $\\rho={rho:.2f}$  n={len(xs)}")
            ax.grid(alpha=0.25, lw=0.5)
        else:
            ax.text(0.5, 0.5, "not enough overlap yet", ha="center", va="center", transform=ax.transAxes)
    else:
        axes[0].text(0.5, 0.5, "exp1 or exp2 missing", ha="center", va="center", transform=axes[0].transAxes)

    # Right: SFT step vs Distill step
    if e1 and e3:
        ax = axes[1]
        xs, ys = [], []
        for fid in sorted(set(e1) & set(e3)):
            ts = t_flip_step(e1[fid])
            td = t_flip_step(e3[fid])
            if ts is None or td is None:
                continue
            xs.append(ts); ys.append(td)
        if len(xs) > 5:
            rho, _ = spearmanr(xs, ys)
            lim = max(max(xs), max(ys)) + 5
            ax.plot([0, lim], [0, lim], "k--", lw=0.7, alpha=0.5)
            ax.scatter(xs, ys, s=10, alpha=0.55, color=C_DIS)
            ax.set_xlabel(r"$t_{\text{flip}}^{(\text{step})}$  (SFT)")
            ax.set_ylabel(r"$t_{\text{flip}}^{(\text{step})}$  (Distill)")
            ax.set_title(f"(b) SFT vs Distill  $\\rho={rho:.2f}$  n={len(xs)}")
            ax.grid(alpha=0.25, lw=0.5)
            ax.set_xlim(-2, lim)
            ax.set_ylim(-2, lim)
        else:
            ax.text(0.5, 0.5, "not enough overlap yet", ha="center", va="center", transform=ax.transAxes)
    else:
        axes[1].text(0.5, 0.5, "exp1 or exp3 missing", ha="center", va="center", transform=axes[1].transAxes)

    fig.tight_layout(pad=0.6, w_pad=1.5)
    fig.savefig(MEDIA / "fig_difficulty_scatter.pdf", bbox_inches="tight")
    fig.savefig(MEDIA / "fig_difficulty_scatter.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


# ---------------- Plot 3: final-state histograms ----------------

def plot_final_state(exp1_rows, exp3_rows):
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    bins = np.linspace(0, 1, 21)
    plotted = False
    if exp1_rows:
        e1 = per_fact(exp1_rows)
        finals = [max(rs, key=lambda r: r["step"])["p_round2"] for rs in e1.values()]
        ax.hist(finals, bins=bins, alpha=0.55, color=C_SFT, label=f"SFT  (n={len(finals)})", edgecolor="black", linewidth=0.4)
        plotted = True
    if exp3_rows:
        e3 = per_fact(exp3_rows)
        finals = [max(rs, key=lambda r: r["step"])["p_round2"] for rs in e3.values()]
        ax.hist(finals, bins=bins, alpha=0.55, color=C_DIS, label=f"Distill  (n={len(finals)})", edgecolor="black", linewidth=0.4)
        plotted = True
    if not plotted:
        ax.text(0.5, 0.5, "no inputs", ha="center", va="center", transform=ax.transAxes)
    ax.set_xlabel(r"final $p_{\mathrm{round2}}$ at last training step")
    ax.set_ylabel("number of facts")
    ax.set_title("Final-state distribution after fine-tuning")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25, lw=0.5)
    fig.tight_layout()
    fig.savefig(MEDIA / "fig_final_state.pdf", bbox_inches="tight")
    fig.savefig(MEDIA / "fig_final_state.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


# ---------------- Plot 4: per-relation small multiples ----------------

def plot_per_relation(exp1_rows, exp2_rows, exp3_rows, facts_meta):
    relations = sorted(set(f["relation"] for f in facts_meta.values()))
    fig, axes = plt.subplots(2, 4, figsize=(9.5, 4.6), sharey=True)
    axes = axes.flatten()

    e1 = per_fact(exp1_rows) if exp1_rows else {}
    e2 = per_fact(exp2_rows) if exp2_rows else {}
    e3 = per_fact(exp3_rows) if exp3_rows else {}

    for i, rel in enumerate(relations):
        ax = axes[i]
        fids = [fid for fid, f in facts_meta.items() if f["relation"] == rel]

        if e2:
            sub = [r for fid in fids if fid in e2 for r in e2[fid]]
            if sub:
                by_n = by_step_or_n(sub, "N")
                xs, m, _, _ = median_iqr(by_n, "p_round2")
                xs_plot = [n if n > 0 else 0.5 for n in xs]
                norm_xs = [x / max(xs) for x in xs_plot]
                ax.plot(norm_xs, m, "-^", color=C_ICL, ms=3, lw=1.2, label="ICL (norm N)")
        if e1:
            sub = [r for fid in fids if fid in e1 for r in e1[fid]]
            if sub:
                by_step = by_step_or_n(sub, "step")
                xs, m, _, _ = median_iqr(by_step, "p_round2")
                if xs:
                    norm_xs = [x / max(xs) for x in xs]
                    ax.plot(norm_xs, m, "-", color=C_SFT, lw=1.4, label="SFT (norm step)")
        if e3:
            sub = [r for fid in fids if fid in e3 for r in e3[fid]]
            if sub:
                by_step = by_step_or_n(sub, "step")
                xs, m, _, _ = median_iqr(by_step, "p_round2")
                if xs:
                    norm_xs = [x / max(xs) for x in xs]
                    ax.plot(norm_xs, m, "-", color=C_DIS, lw=1.4, label="Distill (norm step)")

        ax.set_title(rel)
        ax.set_ylim(-0.03, 1.05)
        ax.set_xlim(-0.02, 1.02)
        ax.grid(alpha=0.25, lw=0.5)
        if i % 4 == 0:
            ax.set_ylabel(r"median $p_{\mathrm{round2}}$")
        if i // 4 == 1:
            ax.set_xlabel("normalized progress (0 → max evidence/step)")

    if axes.size:
        axes[0].legend(loc="lower right", frameon=False, fontsize=7)
    fig.tight_layout(pad=0.6, w_pad=0.6, h_pad=0.8)
    fig.savefig(MEDIA / "fig_per_relation.pdf", bbox_inches="tight")
    fig.savefig(MEDIA / "fig_per_relation.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


# ---------------- Per-experiment standalone plots ----------------

def plot_exp1_standalone(exp1_rows):
    if not exp1_rows:
        write_stub("fig_exp1.png", "exp1.jsonl missing")
        return
    e1 = per_fact(exp1_rows)
    by_step = by_step_or_n(exp1_rows, "step")
    xs, p1m, p1l, p1h = median_iqr(by_step, "p_round1")
    _, p2m, p2l, p2h = median_iqr(by_step, "p_round2")

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.0))

    # Panel A: median curves
    ax = axes[0]
    ax.fill_between(xs, p1l, p1h, color=C_OLD, alpha=0.18, lw=0)
    ax.plot(xs, p1m, "-o", color=C_OLD, ms=3, lw=1.5, label=r"$p_{\mathrm{round1}}$")
    ax.fill_between(xs, p2l, p2h, color=C_SFT, alpha=0.18, lw=0)
    ax.plot(xs, p2m, "-s", color=C_SFT, ms=3, lw=1.5, label=r"$p_{\mathrm{round2}}$")
    ax.set_xlabel("training step")
    ax.set_ylabel("median next-token probability")
    ax.set_ylim(-0.03, 1.05)
    ax.set_title(f"(a) Direct SFT  (n={len(e1)} facts)")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25, lw=0.5)

    # Panel B: per-fact spaghetti
    ax = axes[1]
    for fid, rs in e1.items():
        rs_sorted = sorted(rs, key=lambda r: r["step"])
        xs2 = [r["step"] for r in rs_sorted]
        ys2 = [r["p_round2"] for r in rs_sorted]
        ax.plot(xs2, ys2, "-", color=C_SFT, lw=0.4, alpha=0.18)
    ax.plot(xs, p2m, "-", color="black", lw=1.6, label="median")
    ax.set_xlabel("training step")
    ax.set_ylabel(r"$p_{\mathrm{round2}}$")
    ax.set_title("(b) Per-fact trajectories")
    ax.set_ylim(-0.03, 1.05)
    ax.legend(frameon=False)
    ax.grid(alpha=0.25, lw=0.5)

    # Panel C: t_flip distribution
    ax = axes[2]
    tflips = []
    n_never = 0
    for fid, rs in e1.items():
        tf = t_flip_step(rs)
        if tf is None:
            n_never += 1
        else:
            tflips.append(tf)
    if tflips:
        ax.hist(tflips, bins=range(0, 105, 5), color=C_SFT, alpha=0.7, edgecolor="black", linewidth=0.4)
    ax.set_xlabel(r"$t_{\text{flip}}$  (first step where $p_{\mathrm{round2}} > p_{\mathrm{round1}}$)")
    ax.set_ylabel("number of facts")
    ax.set_title(f"(c) $t_{{\\text{{flip}}}}$ distribution (never-flipped: {n_never})")
    ax.grid(alpha=0.25, lw=0.5)

    fig.tight_layout(pad=0.6, w_pad=1.4)
    fig.savefig(MEDIA / "fig_exp1.pdf", bbox_inches="tight")
    fig.savefig(MEDIA / "fig_exp1.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


def plot_exp3_standalone(exp1_rows, exp3_rows, teacher_data):
    if not exp3_rows:
        write_stub("fig_exp3.png", "exp3.jsonl missing")
        return

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.0))

    # Panel A: distill curve overlay vs SFT
    ax = axes[0]
    if exp1_rows:
        by_step = by_step_or_n(exp1_rows, "step")
        xs, m, l, h = median_iqr(by_step, "p_round2")
        ax.fill_between(xs, l, h, color=C_SFT, alpha=0.15, lw=0)
        ax.plot(xs, m, "-", color=C_SFT, lw=1.5, label="SFT (Exp 1)")
    by_step = by_step_or_n(exp3_rows, "step")
    xs, m, l, h = median_iqr(by_step, "p_round2")
    ax.fill_between(xs, l, h, color=C_DIS, alpha=0.15, lw=0)
    ax.plot(xs, m, "-", color=C_DIS, lw=1.5, label="Distill (Exp 3)")
    ax.set_xlabel("training step")
    ax.set_ylabel(r"median $p_{\mathrm{round2}}$")
    ax.set_ylim(-0.03, 1.05)
    ax.set_title("(a) Distill vs SFT")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25, lw=0.5)

    # Panel B: per-fact t_flip scatter
    ax = axes[1]
    e1 = per_fact(exp1_rows) if exp1_rows else {}
    e3 = per_fact(exp3_rows)
    xs2, ys2 = [], []
    for fid in sorted(set(e1) & set(e3)):
        ts = t_flip_step(e1[fid])
        td = t_flip_step(e3[fid])
        if ts is None or td is None:
            continue
        xs2.append(ts); ys2.append(td)
    if len(xs2) > 5:
        rho, _ = spearmanr(xs2, ys2)
        lim = max(max(xs2), max(ys2)) + 5
        ax.plot([0, lim], [0, lim], "k--", lw=0.7, alpha=0.5)
        ax.scatter(xs2, ys2, s=10, alpha=0.55, color=C_DIS)
        ax.set_xlim(-2, lim); ax.set_ylim(-2, lim)
        ax.set_title(f"(b) Per-fact $t_{{\\text{{flip}}}}$  $\\rho={rho:.2f}$")
    else:
        ax.text(0.5, 0.5, "not enough overlap yet", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("(b) Per-fact t_flip")
    ax.set_xlabel(r"$t_{\text{flip}}$  (SFT)")
    ax.set_ylabel(r"$t_{\text{flip}}$  (Distill)")
    ax.grid(alpha=0.25, lw=0.5)

    # Panel C: teacher pass-rate by relation
    ax = axes[2]
    if teacher_data and "items" in teacher_data:
        items = teacher_data["items"]
        facts = json.load(open(DATA / "facts.json"))["facts"]
        rel_by_id = {f["id"]: f["relation"] for f in facts}
        rel_pass: dict[str, list[bool]] = defaultdict(list)
        for it in items:
            rel = rel_by_id.get(it["fact_id"], "?")
            rel_pass[rel].append(bool(it.get("teacher_passed", False)))
        rels = sorted(rel_pass)
        rates = [sum(rel_pass[r])/len(rel_pass[r]) for r in rels]
        y = np.arange(len(rels))
        ax.barh(y, rates, color="#888888", edgecolor="black", linewidth=0.5)
        ax.set_yticks(y)
        ax.set_yticklabels(rels)
        ax.set_xlim(0, 1.02)
        overall = sum(sum(v) for v in rel_pass.values()) / max(1, sum(len(v) for v in rel_pass.values()))
        ax.set_title(f"(c) Teacher pass-rate (overall {overall:.2f})")
        ax.axvline(0.7, color="black", lw=0.7, ls="--", alpha=0.5)
        ax.set_xlabel("pass rate")
        ax.grid(axis="x", alpha=0.25, lw=0.5)
    else:
        ax.text(0.5, 0.5, "teacher_data.json missing", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("(c) Teacher pass-rate")

    fig.tight_layout(pad=0.6, w_pad=1.4)
    fig.savefig(MEDIA / "fig_exp3.pdf", bbox_inches="tight")
    fig.savefig(MEDIA / "fig_exp3.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


def main():
    facts_meta = {f["id"]: f for f in json.load(open(DATA / "facts.json"))["facts"]}
    exp1_rows = load_jsonl(RESULTS / "exp1.jsonl")
    exp2_rows = load_jsonl(RESULTS / "exp2.jsonl")
    exp3_rows = load_jsonl(RESULTS / "exp3.jsonl")
    teacher_data = None
    teacher_path = DATA / "teacher_data.json"
    if teacher_path.exists():
        try:
            teacher_data = json.load(open(teacher_path))
        except json.JSONDecodeError:
            teacher_data = None

    print(f"loaded exp1={len(exp1_rows)} rows, exp2={len(exp2_rows)} rows, exp3={len(exp3_rows)} rows")

    plot_headline(exp2_rows, exp1_rows, exp3_rows)
    plot_difficulty(exp1_rows, exp2_rows, exp3_rows)
    plot_final_state(exp1_rows, exp3_rows)
    plot_per_relation(exp1_rows, exp2_rows, exp3_rows, facts_meta)
    plot_exp1_standalone(exp1_rows)
    plot_exp3_standalone(exp1_rows, exp3_rows, teacher_data)

    print(f"figures written to {MEDIA}")


if __name__ == "__main__":
    main()
