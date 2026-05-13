"""Exp 4 paper plots.

Generates a single figure with four panels:
  (a) LoRA: median p_round2 vs step, comparing Exp 1 / Exp 3 / Exp 4.
  (b) FT:   same.
  (c) FT:   Exp 4 broken out by teacher-pass vs teacher-fail subset, vs Exp 1.
  (d) FT:   step-100 p_round2 scatter (Exp 1 vs Exp 4) coloured by teacher_passed.

Writes:
  figures/fig_exp4.pdf  (and .png)
  figures/exp4_combined.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCAL_FIG = REPO_ROOT / "figures"

EXP1_LORA = REPO_ROOT / "results" / "exp1.jsonl"
EXP3_LORA = REPO_ROOT / "results" / "exp3.jsonl"
EXP4_LORA = REPO_ROOT / "results" / "exp4.jsonl"
EXP1_FT = REPO_ROOT / "results" / "exp1_ft.jsonl"
EXP3_FT = REPO_ROOT / "results" / "exp3_ft.jsonl"
EXP4_FT = REPO_ROOT / "results" / "exp4_ft.jsonl"

TEACHER_LORA = REPO_ROOT / "data" / "teacher_data_kd.json"
TEACHER_FT = REPO_ROOT / "data" / "teacher_data_kd_ft.json"

COLORS = {
    "exp1": "#1f77b4",
    "exp3": "#d62728",
    "exp4": "#2ca02c",
    "exp4_pass": "#2ca02c",
    "exp4_fail": "#9467bd",
}


def read_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def aggregate(recs, key="p_round2", filter_ids=None):
    d: dict[int, list[float]] = {}
    for r in recs:
        if filter_ids is not None and r["fact_id"] not in filter_ids:
            continue
        d.setdefault(int(r["step"]), []).append(float(r[key]))
    return d


def plot_curve(ax, recs, label, color, filter_ids=None, linestyle="-"):
    if not recs:
        return
    d = aggregate(recs, filter_ids=filter_ids)
    if not d:
        return
    steps = sorted(d.keys())
    med = [np.median(d[s]) for s in steps]
    q25 = [np.quantile(d[s], 0.25) for s in steps]
    q75 = [np.quantile(d[s], 0.75) for s in steps]
    ax.plot(steps, med, label=label, color=color, linestyle=linestyle, linewidth=2)
    ax.fill_between(steps, q25, q75, color=color, alpha=0.13)


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    e1l = read_jsonl(EXP1_LORA)
    e3l = read_jsonl(EXP3_LORA)
    e4l = read_jsonl(EXP4_LORA)
    e1f = read_jsonl(EXP1_FT)
    e3f = read_jsonl(EXP3_FT)
    e4f = read_jsonl(EXP4_FT)

    teacher_ft = json.loads(TEACHER_FT.read_text()) if TEACHER_FT.exists() else None
    teacher_lora = json.loads(TEACHER_LORA.read_text()) if TEACHER_LORA.exists() else None

    passed_ft = {x["fact_id"] for x in (teacher_ft or {}).get("items", []) if x["teacher_passed"]}
    failed_ft = {x["fact_id"] for x in (teacher_ft or {}).get("items", []) if not x["teacher_passed"]}
    passed_lora = {x["fact_id"] for x in (teacher_lora or {}).get("items", []) if x["teacher_passed"]}
    failed_lora = {x["fact_id"] for x in (teacher_lora or {}).get("items", []) if not x["teacher_passed"]}

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    # (a) LoRA: Exp 1/3/4 median curves
    ax = axes[0, 0]
    plot_curve(ax, e1l, "Exp 1 (SFT)", COLORS["exp1"])
    plot_curve(ax, e3l, "Exp 3 (ICL-gated SFT)", COLORS["exp3"])
    plot_curve(ax, e4l, "Exp 4 (logit KD)", COLORS["exp4"])
    ax.set_xlabel("step")
    ax.set_ylabel("median p_round2 (IQR band)")
    ax.set_title("(a) LoRA: per-fact dynamics")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)

    # (b) FT: Exp 1/3/4 median curves
    ax = axes[0, 1]
    plot_curve(ax, e1f, "Exp 1 FT (SFT)", COLORS["exp1"])
    plot_curve(ax, e3f, "Exp 3 FT (ICL-gated SFT)", COLORS["exp3"])
    plot_curve(ax, e4f, "Exp 4 FT (logit KD)", COLORS["exp4"])
    ax.set_xlabel("step")
    ax.set_ylabel("median p_round2 (IQR band)")
    ax.set_title("(b) Full-parameter: per-fact dynamics")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="center right")
    ax.grid(alpha=0.3)

    # (c) FT: Exp 4 by teacher-pass subset, with Exp 1 as reference
    ax = axes[1, 0]
    if e4f and (passed_ft or failed_ft):
        plot_curve(ax, e1f, f"Exp 1 (passed n={len(passed_ft)})",
                   COLORS["exp1"], filter_ids=passed_ft, linestyle="--")
        plot_curve(ax, e1f, f"Exp 1 (failed n={len(failed_ft)})",
                   COLORS["exp1"], filter_ids=failed_ft, linestyle=":")
        plot_curve(ax, e4f, f"Exp 4 (passed n={len(passed_ft)})",
                   COLORS["exp4_pass"], filter_ids=passed_ft)
        plot_curve(ax, e4f, f"Exp 4 (failed n={len(failed_ft)})",
                   COLORS["exp4_fail"], filter_ids=failed_ft)
        ax.set_xlabel("step")
        ax.set_ylabel("median p_round2")
        ax.set_title("(c) FT: Exp 4 by teacher-pass subset")
        ax.set_ylim(0, 1.05)
        ax.legend(loc="center right", fontsize=9)
        ax.grid(alpha=0.3)

    # (d) FT: per-fact final p_round2 scatter, Exp 1 vs Exp 4, coloured by teacher_passed
    ax = axes[1, 1]
    if e1f and e4f:
        def per_fact_final(recs, max_step=100):
            by_fact = {}
            for r in recs:
                if int(r["step"]) == max_step:
                    by_fact[r["fact_id"]] = float(r["p_round2"])
            return by_fact
        f1 = per_fact_final(e1f)
        f4 = per_fact_final(e4f)
        common = sorted(set(f1) & set(f4))
        xs = np.array([f1[k] for k in common])
        ys = np.array([f4[k] for k in common])
        passed = np.array([k in passed_ft for k in common])
        ax.scatter(xs[passed], ys[passed], s=20, alpha=0.6,
                   color=COLORS["exp4_pass"], label=f"teacher passed (n={passed.sum()})")
        ax.scatter(xs[~passed], ys[~passed], s=20, alpha=0.7,
                   color=COLORS["exp4_fail"], label=f"teacher failed (n={(~passed).sum()})")
        ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
        ax.set_xlim(-0.02, 1.05)
        ax.set_ylim(-0.02, 1.05)
        ax.set_xlabel("Exp 1 FT p_round2 (step 100)")
        ax.set_ylabel("Exp 4 FT p_round2 (step 100)")
        ax.set_title("(d) FT: per-fact step-100 p_round2")
        ax.legend(loc="upper left", fontsize=9)
        ax.grid(alpha=0.3)

    fig.tight_layout()
    LOCAL_FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(LOCAL_FIG / "exp4_combined.png", dpi=150)
    fig.savefig(LOCAL_FIG / "fig_exp4.pdf")
    fig.savefig(LOCAL_FIG / "fig_exp4.png", dpi=150)
    plt.close(fig)

    # Print a numerical summary too.
    print("=== Numerical summary ===")
    for name, recs, ids in [
        ("LoRA Exp 4 (all)", e4l, None),
        ("FT   Exp 1 (passed)", e1f, passed_ft),
        ("FT   Exp 1 (failed)", e1f, failed_ft),
        ("FT   Exp 4 (passed)", e4f, passed_ft),
        ("FT   Exp 4 (failed)", e4f, failed_ft),
    ]:
        d = aggregate(recs, filter_ids=ids)
        if not d:
            continue
        finals = d.get(100, [])
        steps5 = d.get(5, [])
        if finals:
            print(f"{name:<25s}  step5 med={np.median(steps5):.4f}  "
                  f"step100 med={np.median(finals):.4f}  n={len(finals)}")


if __name__ == "__main__":
    main()
