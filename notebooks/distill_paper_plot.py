"""Two-panel figure for the merged self-distillation section.

Panel (a) LoRA, panel (b) FT. Each panel: Exp 1 (SFT), argmax distillation
(Exp 3), full-distribution KD (Exp 4). On (b) FT we additionally overlay a
faint Exp 4 curve restricted to teacher-passed facts so the reader can see
that the gap between argmax and full-dist is exactly the 36 teacher-failed
facts pulling the median down.

Writes:
  figures/fig_distill.pdf  (and .png)
"""
from __future__ import annotations

import json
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
TEACHER_FT = REPO_ROOT / "data" / "teacher_data_kd_ft.json"

C_SFT = "#1f77b4"
C_ARGMAX = "#d62728"
C_FULLDIST = "#2ca02c"


def read_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def aggregate(recs, filter_ids=None):
    d: dict[int, list[float]] = {}
    for r in recs:
        if filter_ids is not None and r["fact_id"] not in filter_ids:
            continue
        d.setdefault(int(r["step"]), []).append(float(r["p_round2"]))
    return d


def plot_curve(ax, recs, label, color, filter_ids=None, linestyle="-",
               linewidth=2.0, alpha_band=0.15, with_band=True):
    if not recs:
        return
    d = aggregate(recs, filter_ids=filter_ids)
    if not d:
        return
    steps = sorted(d.keys())
    med = [np.median(d[s]) for s in steps]
    ax.plot(steps, med, label=label, color=color, linestyle=linestyle, linewidth=linewidth)
    if with_band:
        q25 = [np.quantile(d[s], 0.25) for s in steps]
        q75 = [np.quantile(d[s], 0.75) for s in steps]
        ax.fill_between(steps, q25, q75, color=color, alpha=alpha_band)


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    teacher_ft = json.loads(TEACHER_FT.read_text()) if TEACHER_FT.exists() else None
    passed_ft = {x["fact_id"] for x in (teacher_ft or {}).get("items", []) if x["teacher_passed"]}

    e1l, e3l, e4l = (read_jsonl(p) for p in (EXP1_LORA, EXP3_LORA, EXP4_LORA))
    e1f, e3f, e4f = (read_jsonl(p) for p in (EXP1_FT, EXP3_FT, EXP4_FT))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    # (a) LoRA
    ax = axes[0]
    plot_curve(ax, e1l, "Exp 1 (SFT)", C_SFT)
    plot_curve(ax, e3l, "argmax distillation", C_ARGMAX)
    plot_curve(ax, e4l, "full-distribution KD", C_FULLDIST)
    ax.set_xlabel("student gradient step")
    ax.set_ylabel("median p_round2 (IQR band)")
    ax.set_title("(a) LoRA Round 1 prior")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(alpha=0.3)

    # (b) FT
    ax = axes[1]
    plot_curve(ax, e1f, "Exp 1 FT (SFT)", C_SFT)
    plot_curve(ax, e3f, "argmax distillation (n=164)", C_ARGMAX)
    plot_curve(ax, e4f, "full-distribution KD (n=200)", C_FULLDIST)
    if e4f and passed_ft:
        plot_curve(ax, e4f, f"full-dist KD, teacher-passed only (n={len(passed_ft)})",
                   C_FULLDIST, filter_ids=passed_ft, linestyle="--",
                   linewidth=1.5, with_band=False)
    ax.set_xlabel("student gradient step")
    ax.set_ylabel("median p_round2 (IQR band)")
    ax.set_title("(b) Full-parameter Round 1 prior")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="center right", fontsize=9)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    LOCAL_FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(LOCAL_FIG / "fig_distill.pdf")
    fig.savefig(LOCAL_FIG / "fig_distill.png", dpi=150)
    plt.close(fig)
    print("wrote fig_distill.{pdf,png}")


if __name__ == "__main__":
    main()
