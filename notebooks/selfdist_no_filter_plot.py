"""Single-panel comparison of argmax vs full-distribution self-distillation
across two teacher-context sizes (N=1, N=5), no rejection sampling.

One plot, four lines:
  argmax N=1, argmax N=5, full-dist KD N=1, full-dist KD N=5.

Writes:
  figures/fig_selfdist.pdf  (and .png)
  figures/selfdist_no_filter.png
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCAL_FIG = REPO_ROOT / "figures"

RUNS = [
    ("argmax", 1, "argmax SFT, N=1",          "#d62728", "--"),
    ("argmax", 5, "argmax SFT, N=5",          "#d62728", "-"),
    ("kd",     1, "full-distribution KD, N=1", "#2ca02c", "--"),
    ("kd",     5, "full-distribution KD, N=5", "#2ca02c", "-"),
]


def jsonl_path(variant: str, n: int) -> Path:
    return REPO_ROOT / "results" / f"selfdist_{variant}_n{n}_ft.jsonl"


def read_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def aggregate(recs: list[dict]) -> dict[int, list[float]]:
    d: dict[int, list[float]] = {}
    for r in recs:
        d.setdefault(int(r["step"]), []).append(float(r["p_round2"]))
    return d


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 4.8))

    for variant, n, label, color, ls in RUNS:
        recs = read_jsonl(jsonl_path(variant, n))
        if not recs:
            print(f"[skip] no data for {variant} n={n}")
            continue
        agg = aggregate(recs)
        steps = sorted(agg.keys())
        med = [np.median(agg[s]) for s in steps]
        q25 = [np.quantile(agg[s], 0.25) for s in steps]
        q75 = [np.quantile(agg[s], 0.75) for s in steps]
        ax.plot(steps, med, label=label, color=color, linestyle=ls, linewidth=2.0)
        ax.fill_between(steps, q25, q75, color=color, alpha=0.10)

    ax.set_xlabel("student gradient step")
    ax.set_ylabel("median p_round2 (IQR band)")
    ax.set_ylim(0, 1.05)
    ax.set_title("Self-distillation without rejection sampling, full-parameter regime")
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(alpha=0.3)
    fig.tight_layout()

    LOCAL_FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(LOCAL_FIG / "selfdist_no_filter.png", dpi=150)
    fig.savefig(LOCAL_FIG / "fig_selfdist.pdf")
    fig.savefig(LOCAL_FIG / "fig_selfdist.png", dpi=150)
    plt.close(fig)
    print("wrote fig_selfdist.{pdf,png}")

    # Numerical summary
    print("\n=== Median p_round2 by run / step ===")
    print(f"{'run':<35s}  step5      step100")
    for variant, n, label, _, _ in RUNS:
        recs = read_jsonl(jsonl_path(variant, n))
        if not recs:
            continue
        agg = aggregate(recs)
        s5 = np.median(agg.get(5, [])) if 5 in agg else float("nan")
        s100 = np.median(agg.get(100, [])) if 100 in agg else float("nan")
        print(f"{label:<35s}  {s5:7.4f}    {s100:7.4f}")


if __name__ == "__main__":
    main()
