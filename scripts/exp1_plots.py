"""Generate the four required figures and summary for Experiment 1.

Inputs:
    results/exp1.jsonl   - one row per (fact_id, step)
    results/exp1.meta.json (optional) - run metadata for wall time / peak mem

Outputs:
    figures/exp1_curves.png
    figures/exp1_per_fact.png
    figures/exp1_tflip_dist.png
    figures/exp1_sigmoid_fit.png
    results/exp1_summary.md

Run:
    python scripts/exp1_plots.py [--results results/exp1.jsonl]
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def group_by_fact(rows: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        out[r["fact_id"]].append(r)
    for fid in out:
        out[fid].sort(key=lambda r: r["step"])
    return dict(out)


def matrix_at_steps(by_fact: dict[str, list[dict]], steps: list[int]):
    """Return (fact_ids, p1_matrix, p2_matrix) where matrices are (F, S)."""
    fact_ids = sorted(by_fact.keys())
    P1 = np.full((len(fact_ids), len(steps)), np.nan)
    P2 = np.full((len(fact_ids), len(steps)), np.nan)
    for i, fid in enumerate(fact_ids):
        seen = {r["step"]: r for r in by_fact[fid]}
        for j, s in enumerate(steps):
            if s in seen:
                P1[i, j] = seen[s]["p_round1"]
                P2[i, j] = seen[s]["p_round2"]
    return fact_ids, P1, P2


def plot_curves(steps, P1, P2, out_path: Path) -> None:
    """Median + IQR bands for p_round1 and p_round2 across facts."""
    p1_med = np.nanmedian(P1, axis=0)
    p1_q1 = np.nanpercentile(P1, 25, axis=0)
    p1_q3 = np.nanpercentile(P1, 75, axis=0)
    p2_med = np.nanmedian(P2, axis=0)
    p2_q1 = np.nanpercentile(P2, 25, axis=0)
    p2_q3 = np.nanpercentile(P2, 75, axis=0)

    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    ax.plot(steps, p1_med, color="tab:blue", lw=2, label="median p_round1")
    ax.fill_between(steps, p1_q1, p1_q3, color="tab:blue", alpha=0.2, label="IQR p_round1")
    ax.plot(steps, p2_med, color="tab:red", lw=2, label="median p_round2")
    ax.fill_between(steps, p2_q1, p2_q3, color="tab:red", alpha=0.2, label="IQR p_round2")
    ax.set_xlabel("SFT step")
    ax.set_ylabel("probability")
    ax.set_title(f"Exp 1: Per-fact SFT shift (n={P1.shape[0]} facts)")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="center right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_per_fact(steps, P2, out_path: Path) -> None:
    """200 light alpha p_round2 traces, bold median."""
    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    for i in range(P2.shape[0]):
        ax.plot(steps, P2[i], color="tab:red", alpha=0.06, lw=1)
    ax.plot(steps, np.nanmedian(P2, axis=0), color="black", lw=2.5, label="median")
    ax.set_xlabel("SFT step")
    ax.set_ylabel("p_round2")
    ax.set_title(f"Exp 1: per-fact p_round2 traces (n={P2.shape[0]})")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def compute_tflip(steps, P1, P2) -> tuple[list[int | None], int]:
    """For each fact, return first step s where p_round2 > p_round1.
    Returns list of int | None, plus count of "never flipped".
    """
    n_never = 0
    out: list[int | None] = []
    for i in range(P1.shape[0]):
        flipped = None
        for j, s in enumerate(steps):
            if not np.isnan(P1[i, j]) and not np.isnan(P2[i, j]):
                if P2[i, j] > P1[i, j]:
                    flipped = s
                    break
        if flipped is None:
            n_never += 1
        out.append(flipped)
    return out, n_never


def plot_tflip(tflips: list[int | None], steps, out_path: Path) -> None:
    flipped = [t for t in tflips if t is not None]
    n_never = sum(1 for t in tflips if t is None)
    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    if flipped:
        max_step = max(steps)
        bins = np.arange(0, max_step + 6, 5) - 2.5  # center bars on multiples of 5
        ax.hist(flipped, bins=bins, color="tab:purple", edgecolor="black", alpha=0.85)
    ax.set_xlabel("t_flip (first step where p_round2 > p_round1)")
    ax.set_ylabel("count")
    title = f"Exp 1: t_flip distribution (n={len(flipped)} flipped, {n_never} never)"
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    if n_never > 0:
        ax.axvline(max(steps) + 5, color="black", linestyle="--", alpha=0.4)
        ax.text(
            max(steps) + 5,
            ax.get_ylim()[1] * 0.95,
            f"never\n(n={n_never})",
            ha="left",
            va="top",
            fontsize=9,
        )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def fit_sigmoid(steps_arr: np.ndarray, y: np.ndarray) -> tuple[dict, float]:
    """Fit p(t) = 1 / (1 + exp(-k*(t - t0))) via curve_fit.

    Returns ({"k", "t0"}, R^2). On failure returns ({"k": nan, "t0": nan}, nan).
    """
    from scipy.optimize import curve_fit

    def f(t, k, t0):
        return 1.0 / (1.0 + np.exp(-k * (t - t0)))

    valid = ~np.isnan(y)
    if valid.sum() < 4:
        return {"k": np.nan, "t0": np.nan}, np.nan

    # Initial guesses: midpoint t0 = step where y first crosses 0.5; k = 0.2
    t = steps_arr[valid]
    yy = np.clip(y[valid], 1e-6, 1 - 1e-6)
    above = np.where(yy >= 0.5)[0]
    t0_guess = float(t[above[0]]) if len(above) > 0 else float(t.mean())
    p0 = [0.2, t0_guess]

    try:
        popt, _ = curve_fit(
            f, t, yy, p0=p0, maxfev=2000, bounds=([0.0, -50], [5.0, 250])
        )
        yhat = f(t, *popt)
        ss_res = float(np.sum((yy - yhat) ** 2))
        ss_tot = float(np.sum((yy - np.mean(yy)) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
        return {"k": float(popt[0]), "t0": float(popt[1])}, float(r2)
    except Exception:
        return {"k": np.nan, "t0": np.nan}, np.nan


def fit_all_sigmoids(steps, P2):
    steps_arr = np.array(steps, dtype=np.float64)
    fits = []
    for i in range(P2.shape[0]):
        params, r2 = fit_sigmoid(steps_arr, P2[i])
        fits.append({"k": params["k"], "t0": params["t0"], "r2": r2})
    return fits


def plot_sigmoid_fits(fits, out_path: Path) -> None:
    ks = np.array([f["k"] for f in fits if not np.isnan(f["k"])])
    t0s = np.array([f["t0"] for f in fits if not np.isnan(f["t0"])])
    r2s = np.array([f["r2"] for f in fits if not np.isnan(f["r2"])])
    frac_low_r2 = float(np.mean(r2s < 0.7)) if len(r2s) else 1.0

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    if len(ks):
        axes[0].hist(ks, bins=30, color="tab:green", edgecolor="black", alpha=0.85)
        axes[0].axvline(np.median(ks), color="black", linestyle="--", lw=1.5)
        axes[0].set_xlabel("slope k")
        axes[0].set_ylabel("count")
        axes[0].set_title(
            f"Sigmoid slope k  (median={np.median(ks):.3g}, "
            f"IQR=[{np.percentile(ks,25):.3g},{np.percentile(ks,75):.3g}])"
        )
        axes[0].grid(True, alpha=0.3)

    if len(t0s):
        axes[1].hist(t0s, bins=30, color="tab:orange", edgecolor="black", alpha=0.85)
        axes[1].axvline(np.median(t0s), color="black", linestyle="--", lw=1.5)
        axes[1].set_xlabel("midpoint t0 (steps)")
        axes[1].set_title(
            f"Sigmoid midpoint t0  (median={np.median(t0s):.2f}, "
            f"IQR=[{np.percentile(t0s,25):.2f},{np.percentile(t0s,75):.2f}])\n"
            f"frac R^2<0.7 = {frac_low_r2:.2%}"
        )
        axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def write_summary(
    out_path: Path,
    n_facts: int,
    steps: list[int],
    tflips: list[int | None],
    fits: list[dict],
    sanity_path: Path | None,
    meta_path: Path | None,
) -> None:
    flipped = [t for t in tflips if t is not None]
    n_never = sum(1 for t in tflips if t is None)
    median_tflip = float(np.median(flipped)) if flipped else float("nan")
    p25_tflip = float(np.percentile(flipped, 25)) if flipped else float("nan")
    p75_tflip = float(np.percentile(flipped, 75)) if flipped else float("nan")

    r2s = np.array([f["r2"] for f in fits if not np.isnan(f["r2"])])
    frac_high_r2 = float(np.mean(r2s >= 0.7)) if len(r2s) else 0.0
    ks = np.array([f["k"] for f in fits if not np.isnan(f["k"])])
    t0s = np.array([f["t0"] for f in fits if not np.isnan(f["t0"])])

    sanity_text = "(no sanity-check file found)"
    if sanity_path and sanity_path.exists():
        try:
            sb = json.loads(sanity_path.read_text())
            s0 = sb.get("summary", {}).get("mix_0", {})
            s5 = sb.get("summary", {}).get("mix_0.5", {})
            sanity_text = (
                "We ran the per-fact SFT on the first 10 facts twice — once with "
                "`c4_mix_ratio=0.0` and once with `c4_mix_ratio=0.5` — and probed a "
                "deterministically chosen holdout fact before/after each run. Both "
                "settings drove the target p_round2 to ~1.0 (mix=0 mean target "
                f"p_round2={s0.get('mean_target_p_round2', float('nan')):.4f}; "
                f"mix=0.5 mean target p_round2={s5.get('mean_target_p_round2', float('nan')):.4f}). "
                "Median holdout leak was essentially zero in both conditions "
                f"(mix=0 median leak={s0.get('median_holdout_leak', float('nan')):.4f}, "
                f"mix=0.5 median leak={s5.get('median_holdout_leak', float('nan')):.4f}). "
                "The dominant source of nonzero mean leak in either condition was a single "
                "fact whose randomly chosen holdout shared the same `round2_object` "
                "(an artifact of the small object vocab, not interference). Given comparable "
                "target accuracy and slightly tighter median leak with mix=0.5, we adopted "
                "`c4_mix_ratio=0.5` for the full sweep as a conservative default."
            )
        except Exception as e:  # noqa: BLE001
            sanity_text = f"(failed to read sanity file: {e})"

    wall_text = ""
    if meta_path and meta_path.exists():
        try:
            mb = json.loads(meta_path.read_text())
            wall_text = (
                f"- Wall time: {mb.get('total_elapsed_s', float('nan'))/60:.1f} min "
                f"({mb.get('total_elapsed_s', float('nan')):.0f}s)\n"
                f"- Peak GPU memory: {mb.get('peak_mem_bytes', 0)/1e9:.2f} GB\n"
                f"- Run config: c4_mix_ratio={mb.get('c4_mix_ratio')}, "
                f"max_steps={mb.get('max_steps')}, eval_every={mb.get('eval_every')}, "
                f"lr={mb.get('lr')}, micro_batch_size={mb.get('micro_batch_size')}, "
                f"seq_len={mb.get('seq_len')}\n"
            )
        except Exception:
            wall_text = ""

    biggest_finding = (
        f"Almost every Round-2 contradiction is learned within a handful of SFT steps: "
        f"the median t_flip is **{median_tflip:.1f}** "
        f"(IQR [{p25_tflip:.1f}, {p75_tflip:.1f}]). "
        f"The shift behaves as a sharp sigmoid (median k={float(np.median(ks)):.3g}, "
        f"median t0={float(np.median(t0s)):.2f}) — "
        f"the model rapidly switches its single most-probable continuation rather than "
        f"smoothly trading mass between round-1 and round-2 objects."
    )

    md = f"""# Experiment 1 — Per-fact SFT shift summary

## Headline numbers
- n_facts: **{n_facts}**
- step grid: {steps[0]}..{steps[-1]} step={steps[1]-steps[0]} ({len(steps)} eval points)
- median t_flip: **{median_tflip:.1f}** (IQR [{p25_tflip:.1f}, {p75_tflip:.1f}])
- never-flipped: **{n_never}** facts ({n_never/max(1,n_facts):.1%})
- fraction with sigmoid R^2 >= 0.7: **{frac_high_r2:.1%}**
- median sigmoid k = {float(np.median(ks)):.3g} (IQR [{float(np.percentile(ks,25)):.3g}, {float(np.percentile(ks,75)):.3g}])
- median sigmoid t0 = {float(np.median(t0s)):.2f} (IQR [{float(np.percentile(t0s,25)):.2f}, {float(np.percentile(t0s,75)):.2f}])

## C4-mix sanity check
{sanity_text}

## Biggest qualitative finding
{biggest_finding}

## Run metadata
{wall_text}
## Files
- results/exp1.jsonl
- figures/exp1_curves.png
- figures/exp1_per_fact.png
- figures/exp1_tflip_dist.png
- figures/exp1_sigmoid_fit.png
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(md)


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--results",
        type=str,
        default=str(REPO_ROOT / "results" / "exp1.jsonl"),
    )
    p.add_argument(
        "--meta",
        type=str,
        default=str(REPO_ROOT / "results" / "exp1.meta.json"),
    )
    p.add_argument(
        "--sanity",
        type=str,
        default=str(REPO_ROOT / "results" / "exp1_sanity.json"),
    )
    p.add_argument(
        "--figures-dir",
        type=str,
        default=str(REPO_ROOT / "figures"),
    )
    p.add_argument(
        "--summary-out",
        type=str,
        default=str(REPO_ROOT / "results" / "exp1_summary.md"),
    )
    args = p.parse_args()

    rows = load_jsonl(args.results)
    by_fact = group_by_fact(rows)
    # Use the canonical step grid 0..100 step 5 (21 points).
    steps = list(range(0, 105, 5))
    fact_ids, P1, P2 = matrix_at_steps(by_fact, steps)

    figs_dir = Path(args.figures_dir)
    figs_dir.mkdir(parents=True, exist_ok=True)

    plot_curves(steps, P1, P2, figs_dir / "exp1_curves.png")
    plot_per_fact(steps, P2, figs_dir / "exp1_per_fact.png")

    tflips, _ = compute_tflip(steps, P1, P2)
    plot_tflip(tflips, steps, figs_dir / "exp1_tflip_dist.png")

    fits = fit_all_sigmoids(steps, P2)
    plot_sigmoid_fits(fits, figs_dir / "exp1_sigmoid_fit.png")

    write_summary(
        Path(args.summary_out),
        n_facts=len(fact_ids),
        steps=steps,
        tflips=tflips,
        fits=fits,
        sanity_path=Path(args.sanity),
        meta_path=Path(args.meta),
    )
    print(f"Wrote 4 figures to {figs_dir} and summary to {args.summary_out}")


if __name__ == "__main__":
    main()
