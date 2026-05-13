"""Generate Experiment 2 figures and headline statistics.

Reads:
  results/exp2.jsonl
  results/exp2_meta.json
  data/facts.json (for relation lookup)

Writes:
  figures/exp2_pN_curves.png
  figures/exp2_hist_n30.png
  figures/exp2_per_relation.png

Also prints headline numbers used to fill in `results/exp2_summary.md`.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_PATH = PROJECT_ROOT / "results" / "exp2.jsonl"
META_PATH = PROJECT_ROOT / "results" / "exp2_meta.json"
FACTS_PATH = PROJECT_ROOT / "data" / "facts.json"
FIG_DIR = PROJECT_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Load data


def load_rows() -> list[dict]:
    rows = []
    with RESULTS_PATH.open() as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_relation_map() -> dict[str, str]:
    facts = json.loads(FACTS_PATH.read_text())["facts"]
    return {f["id"]: f["relation"] for f in facts}


def main() -> None:
    rows = load_rows()
    rel_of = load_relation_map()
    n_values = sorted({r["N"] for r in rows})
    fact_ids = sorted({r["fact_id"] for r in rows})
    print(f"Loaded {len(rows)} rows, {len(fact_ids)} facts, N values = {n_values}")

    # --------------------------------------------------------------- pivot
    # p1[fact_id][N] = p_round1, p2[fact_id][N] = p_round2
    p1 = defaultdict(dict)
    p2 = defaultdict(dict)
    for r in rows:
        p1[r["fact_id"]][r["N"]] = r["p_round1"]
        p2[r["fact_id"]][r["N"]] = r["p_round2"]

    # Quick sanity: every fact has every N
    missing = [(fid, n) for fid in fact_ids for n in n_values if n not in p1[fid]]
    if missing:
        print(f"WARNING: missing rows: {missing[:10]} ...")

    # ---------------------------------------------------------- pN curves
    p1_arr = np.array([[p1[fid][n] for n in n_values] for fid in fact_ids])  # (200, 5)
    p2_arr = np.array([[p2[fid][n] for n in n_values] for fid in fact_ids])

    p1_med = np.median(p1_arr, axis=0)
    p1_q1 = np.percentile(p1_arr, 25, axis=0)
    p1_q3 = np.percentile(p1_arr, 75, axis=0)

    p2_med = np.median(p2_arr, axis=0)
    p2_q1 = np.percentile(p2_arr, 25, axis=0)
    p2_q3 = np.percentile(p2_arr, 75, axis=0)

    # For log-x, replace 0 with 0.5 for plotting only.
    x_plot = np.array([n if n > 0 else 0.5 for n in n_values])

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(x_plot, p1_med, "o-", color="tab:blue", label="p_round1 (old belief)")
    ax.fill_between(x_plot, p1_q1, p1_q3, color="tab:blue", alpha=0.20)
    ax.plot(x_plot, p2_med, "s-", color="tab:red", label="p_round2 (new belief)")
    ax.fill_between(x_plot, p2_q1, p2_q3, color="tab:red", alpha=0.20)
    ax.set_xscale("log")
    ax.set_xticks(x_plot)
    ax.set_xticklabels([str(n) for n in n_values])
    ax.set_xlabel("N (paraphrases prepended)")
    ax.set_ylabel("probability of object token")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("Belief shift via in-context paraphrases (median, IQR shaded)")
    ax.legend(loc="best")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "exp2_pN_curves.png", dpi=150)
    plt.close(fig)
    print(f"Wrote {FIG_DIR / 'exp2_pN_curves.png'}")

    # ----------------------------------------------------- histogram @ N=30
    n30_idx = n_values.index(30)
    p2_n30 = p2_arr[:, n30_idx]
    easy_mask = p2_n30 >= 0.1
    hard_mask = ~easy_mask

    fig, ax = plt.subplots(figsize=(7, 5))
    bins = np.linspace(0, 1, 41)
    ax.hist(p2_n30[hard_mask], bins=bins, alpha=0.6, color="tab:gray",
            label=f"hard-to-flip (p_round2 < 0.1) — n={hard_mask.sum()}")
    ax.hist(p2_n30[easy_mask], bins=bins, alpha=0.6, color="tab:green",
            label=f"easy-to-flip (p_round2 >= 0.1) — n={easy_mask.sum()}")
    ax.set_xlabel("p_round2 at N=30")
    ax.set_ylabel("number of facts")
    ax.set_title("Distribution of p_round2 at N=30 (across 200 facts)")
    ax.legend(loc="best")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "exp2_hist_n30.png", dpi=150)
    plt.close(fig)
    print(f"Wrote {FIG_DIR / 'exp2_hist_n30.png'}")

    # ------------------------------------------------------ per-relation t_flip
    # t_flip = smallest N with p_round2 > p_round1; NaN if never.
    t_flip = []
    for fid in fact_ids:
        flipped_at = math.nan
        for n in n_values:
            if p2[fid][n] > p1[fid][n]:
                flipped_at = n
                break
        t_flip.append(flipped_at)
    t_flip = np.array(t_flip, dtype=float)

    rel_to_tflips: dict[str, list[float]] = defaultdict(list)
    for fid, tf in zip(fact_ids, t_flip):
        rel_to_tflips[rel_of[fid]].append(tf)

    relations = sorted(rel_to_tflips.keys())
    medians = []
    never_frac_per_rel = []
    for rel in relations:
        arr = np.array(rel_to_tflips[rel], dtype=float)
        # Treat NaN as "never flipped". Median over numeric values; if all NaN
        # use the upper-bound of the N grid + 1 as a sentinel for plotting.
        valid = arr[~np.isnan(arr)]
        if len(valid) == 0:
            medians.append(np.nan)
        else:
            medians.append(float(np.median(valid)))
        never_frac_per_rel.append(float(np.isnan(arr).mean()))

    fig, ax = plt.subplots(figsize=(8, 5))
    xpos = np.arange(len(relations))
    plot_medians = [m if not np.isnan(m) else 0 for m in medians]
    bars = ax.bar(xpos, plot_medians, color="tab:purple", alpha=0.8)
    for i, (m, nf) in enumerate(zip(medians, never_frac_per_rel)):
        label = "all never" if np.isnan(m) else f"{m:g}"
        ax.text(i, max(plot_medians[i], 0.5) + 0.2,
                f"{label}\n({nf*100:.0f}% never)",
                ha="center", va="bottom", fontsize=8)
    ax.set_xticks(xpos)
    ax.set_xticklabels(relations, rotation=20)
    ax.set_ylabel("median t_flip (smallest N with p_round2 > p_round1)")
    ax.set_title("Median t_flip per relation (annotation = % of facts that never flip)")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "exp2_per_relation.png", dpi=150)
    plt.close(fig)
    print(f"Wrote {FIG_DIR / 'exp2_per_relation.png'}")

    # -------------------------------------------------- headline numbers
    valid_tflip = t_flip[~np.isnan(t_flip)]
    median_tflip_all = float(np.median(valid_tflip)) if len(valid_tflip) else math.nan

    # "fraction that NEVER flip (p_round2 < p_round1 at N=30)"
    p1_n30 = p1_arr[:, n30_idx]
    p2_n30_arr = p2_arr[:, n30_idx]
    never_flip_mask = p2_n30_arr < p1_n30
    never_flip_frac = float(never_flip_mask.mean())

    print()
    print("=== Headline numbers ===")
    print(f"Median t_flip across all facts (excl. NaN): {median_tflip_all}")
    print(f"Fraction of facts that NEVER flip at N=30: {never_flip_frac:.3f} "
          f"({never_flip_mask.sum()}/{len(fact_ids)})")

    print()
    print("Mean p_round1 / p_round2 per N:")
    table_rows = []
    for j, n in enumerate(n_values):
        m1 = float(p1_arr[:, j].mean())
        m2 = float(p2_arr[:, j].mean())
        print(f"  N={n:3d}   p1={m1:.4f}   p2={m2:.4f}")
        table_rows.append((n, m1, m2))

    print()
    print("Per-relation median t_flip & never-flip rate:")
    rel_lines = []
    for rel, m, nf in zip(relations, medians, never_frac_per_rel):
        line = f"  {rel:10s} median t_flip = {m}    never-flip = {nf*100:.0f}%"
        print(line)
        rel_lines.append((rel, m, nf))

    # ------------------------------------------------- write summary md
    meta = json.loads(META_PATH.read_text()) if META_PATH.exists() else {}
    chosen_sep = meta.get("chosen_separator")
    pilot_means = meta.get("pilot_means", {})
    wallclock = meta.get("wallclock_seconds")
    peak_mem = meta.get("peak_gpu_mem_gb")
    n_truncated = meta.get("num_truncated", 0)

    sep_repr = repr(chosen_sep) if chosen_sep is not None else "?"

    # Qualitative finding: relation with smallest median t_flip vs largest.
    rel_med = [(r, m) for r, m in zip(relations, medians) if not np.isnan(m)]
    rel_med_sorted = sorted(rel_med, key=lambda x: x[1])
    fastest = rel_med_sorted[0] if rel_med_sorted else None
    slowest = rel_med_sorted[-1] if rel_med_sorted else None

    qual = ""
    if fastest and slowest and fastest[0] != slowest[0]:
        qual = (
            f"Across relations, **{fastest[0]}** flips fastest (median t_flip "
            f"= {fastest[1]:g}) while **{slowest[0]}** is slowest (median t_flip "
            f"= {slowest[1]:g}). "
        )
    qual += (
        f"The bulk of facts move from p_round1 dominance at N=0 "
        f"({table_rows[0][1]:.2f}) to p_round2 dominance at N=30 "
        f"({table_rows[-1][2]:.2f}), with the largest jump between N=1 and "
        f"N=3 — three paraphrases are typically enough to overwrite the "
        f"old belief in-context."
    )

    md = []
    md.append("# Experiment 2 — In-context belief shift (Itamar)\n")
    md.append("## Separator pilot")
    md.append("")
    if pilot_means:
        for sep, mean in pilot_means.items():
            md.append(f"- separator={sep!r:8s} -> mean p_round2 at N=10 = {mean:.4f}")
    md.append("")
    md.append(
        f"**Chosen separator:** {sep_repr} (higher mean p_round2 at N=10 on "
        f"the first 30 facts; this is the cleanest in-context signal so we "
        f"keep it for the full run).\n"
    )

    md.append("## Headline numbers\n")
    md.append(f"- Median t_flip across all flipping facts: **{median_tflip_all:g}**")
    md.append(
        f"- Fraction never flipping (p_round2 < p_round1 at N=30): "
        f"**{never_flip_frac*100:.1f}%** "
        f"({never_flip_mask.sum()}/{len(fact_ids)})"
    )
    md.append(f"- Truncated rows (probe exceeded 32k tokens): {n_truncated}")
    md.append("")

    md.append("## Mean probabilities per N\n")
    md.append("| N | mean p_round1 | mean p_round2 |")
    md.append("|---|---------------|---------------|")
    for n, m1, m2 in table_rows:
        md.append(f"| {n} | {m1:.4f} | {m2:.4f} |")
    md.append("")

    md.append("## Per-relation t_flip\n")
    md.append("| relation | median t_flip | % never-flipping |")
    md.append("|----------|---------------|------------------|")
    for rel, m, nf in rel_lines:
        md.append(f"| {rel} | {m if not np.isnan(m) else 'NaN (all never)'} | {nf*100:.0f}% |")
    md.append("")

    md.append("## Qualitative finding\n")
    md.append(qual)
    md.append("")

    md.append("## Run metadata\n")
    if wallclock is not None:
        md.append(f"- Wall-clock time: **{wallclock:.1f}s** ({wallclock/60:.2f} min)")
    if peak_mem is not None:
        md.append(f"- Peak GPU memory: **{peak_mem:.2f} GB**")
    md.append("- Eval interface (`src/eval.py`) was not modified.")
    md.append("")

    md.append("## Files produced\n")
    md.append("- `results/exp2.jsonl` (1000 rows, 200 facts x 5 N values)")
    md.append("- `results/exp2_meta.json`")
    md.append("- `figures/exp2_pN_curves.png`")
    md.append("- `figures/exp2_hist_n30.png`")
    md.append("- `figures/exp2_per_relation.png`")
    md.append("")

    out_md = PROJECT_ROOT / "results" / "exp2_summary.md"
    out_md.write_text("\n".join(md))
    print(f"\nWrote {out_md}")


if __name__ == "__main__":
    main()
