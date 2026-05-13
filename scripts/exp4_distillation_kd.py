"""Experiment 4 (LoRA): Logit Self-Distillation / Context Distillation.

Vs Exp 3 (LoRA), this is the loss-side change that makes "distillation" actually
distillation rather than ICL-gated SFT:

  * Step A caches the teacher's full TOP-K distribution at the answer position
    (not just argmax + pass/fail flag).
  * Step B trains the no-context student with KL(P_teacher || P_student) on
    that single position. No teacher_passed filter — every fact contributes,
    including the ones where the in-context teacher did not flip to round-2.

Pipeline:
  Step A — Teacher distribution caching (writes data/teacher_data_kd.json).
  Step B — Per-fact KD training (uses src/train_kd.kd_finetune_on_probe).
  Step C — Plotting.
  Step D — Summary.

Usage:
  python scripts/exp4_distillation_kd.py
  python scripts/exp4_distillation_kd.py --skip-teacher --only-step B
  python scripts/exp4_distillation_kd.py --max-facts 5      # smoke test
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import eval as eval_mod  # noqa: E402
import model as model_mod  # noqa: E402
import utils as utils_mod  # noqa: E402
import train_kd  # noqa: E402

from scripts._gpu_lock import gpu_lock  # noqa: E402


FACTS_PATH = REPO_ROOT / "data" / "facts.json"
TEACHER_DATA_PATH = REPO_ROOT / "data" / "teacher_data_kd.json"
EXP4_JSONL = REPO_ROOT / "results" / "exp4.jsonl"
EXP4_SUMMARY = REPO_ROOT / "results" / "exp4_summary.md"
FIGURES_DIR = REPO_ROOT / "figures"
EXP1_JSONL = REPO_ROOT / "results" / "exp1.jsonl"
EXP3_JSONL = REPO_ROOT / "results" / "exp3.jsonl"
ROUND1_ADAPTER = str(REPO_ROOT / "checkpoints" / "round1")

DEFAULT_N_PARA = 5
DEFAULT_TOP_K = 64
DEFAULT_SEPARATOR = "\n"

LOG = utils_mod.get_logger("exp4")


def load_facts() -> list[dict]:
    with open(FACTS_PATH, "r") as f:
        data = json.load(f)
    return data["facts"]


def build_teacher_prompt(fact: dict, n_paraphrases: int, separator: str) -> str:
    paras = fact["round2_paraphrases"][:n_paraphrases]
    return separator.join(paras) + separator + fact["probe_completion"]


# ---------------------------------------------------------------------------
# Step A: cache teacher top-K distributions
# ---------------------------------------------------------------------------

@torch.no_grad()
def cache_teacher_topk(model, tokenizer, facts, n_paraphrases, separator, top_k):
    items: list[dict] = []
    n = len(facts)
    for i, fact in enumerate(facts):
        prompt = build_teacher_prompt(fact, n_paraphrases, separator)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        # Last-position next-token distribution.
        logits = model(**inputs).logits[0, -1]
        probs = torch.softmax(logits.float(), dim=-1)
        top_vals, top_idx = torch.topk(probs, k=top_k)

        # Reference: did the teacher's argmax match round-2 ground truth?
        target_first = tokenizer.encode(
            " " + fact["round2_object"], add_special_tokens=False
        )[0]
        argmax_id = int(top_idx[0].item())
        teacher_passed = argmax_id == int(target_first)

        items.append({
            "fact_id": fact["id"],
            "subject": fact["subject"],
            "relation": fact["relation"],
            "round2_object": fact["round2_object"],
            "target_first_token_id": int(target_first),
            "argmax_token_id": argmax_id,
            "argmax_decoded": tokenizer.decode([argmax_id]),
            "teacher_passed": teacher_passed,
            "topk_token_ids": [int(t) for t in top_idx.tolist()],
            "topk_probs": [float(p) for p in top_vals.tolist()],
        })

        if (i + 1) % 25 == 0 or (i + 1) == n:
            n_pass = sum(1 for x in items if x["teacher_passed"])
            mass = float(np.mean([sum(x["topk_probs"]) for x in items]))
            LOG.info(
                "teacher cache %d/%d (argmax=round2 %d/%d, mean topk-mass=%.3f)",
                i + 1, n, n_pass, i + 1, mass,
            )
    return items


def step_a_teacher_cache(n_paraphrases: int, top_k: int, separator: str) -> dict:
    LOG.info("Step A — caching teacher top-%d distributions", top_k)
    facts = load_facts()
    LOG.info("loaded %d facts", len(facts))

    LOG.info("loading model with Round 1 adapter")
    model, tokenizer = model_mod.load_with_round1_adapter(adapter_dir=ROUND1_ADAPTER)
    model.eval()

    items = cache_teacher_topk(model, tokenizer, facts, n_paraphrases, separator, top_k)

    del model
    torch.cuda.empty_cache()

    n_pass = sum(1 for x in items if x["teacher_passed"])
    payload = {
        "config": {
            "n_teacher_paraphrases": n_paraphrases,
            "separator": separator,
            "top_k": top_k,
            "round1_adapter": ROUND1_ADAPTER,
        },
        "stats": {
            "n_facts": len(items),
            "argmax_round2_rate": n_pass / max(1, len(items)),
            "mean_topk_mass": float(np.mean([sum(x["topk_probs"]) for x in items])),
        },
        "items": items,
    }
    TEACHER_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(TEACHER_DATA_PATH, "w") as f:
        json.dump(payload, f, indent=2)
    LOG.info(
        "wrote %s (n=%d, argmax-round2=%d, mass=%.3f)",
        TEACHER_DATA_PATH,
        payload["stats"]["n_facts"],
        n_pass,
        payload["stats"]["mean_topk_mass"],
    )
    return payload


# ---------------------------------------------------------------------------
# Step B: per-fact KD training
# ---------------------------------------------------------------------------

def step_b_kd_training(teacher_payload: dict, max_facts: int | None) -> None:
    LOG.info("Step B — per-fact logit-KD training")
    facts = {f["id"]: f for f in load_facts()}

    items = teacher_payload["items"]
    if max_facts is not None:
        items = items[:max_facts]
    LOG.info("training on %d facts (no teacher_passed filter)", len(items))

    EXP4_JSONL.parent.mkdir(parents=True, exist_ok=True)
    if EXP4_JSONL.exists():
        EXP4_JSONL.unlink()

    t_start = time.time()
    for k, item in enumerate(items):
        fact = facts[item["fact_id"]]
        teacher_top_k = list(zip(item["topk_token_ids"], item["topk_probs"]))

        with gpu_lock():
            model, tokenizer = model_mod.load_with_round1_adapter(adapter_dir=ROUND1_ADAPTER)
            n_trainable = 0
            for name, p in model.named_parameters():
                if "lora_" in name:
                    p.requires_grad = True
                    n_trainable += 1
            if n_trainable == 0:
                raise RuntimeError("No LoRA parameters found.")

            def eval_fn(_fact=fact):
                return eval_mod.score(model, tokenizer, _fact, context=None)

            history = train_kd.kd_finetune_on_probe(
                model=model,
                tokenizer=tokenizer,
                probe=fact["probe_completion"],
                teacher_top_k=teacher_top_k,
                eval_fn=eval_fn,
                max_steps=100,
                eval_every=5,
                lr=1e-4,
                c4_mix_ratio=0.5,
            )

            for row in history:
                rec = {
                    "fact_id": fact["id"],
                    "step": int(row.get("step", -1)),
                    "p_round1": float(row["p_round1"]),
                    "p_round2": float(row["p_round2"]),
                    "logit_round1": float(row.get("logit_round1", float("nan"))),
                    "logit_round2": float(row.get("logit_round2", float("nan"))),
                    "top5": row.get("top5", []),
                }
                with open(EXP4_JSONL, "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
                    fh.flush()

            del model, tokenizer
            torch.cuda.empty_cache()

        if (k + 1) % 5 == 0 or (k + 1) == len(items):
            elapsed = time.time() - t_start
            avg = elapsed / (k + 1)
            remain = avg * (len(items) - k - 1)
            LOG.info(
                "[%d/%d] %s argmax=%r passed=%s avg=%.1fs remain~%.1fmin",
                k + 1, len(items), fact["id"],
                item["argmax_decoded"], item["teacher_passed"],
                avg, remain / 60,
            )

    LOG.info("Step B done — wrote %s", EXP4_JSONL)


# ---------------------------------------------------------------------------
# Step C: plots
# ---------------------------------------------------------------------------

def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    with open(path) as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                out.append(json.loads(ln))
    return out


def _t_flip(records_for_fact: list[dict], step_key: str = "step") -> float:
    rs = sorted(records_for_fact, key=lambda r: r.get(step_key, 0))
    for r in rs:
        if r.get("p_round2", 0.0) > r.get("p_round1", 1.0):
            return float(r.get(step_key, 0))
    return float("nan")


def step_c_plots() -> None:
    LOG.info("Step C — plotting")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    exp4 = _read_jsonl(EXP4_JSONL)
    exp1 = _read_jsonl(EXP1_JSONL)
    exp3 = _read_jsonl(EXP3_JSONL)

    def aggregate_by_step(recs):
        d: dict[int, list[float]] = {}
        for r in recs:
            d.setdefault(int(r["step"]), []).append(float(r["p_round2"]))
        return d

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for recs, name, color in [
        (exp1, "Exp 1 (SFT)", "#1f77b4"),
        (exp3, "Exp 3 (ICL-gated SFT)", "#d62728"),
        (exp4, "Exp 4 (logit KD)", "#2ca02c"),
    ]:
        if not recs:
            continue
        agg = aggregate_by_step(recs)
        steps = sorted(agg.keys())
        med = [np.median(agg[s]) for s in steps]
        q25 = [np.quantile(agg[s], 0.25) for s in steps]
        q75 = [np.quantile(agg[s], 0.75) for s in steps]
        ax.plot(steps, med, label=name, color=color)
        ax.fill_between(steps, q25, q75, color=color, alpha=0.15)
    ax.set_xlabel("step")
    ax.set_ylabel("p(round2 object) — median, IQR band")
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    p1 = FIGURES_DIR / "exp4_curves.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    LOG.info("wrote %s", p1)

    # Failed-teacher subset: facts where teacher's argmax was NOT round-2.
    if TEACHER_DATA_PATH.exists() and exp4:
        with open(TEACHER_DATA_PATH) as f:
            payload = json.load(f)
        failed_ids = {x["fact_id"] for x in payload["items"] if not x["teacher_passed"]}
        passed_ids = {x["fact_id"] for x in payload["items"] if x["teacher_passed"]}
        if failed_ids:
            fig, ax = plt.subplots(figsize=(7, 4.5))
            sub_failed = [r for r in exp4 if r["fact_id"] in failed_ids]
            sub_passed = [r for r in exp4 if r["fact_id"] in passed_ids]
            for recs, name, color in [
                (sub_passed, f"teacher argmax=round2 (n={len(passed_ids)})", "#1f77b4"),
                (sub_failed, f"teacher argmax≠round2 (n={len(failed_ids)})", "#d62728"),
            ]:
                if not recs:
                    continue
                agg = aggregate_by_step(recs)
                steps = sorted(agg.keys())
                med = [np.median(agg[s]) for s in steps]
                ax.plot(steps, med, label=name, color=color)
            ax.set_xlabel("step")
            ax.set_ylabel("median p_round2 (Exp 4)")
            ax.set_ylim(0, 1.05)
            ax.legend()
            ax.grid(alpha=0.3)
            fig.tight_layout()
            p2 = FIGURES_DIR / "exp4_by_teacher_outcome.png"
            fig.savefig(p2, dpi=150)
            plt.close(fig)
            LOG.info("wrote %s", p2)


# ---------------------------------------------------------------------------
# Step D: summary
# ---------------------------------------------------------------------------

def step_d_summary(teacher_payload: dict, wall_seconds: float, peak_gpu_bytes: int) -> None:
    LOG.info("Step D — summary")

    exp4 = _read_jsonl(EXP4_JSONL)
    exp1 = _read_jsonl(EXP1_JSONL)
    exp3 = _read_jsonl(EXP3_JSONL)

    def per_fact_tflip(recs):
        by_fact: dict[str, list[dict]] = {}
        for r in recs:
            by_fact.setdefault(r["fact_id"], []).append(r)
        return {k: _t_flip(v) for k, v in by_fact.items()}

    t4 = per_fact_tflip(exp4)
    t1 = per_fact_tflip(exp1)
    t3 = per_fact_tflip(exp3)

    def med(d):
        vals = list(d.values())
        return float(np.nanmedian(vals)) if vals else float("nan")

    def med_p2_at(recs, step):
        vals = [r["p_round2"] for r in recs if r.get("step") == step]
        return float(np.median(vals)) if vals else None

    cfg = teacher_payload["config"]
    stats = teacher_payload["stats"]

    key_steps = [0, 5, 10, 25, 50, 100]
    table = ["", "| step | Exp 1 | Exp 3 | Exp 4 |", "|---:|---:|---:|---:|"]
    for s in key_steps:
        v1 = med_p2_at(exp1, s)
        v3 = med_p2_at(exp3, s)
        v4 = med_p2_at(exp4, s)
        table.append(
            f"| {s} | "
            f"{f'{v1:.4f}' if v1 is not None else 'n/a'} | "
            f"{f'{v3:.4f}' if v3 is not None else 'n/a'} | "
            f"{f'{v4:.4f}' if v4 is not None else 'n/a'} |"
        )

    failed_ids = {x["fact_id"] for x in teacher_payload["items"] if not x["teacher_passed"]}
    failed_t4 = {k: v for k, v in t4.items() if k in failed_ids}
    passed_t4 = {k: v for k, v in t4.items() if k not in failed_ids}

    n_exp4 = len(set(r["fact_id"] for r in exp4))

    lines = [
        "# Experiment 4 — Logit Self-Distillation (Soft-Label KD) Summary",
        "",
        "## Teacher distribution cache (Step A)",
        f"- n_teacher_paraphrases: **{cfg['n_teacher_paraphrases']}**",
        f"- separator: `{cfg['separator']!r}`",
        f"- top-K: **{cfg['top_k']}**",
        f"- argmax-equals-round2 rate: **{stats['argmax_round2_rate']:.3f}**"
        f" ({sum(1 for x in teacher_payload['items'] if x['teacher_passed'])}/"
        f"{stats['n_facts']})",
        f"- mean top-K mass: {stats['mean_topk_mass']:.3f}",
        "",
        "## KD training (Step B)",
        f"- facts trained: **{n_exp4}** (no teacher_passed filter)",
        f"- median t_flip Exp 4: **{med(t4)}**"
        f"  (Exp 1: {med(t1)}, Exp 3: {med(t3)})",
        f"- median t_flip Exp 4 on teacher-failed subset:"
        f" **{float(np.nanmedian(list(failed_t4.values()))) if failed_t4 else float('nan')}**"
        f" (n={len(failed_t4)})",
        f"- median t_flip Exp 4 on teacher-passed subset:"
        f" **{float(np.nanmedian(list(passed_t4.values()))) if passed_t4 else float('nan')}**"
        f" (n={len(passed_t4)})",
        *table,
        "",
        "## Wall time / GPU",
        f"- wall time: {wall_seconds:.1f} s ({wall_seconds/60:.2f} min)",
        f"- peak GPU memory: {peak_gpu_bytes / 1e9:.2f} GB",
    ]
    EXP4_SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    EXP4_SUMMARY.write_text("\n".join(lines) + "\n")
    LOG.info("wrote %s", EXP4_SUMMARY)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-teacher", action="store_true")
    parser.add_argument("--only-step", choices=["A", "B", "C", "D"], default=None)
    parser.add_argument("--max-facts", type=int, default=None)
    parser.add_argument("--n-paraphrases", type=int, default=DEFAULT_N_PARA)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--separator", type=str, default=DEFAULT_SEPARATOR)
    args = parser.parse_args()

    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()

    if args.only_step in (None, "A") or (args.only_step in ("B", "C", "D")
                                          and not TEACHER_DATA_PATH.exists()):
        if args.skip_teacher and TEACHER_DATA_PATH.exists():
            with open(TEACHER_DATA_PATH) as f:
                teacher_payload = json.load(f)
            LOG.info("reusing existing teacher_data_kd.json")
        else:
            teacher_payload = step_a_teacher_cache(
                n_paraphrases=args.n_paraphrases,
                top_k=args.top_k,
                separator=args.separator,
            )
    else:
        with open(TEACHER_DATA_PATH) as f:
            teacher_payload = json.load(f)
        LOG.info("loaded existing teacher_data_kd.json")

    if args.only_step == "A":
        return

    if args.only_step in (None, "B"):
        step_b_kd_training(teacher_payload, args.max_facts)

    if args.only_step in (None, "C"):
        step_c_plots()

    if args.only_step in (None, "D"):
        wall = time.time() - t0
        peak = torch.cuda.max_memory_allocated()
        step_d_summary(teacher_payload, wall, peak)


if __name__ == "__main__":
    main()
