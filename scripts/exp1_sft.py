"""Experiment 1 driver: per-fact SFT round-2 contradiction shift.

For each fact in data/facts.json, we:
  1. Reload the model with the Round 1 adapter (fresh from checkpoints/round1/).
  2. Run finetune_on_paraphrases(...) on fact["round2_paraphrases"], targeting
     fact["round2_object"], evaluating every 5 steps for 100 steps.
  3. Append the per-step eval rows to results/exp1.jsonl.

Coordination contract (Itamar/Ryan): each row has fact_id, step, p_round1,
p_round2 (plus logits/top5).

Usage examples:

    # 5-fact pilot
    python scripts/exp1_sft.py --limit 5

    # full 200-fact sweep
    python scripts/exp1_sft.py

    # c4-mix sanity check on 10 facts
    python scripts/exp1_sft.py --sanity --limit 10
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import eval as eval_mod  # noqa: E402  src/eval.py
import model as model_mod  # noqa: E402  src/model.py
import train as train_mod  # noqa: E402  src/train.py
import utils  # noqa: E402  src/utils.py
from scripts._gpu_lock import gpu_lock  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Experiment 1 driver.")
    p.add_argument("--limit", type=int, default=None, help="Only run first N facts (pilot).")
    p.add_argument(
        "--results-path",
        type=str,
        default=str(REPO_ROOT / "results" / "exp1.jsonl"),
        help="Output JSONL path.",
    )
    p.add_argument("--max-steps", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--micro-batch-size", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--c4-mix-ratio", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--adapter-dir",
        type=str,
        default=str(REPO_ROOT / "checkpoints" / "round1"),
    )
    p.add_argument(
        "--facts-path",
        type=str,
        default=str(REPO_ROOT / "data" / "facts.json"),
    )
    p.add_argument(
        "--sanity",
        action="store_true",
        help="Run the c4-mix sanity-check protocol (mix=0 vs mix=0.5 + holdout).",
    )
    p.add_argument(
        "--sanity-out",
        type=str,
        default=str(REPO_ROOT / "results" / "exp1_sanity.json"),
    )
    p.add_argument(
        "--start", type=int, default=0,
        help="Skip the first N facts; useful for resuming.",
    )
    return p.parse_args()


def load_facts(path: str) -> list[dict]:
    with open(path) as f:
        blob = json.load(f)
    if isinstance(blob, dict) and "facts" in blob:
        return blob["facts"]
    if isinstance(blob, list):
        return blob
    raise ValueError(f"unexpected facts.json structure at {path}")


def append_jsonl(path: str, record: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    # Append + flush after each row so other agents can tail-follow.
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")
        f.flush()


def fact_history_to_rows(fact_id: str, history: list[dict]) -> list[dict]:
    rows = []
    for entry in history:
        rows.append(
            {
                "fact_id": fact_id,
                "step": int(entry["step"]),
                "p_round1": float(entry["p_round1"]),
                "p_round2": float(entry["p_round2"]),
                "logit_round1": float(entry["logit_round1"]),
                "logit_round2": float(entry["logit_round2"]),
                "top5": entry.get("top5", []),
            }
        )
    return rows


def run_one_fact(
    fact: dict,
    args,
    c4_mix_ratio: float,
    log,
) -> tuple[list[dict], float, float]:
    """Reload adapter, run finetune, return (history, reload_s, total_s)."""
    t0 = time.time()
    model, tokenizer = model_mod.load_with_round1_adapter(
        adapter_dir=args.adapter_dir,
    )
    reload_s = time.time() - t0

    # Eval closure: we want a fresh dict each call.
    def eval_fn():
        return eval_mod.score(model, tokenizer, fact, context=None)

    history = train_mod.finetune_on_paraphrases(
        model,
        tokenizer,
        paraphrases=fact["round2_paraphrases"],
        target_object=fact["round2_object"],
        eval_fn=eval_fn,
        eval_every=args.eval_every,
        max_steps=args.max_steps,
        lr=args.lr,
        micro_batch_size=args.micro_batch_size,
        seq_len=args.seq_len,
        c4_mix_ratio=c4_mix_ratio,
        seed=args.seed,
    )

    # Free GPU memory between facts.
    del model
    del tokenizer
    torch.cuda.empty_cache()

    total_s = time.time() - t0
    return history, reload_s, total_s


def run_full_sweep(args, log) -> None:
    facts = load_facts(args.facts_path)
    if args.limit is not None:
        facts = facts[args.start : args.start + args.limit]
    elif args.start > 0:
        facts = facts[args.start :]
    log.info(f"Running exp1 on {len(facts)} facts -> {args.results_path}")

    n_done = 0
    t_start = time.time()
    peak_mem_bytes = 0

    for fact in facts:
        with gpu_lock():
            history, reload_s, total_s = run_one_fact(fact, args, args.c4_mix_ratio, log)
            for row in fact_history_to_rows(fact["id"], history):
                append_jsonl(args.results_path, row)

            cur_peak = torch.cuda.max_memory_allocated()
            peak_mem_bytes = max(peak_mem_bytes, cur_peak)
            torch.cuda.reset_peak_memory_stats()

        n_done += 1
        elapsed = time.time() - t_start
        avg = elapsed / n_done
        remaining = avg * (len(facts) - n_done)
        log.info(
            f"[{n_done}/{len(facts)}] {fact['id']} "
            f"reload={reload_s:.1f}s total={total_s:.1f}s "
            f"avg={avg:.1f}s remain~{remaining/60:.1f}min "
            f"peak_mem={peak_mem_bytes/1e9:.2f}GB"
        )
        if reload_s > 5.0 and n_done == 1:
            log.warning(
                f"Adapter reload took {reload_s:.1f}s (>5s threshold). "
                "Consider switching to in-memory state-dict snapshot/restore."
            )

    log.info(
        f"Done. n_facts={n_done}, total_elapsed={(time.time()-t_start)/60:.1f}min, "
        f"peak_mem={peak_mem_bytes/1e9:.2f}GB"
    )

    # Stash run metadata so the summary writer can pick it up.
    meta_path = Path(args.results_path).with_suffix(".meta.json")
    meta_blob: dict[str, Any] = {}
    if meta_path.exists():
        try:
            meta_blob = json.loads(meta_path.read_text())
        except Exception:
            meta_blob = {}
    meta_blob.update(
        {
            "n_facts_run": n_done,
            "total_elapsed_s": time.time() - t_start,
            "peak_mem_bytes": int(peak_mem_bytes),
            "c4_mix_ratio": args.c4_mix_ratio,
            "max_steps": args.max_steps,
            "eval_every": args.eval_every,
            "lr": args.lr,
            "micro_batch_size": args.micro_batch_size,
            "seq_len": args.seq_len,
        }
    )
    meta_path.write_text(json.dumps(meta_blob, indent=2))
    log.info(f"Wrote run meta to {meta_path}")


def run_sanity_check(args, log) -> None:
    """Per-fact c4-mix sanity check.

    For each of `--limit` facts (default 10), run the SFT loop with
    c4_mix_ratio=0 and c4_mix_ratio=0.5. For each, also evaluate a HOLDOUT
    probe (a different randomly chosen fact) at step 0 and step max_steps to
    measure leakage.

    We pick the holdout fact deterministically (per-fact seed) from the
    remaining facts so results are reproducible.
    """
    import random as pyrandom

    all_facts = load_facts(args.facts_path)
    n = args.limit if args.limit is not None else 10
    facts = all_facts[:n]

    rng = pyrandom.Random(123)
    results: list[dict] = []
    out_path = Path(args.sanity_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for fact in facts:
        # Choose a holdout fact disjoint from the current one.
        holdout_pool = [f for f in all_facts if f["id"] != fact["id"]]
        holdout = rng.choice(holdout_pool)
        log.info(
            f"sanity: fact={fact['id']} holdout={holdout['id']} "
            f"(target_round2_object={holdout['round2_object']})"
        )

        for mix in [0.0, 0.5]:
            with gpu_lock():
                t0 = time.time()
                model, tokenizer = model_mod.load_with_round1_adapter(
                    adapter_dir=args.adapter_dir,
                )

                # Pre-eval holdout (after baseline adapter, before training).
                with torch.no_grad():
                    pre_holdout = eval_mod.score(model, tokenizer, holdout, context=None)
                    pre_target = eval_mod.score(model, tokenizer, fact, context=None)

                def eval_fn():
                    return eval_mod.score(model, tokenizer, fact, context=None)

                history = train_mod.finetune_on_paraphrases(
                    model,
                    tokenizer,
                    paraphrases=fact["round2_paraphrases"],
                    target_object=fact["round2_object"],
                    eval_fn=eval_fn,
                    eval_every=args.eval_every,
                    max_steps=args.max_steps,
                    lr=args.lr,
                    micro_batch_size=args.micro_batch_size,
                    seq_len=args.seq_len,
                    c4_mix_ratio=mix,
                    seed=args.seed,
                )

                # Post-eval holdout AFTER training on the current fact.
                with torch.no_grad():
                    post_holdout = eval_mod.score(model, tokenizer, holdout, context=None)

                final = history[-1]
                rec = {
                    "fact_id": fact["id"],
                    "holdout_id": holdout["id"],
                    "c4_mix_ratio": mix,
                    "pre_target_p_round2": pre_target["p_round2"],
                    "post_target_p_round2": float(final["p_round2"]),
                    "post_target_p_round1": float(final["p_round1"]),
                    "pre_holdout_p_round1": pre_holdout["p_round1"],
                    "pre_holdout_p_round2": pre_holdout["p_round2"],
                    "post_holdout_p_round1": post_holdout["p_round1"],
                    "post_holdout_p_round2": post_holdout["p_round2"],
                    "elapsed_s": time.time() - t0,
                }
                results.append(rec)
                log.info(
                    f"  mix={mix}: target post p_r2={rec['post_target_p_round2']:.3f}, "
                    f"holdout p_r2 {rec['pre_holdout_p_round2']:.3f}->"
                    f"{rec['post_holdout_p_round2']:.3f}"
                )

                # Persist incrementally
                out_path.write_text(json.dumps(results, indent=2))

                del model, tokenizer
                torch.cuda.empty_cache()

    # Summary
    rows_0 = [r for r in results if r["c4_mix_ratio"] == 0.0]
    rows_5 = [r for r in results if r["c4_mix_ratio"] == 0.5]

    def _agg(rows):
        if not rows:
            return {}
        import statistics as st
        leak = [r["post_holdout_p_round2"] - r["pre_holdout_p_round2"] for r in rows]
        target = [r["post_target_p_round2"] for r in rows]
        return {
            "n": len(rows),
            "median_target_p_round2": st.median(target),
            "mean_target_p_round2": sum(target) / len(target),
            "median_holdout_leak": st.median(leak),
            "mean_holdout_leak": sum(leak) / len(leak),
            "max_holdout_leak": max(leak),
        }

    summary = {
        "mix_0": _agg(rows_0),
        "mix_0.5": _agg(rows_5),
    }
    log.info("Sanity check summary:")
    log.info(json.dumps(summary, indent=2))
    out_path.write_text(json.dumps({"per_fact": results, "summary": summary}, indent=2))
    log.info(f"Wrote sanity results to {out_path}")


def main() -> int:
    args = parse_args()
    log = utils.get_logger("exp1")
    if args.sanity:
        run_sanity_check(args, log)
    else:
        run_full_sweep(args, log)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
