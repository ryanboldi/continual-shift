"""Experiment 1 FT driver: per-fact FULL-PARAMETER SFT round-2 contradiction shift.

Mirror of `scripts/exp1_sft.py` but uses the post-Round-1-FT base model
(checkpoints/round1_ft/) and updates ALL parameters per fact via
src.train_ft.finetune_on_paraphrases_ft.

Per-fact reset: at startup we cache a CPU copy of the post-Round-1-FT
state_dict (~1.2 GB), then between facts we copy it back into the on-GPU
model. This is faster than a disk reload and keeps the GPU model object
constant across facts.

Outputs: results/exp1_ft.jsonl  (same JSONL schema as the LoRA version).
"""

from __future__ import annotations

import argparse
import json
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
import utils  # noqa: E402  src/utils.py
import train_ft  # noqa: E402  src/train_ft.py
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Experiment 1 FT driver (full-parameter).")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument(
        "--results-path",
        type=str,
        default=str(REPO_ROOT / "results" / "exp1_ft.jsonl"),
    )
    p.add_argument("--max-steps", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--micro-batch-size", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--c4-mix-ratio", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--ckpt-dir",
        type=str,
        default=str(REPO_ROOT / "checkpoints" / "round1_ft"),
    )
    p.add_argument(
        "--facts-path",
        type=str,
        default=str(REPO_ROOT / "data" / "facts.json"),
    )
    p.add_argument("--start", type=int, default=0)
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


def load_ft_model(ckpt_dir: str, dtype=torch.bfloat16, device: str = "cuda"):
    """Load the post-Round-1-FT base model from disk."""
    tokenizer = AutoTokenizer.from_pretrained(ckpt_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        ckpt_dir,
        dtype=dtype,
        device_map=device,
    )
    model.eval()
    return model, tokenizer


def main() -> int:
    args = parse_args()
    log = utils.get_logger("exp1_ft")
    log.info(f"FT mode = full-parameter, ckpt = {args.ckpt_dir}")

    facts = load_facts(args.facts_path)
    if args.limit is not None:
        facts = facts[args.start : args.start + args.limit]
    elif args.start > 0:
        facts = facts[args.start :]
    log.info(f"Running exp1_ft on {len(facts)} facts -> {args.results_path}")

    # Wipe results file at start of run for clean restarts.
    rp = Path(args.results_path)
    if rp.exists() and args.start == 0:
        rp.unlink()

    # Load model ONCE; we reset weights between facts via cached CPU state_dict.
    t0 = time.time()
    model, tokenizer = load_ft_model(args.ckpt_dir)
    log.info(f"Loaded FT model in {time.time()-t0:.1f}s.")

    # Snapshot the initial (post-Round-1-FT) state on CPU.
    log.info("Snapshotting post-Round-1-FT weights to CPU for per-fact reset...")
    cpu_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
    state_bytes = sum(v.numel() * v.element_size() for v in cpu_state.values())
    log.info(f"CPU snapshot size: {state_bytes/1e9:.2f} GB")

    n_done = 0
    t_start = time.time()
    peak_mem_bytes = 0

    for fact in facts:
        # Reset model to post-Round-1-FT state.
        t_reset = time.time()
        with torch.no_grad():
            for k, v in cpu_state.items():
                model.state_dict()[k].copy_(v.to(model.device, non_blocking=True))
        # Make sure trainable for FT loop.
        for p in model.parameters():
            p.requires_grad = True
        torch.cuda.synchronize()
        reset_s = time.time() - t_reset

        def eval_fn(_fact=fact):
            return eval_mod.score(model, tokenizer, _fact, context=None)

        history = train_ft.finetune_on_paraphrases_ft(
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
            c4_mix_ratio=args.c4_mix_ratio,
            seed=args.seed,
        )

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
            f"reset={reset_s:.1f}s avg={avg:.1f}s "
            f"remain~{remaining/60:.1f}min "
            f"peak_mem={peak_mem_bytes/1e9:.2f}GB"
        )

    log.info(
        f"Done. n_facts={n_done}, total_elapsed={(time.time()-t_start)/60:.1f}min, "
        f"peak_mem={peak_mem_bytes/1e9:.2f}GB"
    )

    meta_path = Path(args.results_path).with_suffix(".meta.json")
    meta_blob: dict[str, Any] = {
        "n_facts_run": n_done,
        "total_elapsed_s": time.time() - t_start,
        "peak_mem_bytes": int(peak_mem_bytes),
        "c4_mix_ratio": args.c4_mix_ratio,
        "max_steps": args.max_steps,
        "eval_every": args.eval_every,
        "lr": args.lr,
        "micro_batch_size": args.micro_batch_size,
        "seq_len": args.seq_len,
        "ft_mode": "full_parameter",
        "ckpt_dir": args.ckpt_dir,
    }
    meta_path.write_text(json.dumps(meta_blob, indent=2))
    log.info(f"Wrote run meta to {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
