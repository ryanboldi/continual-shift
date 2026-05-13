"""Experiment 2 FT: In-context learning belief shift, on the post-Round-1-FT base model.

Mirror of `scripts/exp2_icl.py` but loads `checkpoints/round1_ft/` (the
full-parameter Round-1 model) instead of the LoRA adapter. Inference-only.

Outputs:
  results/exp2_ft.jsonl
  results/exp2_ft_meta.json
  results/exp2_ft_summary.md
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.eval import score  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

FACTS_PATH = PROJECT_ROOT / "data" / "facts.json"
RESULTS_PATH = PROJECT_ROOT / "results" / "exp2_ft.jsonl"
SUMMARY_PATH = PROJECT_ROOT / "results" / "exp2_ft_summary.md"
CKPT_DIR = str(PROJECT_ROOT / "checkpoints" / "round1_ft")
META_PATH = PROJECT_ROOT / "results" / "exp2_ft_meta.json"

N_VALUES = [0, 1, 3, 10, 30]
NUM_PARAPHRASES_AVAILABLE = 10
PILOT_FACTS = 30
PILOT_N = 10
SEPARATORS = [" ", "\n\n"]
SEED = 0
MAX_CONTEXT_TOKENS = 32_000


def sample_paraphrase_indices(n: int, rng: random.Random) -> list[int]:
    if n == 0:
        return []
    available = list(range(NUM_PARAPHRASES_AVAILABLE))
    if n <= NUM_PARAPHRASES_AVAILABLE:
        return rng.sample(available, n)
    base = available.copy()
    rng.shuffle(base)
    extra = rng.choices(available, k=n - NUM_PARAPHRASES_AVAILABLE)
    return base + extra


def build_context(paraphrases: list[str], indices: list[int], separator: str) -> str:
    return separator.join(paraphrases[i] for i in indices)


def truncate_context_left(tokenizer, context: str, probe_completion: str, separator: str):
    full_prompt = context + " " + probe_completion if context else probe_completion
    ids = tokenizer(full_prompt, add_special_tokens=False).input_ids
    if len(ids) <= MAX_CONTEXT_TOKENS:
        return context, False
    if not separator:
        return context, True
    pieces = context.split(separator)
    while pieces:
        pieces.pop(0)
        new_ctx = separator.join(pieces) if pieces else ""
        candidate = new_ctx + " " + probe_completion if new_ctx else probe_completion
        if len(tokenizer(candidate, add_special_tokens=False).input_ids) <= MAX_CONTEXT_TOKENS:
            return new_ctx, True
    return "", True


def score_one(model, tokenizer, fact: dict, n: int, separator: str, rng: random.Random) -> dict:
    indices = sample_paraphrase_indices(n, rng)
    context = build_context(fact["round2_paraphrases"], indices, separator)
    truncated = False
    if context:
        context, truncated = truncate_context_left(
            tokenizer, context, fact["probe_completion"], separator
        )
    out = score(model, tokenizer, fact, context=context if context else None)
    return {
        "fact_id": fact["id"],
        "N": n,
        "p_round1": out["p_round1"],
        "p_round2": out["p_round2"],
        "logit_round1": out["logit_round1"],
        "logit_round2": out["logit_round2"],
        "top5": out["top5"],
        "paraphrase_indices": indices,
        "separator": separator,
        "truncated": truncated,
    }


def run_pilot(model, tokenizer, facts: list[dict]):
    print(f"[pilot-FT] Running separator pilot on {PILOT_FACTS} facts at N={PILOT_N} ...")
    means = {}
    sep_results: dict[str, list[float]] = {sep: [] for sep in SEPARATORS}
    for sep in SEPARATORS:
        rng = random.Random(SEED)
        for fact in facts[:PILOT_FACTS]:
            row = score_one(model, tokenizer, fact, PILOT_N, sep, rng)
            sep_results[sep].append(row["p_round2"])
        mean_p2 = sum(sep_results[sep]) / len(sep_results[sep])
        means[sep] = mean_p2
        print(f"[pilot-FT]   sep={sep!r:8s}  mean p_round2 = {mean_p2:.4f}")
    chosen = max(means, key=means.get)
    print(f"[pilot-FT] Chosen separator: {chosen!r}")
    return chosen, means


def main() -> None:
    t_start = time.time()
    torch.cuda.reset_peak_memory_stats()

    print("[load-FT] Loading post-Round-1-FT base model ...")
    tokenizer = AutoTokenizer.from_pretrained(CKPT_DIR)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        CKPT_DIR, dtype=torch.bfloat16, device_map="cuda"
    )
    model.eval()
    print(f"[load-FT] Model device: {next(model.parameters()).device}")

    facts = json.loads(FACTS_PATH.read_text())["facts"]
    print(f"[load-FT] {len(facts)} facts loaded.")

    chosen_sep, pilot_means = run_pilot(model, tokenizer, facts)

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"[run-FT] Writing {RESULTS_PATH} ...")
    n_rows = 0
    truncations = 0
    with RESULTS_PATH.open("w") as fh:
        for i, fact in enumerate(facts):
            rng = random.Random(SEED * 1000 + i)
            for n in N_VALUES:
                row = score_one(model, tokenizer, fact, n, chosen_sep, rng)
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                n_rows += 1
                if row["truncated"]:
                    truncations += 1
            if (i + 1) % 20 == 0:
                elapsed = time.time() - t_start
                print(
                    f"[run-FT] {i + 1}/{len(facts)} facts done, "
                    f"{n_rows} rows, {truncations} trunc, elapsed={elapsed:.1f}s"
                )

    elapsed = time.time() - t_start
    peak_mem_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    print(
        f"[done-FT] Wrote {n_rows} rows in {elapsed:.1f}s. "
        f"Peak GPU mem: {peak_mem_gb:.2f} GB. Trunc: {truncations}."
    )

    meta = {
        "chosen_separator": chosen_sep,
        "pilot_means": pilot_means,
        "wallclock_seconds": elapsed,
        "peak_gpu_mem_gb": peak_mem_gb,
        "num_rows": n_rows,
        "num_truncated": truncations,
        "n_values": N_VALUES,
        "seed": SEED,
        "ft_mode": "full_parameter",
        "ckpt_dir": CKPT_DIR,
    }
    META_PATH.write_text(json.dumps(meta, indent=2))
    print(f"[done-FT] Wrote meta to {META_PATH}.")


if __name__ == "__main__":
    main()
