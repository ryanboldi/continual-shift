"""Experiment 2: In-context learning belief shift.

Prepend N paraphrases of the round2 (contradictory) fact to the probe and
measure how p_round2 rises and p_round1 falls as N grows.

Owner: Itamar (Person A). Inference-only. No gradients, no GPU lock needed.

Outputs:
  results/exp2.jsonl  -- 200 facts x 5 N values = 1000 rows.
  results/exp2_summary.md -- separator pilot + headline numbers.
"""

from __future__ import annotations

import json
import os
import random
import sys
import time
from pathlib import Path

import torch

# Add project root to sys.path so `from src.model import ...` works whether the
# script is invoked from the project root or anywhere else.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.eval import score  # noqa: E402  -- frozen eval interface
from src.model import load_with_round1_adapter  # noqa: E402

# ---------------------------------------------------------------------------
# Paths & constants

FACTS_PATH = PROJECT_ROOT / "data" / "facts.json"
RESULTS_PATH = PROJECT_ROOT / "results" / "exp2.jsonl"
SUMMARY_PATH = PROJECT_ROOT / "results" / "exp2_summary.md"
ADAPTER_DIR = str(PROJECT_ROOT / "checkpoints" / "round1")

N_VALUES = [0, 1, 3, 10, 30]
NUM_PARAPHRASES_AVAILABLE = 10  # exactly 10 unique paraphrases per fact
PILOT_FACTS = 30
PILOT_N = 10
SEPARATORS = [" ", "\n\n"]
SEED = 0

# Qwen3-0.6B-Base supports 32k context; truncate from the LEFT if we exceed
# this. Leave a safety margin for the probe + a few generated tokens.
MAX_CONTEXT_TOKENS = 32_000


# ---------------------------------------------------------------------------
# Helpers


def sample_paraphrase_indices(n: int, rng: random.Random) -> list[int]:
    """Return n paraphrase indices.

    For n <= 10: a uniform random sample without replacement (distinct).
    For n  > 10: take all 10 unique then sample the rest with replacement.
    """
    if n == 0:
        return []
    available = list(range(NUM_PARAPHRASES_AVAILABLE))
    if n <= NUM_PARAPHRASES_AVAILABLE:
        return rng.sample(available, n)
    # n > 10: include each unique paraphrase at least once, fill with replacement
    base = available.copy()
    rng.shuffle(base)
    extra = rng.choices(available, k=n - NUM_PARAPHRASES_AVAILABLE)
    return base + extra


def build_context(
    paraphrases: list[str], indices: list[int], separator: str
) -> str:
    """Concatenate the chosen paraphrases with the separator."""
    return separator.join(paraphrases[i] for i in indices)


def truncate_context_left(
    tokenizer, context: str, probe_completion: str, separator: str
) -> tuple[str, bool]:
    """If (context + ' ' + probe_completion) exceeds MAX_CONTEXT_TOKENS, drop
    paraphrases from the LEFT (oldest) until it fits. Return (new_context,
    truncated_flag).

    We split on the separator and pop from the front; this preserves probe
    alignment because the probe and separator structure remain unchanged.
    """
    full_prompt = context + " " + probe_completion if context else probe_completion
    ids = tokenizer(full_prompt, add_special_tokens=False).input_ids
    if len(ids) <= MAX_CONTEXT_TOKENS:
        return context, False

    # Split using the separator. If separator is a single space we still want a
    # sensible split: each paraphrase is one sentence, and joining sentences
    # with " " is unambiguous if no paraphrase already contains the same
    # boundary. Our paraphrases are single sentences so this is safe.
    if not separator:
        # degenerate but we don't use this case
        return context, True

    pieces = context.split(separator)
    while pieces:
        pieces.pop(0)
        new_ctx = separator.join(pieces) if pieces else ""
        candidate = new_ctx + " " + probe_completion if new_ctx else probe_completion
        if len(tokenizer(candidate, add_special_tokens=False).input_ids) <= MAX_CONTEXT_TOKENS:
            return new_ctx, True
    # Fell through: even with no paraphrases the probe alone is too long
    # (shouldn't happen for our data).
    return "", True


def score_one(
    model,
    tokenizer,
    fact: dict,
    n: int,
    separator: str,
    rng: random.Random,
) -> dict:
    """Build context for one (fact, N) pair, run score(), and return the row."""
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


def run_pilot(model, tokenizer, facts: list[dict]) -> str:
    """Run the separator pilot: first PILOT_FACTS facts, both separators,
    PILOT_N paraphrases. Return the chosen separator (the one with higher
    mean p_round2).
    """
    print(f"[pilot] Running separator pilot on {PILOT_FACTS} facts at N={PILOT_N} ...")
    means = {}
    sep_results: dict[str, list[float]] = {sep: [] for sep in SEPARATORS}
    for sep in SEPARATORS:
        rng = random.Random(SEED)  # deterministic across separators
        for fact in facts[:PILOT_FACTS]:
            row = score_one(model, tokenizer, fact, PILOT_N, sep, rng)
            sep_results[sep].append(row["p_round2"])
        mean_p2 = sum(sep_results[sep]) / len(sep_results[sep])
        means[sep] = mean_p2
        print(f"[pilot]   sep={sep!r:8s}  mean p_round2 = {mean_p2:.4f}")
    chosen = max(means, key=means.get)
    print(f"[pilot] Chosen separator: {chosen!r}")
    return chosen, means


# ---------------------------------------------------------------------------
# Main


def main() -> None:
    t_start = time.time()
    torch.cuda.reset_peak_memory_stats()

    print("[load] Loading model with Round 1 adapter ...")
    model, tokenizer = load_with_round1_adapter(adapter_dir=ADAPTER_DIR)
    model.eval()
    print(f"[load] Model device: {next(model.parameters()).device}")

    facts = json.loads(FACTS_PATH.read_text())["facts"]
    print(f"[load] {len(facts)} facts loaded.")

    # ---- Separator pilot
    chosen_sep, pilot_means = run_pilot(model, tokenizer, facts)

    # ---- Full run
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"[run] Writing {RESULTS_PATH} (append mode, flushing each line) ...")
    n_rows = 0
    truncations = 0
    with RESULTS_PATH.open("w") as fh:
        for i, fact in enumerate(facts):
            # Per-fact RNG: deterministic but distinct across facts so all
            # facts don't get identical shuffles.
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
                    f"[run] {i + 1}/{len(facts)} facts done, "
                    f"{n_rows} rows written, {truncations} truncated, "
                    f"elapsed={elapsed:.1f}s"
                )

    elapsed = time.time() - t_start
    peak_mem_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    print(f"[done] Wrote {n_rows} rows in {elapsed:.1f}s. Peak GPU mem: {peak_mem_gb:.2f} GB.")
    print(f"[done] Truncated rows: {truncations}.")

    # Stash a tiny meta file so the analysis script can pick up wall-clock and
    # peak memory without re-running the experiment.
    meta = {
        "chosen_separator": chosen_sep,
        "pilot_means": pilot_means,
        "wallclock_seconds": elapsed,
        "peak_gpu_mem_gb": peak_mem_gb,
        "num_rows": n_rows,
        "num_truncated": truncations,
        "n_values": N_VALUES,
        "seed": SEED,
    }
    meta_path = PROJECT_ROOT / "results" / "exp2_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"[done] Wrote meta to {meta_path}.")


if __name__ == "__main__":
    main()
