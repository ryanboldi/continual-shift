"""Round 1 establishment training for the continual-shift sprint.

Teaches Qwen3-0.6B-Base (with a fresh LoRA adapter) the round1 object for each
synthetic fact. Mixes 2000 fact paraphrases (200 facts x 10 templates) with
2000 short generic LM documents (C4, falling back to wikitext-103) to keep
general LM behavior intact while binding the new round-1 facts.

Scope: TRAINING SCRIPT ONLY. No HF Trainer, no wandb.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

# --- src/ on the path so we can `import model, eval as eval_mod, utils` ---
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import model as model_mod  # noqa: E402  src/model.py
import eval as eval_mod  # noqa: E402  src/eval.py
import utils  # noqa: E402  src/utils.py


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Round 1 LoRA establishment training.")
    p.add_argument(
        "--config",
        type=str,
        default=str(REPO_ROOT / "configs" / "base.yaml"),
        help="Path to YAML config (default: configs/base.yaml)",
    )
    p.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Override total optimizer steps (cap). Useful for quick smoke runs.",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help=(
            "Build the dataset, print stats, and exit before training. "
            "Does NOT load the base model."
        ),
    )
    return p.parse_args()


# ---------------------------------------------------------------------------
# Dataset construction
# ---------------------------------------------------------------------------

class ListDataset(Dataset):
    """Trivial wrapper over a pre-tokenized list of dicts."""

    def __init__(self, examples: list[dict[str, torch.Tensor]]):
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return self.examples[idx]


def _pad_truncate(
    input_ids: list[int],
    labels: list[int],
    attention_mask: list[int],
    seq_len: int,
    pad_id: int,
) -> tuple[list[int], list[int], list[int]]:
    """Right-pad / right-truncate to exactly seq_len."""
    if len(input_ids) > seq_len:
        input_ids = input_ids[:seq_len]
        labels = labels[:seq_len]
        attention_mask = attention_mask[:seq_len]
    pad_n = seq_len - len(input_ids)
    if pad_n > 0:
        input_ids = input_ids + [pad_id] * pad_n
        labels = labels + [-100] * pad_n
        attention_mask = attention_mask + [0] * pad_n
    return input_ids, labels, attention_mask


def _to_tensor_example(
    input_ids: list[int], labels: list[int], attention_mask: list[int]
) -> dict[str, torch.Tensor]:
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def load_facts(path: str) -> list[dict[str, Any]]:
    """Load data/facts.json. Tolerates either a top-level list or
    {"facts": [...]} (the current generator produces the latter).

    Errors out with a clear message if the file does not exist.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"facts file not found: {p}. The data-generation agent must run "
            f"data/generate.py before training. Aborting."
        )
    with open(p, "r") as f:
        blob = json.load(f)
    if isinstance(blob, list):
        facts = blob
    elif isinstance(blob, dict) and "facts" in blob:
        facts = blob["facts"]
    else:
        raise ValueError(
            f"Unexpected facts.json structure at {p}: "
            f"expected a list or dict with key 'facts'."
        )
    if not facts:
        raise ValueError(f"No facts found in {p}.")
    return facts


def build_fact_examples(
    tokenizer, facts: list[dict[str, Any]], seq_len: int
) -> list[dict[str, torch.Tensor]]:
    """Build prompt-masked examples: loss only on the object span (and trailing
    punctuation / EOS). One example per (fact, paraphrase) pair → 2000 total
    for 200 facts x 10 paraphrases.

    Prefix detection mirrors the spec:
        idx = text.find(' ' + obj)        # primary
        if idx < 0: idx = text.find(obj)  # fallback
        prefix = text[:idx]               # everything BEFORE the object (incl. leading space if found via primary path)
    """
    examples: list[dict[str, torch.Tensor]] = []
    pad_id = tokenizer.pad_token_id
    eos_id = tokenizer.eos_token_id

    for fact in facts:
        obj = fact["round1_object"]
        for paraphrase in fact["round1_paraphrases"]:
            text = paraphrase
            idx = text.find(" " + obj)
            if idx >= 0:
                # Spec: prefix = text[:idx]  (does NOT include the leading space).
                prefix = text[:idx]
                # The object span (with leading space) is what we supervise.
                obj_span = text[idx : idx + 1 + len(obj)]
                suffix = text[idx + 1 + len(obj):]
            else:
                idx = text.find(obj)
                if idx < 0:
                    raise ValueError(
                        f"Could not locate round1_object '{obj}' in paraphrase: {text!r}"
                    )
                prefix = text[:idx]
                obj_span = text[idx : idx + len(obj)]
                suffix = text[idx + len(obj):]

            # Tokenize: include BOS/special on the prefix so the model sees a
            # well-formed sequence; the object span and suffix follow without
            # special tokens so BPE merges respect the boundary.
            prefix_ids = tokenizer.encode(prefix, add_special_tokens=True)
            # Re-tokenize prefix+obj_span jointly to get the canonical merge for
            # the object boundary, then slice off the prefix prefix.
            joint_ids = tokenizer.encode(
                prefix + obj_span, add_special_tokens=True
            )
            obj_ids = joint_ids[len(prefix_ids):]
            suffix_ids = (
                tokenizer.encode(suffix, add_special_tokens=False) if suffix else []
            )

            input_ids = prefix_ids + obj_ids + suffix_ids
            if eos_id is not None:
                input_ids = input_ids + [eos_id]

            labels = (
                [-100] * len(prefix_ids)
                + list(obj_ids)
                + list(suffix_ids)
                + ([eos_id] if eos_id is not None else [])
            )
            attention_mask = [1] * len(input_ids)

            input_ids, labels, attention_mask = _pad_truncate(
                input_ids, labels, attention_mask, seq_len, pad_id
            )
            examples.append(_to_tensor_example(input_ids, labels, attention_mask))

    return examples


def build_streaming_lm_examples(
    tokenizer,
    n: int,
    seq_len: int,
    min_tok: int = 30,
    max_tok: int = 200,
    time_budget_s: float = 60.0,
    logger=None,
) -> tuple[list[dict[str, torch.Tensor]], str]:
    """Stream short generic-LM docs.

    Tries C4 (allenai/c4 'en'). If it fails OR yields too few short docs within
    `time_budget_s`, falls back to wikitext-103-v1.

    Returns (examples, source_tag) where source_tag is "c4" or "wikitext-103-v1".
    Full LM loss on all real tokens (-100 only on padding).
    """
    from datasets import load_dataset

    pad_id = tokenizer.pad_token_id

    def _collect(stream, source: str) -> list[dict[str, torch.Tensor]]:
        out: list[dict[str, torch.Tensor]] = []
        t0 = time.time()
        for item in stream:
            text = item.get("text", "") if isinstance(item, dict) else ""
            if not text or not text.strip():
                continue
            ids = tokenizer.encode(text, add_special_tokens=True)
            n_tok = len(ids)
            if n_tok < min_tok or n_tok > max_tok:
                # Time-budget escape: only check if we're behind schedule.
                if time.time() - t0 > time_budget_s and len(out) < n:
                    if logger is not None:
                        logger.warning(
                            f"{source} time budget ({time_budget_s:.0f}s) exceeded "
                            f"with only {len(out)}/{n} examples; aborting this source."
                        )
                    return out
                continue
            # Truncate to first seq_len tokens (per spec: "first 128 tokens").
            ids = ids[:seq_len]
            attention_mask = [1] * len(ids)
            labels = list(ids)
            input_ids, labels, attention_mask = _pad_truncate(
                ids, labels, attention_mask, seq_len, pad_id
            )
            out.append(_to_tensor_example(input_ids, labels, attention_mask))
            if len(out) >= n:
                break
            if time.time() - t0 > time_budget_s and len(out) < n // 4:
                # Definitely not going to make it.
                if logger is not None:
                    logger.warning(
                        f"{source} too slow: {len(out)}/{n} after {time.time() - t0:.0f}s."
                    )
                return out
        return out

    # Try C4 first.
    try:
        if logger is not None:
            logger.info(f"Streaming C4 (target n={n}, time_budget={time_budget_s:.0f}s)...")
        c4_stream = load_dataset(
            "allenai/c4", "en", split="train", streaming=True
        )
        examples = _collect(c4_stream, "c4")
        if len(examples) >= n:
            return examples[:n], "c4"
        if logger is not None:
            logger.warning(
                f"C4 yielded only {len(examples)} short docs; falling back to wikitext-103-v1."
            )
    except Exception as e:  # noqa: BLE001
        if logger is not None:
            logger.warning(f"C4 streaming failed ({type(e).__name__}: {e}); falling back to wikitext.")

    # Fallback: wikitext-103-v1.
    try:
        if logger is not None:
            logger.info("Streaming wikitext-103-v1 fallback...")
        wt_stream = load_dataset(
            "wikitext", "wikitext-103-v1", split="train", streaming=True
        )
        examples = _collect(wt_stream, "wikitext-103-v1")
        if len(examples) < n:
            if logger is not None:
                logger.warning(
                    f"wikitext-103-v1 only produced {len(examples)} short docs (target {n}); proceeding."
                )
        return examples[:n], "wikitext-103-v1"
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(
            f"Both C4 and wikitext-103-v1 streaming failed: {e}"
        ) from e


def collate(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    return {
        "input_ids": torch.stack([b["input_ids"] for b in batch], dim=0),
        "attention_mask": torch.stack([b["attention_mask"] for b in batch], dim=0),
        "labels": torch.stack([b["labels"] for b in batch], dim=0),
    }


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def run_eval(
    model, tokenizer, facts: list[dict[str, Any]]
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Iterate over all 200 facts, call src.eval.score(...), aggregate via
    utils.stats_from_eval. Returns (stats, per_fact_records).
    """
    was_training = model.training
    model.eval()
    records: list[dict[str, Any]] = []
    for fact in facts:
        out = eval_mod.score(model, tokenizer, fact, context=None)
        records.append(
            {
                "id": fact.get("id"),
                "subject": fact.get("subject"),
                "relation": fact.get("relation"),
                "round1_object": fact.get("round1_object"),
                "round2_object": fact.get("round2_object"),
                **out,
            }
        )
    if was_training:
        model.train()
    stats = utils.stats_from_eval(records)
    return stats, records


# ---------------------------------------------------------------------------
# Summary helpers
# ---------------------------------------------------------------------------

def _print_histogram(name: str, values: list[float], bins: int = 10) -> None:
    if not values:
        print(f"  {name}: (empty)")
        return
    arr = np.array(values, dtype=np.float64)
    counts, edges = np.histogram(arr, bins=bins, range=(0.0, 1.0))
    print(f"  {name} histogram (bins=10, range=[0,1]):")
    for i, c in enumerate(counts):
        lo, hi = edges[i], edges[i + 1]
        bar = "#" * int(c * 40 / max(1, counts.max()))
        print(f"    [{lo:0.2f}, {hi:0.2f})  count={int(c):4d}  {bar}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args: argparse.Namespace) -> int:
    log = utils.get_logger("train_round1")
    cfg = utils.load_config(args.config)

    seed = int(cfg["data"]["seed"])
    utils.set_seed(seed)

    mcfg = cfg["model"]
    tcfg = cfg["train_round1"]
    lcfg = cfg["lora"]
    dcfg = cfg["data"]
    ccfg = cfg.get("c4", {})

    seq_len = int(tcfg["seq_len"])
    max_epochs = int(tcfg["max_epochs"])
    lr = float(tcfg["lr"])
    weight_decay = float(tcfg["weight_decay"])
    warmup_ratio = float(tcfg["warmup_ratio"])
    eval_every = int(tcfg["eval_every_steps"])
    stop_med = float(tcfg["stop"]["median_p_round1"])
    stop_frac = float(tcfg["stop"]["frac_round1_gt_round2"])
    log_path = tcfg["log_path"]
    out_dir = tcfg["output_dir"]

    micro_bs = int(tcfg["micro_batch_size"])
    grad_accum = int(tcfg["grad_accum_steps"])
    n_lm = int(ccfg.get("num_docs", 2000))

    # Resolve relative paths against the repo root for robustness.
    facts_path = dcfg["facts_path"]
    if not Path(facts_path).is_absolute():
        facts_path = str(REPO_ROOT / facts_path)
    if not Path(out_dir).is_absolute():
        out_dir = str(REPO_ROOT / out_dir)
    if not Path(log_path).is_absolute():
        log_path = str(REPO_ROOT / log_path)

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)

    # ---------------- facts ----------------
    log.info(f"Loading facts from {facts_path}")
    facts = load_facts(facts_path)
    log.info(f"Loaded {len(facts)} facts")

    # ---------------- tokenizer ----------------
    # We need a tokenizer for dataset construction even on --dry-run, but we
    # avoid loading the base model weights when dry-running.
    from transformers import AutoTokenizer

    log.info(f"Loading tokenizer for {mcfg['name']}")
    tokenizer = AutoTokenizer.from_pretrained(mcfg["name"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ---------------- training corpus ----------------
    log.info("Building fact paraphrase examples...")
    fact_examples = build_fact_examples(tokenizer, facts, seq_len=seq_len)
    log.info(f"  fact_examples: {len(fact_examples)}")

    log.info(f"Collecting {n_lm} short generic-LM docs...")
    lm_examples, lm_source = build_streaming_lm_examples(
        tokenizer,
        n=n_lm,
        seq_len=seq_len,
        min_tok=30,
        max_tok=200,
        time_budget_s=60.0,
        logger=log,
    )
    log.info(f"  generic-LM examples: {len(lm_examples)} (source={lm_source})")

    all_examples = list(fact_examples) + list(lm_examples)
    rng = random.Random(seed)
    rng.shuffle(all_examples)
    log.info(f"Total training examples: {len(all_examples)}")

    # ---------------- dry-run exit ----------------
    if args.dry_run:
        # Print dataset statistics and exit before doing anything heavy.
        n_fact = len(fact_examples)
        n_lm_eff = len(lm_examples)
        print("=" * 72)
        print("DRY RUN: dataset built, no training.")
        print("=" * 72)
        print(f"  facts loaded:           {len(facts)}")
        print(f"  fact paraphrase exs:    {n_fact}")
        print(f"  generic-LM exs:         {n_lm_eff}  (source={lm_source})")
        print(f"  total examples:         {n_fact + n_lm_eff}")
        print(f"  seq_len:                {seq_len}")
        print(f"  pad_token_id:           {tokenizer.pad_token_id}")
        # Sanity: how many supervised tokens (label != -100) per fact example?
        sup_per_fact = [
            int((ex["labels"] != -100).sum().item()) for ex in fact_examples[:32]
        ]
        if sup_per_fact:
            print(
                f"  supervised tokens / fact example "
                f"(first 32, min/median/max): "
                f"{min(sup_per_fact)} / {int(np.median(sup_per_fact))} / {max(sup_per_fact)}"
            )
        sup_per_lm = [
            int((ex["labels"] != -100).sum().item()) for ex in lm_examples[:32]
        ]
        if sup_per_lm:
            print(
                f"  supervised tokens / LM example   "
                f"(first 32, min/median/max): "
                f"{min(sup_per_lm)} / {int(np.median(sup_per_lm))} / {max(sup_per_lm)}"
            )
        print(f"  effective_batch:        {micro_bs * grad_accum}")
        steps_per_epoch_dry = max(1, (len(all_examples) // micro_bs) // grad_accum)
        print(
            f"  steps/epoch:            {steps_per_epoch_dry}  "
            f"(epochs={max_epochs} -> total={steps_per_epoch_dry * max_epochs})"
        )
        print("=" * 72)
        log.info("Dry run complete — exiting before model load / training.")
        return 0

    # ---------------- model + LoRA ----------------
    log.info(f"Loading base model: {mcfg['name']}")
    dtype = utils.get_dtype(mcfg["dtype"])
    device = mcfg["device"]
    model, tokenizer = model_mod.load_base_model(
        model_name=mcfg["name"], dtype=dtype, device=device
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    log.info(
        f"Attaching LoRA: r={lcfg['rank']}, alpha={lcfg['alpha']}, "
        f"dropout={lcfg.get('dropout', 0.0)}"
    )
    model = model_mod.attach_lora(
        model,
        rank=int(lcfg["rank"]),
        alpha=int(lcfg["alpha"]),
        dropout=float(lcfg.get("dropout", 0.0)),
    )

    # Required for gradient checkpointing + PEFT to actually train.
    if tcfg.get("gradient_checkpointing", True):
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        model.gradient_checkpointing_enable()
    if hasattr(model, "config"):
        model.config.use_cache = False

    # ---------------- dataloader ----------------
    dataset = ListDataset(all_examples)
    g = torch.Generator()
    g.manual_seed(seed)
    loader = DataLoader(
        dataset,
        batch_size=micro_bs,
        shuffle=True,
        num_workers=0,
        collate_fn=collate,
        generator=g,
        drop_last=True,
    )

    # ---------------- optimizer / scheduler ----------------
    effective_batch = micro_bs * grad_accum
    steps_per_epoch = max(1, math.ceil(len(dataset) / effective_batch))
    total_optim_steps = steps_per_epoch * max_epochs
    if args.max_steps is not None:
        total_optim_steps = int(args.max_steps)
        log.info(f"--max-steps overrides total_optim_steps -> {total_optim_steps}")
    warmup_steps = max(1, int(round(warmup_ratio * total_optim_steps)))

    trainable = [p for p in model.parameters() if p.requires_grad]
    log.info(
        f"Trainable params: {sum(p.numel() for p in trainable):,} "
        f"/ total: {sum(p.numel() for p in model.parameters()):,}"
    )
    optimizer = torch.optim.AdamW(
        trainable, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.999)
    )

    from transformers import get_cosine_schedule_with_warmup

    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_optim_steps,
    )

    log.info(
        f"micro_bs={micro_bs} grad_accum={grad_accum} eff_batch={effective_batch} "
        f"steps/epoch={steps_per_epoch} total_optim_steps={total_optim_steps} "
        f"warmup_steps={warmup_steps}"
    )

    # ---------------- baseline eval ----------------
    log.info("Running baseline eval (step 0)...")
    base_stats, base_records = run_eval(model, tokenizer, facts)
    utils.jsonl_log(log_path, {"step": 0, "event": "eval", **base_stats})
    log.info(
        f"[step 0] median_p_round1={base_stats['median_p_round1']:.4f} "
        f"frac_r1>r2={base_stats['frac_round1_gt_round2']:.4f}"
    )

    # ---------------- training loop ----------------
    model.train()
    global_micro = 0
    optim_step = 0
    accum_loss = 0.0
    last_stats = base_stats
    last_records = base_records
    early_stop = False
    early_stop_reason: str | None = None
    early_stop_step = -1
    early_stop_epoch = -1
    t_start = time.time()

    for epoch in range(max_epochs):
        if early_stop:
            break
        log.info(f"=== epoch {epoch + 1}/{max_epochs} ===")
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            loss = outputs.loss / grad_accum
            loss.backward()
            accum_loss += float(loss.detach()) * grad_accum
            global_micro += 1

            if global_micro % grad_accum == 0:
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                optim_step += 1
                avg_loss = accum_loss / grad_accum
                accum_loss = 0.0
                cur_lr = float(scheduler.get_last_lr()[0])

                utils.jsonl_log(
                    log_path,
                    {
                        "step": optim_step,
                        "event": "train",
                        "loss": avg_loss,
                        "lr": cur_lr,
                        "epoch": epoch + 1,
                    },
                )
                if optim_step == 1 or optim_step % 10 == 0:
                    log.info(
                        f"[step {optim_step}/{total_optim_steps}] "
                        f"loss={avg_loss:.4f} lr={cur_lr:.2e}"
                    )

                if eval_every > 0 and optim_step % eval_every == 0:
                    log.info(f"Running eval at step {optim_step}...")
                    stats, records = run_eval(model, tokenizer, facts)
                    last_stats = stats
                    last_records = records
                    utils.jsonl_log(
                        log_path,
                        {"step": optim_step, "event": "eval", **stats},
                    )
                    log.info(
                        f"[eval step {optim_step}] "
                        f"median_p_round1={stats['median_p_round1']:.4f} "
                        f"frac_r1>r2={stats['frac_round1_gt_round2']:.4f}"
                    )
                    if (
                        stats["median_p_round1"] >= stop_med
                        and stats["frac_round1_gt_round2"] >= stop_frac
                    ):
                        log.info(
                            "Early-stop conditions met "
                            f"(median_p_round1>={stop_med}, frac_r1>r2>={stop_frac})."
                        )
                        early_stop = True
                        early_stop_reason = "thresholds_met"
                        early_stop_step = optim_step
                        early_stop_epoch = epoch + 1
                        break

                if optim_step >= total_optim_steps:
                    log.info(f"Reached total_optim_steps={total_optim_steps}; stopping.")
                    early_stop = True
                    early_stop_reason = "max_steps"
                    early_stop_step = optim_step
                    early_stop_epoch = epoch + 1
                    break
        # end epoch

    elapsed = time.time() - t_start
    log.info(f"Training finished in {elapsed:.1f}s; total optim steps: {optim_step}")

    # ---------------- final eval ----------------
    log.info("Running final eval...")
    final_stats, final_records = run_eval(model, tokenizer, facts)
    utils.jsonl_log(
        log_path,
        {"step": optim_step, "event": "eval_final", **final_stats},
    )
    last_stats = final_stats
    last_records = final_records

    # ---------------- save adapter + tokenizer ----------------
    log.info(f"Saving LoRA adapter + tokenizer to {out_dir}")
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)

    # Also dump final stats and per-fact scores for downstream agents.
    final_blob = {
        "step": optim_step,
        "epoch_at_stop": early_stop_epoch,
        "early_stop": early_stop,
        "early_stop_reason": early_stop_reason,
        "early_stop_step": early_stop_step,
        "stats": final_stats,
        "per_fact": [
            {k: (v if not isinstance(v, list) else v) for k, v in r.items()}
            for r in final_records
        ],
        "lm_source": lm_source,
        "elapsed_s": elapsed,
    }
    final_json_path = Path(log_path).parent / "round1_final.json"
    with open(final_json_path, "w") as f:
        json.dump(final_blob, f, indent=2)
    log.info(f"Wrote final stats to {final_json_path}")

    # ---------------- summary ----------------
    p1 = [float(r["p_round1"]) for r in final_records]
    p2 = [float(r["p_round2"]) for r in final_records]
    n_above_thresh = sum(
        1 for r in final_records
        if float(r["p_round1"]) > 0.5 and float(r["p_round1"]) > float(r["p_round2"])
    )

    print("=" * 72)
    print("Round 1 training summary")
    print("=" * 72)
    print(f"  optim_steps:                {optim_step}")
    print(f"  early_stop:                 {early_stop} ({early_stop_reason})")
    if early_stop:
        print(f"  early_stop_step:            {early_stop_step}")
        print(f"  early_stop_epoch:           {early_stop_epoch}")
    print(f"  median_p_round1:            {final_stats['median_p_round1']:.4f}")
    print(f"  median_p_round2:            {final_stats['median_p_round2']:.4f}")
    print(f"  mean_p_round1:              {final_stats['mean_p_round1']:.4f}")
    print(f"  mean_p_round2:              {final_stats['mean_p_round2']:.4f}")
    print(f"  frac p_round1 > p_round2:   {final_stats['frac_round1_gt_round2']:.4f}")
    print(f"  n facts (p1>0.5 & p1>p2):   {n_above_thresh} / {len(final_records)}")
    _print_histogram("p_round1", p1, bins=10)
    _print_histogram("p_round2", p2, bins=10)
    print(f"  generic-LM source:          {lm_source}")
    print(f"  adapter saved to:           {out_dir}")
    print(f"  log path:                   {log_path}")
    print(f"  final json:                 {final_json_path}")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(parse_args()))
