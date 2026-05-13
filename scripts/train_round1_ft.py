"""Round 1 FULL-PARAMETER fine-tuning training for the continual-shift sprint.

Mirror of `scripts/train_round1.py` but with NO LoRA: every parameter of the
base model is updated. Same data pipeline (50/50 fact paraphrases + C4),
prompt-masked LM loss on the object span, AdamW, cosine schedule with 3%
warmup, micro_batch=4 / grad_accum=4 (effective 16), seq_len=128, bf16,
gradient checkpointing, max 3 epochs.

Stop condition (same): median p_round1 >= 0.6 AND >= 85% of facts have
p_round1 > p_round2.

Saves: model.save_pretrained("checkpoints/round1_ft") and tokenizer too.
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

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import model as model_mod  # noqa: E402
import eval as eval_mod  # noqa: E402
import utils  # noqa: E402

# Re-use the data builders from the LoRA round-1 trainer to guarantee parity.
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import train_round1 as r1_mod  # noqa: E402  scripts/train_round1.py


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Round 1 FULL-PARAMETER training.")
    p.add_argument(
        "--config",
        type=str,
        default=str(REPO_ROOT / "configs" / "base.yaml"),
        help="Path to YAML config (default: configs/base.yaml)",
    )
    p.add_argument(
        "--output-dir",
        type=str,
        default=str(REPO_ROOT / "checkpoints" / "round1_ft"),
    )
    p.add_argument(
        "--log-path",
        type=str,
        default=str(REPO_ROOT / "logs" / "round1_ft.jsonl"),
    )
    p.add_argument(
        "--lr",
        type=float,
        default=2e-5,
        help="LR for full-FT. Default 2e-5 (10x smaller than LoRA's 1e-4).",
    )
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--max-epochs", type=int, default=None)
    return p.parse_args()


def main(args: argparse.Namespace) -> int:
    log = utils.get_logger("train_round1_ft")
    cfg = utils.load_config(args.config)

    seed = int(cfg["data"]["seed"])
    utils.set_seed(seed)

    mcfg = cfg["model"]
    tcfg = cfg["train_round1"]
    dcfg = cfg["data"]
    ccfg = cfg.get("c4", {})

    seq_len = int(tcfg["seq_len"])
    max_epochs = int(args.max_epochs if args.max_epochs is not None else tcfg["max_epochs"])
    lr = float(args.lr)
    weight_decay = float(tcfg["weight_decay"])
    warmup_ratio = float(tcfg["warmup_ratio"])
    eval_every = int(tcfg["eval_every_steps"])
    stop_med = float(tcfg["stop"]["median_p_round1"])
    stop_frac = float(tcfg["stop"]["frac_round1_gt_round2"])
    log_path = args.log_path
    out_dir = args.output_dir

    micro_bs = int(tcfg["micro_batch_size"])
    grad_accum = int(tcfg["grad_accum_steps"])
    n_lm = int(ccfg.get("num_docs", 2000))

    facts_path = dcfg["facts_path"]
    if not Path(facts_path).is_absolute():
        facts_path = str(REPO_ROOT / facts_path)
    if not Path(out_dir).is_absolute():
        out_dir = str(REPO_ROOT / out_dir)
    if not Path(log_path).is_absolute():
        log_path = str(REPO_ROOT / log_path)

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    # Fresh log per run.
    if Path(log_path).exists():
        Path(log_path).unlink()

    log.info(f"Loading facts from {facts_path}")
    facts = r1_mod.load_facts(facts_path)
    log.info(f"Loaded {len(facts)} facts")

    from transformers import AutoTokenizer

    log.info(f"Loading tokenizer for {mcfg['name']}")
    tokenizer = AutoTokenizer.from_pretrained(mcfg["name"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    log.info("Building fact paraphrase examples...")
    fact_examples = r1_mod.build_fact_examples(tokenizer, facts, seq_len=seq_len)
    log.info(f"  fact_examples: {len(fact_examples)}")

    log.info(f"Collecting {n_lm} short generic-LM docs...")
    lm_examples, lm_source = r1_mod.build_streaming_lm_examples(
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

    log.info(f"Loading base model: {mcfg['name']} (FULL-PARAMETER, no LoRA)")
    dtype = utils.get_dtype(mcfg["dtype"])
    device = mcfg["device"]
    model, tokenizer = model_mod.load_base_model(
        model_name=mcfg["name"], dtype=dtype, device=device
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Make sure ALL parameters are trainable.
    for p in model.parameters():
        p.requires_grad = True

    if tcfg.get("gradient_checkpointing", True):
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        model.gradient_checkpointing_enable()
    if hasattr(model, "config"):
        model.config.use_cache = False

    dataset = r1_mod.ListDataset(all_examples)
    g = torch.Generator()
    g.manual_seed(seed)
    loader = DataLoader(
        dataset,
        batch_size=micro_bs,
        shuffle=True,
        num_workers=0,
        collate_fn=r1_mod.collate,
        generator=g,
        drop_last=True,
    )

    effective_batch = micro_bs * grad_accum
    steps_per_epoch = max(1, math.ceil(len(dataset) / effective_batch))
    total_optim_steps = steps_per_epoch * max_epochs
    if args.max_steps is not None:
        total_optim_steps = int(args.max_steps)
        log.info(f"--max-steps overrides total_optim_steps -> {total_optim_steps}")
    warmup_steps = max(1, int(round(warmup_ratio * total_optim_steps)))

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in model.parameters())
    log.info(f"Trainable params (FULL FT): {n_trainable:,} / total: {n_total:,}")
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
        f"FT: lr={lr:.1e} micro_bs={micro_bs} grad_accum={grad_accum} eff_batch={effective_batch} "
        f"steps/epoch={steps_per_epoch} total_optim_steps={total_optim_steps} "
        f"warmup_steps={warmup_steps}"
    )

    log.info("Running baseline eval (step 0)...")
    base_stats, base_records = r1_mod.run_eval(model, tokenizer, facts)
    utils.jsonl_log(log_path, {"step": 0, "event": "eval", **base_stats})
    log.info(
        f"[step 0] median_p_round1={base_stats['median_p_round1']:.4f} "
        f"frac_r1>r2={base_stats['frac_round1_gt_round2']:.4f}"
    )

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
                    stats, records = r1_mod.run_eval(model, tokenizer, facts)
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

    elapsed = time.time() - t_start
    log.info(f"Training finished in {elapsed:.1f}s; total optim steps: {optim_step}")

    log.info("Running final eval...")
    final_stats, final_records = r1_mod.run_eval(model, tokenizer, facts)
    utils.jsonl_log(
        log_path,
        {"step": optim_step, "event": "eval_final", **final_stats},
    )
    last_stats = final_stats
    last_records = final_records

    log.info(f"Saving FULL-PARAMETER weights + tokenizer to {out_dir}")
    # Disable gradient checkpointing before saving (it can interfere with state_dict).
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    if hasattr(model, "config"):
        model.config.use_cache = True
    model.save_pretrained(out_dir, safe_serialization=True)
    tokenizer.save_pretrained(out_dir)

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
        "lr": lr,
        "ft_mode": "full_parameter",
    }
    final_json_path = Path(log_path).parent / "round1_ft_final.json"
    with open(final_json_path, "w") as f:
        json.dump(final_blob, f, indent=2)
    log.info(f"Wrote final stats to {final_json_path}")

    p1 = [float(r["p_round1"]) for r in final_records]
    p2 = [float(r["p_round2"]) for r in final_records]
    n_above_thresh = sum(
        1 for r in final_records
        if float(r["p_round1"]) > 0.5 and float(r["p_round1"]) > float(r["p_round2"])
    )

    print("=" * 72)
    print("Round 1 FULL-PARAMETER training summary")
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
    r1_mod._print_histogram("p_round1", p1, bins=10)
    r1_mod._print_histogram("p_round2", p2, bins=10)
    print(f"  generic-LM source:          {lm_source}")
    print(f"  weights saved to:           {out_dir}")
    print(f"  log path:                   {log_path}")
    print(f"  final json:                 {final_json_path}")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(parse_args()))
