"""Reusable per-fact FULL-PARAMETER SFT loop for the continual-shift sprint.

Mirror of `src/train.py::finetune_on_paraphrases`, but operating on a model
where ALL parameters have `requires_grad=True` (no LoRA). Same prompt-masked
loss, same C4 mix, same eval cadence.

Hyperparameters chosen for full-FT:
    lr = 2e-5 (10x smaller than LoRA's 1e-4)
    AdamW, weight_decay=0.0
    micro_batch=4, c4_mix_ratio=0.5, max_steps=100, eval_every=5, seq_len=128

Per-fact reset is the CALLER's responsibility — it is expected to reload the
post-Round-1-FT state dict between facts (either from disk or a CPU cache).
This function does not snapshot/restore on its own.

Public API:
    finetune_on_paraphrases_ft(model, tokenizer, paraphrases, target_object,
                               eval_fn, ...)
    -> list[dict]  (history, same shape as the LoRA version)
"""

from __future__ import annotations

import logging
import random
from typing import Callable, Optional

import torch

# Re-use the helpers from the LoRA per-fact trainer to keep tokenization identical.
from train import (  # noqa: E402  src/train.py
    _build_paraphrase_example,
    _build_lm_example,
    _stream_c4_pool,
    finetune_on_paraphrases as _lora_finetune_on_paraphrases,
)

LOG = logging.getLogger("train_ft")


def _get_or_build_c4_pool_ft(tokenizer, seq_len: int, n: int = 200) -> list[str]:
    """Cached C4/wikitext pool, distinct cache from the LoRA module so the FT
    runs do not race against the LoRA pool if both modules are imported.
    """
    cache: dict = getattr(finetune_on_paraphrases_ft, "_c4_cache", {})
    key = (getattr(tokenizer, "name_or_path", "?"), seq_len, n)
    if key in cache:
        return cache[key]
    docs = _stream_c4_pool(tokenizer, n=n, seq_len=seq_len)
    cache[key] = docs
    finetune_on_paraphrases_ft._c4_cache = cache  # type: ignore[attr-defined]
    return docs


def finetune_on_paraphrases_ft(
    model,
    tokenizer,
    paraphrases: list[str],
    target_object: str,
    eval_fn: Callable[[], dict],
    *,
    eval_every: int = 5,
    max_steps: int = 100,
    lr: float = 2e-5,
    micro_batch_size: int = 4,
    seq_len: int = 128,
    c4_mix_ratio: float = 0.5,
    c4_pool: Optional[list[str]] = None,
    seed: int = 0,
) -> list[dict]:
    """Run a short FULL-PARAMETER SFT on the given paraphrases.

    The caller is responsible for loading the post-Round-1-FT weights into
    `model` BEFORE this is called, and for resetting them between facts.

    Returns
    -------
    list[dict]
        eval_fn() outputs, augmented with "step": int. history[0] is the
        baseline at step 0 (before any optimizer step).
    """
    rng = random.Random(seed)

    if c4_mix_ratio > 0:
        if c4_pool is None:
            c4_pool = _get_or_build_c4_pool_ft(tokenizer, seq_len=seq_len, n=200)
        if not c4_pool:
            LOG.warning(
                "c4_mix_ratio > 0 but c4_pool is empty; setting c4_mix_ratio=0."
            )
            c4_mix_ratio = 0.0

    para_examples = [
        _build_paraphrase_example(tokenizer, p, target_object, seq_len) for p in paraphrases
    ]
    if not para_examples:
        raise ValueError("paraphrases is empty.")

    lm_examples_cache: list[dict[str, torch.Tensor]] = []
    if c4_pool:
        for doc in c4_pool:
            ex = _build_lm_example(tokenizer, doc, seq_len=seq_len)
            if ex is not None:
                lm_examples_cache.append(ex)
        if not lm_examples_cache:
            LOG.warning("LM pool produced no usable examples; disabling C4 mix.")
            c4_mix_ratio = 0.0

    device = next(model.parameters()).device

    # FULL-FT: ensure every parameter is trainable (caller may have left this
    # in either state). We do NOT save/restore this — caller resets the model.
    for p in model.parameters():
        p.requires_grad = True
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError("No trainable parameters found.")

    # Constant-LR AdamW, no weight decay (per spec).
    optimizer = torch.optim.AdamW(
        trainable, lr=lr, weight_decay=0.0, betas=(0.9, 0.999)
    )

    saved_use_cache = None
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        saved_use_cache = model.config.use_cache
        model.config.use_cache = False

    history: list[dict] = []

    def _do_eval(step: int) -> None:
        was_training = model.training
        model.eval()
        with torch.no_grad():
            out = eval_fn()
        history.append({**out, "step": int(step)})
        if was_training:
            model.train()

    _do_eval(0)
    model.train()

    def _sample_batch() -> dict[str, torch.Tensor]:
        n_lm_target = int(round(micro_batch_size * c4_mix_ratio))
        n_para = micro_batch_size - n_lm_target
        items: list[dict[str, torch.Tensor]] = []
        for _ in range(n_para):
            items.append(rng.choice(para_examples))
        for _ in range(n_lm_target):
            if lm_examples_cache:
                items.append(rng.choice(lm_examples_cache))
            else:
                items.append(rng.choice(para_examples))
        rng.shuffle(items)
        return {
            "input_ids": torch.stack([b["input_ids"] for b in items], dim=0).to(device),
            "attention_mask": torch.stack([b["attention_mask"] for b in items], dim=0).to(device),
            "labels": torch.stack([b["labels"] for b in items], dim=0).to(device),
        }

    try:
        for step in range(1, max_steps + 1):
            batch = _sample_batch()
            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
            )
            loss = outputs.loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            if eval_every > 0 and step % eval_every == 0:
                _do_eval(step)
    finally:
        if saved_use_cache is not None and hasattr(model, "config"):
            model.config.use_cache = saved_use_cache

    return history
