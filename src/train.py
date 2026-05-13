"""Reusable per-fact LoRA SFT loop for the continual-shift sprint.

Public API (Ryan & Han both import this):

    from train import finetune_on_paraphrases

    history = finetune_on_paraphrases(
        model, tokenizer,
        paraphrases=fact["round2_paraphrases"],
        target_object=fact["round2_object"],
        eval_fn=lambda: score(model, tokenizer, fact, context=None),
        eval_every=5,
        max_steps=100,
        lr=1e-4,
        micro_batch_size=4,
        seq_len=128,
        c4_mix_ratio=0.5,
        c4_pool=None,    # callable can pass a pre-tokenized pool if desired
        seed=0,
    )

`history` is a list of dicts; each dict is the eval_fn() return value augmented
with "step" (int). The first entry is the baseline at step 0 (BEFORE any
optimizer step).

Loss masking
------------
For each paraphrase, we locate the literal occurrence of " " + target_object
inside the string. We tokenize prefix and prefix + " " + target_object jointly
so that the BPE merges across the boundary are canonical, then read off the
object-span token ids by slicing. labels are -100 on the prefix tokens and
real ids on the object span (+ suffix + EOS). C4-mix items get full LM loss
on real tokens (-100 only on padding).

Adapter state
-------------
This function does NOT permanently mutate model parameters in a way that
matters across calls — the caller is expected to reload the Round 1 adapter
fresh between facts via `load_with_round1_adapter`. We do NOT clone state
on entry. (We tested both; reload-from-disk is what we ship with.)

C4 pool
-------
If `c4_pool` is None, the function streams a small pool (200 short docs of
32-200 tokens) on first call and caches it on the function as
`finetune_on_paraphrases._c4_cache`. Subsequent calls reuse the cache.
Falls back to wikitext-103-v1 if C4 fails (the HF C4 endpoint has been flaky).

The cache is keyed by (tokenizer.name_or_path, seq_len) to avoid reusing a
pool tokenized for a different model/seq_len.
"""

from __future__ import annotations

import logging
import random
import time
from typing import Callable, Optional

import torch

LOG = logging.getLogger("train")


# ---------------------------------------------------------------------------
# Tokenization helpers
# ---------------------------------------------------------------------------

def _build_paraphrase_example(
    tokenizer,
    text: str,
    target_object: str,
    seq_len: int,
) -> dict[str, torch.Tensor]:
    """Tokenize one paraphrase with prompt-masked labels.

    Strategy mirrors scripts/train_round1.py: locate ' ' + target_object in text,
    tokenize prefix and (prefix + obj_span) jointly so the BPE merge across the
    boundary is canonical, then slice off prefix tokens. Suffix + EOS are also
    supervised (full LM loss on the object continuation).
    """
    pad_id = tokenizer.pad_token_id
    eos_id = tokenizer.eos_token_id

    idx = text.find(" " + target_object)
    if idx >= 0:
        prefix = text[:idx]
        obj_span = text[idx : idx + 1 + len(target_object)]
        suffix = text[idx + 1 + len(target_object) :]
    else:
        idx = text.find(target_object)
        if idx < 0:
            raise ValueError(
                f"Could not locate target_object {target_object!r} in paraphrase: {text!r}"
            )
        prefix = text[:idx]
        obj_span = text[idx : idx + len(target_object)]
        suffix = text[idx + len(target_object) :]

    prefix_ids = tokenizer.encode(prefix, add_special_tokens=True)
    joint_ids = tokenizer.encode(prefix + obj_span, add_special_tokens=True)
    obj_ids = joint_ids[len(prefix_ids) :]
    suffix_ids = tokenizer.encode(suffix, add_special_tokens=False) if suffix else []

    input_ids = list(prefix_ids) + list(obj_ids) + list(suffix_ids)
    if eos_id is not None:
        input_ids = input_ids + [eos_id]

    labels = (
        [-100] * len(prefix_ids)
        + list(obj_ids)
        + list(suffix_ids)
        + ([eos_id] if eos_id is not None else [])
    )
    attention_mask = [1] * len(input_ids)

    # Right-pad / right-truncate to exactly seq_len.
    if len(input_ids) > seq_len:
        input_ids = input_ids[:seq_len]
        labels = labels[:seq_len]
        attention_mask = attention_mask[:seq_len]
    pad_n = seq_len - len(input_ids)
    if pad_n > 0:
        input_ids = input_ids + [pad_id] * pad_n
        labels = labels + [-100] * pad_n
        attention_mask = attention_mask + [0] * pad_n

    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def _build_lm_example(
    tokenizer, text: str, seq_len: int
) -> Optional[dict[str, torch.Tensor]]:
    """Tokenize one neutral-LM doc; full LM loss on real tokens, -100 on padding."""
    pad_id = tokenizer.pad_token_id
    ids = tokenizer.encode(text, add_special_tokens=True)
    if len(ids) < 8:
        return None
    ids = ids[:seq_len]
    attention_mask = [1] * len(ids)
    labels = list(ids)

    pad_n = seq_len - len(ids)
    if pad_n > 0:
        ids = ids + [pad_id] * pad_n
        labels = labels + [-100] * pad_n
        attention_mask = attention_mask + [0] * pad_n
    return {
        "input_ids": torch.tensor(ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


# ---------------------------------------------------------------------------
# C4 pool with wikitext fallback (cached)
# ---------------------------------------------------------------------------

def _stream_c4_pool(
    tokenizer,
    n: int,
    seq_len: int,
    min_tok: int = 32,
    max_tok: int = 200,
    time_budget_s: float = 60.0,
) -> list[str]:
    """Stream `n` short docs (returned as raw strings, not pre-tokenized)."""
    from datasets import load_dataset

    def _collect(stream, source: str) -> list[str]:
        out: list[str] = []
        t0 = time.time()
        for item in stream:
            text = item.get("text", "") if isinstance(item, dict) else ""
            if not text or not text.strip():
                continue
            ids = tokenizer.encode(text, add_special_tokens=True)
            n_tok = len(ids)
            if n_tok < min_tok or n_tok > max_tok:
                if time.time() - t0 > time_budget_s and len(out) < n:
                    LOG.warning(
                        f"{source} time budget ({time_budget_s:.0f}s) exceeded "
                        f"with only {len(out)}/{n} docs; aborting source."
                    )
                    return out
                continue
            out.append(text)
            if len(out) >= n:
                break
            if time.time() - t0 > time_budget_s and len(out) < n // 4:
                LOG.warning(
                    f"{source} too slow: {len(out)}/{n} after {time.time() - t0:.0f}s."
                )
                return out
        return out

    # Try C4
    try:
        LOG.info(f"Streaming C4 pool (target n={n}) ...")
        c4_stream = load_dataset("allenai/c4", "en", split="train", streaming=True)
        docs = _collect(c4_stream, "c4")
        if len(docs) >= n:
            LOG.info(f"  C4 pool: {len(docs)} docs")
            return docs[:n]
        LOG.warning(
            f"C4 yielded only {len(docs)} short docs; falling back to wikitext-103-v1."
        )
    except Exception as e:  # noqa: BLE001
        LOG.warning(
            f"C4 streaming failed ({type(e).__name__}: {e}); falling back to wikitext."
        )

    # Fallback: wikitext-103-v1
    try:
        LOG.info("Streaming wikitext-103-v1 fallback for C4 pool...")
        wt_stream = load_dataset(
            "wikitext", "wikitext-103-v1", split="train", streaming=True
        )
        docs = _collect(wt_stream, "wikitext-103-v1")
        LOG.info(f"  wikitext pool: {len(docs)} docs")
        return docs[:n]
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"Both C4 and wikitext-103-v1 streaming failed: {e}") from e


def _get_or_build_c4_pool(tokenizer, seq_len: int, n: int = 200) -> list[str]:
    """Return a cached pool of raw text docs. Cached on the function object."""
    cache: dict = getattr(finetune_on_paraphrases, "_c4_cache", {})
    key = (getattr(tokenizer, "name_or_path", "?"), seq_len, n)
    if key in cache:
        return cache[key]
    docs = _stream_c4_pool(tokenizer, n=n, seq_len=seq_len)
    cache[key] = docs
    finetune_on_paraphrases._c4_cache = cache  # type: ignore[attr-defined]
    return docs


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def finetune_on_paraphrases(
    model,
    tokenizer,
    paraphrases: list[str],
    target_object: str,
    eval_fn: Callable[[], dict],
    *,
    eval_every: int = 5,
    max_steps: int = 100,
    lr: float = 1e-4,
    micro_batch_size: int = 4,
    seq_len: int = 128,
    c4_mix_ratio: float = 0.5,
    c4_pool: Optional[list[str]] = None,
    seed: int = 0,
) -> list[dict]:
    """Run a short LoRA SFT on the given paraphrases, evaluating periodically.

    See module docstring for full contract.

    Returns
    -------
    list[dict]
        Each entry = eval_fn() output dict augmented with "step": int.
        history[0] is the baseline eval at step=0 (before any optimizer step).
    """
    rng = random.Random(seed)

    # Resolve C4 pool: caller-supplied takes precedence; else use cached.
    if c4_mix_ratio > 0:
        if c4_pool is None:
            c4_pool = _get_or_build_c4_pool(tokenizer, seq_len=seq_len, n=200)
        if not c4_pool:
            LOG.warning(
                "c4_mix_ratio > 0 but c4_pool is empty; setting c4_mix_ratio=0."
            )
            c4_mix_ratio = 0.0

    # Pre-build paraphrase tensors (cheap, only ~10 of them).
    para_examples = [
        _build_paraphrase_example(tokenizer, p, target_object, seq_len) for p in paraphrases
    ]
    if not para_examples:
        raise ValueError("paraphrases is empty.")

    # Pre-build LM tensors lazily on demand.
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

    # Optimizer: only train params that already require grad (LoRA adapters).
    # PeftModel.from_pretrained loads adapters with requires_grad=False by
    # default; flip the LoRA params back on so we can fine-tune through them.
    # We track which params we flipped so we can restore the state later.
    flipped: list = []
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        for n, p in model.named_parameters():
            if "lora_" in n.lower() and not p.requires_grad:
                p.requires_grad = True
                flipped.append(p)
        trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError(
            "No trainable parameters found; did you forget to attach a LoRA "
            "adapter or call load_with_round1_adapter?"
        )
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.0, betas=(0.9, 0.999))

    # Make sure use_cache is off during training (otherwise gradient mismatch).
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

    # Baseline eval at step 0.
    _do_eval(0)

    model.train()

    def _sample_batch() -> dict[str, torch.Tensor]:
        """Sample a mixed batch: c4_mix_ratio fraction LM, rest paraphrase."""
        n_lm_target = int(round(micro_batch_size * c4_mix_ratio))
        n_para = micro_batch_size - n_lm_target
        items: list[dict[str, torch.Tensor]] = []
        for _ in range(n_para):
            items.append(rng.choice(para_examples))
        for _ in range(n_lm_target):
            if lm_examples_cache:
                items.append(rng.choice(lm_examples_cache))
            else:
                # Fallback: just use another paraphrase.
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
        # Restore prior use_cache flag.
        if saved_use_cache is not None and hasattr(model, "config"):
            model.config.use_cache = saved_use_cache
        # Restore requires_grad on params we flipped (be a polite citizen).
        for p in flipped:
            p.requires_grad = False

    return history
