"""Per-fact context-distillation (logit-KD) trainer for Exp 4.

Distills the with-context teacher's answer-position distribution into the
no-context student. Single-position KD because eval.py::score reads a single
token id at the last position; multi-position KD would supervise positions the
metric does not measure.

Public API:
    from train_kd import kd_finetune_on_probe

    history = kd_finetune_on_probe(
        model, tokenizer,
        probe=fact["probe_completion"],
        teacher_top_k=[(tok_id, prob), ...],   # length K, prob>=0, normalized
        eval_fn=lambda: score(model, tokenizer, fact, context=None),
        ...
    )

Works for both LoRA and full-FT — caller is responsible for setting
requires_grad correctly before the call (LoRA: only lora_ params trainable;
FT: every param trainable). Mirrors src/train.py and src/train_ft.py.

Loss
----
At every step, one forward pass on the probe yields the student's last-position
log-probs. Cross-entropy with the cached teacher top-K is the KD term:

    L_KD = sum_k P_T(k) * (log P_T(k) - log P_S(k))     # KL(teacher || student)
                                                          over the top-K support

When c4_mix_ratio > 0, an additional forward pass on a small C4 batch produces
the standard LM CE loss; the two losses are summed (no rescaling). C4 mix is
the same anti-interference regularizer used in Exp 1 / Exp 3.
"""

from __future__ import annotations

import logging
import random
from typing import Callable, Optional, Sequence

import torch

from train import (  # noqa: E402  src/train.py
    _build_lm_example,
    _stream_c4_pool,
)

LOG = logging.getLogger("train_kd")


def _get_or_build_c4_pool_kd(tokenizer, seq_len: int, n: int = 200) -> list[str]:
    cache: dict = getattr(kd_finetune_on_probe, "_c4_cache", {})
    key = (getattr(tokenizer, "name_or_path", "?"), seq_len, n)
    if key in cache:
        return cache[key]
    docs = _stream_c4_pool(tokenizer, n=n, seq_len=seq_len)
    cache[key] = docs
    kd_finetune_on_probe._c4_cache = cache  # type: ignore[attr-defined]
    return docs


def kd_finetune_on_probe(
    model,
    tokenizer,
    probe: str,
    teacher_top_k: Sequence[tuple[int, float]],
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
    """Run per-fact context-distillation. Returns the eval history.

    The KD signal is a *single* KL term per step, on the last position of the
    probe forward. This matches the eval (which reads a single token id at the
    last position).
    """
    rng = random.Random(seed)

    if not teacher_top_k:
        raise ValueError("teacher_top_k is empty.")

    # ---------------- C4 pool ----------------
    if c4_mix_ratio > 0:
        if c4_pool is None:
            c4_pool = _get_or_build_c4_pool_kd(tokenizer, seq_len=seq_len, n=200)
        if not c4_pool:
            LOG.warning("c4_mix_ratio > 0 but c4_pool is empty; setting c4_mix_ratio=0.")
            c4_mix_ratio = 0.0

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

    # ---------------- Probe tensor ----------------
    # No padding; we want the last position of the actual probe.
    probe_ids = tokenizer.encode(probe, add_special_tokens=True)
    probe_input = torch.tensor(probe_ids, dtype=torch.long, device=device).unsqueeze(0)
    probe_attn = torch.ones_like(probe_input)

    # ---------------- Teacher tensors ----------------
    tids = [int(t[0]) for t in teacher_top_k]
    tprobs = [float(t[1]) for t in teacher_top_k]
    teacher_token_ids = torch.tensor(tids, dtype=torch.long, device=device)
    teacher_probs = torch.tensor(tprobs, dtype=torch.float32, device=device)
    teacher_probs = teacher_probs / teacher_probs.sum().clamp_min(1e-12)
    teacher_log_probs = teacher_probs.clamp_min(1e-12).log()

    # ---------------- Optimizer ----------------
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError(
            "No trainable parameters. Caller must set requires_grad=True on the "
            "params to train (LoRA: lora_*; FT: all params) BEFORE calling."
        )
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.0, betas=(0.9, 0.999))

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

    n_lm = max(0, int(round(micro_batch_size * c4_mix_ratio))) if lm_examples_cache else 0

    def _sample_lm_batch(n: int) -> Optional[dict[str, torch.Tensor]]:
        if n <= 0 or not lm_examples_cache:
            return None
        items = [rng.choice(lm_examples_cache) for _ in range(n)]
        return {
            "input_ids": torch.stack([b["input_ids"] for b in items]).to(device),
            "attention_mask": torch.stack([b["attention_mask"] for b in items]).to(device),
            "labels": torch.stack([b["labels"] for b in items]).to(device),
        }

    try:
        for step in range(1, max_steps + 1):
            optimizer.zero_grad(set_to_none=True)

            # KD term — single forward on the probe, KL at the last position
            # restricted to the teacher top-K support.
            probe_out = model(input_ids=probe_input, attention_mask=probe_attn)
            last_logits = probe_out.logits[0, -1].float()
            student_logp_full = torch.log_softmax(last_logits, dim=-1)
            student_logp_topk = student_logp_full[teacher_token_ids]
            kd_loss = (teacher_probs * (teacher_log_probs - student_logp_topk)).sum()

            total_loss = kd_loss

            # LM regularizer on a small C4 batch
            if n_lm > 0:
                lm_batch = _sample_lm_batch(n_lm)
                if lm_batch is not None:
                    lm_out = model(**lm_batch)
                    total_loss = total_loss + lm_out.loss

            total_loss.backward()
            optimizer.step()

            if eval_every > 0 and step % eval_every == 0:
                _do_eval(step)
    finally:
        if saved_use_cache is not None and hasattr(model, "config"):
            model.config.use_cache = saved_use_cache

    return history
