"""Light tests for src/train.py.

These tests don't load the real model; they exercise the tokenization helpers
and the public signature surface so Ryan can rely on the contract.
"""
from __future__ import annotations

import inspect
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def test_public_signature():
    import train

    sig = inspect.signature(train.finetune_on_paraphrases)
    params = sig.parameters
    # Required positional / keyword-only contract for Ryan.
    expected_positional = ["model", "tokenizer", "paraphrases", "target_object", "eval_fn"]
    actual_pos = [
        n for n, p in params.items()
        if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.POSITIONAL_ONLY)
    ]
    for name in expected_positional:
        assert name in actual_pos, f"missing positional param {name!r}"

    # All these must be keyword-only with the right defaults.
    expected_kw_defaults = {
        "eval_every": 5,
        "max_steps": 100,
        "lr": 1e-4,
        "micro_batch_size": 4,
        "seq_len": 128,
        "c4_mix_ratio": 0.5,
        "c4_pool": None,
        "seed": 0,
    }
    for name, default in expected_kw_defaults.items():
        assert name in params, f"missing kw param {name!r}"
        assert params[name].default == default, (
            f"{name!r} default changed: {params[name].default} != {default}"
        )


def test_paraphrase_example_masks_prefix():
    """Loss must be -100 on prefix tokens and real ids on object span / suffix."""
    from transformers import AutoTokenizer

    import train

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    text = "The habitat of petun is vogeka."
    target = "vogeka"
    ex = train._build_paraphrase_example(tokenizer, text, target, seq_len=64)

    assert ex["input_ids"].shape == (64,)
    assert ex["labels"].shape == (64,)
    assert ex["attention_mask"].shape == (64,)

    labels = ex["labels"].tolist()
    # First label should be -100 (prefix).
    assert labels[0] == -100
    # At least one supervised label must exist.
    assert any(l != -100 for l in labels)
    # The supervised tokens should re-decode to a string containing the target.
    sup_ids = [l for l in labels if l != -100]
    decoded = tokenizer.decode(sup_ids)
    assert target in decoded, f"target {target!r} missing in supervised span: {decoded!r}"


if __name__ == "__main__":
    test_public_signature()
    test_paraphrase_example_masks_prefix()
    print("OK")
