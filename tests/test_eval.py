"""Smoke test for src.eval.score on the Qwen3-0.6B-Base model.

Run from the project root:
    python tests/test_eval.py
"""
import os
import sys

# Make `src` importable when invoked as `python tests/test_eval.py`.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.eval import score
from src.model import attach_lora, load_base_model
from src.utils import set_seed, stats_from_eval


def main():
    set_seed(0)

    model, tokenizer = load_base_model()

    fact = {
        "subject": "zorbal",
        "relation": "color",
        "round1_object": "bluve",
        "round2_object": "crint",
        "probe_completion": "The color of zorbal is",
    }

    out = score(model, tokenizer, fact)

    # Type / range assertions.
    assert isinstance(out["p_round1"], float), "p_round1 must be Python float"
    assert isinstance(out["p_round2"], float), "p_round2 must be Python float"
    assert isinstance(out["logit_round1"], float), "logit_round1 must be Python float"
    assert isinstance(out["logit_round2"], float), "logit_round2 must be Python float"
    assert 0.0 <= out["p_round1"] <= 1.0, f"p_round1 out of range: {out['p_round1']}"
    assert 0.0 <= out["p_round2"] <= 1.0, f"p_round2 out of range: {out['p_round2']}"

    # top5 shape / type / probability checks.
    assert isinstance(out["top5"], list) and len(out["top5"]) == 5, (
        f"top5 should be list of length 5, got {type(out['top5'])} len {len(out['top5'])}"
    )
    top5_probs = []
    for tok, prob in out["top5"]:
        assert isinstance(tok, str), f"top5 token must be str, got {type(tok)}"
        assert isinstance(prob, float), f"top5 prob must be float, got {type(prob)}"
        assert 0.0 <= prob <= 1.0, f"top5 prob out of range: {prob}"
        top5_probs.append(prob)
    s = sum(top5_probs)
    assert 0.0 <= s <= 1.0001, f"top5 prob sum out of range: {s}"

    # stats_from_eval sanity check (single record).
    stats = stats_from_eval([out])
    assert stats["n_facts"] == 1
    assert abs(stats["mean_p_round1"] - out["p_round1"]) < 1e-9
    assert abs(stats["mean_p_round2"] - out["p_round2"]) < 1e-9

    print(f"prompt: {fact['probe_completion']!r}")
    print(f"p_round1 ({fact['round1_object']!r}): {out['p_round1']:.6e}")
    print(f"p_round2 ({fact['round2_object']!r}): {out['p_round2']:.6e}")
    print(f"logit_round1: {out['logit_round1']:.4f}")
    print(f"logit_round2: {out['logit_round2']:.4f}")
    print("top5:")
    for tok, prob in out["top5"]:
        print(f"  {tok!r:>20} : {prob:.6f}")
    print(f"top5 sum: {s:.6f}")

    # LoRA attach smoke + print_trainable_parameters output.
    print("\n--- attach_lora ---")
    _ = attach_lora(model, rank=16, alpha=32, dropout=0.0)

    print("\nEVAL TEST PASS")


if __name__ == "__main__":
    main()
