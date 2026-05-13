"""Dense-eval pilot: per-fact SFT and self-distillation with eval_every=1, max_steps=20.

Fills the [step 0, step 5] gap in the existing exp1/exp3 runs so the joint-analysis
headline figure has datapoints at every exposure from 0 to 40.

Output JSONL filenames are deliberately distinct from the main experiments:
  results/exp1_dense_lora.jsonl    (SFT, LoRA)
  results/exp1_dense_ft.jsonl      (SFT, FT)
  results/exp3_dense_lora.jsonl    (Argmax distillation, LoRA)
  results/exp3_dense_ft.jsonl      (Argmax distillation, FT)

Usage:
  python scripts/exp_dense.py --regime lora --method sft
  python scripts/exp_dense.py --regime ft   --method sft
  python scripts/exp_dense.py --regime lora --method distill
  python scripts/exp_dense.py --regime ft   --method distill
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import torch  # noqa: E402
import model as model_mod  # noqa: E402
import eval as eval_mod  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--regime", choices=["lora", "ft"], required=True)
    ap.add_argument("--method", choices=["sft", "distill"], default="sft")
    ap.add_argument("--n-facts", type=int, default=30)
    ap.add_argument("--max-steps", type=int, default=20)
    ap.add_argument("--eval-every", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    facts_path = REPO / "data" / "facts.json"
    out_path = REPO / "results" / f"exp{'1' if args.method == 'sft' else '3'}_dense_{args.regime}.jsonl"
    log_path = REPO / "logs" / f"exp_dense_{args.method}_{args.regime}.log"

    # Pick fact subset (deterministic, same seed as exp_depth for cross-comparability)
    facts_all = json.load(open(facts_path))["facts"]
    rng = random.Random(args.seed)
    facts = rng.sample(facts_all, args.n_facts)
    print(f"[dense {args.method}/{args.regime}] {len(facts)} facts, max_steps={args.max_steps}, eval_every={args.eval_every}")
    print(f"  output -> {out_path}")

    # Prepare teacher data for distillation
    teacher_path = REPO / "data" / ("teacher_data_ft.json" if args.regime == "ft" else "teacher_data.json")
    teacher_map = {}
    if args.method == "distill":
        teacher = json.load(open(teacher_path))
        teacher_map = {item["fact_id"]: item for item in teacher["items"]}

    # Load training function
    if args.regime == "lora":
        sys.path.insert(0, str(SRC))
        from train import finetune_on_paraphrases  # noqa: F401
        train_fn = finetune_on_paraphrases
    else:
        from train_ft import finetune_on_paraphrases_ft
        train_fn = finetune_on_paraphrases_ft

    # Clear existing output (this is a re-runnable pilot)
    if out_path.exists():
        out_path.unlink()

    n_done = 0
    t_start = time.time()
    peak_mem_bytes = 0

    # FT path: load state dict once, copy between facts
    state_dict_cpu = None
    tokenizer = None
    model = None
    if args.regime == "ft":
        ckpt = REPO / "checkpoints" / "round1_ft"
        from transformers import AutoModelForCausalLM, AutoTokenizer
        model = AutoModelForCausalLM.from_pretrained(str(ckpt), torch_dtype=torch.bfloat16).to("cuda")
        tokenizer = AutoTokenizer.from_pretrained(str(ckpt))
        state_dict_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"  FT snapshot ready ({sum(v.numel() * v.element_size() for v in state_dict_cpu.values()) / 1e9:.2f} GB on CPU)")

    for i, fact in enumerate(facts):
        t_fact = time.time()

        if args.regime == "lora":
            model, tokenizer = model_mod.load_with_round1_adapter("checkpoints/round1")
        else:
            assert state_dict_cpu is not None
            model.load_state_dict({k: v.to("cuda") for k, v in state_dict_cpu.items()})
            model.train()

        # Build training data
        if args.method == "sft":
            paraphrases = fact["round2_paraphrases"]
            target_object = fact["round2_object"]
        else:
            # Match Exp 3 (argmax distillation, with teacher filter): training string is
            # probe_completion + " " + round2_object; the loss mask locks to round2_object's
            # token span. The teacher data is only used to filter which facts qualify.
            training_string = fact["probe_completion"] + " " + fact["round2_object"]
            paraphrases = [training_string] * 10
            target_object = fact["round2_object"]

        def eval_fn():
            return eval_mod.score(model, tokenizer, fact, context=None)

        history = train_fn(
            model, tokenizer,
            paraphrases=paraphrases,
            target_object=target_object,
            eval_fn=eval_fn,
            eval_every=args.eval_every,
            max_steps=args.max_steps,
            lr=1e-4 if args.regime == "lora" else 1e-4,
            micro_batch_size=4,
            seq_len=128,
            c4_mix_ratio=0.5,
            seed=0,
        )

        with open(out_path, "a") as fh:
            for entry in history:
                row = {
                    "fact_id": fact["id"],
                    "step": int(entry["step"]),
                    "p_round1": float(entry["p_round1"]),
                    "p_round2": float(entry["p_round2"]),
                }
                fh.write(json.dumps(row) + "\n")
                fh.flush()

        n_done += 1
        dt = time.time() - t_fact
        elapsed = time.time() - t_start
        avg = elapsed / n_done
        peak = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
        peak_mem_bytes = max(peak_mem_bytes, peak)
        torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
        print(f"  [{n_done}/{len(facts)}] {fact['id']} total={dt:.1f}s avg={avg:.1f}s peak_mem={peak_mem_bytes/1e9:.2f}GB")

    print(f"[done dense {args.method}/{args.regime}] elapsed={time.time() - t_start:.0f}s -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
