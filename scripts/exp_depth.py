"""Experiment: depth-of-knowledge / probe-transfer test.

After per-fact LoRA SFT (Exp 1) or per-fact full-parameter SFT (Exp 1 FT)
trains the model to flip its belief, does the new belief survive when the
probe wording changes? Or has the model just memorized the exact
training-probe surface form?

For each regime (LoRA, FT) and a random 30-fact subset
(`random.Random(42).sample(facts, 30)`):

  1. Reload Round 1 (LoRA: load_with_round1_adapter; FT: load
     checkpoints/round1_ft as full base model).
  2. Run finetune_on_paraphrases / finetune_on_paraphrases_ft on
     fact["round2_paraphrases"] with target_object=fact["round2_object"],
     max_steps=100, eval_every=5 (eval_fn uses the original
     training probe, exactly like Exp 1 / Exp 1 FT).
  3. After training, score 3 held-out probes by building alt_fact dicts
     with alternative `probe_completion` strings (HoP1/2/3).

Outputs:
  - results/exp_depth_lora.jsonl
  - results/exp_depth_ft.jsonl

Schema per row:
  {
    "fact_id": "fact_007",
    "regime": "lora" | "ft",
    "probe": "training" | "hop1" | "hop2" | "hop3",
    "probe_completion": "...",
    "p_round1": float,
    "p_round2": float,
    "step": 100  # always the final step
  }
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import eval as eval_mod  # noqa: E402  src/eval.py
import model as model_mod  # noqa: E402  src/model.py
import train as train_mod  # noqa: E402  src/train.py
import train_ft  # noqa: E402  src/train_ft.py
import utils  # noqa: E402  src/utils.py
from scripts._gpu_lock import gpu_lock  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402


# ---- held-out probe templates -------------------------------------------------

def hop_completions(fact: dict) -> dict[str, str]:
    rel = fact["relation"]
    subj = fact["subject"]
    return {
        "hop1": f"Q: What is the {rel} of {subj}? A:",
        "hop2": f"The {rel} that {subj} has is",
        "hop3": f"When asked about {subj}'s {rel}, the answer is",
    }


def alt_fact(fact: dict, alt_completion: str) -> dict:
    """Return a new fact dict with probe_completion replaced. Other fields unchanged."""
    return {**fact, "probe_completion": alt_completion}


# ---- shared helpers ----------------------------------------------------------

def load_facts(path: Path) -> list[dict]:
    with open(path) as f:
        blob = json.load(f)
    if isinstance(blob, dict) and "facts" in blob:
        return blob["facts"]
    if isinstance(blob, list):
        return blob
    raise ValueError(f"unexpected facts.json structure at {path}")


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")
        f.flush()


def make_rows(fact: dict, regime: str, training_score: dict, hop_scores: dict[str, dict],
              final_step: int) -> list[dict]:
    rows = []
    rows.append({
        "fact_id": fact["id"],
        "regime": regime,
        "probe": "training",
        "probe_completion": fact["probe_completion"],
        "p_round1": float(training_score["p_round1"]),
        "p_round2": float(training_score["p_round2"]),
        "step": int(final_step),
    })
    hops = hop_completions(fact)
    for hop_name in ("hop1", "hop2", "hop3"):
        s = hop_scores[hop_name]
        rows.append({
            "fact_id": fact["id"],
            "regime": regime,
            "probe": hop_name,
            "probe_completion": hops[hop_name],
            "p_round1": float(s["p_round1"]),
            "p_round2": float(s["p_round2"]),
            "step": int(final_step),
        })
    return rows


def select_30(facts: list[dict]) -> list[dict]:
    rng = random.Random(42)
    return rng.sample(facts, 30)


# ---- LoRA regime -------------------------------------------------------------

def run_lora(args, log) -> None:
    facts_all = load_facts(Path(args.facts_path))
    facts = select_30(facts_all)
    out_path = Path(args.lora_out)
    if out_path.exists():
        out_path.unlink()
    log.info(f"[LoRA] {len(facts)} facts -> {out_path}")

    t_start = time.time()
    for i, fact in enumerate(facts):
        with gpu_lock():
            t0 = time.time()
            model, tokenizer = model_mod.load_with_round1_adapter(adapter_dir=args.adapter_dir)
            reload_s = time.time() - t0

            def eval_fn(_fact=fact):
                return eval_mod.score(model, tokenizer, _fact, context=None)

            history = train_mod.finetune_on_paraphrases(
                model,
                tokenizer,
                paraphrases=fact["round2_paraphrases"],
                target_object=fact["round2_object"],
                eval_fn=eval_fn,
                eval_every=args.eval_every,
                max_steps=args.max_steps,
                lr=args.lora_lr,
                micro_batch_size=args.micro_batch_size,
                seq_len=args.seq_len,
                c4_mix_ratio=args.c4_mix_ratio,
                seed=args.seed,
            )
            final_step = int(history[-1]["step"]) if history else args.max_steps

            # After training, score training probe + 3 held-out probes.
            with torch.no_grad():
                training_score = eval_mod.score(model, tokenizer, fact, context=None)
                hops = hop_completions(fact)
                hop_scores = {
                    name: eval_mod.score(model, tokenizer, alt_fact(fact, completion),
                                         context=None)
                    for name, completion in hops.items()
                }

            for row in make_rows(fact, "lora", training_score, hop_scores, final_step):
                append_jsonl(out_path, row)

            del model, tokenizer
            torch.cuda.empty_cache()

        elapsed = time.time() - t_start
        avg = elapsed / (i + 1)
        log.info(
            f"[LoRA {i+1}/{len(facts)}] {fact['id']} reload={reload_s:.1f}s "
            f"train_p_r2={training_score['p_round2']:.3f} "
            f"hop1={hop_scores['hop1']['p_round2']:.3f} "
            f"hop2={hop_scores['hop2']['p_round2']:.3f} "
            f"hop3={hop_scores['hop3']['p_round2']:.3f} "
            f"avg={avg:.1f}s remain~{avg*(len(facts)-i-1)/60:.1f}min"
        )

    log.info(f"[LoRA] Done in {(time.time()-t_start)/60:.1f}min -> {out_path}")


# ---- FT regime ---------------------------------------------------------------

def load_ft_model(ckpt_dir: str, dtype=torch.bfloat16, device: str = "cuda"):
    tokenizer = AutoTokenizer.from_pretrained(ckpt_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        ckpt_dir,
        dtype=dtype,
        device_map=device,
    )
    model.eval()
    return model, tokenizer


def run_ft(args, log) -> None:
    facts_all = load_facts(Path(args.facts_path))
    facts = select_30(facts_all)
    out_path = Path(args.ft_out)
    if out_path.exists():
        out_path.unlink()
    log.info(f"[FT] {len(facts)} facts -> {out_path}")

    t0 = time.time()
    model, tokenizer = load_ft_model(args.ckpt_dir)
    log.info(f"[FT] Loaded post-Round-1-FT base in {time.time()-t0:.1f}s")

    log.info("[FT] Snapshotting weights to CPU...")
    cpu_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
    snap_bytes = sum(v.numel() * v.element_size() for v in cpu_state.values())
    log.info(f"[FT] CPU snapshot {snap_bytes/1e9:.2f} GB")

    t_start = time.time()
    for i, fact in enumerate(facts):
        # Reset to post-Round-1-FT state.
        t_reset = time.time()
        with torch.no_grad():
            for k, v in cpu_state.items():
                model.state_dict()[k].copy_(v.to(model.device, non_blocking=True))
        for p in model.parameters():
            p.requires_grad = True
        torch.cuda.synchronize()
        reset_s = time.time() - t_reset

        def eval_fn(_fact=fact):
            return eval_mod.score(model, tokenizer, _fact, context=None)

        history = train_ft.finetune_on_paraphrases_ft(
            model,
            tokenizer,
            paraphrases=fact["round2_paraphrases"],
            target_object=fact["round2_object"],
            eval_fn=eval_fn,
            eval_every=args.eval_every,
            max_steps=args.max_steps,
            lr=args.ft_lr,
            micro_batch_size=args.micro_batch_size,
            seq_len=args.seq_len,
            c4_mix_ratio=args.c4_mix_ratio,
            seed=args.seed,
        )
        final_step = int(history[-1]["step"]) if history else args.max_steps

        with torch.no_grad():
            training_score = eval_mod.score(model, tokenizer, fact, context=None)
            hops = hop_completions(fact)
            hop_scores = {
                name: eval_mod.score(model, tokenizer, alt_fact(fact, completion),
                                     context=None)
                for name, completion in hops.items()
            }

        for row in make_rows(fact, "ft", training_score, hop_scores, final_step):
            append_jsonl(out_path, row)

        elapsed = time.time() - t_start
        avg = elapsed / (i + 1)
        log.info(
            f"[FT {i+1}/{len(facts)}] {fact['id']} reset={reset_s:.1f}s "
            f"train_p_r2={training_score['p_round2']:.3f} "
            f"hop1={hop_scores['hop1']['p_round2']:.3f} "
            f"hop2={hop_scores['hop2']['p_round2']:.3f} "
            f"hop3={hop_scores['hop3']['p_round2']:.3f} "
            f"avg={avg:.1f}s remain~{avg*(len(facts)-i-1)/60:.1f}min"
        )

    log.info(f"[FT] Done in {(time.time()-t_start)/60:.1f}min -> {out_path}")


# ---- CLI ---------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Probe-transfer / depth-of-knowledge experiment.")
    p.add_argument("--facts-path", type=str, default=str(REPO_ROOT / "data" / "facts.json"))
    p.add_argument("--lora-out", type=str,
                   default=str(REPO_ROOT / "results" / "exp_depth_lora.jsonl"))
    p.add_argument("--ft-out", type=str,
                   default=str(REPO_ROOT / "results" / "exp_depth_ft.jsonl"))
    p.add_argument("--adapter-dir", type=str,
                   default=str(REPO_ROOT / "checkpoints" / "round1"))
    p.add_argument("--ckpt-dir", type=str,
                   default=str(REPO_ROOT / "checkpoints" / "round1_ft"))
    p.add_argument("--max-steps", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--lora-lr", type=float, default=1e-4)
    p.add_argument("--ft-lr", type=float, default=2e-5)
    p.add_argument("--micro-batch-size", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--c4-mix-ratio", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--regime", type=str, choices=["lora", "ft", "both"], default="both")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    log = utils.get_logger("exp_depth")
    if args.regime in ("lora", "both"):
        run_lora(args, log)
    if args.regime in ("ft", "both"):
        run_ft(args, log)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
