"""Self-distillation without teacher rejection sampling.

Two variants share the teacher prompt (N round-2 paraphrases + probe) and the
student schedule (lr=2e-5 FT, 100 SFT steps, c4-mix=0.5, eval every 5).
They differ only in what the teacher hands the student:

  --variant argmax : train student to match the teacher's first generated
                     token via single-position CE. NO rejection sampling
                     (every fact contributes; on facts where the teacher's
                     argmax is wrong, the student learns the wrong thing).

  --variant kd     : train student to match the teacher's top-K=64 next-token
                     distribution via KL.

Implementation note: the argmax variant is implemented as a one-hot
KL-distillation against `[(teacher_argmax_id, 1.0)]`, which is mathematically
identical to single-position CE on the teacher's argmax. This lets both
variants share the same trainer (`src/train_kd.py::kd_finetune_on_probe`).

Usage:
  python scripts/selfdist_no_filter.py --variant argmax --n-paras 1
  python scripts/selfdist_no_filter.py --variant kd     --n-paras 5
  python scripts/selfdist_no_filter.py --only-step A --n-paras 1     # cache only
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import eval as eval_mod  # noqa: E402
import utils as utils_mod  # noqa: E402
import train_kd  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

FACTS_PATH = REPO_ROOT / "data" / "facts.json"
ROUND1_FT = str(REPO_ROOT / "checkpoints" / "round1_ft")
SEPARATOR = "\n"
TOP_K = 64

LOG = utils_mod.get_logger("selfdist")


def teacher_cache_path(n_paras: int) -> Path:
    return REPO_ROOT / "data" / f"selfdist_teacher_n{n_paras}_ft.json"


def results_path(variant: str, n_paras: int) -> Path:
    return REPO_ROOT / "results" / f"selfdist_{variant}_n{n_paras}_ft.jsonl"


def load_facts() -> list[dict]:
    return json.loads(FACTS_PATH.read_text())["facts"]


def load_ft_model():
    tok = AutoTokenizer.from_pretrained(ROUND1_FT)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    m = AutoModelForCausalLM.from_pretrained(ROUND1_FT, dtype=torch.bfloat16, device_map="cuda")
    m.eval()
    return m, tok


def build_teacher_prompt(fact: dict, n_paras: int) -> str:
    return SEPARATOR.join(fact["round2_paraphrases"][:n_paras]) + SEPARATOR + fact["probe_completion"]


@torch.no_grad()
def step_a(n_paras: int) -> dict:
    cache = teacher_cache_path(n_paras)
    if cache.exists():
        LOG.info("teacher cache exists for n=%d, skipping Step A", n_paras)
        return json.loads(cache.read_text())
    LOG.info("Step A — caching teacher (n_paras=%d, top_K=%d)", n_paras, TOP_K)
    facts = load_facts()
    model, tok = load_ft_model()
    items: list[dict] = []
    for i, fact in enumerate(facts):
        prompt = build_teacher_prompt(fact, n_paras)
        inp = tok(prompt, return_tensors="pt").to(model.device)
        logits = model(**inp).logits[0, -1]
        probs = torch.softmax(logits.float(), dim=-1)
        top_vals, top_idx = torch.topk(probs, k=TOP_K)
        argmax_id = int(top_idx[0].item())
        target_first = tok.encode(" " + fact["round2_object"], add_special_tokens=False)[0]
        items.append({
            "fact_id": fact["id"],
            "round2_object": fact["round2_object"],
            "target_first_token_id": int(target_first),
            "argmax_token_id": argmax_id,
            "argmax_decoded": tok.decode([argmax_id]),
            "argmax_equals_round2": argmax_id == int(target_first),
            "topk_token_ids": [int(t) for t in top_idx.tolist()],
            "topk_probs": [float(p) for p in top_vals.tolist()],
        })
        if (i + 1) % 50 == 0 or (i + 1) == len(facts):
            r = float(np.mean([x["argmax_equals_round2"] for x in items]))
            m = float(np.mean([sum(x["topk_probs"]) for x in items]))
            LOG.info("teacher cache n=%d: %d/%d (argmax=r2 rate=%.3f, top-K mass=%.3f)",
                     n_paras, i + 1, len(facts), r, m)
    del model
    torch.cuda.empty_cache()
    payload = {
        "config": {"n_paras": n_paras, "separator": SEPARATOR, "top_k": TOP_K, "round1_ckpt": ROUND1_FT},
        "stats": {
            "n_facts": len(items),
            "argmax_round2_rate": float(np.mean([x["argmax_equals_round2"] for x in items])),
            "mean_topk_mass": float(np.mean([sum(x["topk_probs"]) for x in items])),
        },
        "items": items,
    }
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(payload, indent=2))
    LOG.info("wrote %s", cache)
    return payload


def step_b(payload: dict, variant: str, n_paras: int, max_facts: int | None) -> None:
    LOG.info("Step B — training (variant=%s, n_paras=%d)", variant, n_paras)
    facts_by_id = {f["id"]: f for f in load_facts()}
    items = payload["items"]
    if max_facts is not None:
        items = items[:max_facts]

    out_path = results_path(variant, n_paras)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()

    model, tok = load_ft_model()
    cpu_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
    state_bytes = sum(v.numel() * v.element_size() for v in cpu_state.values())
    LOG.info("CPU snapshot: %.2f GB", state_bytes / 1e9)

    t_start = time.time()
    for k, item in enumerate(items):
        fact = facts_by_id[item["fact_id"]]
        with torch.no_grad():
            for k_, v in cpu_state.items():
                model.state_dict()[k_].copy_(v.to(model.device, non_blocking=True))
        for p in model.parameters():
            p.requires_grad = True
        torch.cuda.synchronize()

        if variant == "argmax":
            teacher_top_k = [(item["argmax_token_id"], 1.0)]
        elif variant == "kd":
            teacher_top_k = list(zip(item["topk_token_ids"], item["topk_probs"]))
        else:
            raise ValueError(f"Unknown variant: {variant}")

        def eval_fn(_fact=fact):
            return eval_mod.score(model, tok, _fact, context=None)

        history = train_kd.kd_finetune_on_probe(
            model=model,
            tokenizer=tok,
            probe=fact["probe_completion"],
            teacher_top_k=teacher_top_k,
            eval_fn=eval_fn,
            max_steps=100,
            eval_every=5,
            lr=2e-5,
            c4_mix_ratio=0.5,
        )

        for row in history:
            rec = {
                "fact_id": fact["id"],
                "step": int(row["step"]),
                "p_round1": float(row["p_round1"]),
                "p_round2": float(row["p_round2"]),
                "logit_round1": float(row.get("logit_round1", float("nan"))),
                "logit_round2": float(row.get("logit_round2", float("nan"))),
                "argmax_token_id": item["argmax_token_id"],
                "argmax_equals_round2": item["argmax_equals_round2"],
            }
            with open(out_path, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
                fh.flush()

        if (k + 1) % 5 == 0 or (k + 1) == len(items):
            elapsed = time.time() - t_start
            avg = elapsed / (k + 1)
            remain = avg * (len(items) - k - 1)
            LOG.info("[%d/%d] %s argmax=%r argmax==r2=%s avg=%.1fs remain~%.1fmin",
                     k + 1, len(items), fact["id"], item["argmax_decoded"],
                     item["argmax_equals_round2"], avg, remain / 60)

    LOG.info("Step B done — wrote %s", out_path)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=["argmax", "kd"], default=None)
    p.add_argument("--n-paras", type=int, required=True)
    p.add_argument("--max-facts", type=int, default=None)
    p.add_argument("--only-step", choices=["A", "B"], default=None)
    args = p.parse_args()

    payload = step_a(args.n_paras)
    if args.only_step == "A":
        return
    if args.variant is None:
        raise SystemExit("--variant is required unless --only-step A")
    step_b(payload, args.variant, args.n_paras, args.max_facts)


if __name__ == "__main__":
    main()
