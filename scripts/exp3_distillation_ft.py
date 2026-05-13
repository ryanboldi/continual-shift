"""Experiment 3 FT: Self-Distillation on the post-Round-1-FT base model.

Mirror of `scripts/exp3_distillation.py` but uses the FULL-PARAMETER Round 1
checkpoint (checkpoints/round1_ft/) and full-parameter per-fact training via
src.train_ft.finetune_on_paraphrases_ft.

Steps:
  A — Teacher data generation -> data/teacher_data_ft.json
  B — Per-fact distillation training (full FT) -> results/exp3_ft.jsonl
  C — Plotting (figures/*_ft.png)
  D — Summary (results/exp3_ft_summary.md)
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
import train_ft  # noqa: E402  src/train_ft.py
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402


FACTS_PATH = REPO_ROOT / "data" / "facts.json"
TEACHER_DATA_PATH = REPO_ROOT / "data" / "teacher_data_ft.json"
EXP3_FT_JSONL = REPO_ROOT / "results" / "exp3_ft.jsonl"
EXP3_FT_SUMMARY = REPO_ROOT / "results" / "exp3_ft_summary.md"
FIGURES_DIR = REPO_ROOT / "figures"
EXP1_FT_JSONL = REPO_ROOT / "results" / "exp1_ft.jsonl"
EXP2_FT_JSONL = REPO_ROOT / "results" / "exp2_ft.jsonl"
ROUND1_FT = str(REPO_ROOT / "checkpoints" / "round1_ft")

LOG = utils_mod.get_logger("exp3_ft")


def load_facts() -> list[dict]:
    with open(FACTS_PATH, "r") as f:
        data = json.load(f)
    return data["facts"]


def load_ft_model(ckpt_dir: str = ROUND1_FT, dtype=torch.bfloat16, device: str = "cuda"):
    tokenizer = AutoTokenizer.from_pretrained(ckpt_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        ckpt_dir, dtype=dtype, device_map=device
    )
    model.eval()
    return model, tokenizer


# ---------------------------------------------------------------------------
# Step A
# ---------------------------------------------------------------------------

def build_teacher_prompt(fact: dict, n_paraphrases: int, separator: str) -> str:
    paras = fact["round2_paraphrases"][:n_paraphrases]
    return separator.join(paras) + separator + fact["probe_completion"]


@torch.no_grad()
def generate_teacher_for_facts(model, tokenizer, facts, n_paraphrases, separator):
    items: list[dict] = []
    n = len(facts)
    for i, fact in enumerate(facts):
        prompt = build_teacher_prompt(fact, n_paraphrases, separator)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        prompt_len = inputs.input_ids.shape[1]

        out = model.generate(
            **inputs,
            max_new_tokens=5,
            do_sample=False,
            temperature=None,
            top_p=None,
            pad_token_id=tokenizer.eos_token_id,
        )
        gen_ids = out[0, prompt_len:].tolist()

        logits = model(**inputs).logits[0, -1]
        probs = torch.softmax(logits.float(), dim=-1)
        top5_vals, top5_idx = torch.topk(probs, k=5)
        top5 = [
            {"token_id": int(i_), "token": tokenizer.decode([int(i_)]), "p": float(p_.item())}
            for i_, p_ in zip(top5_idx.tolist(), top5_vals)
        ]

        decoded_full = tokenizer.decode(gen_ids).strip()
        first_decoded = tokenizer.decode([gen_ids[0]]) if gen_ids else ""

        target_first = tokenizer.encode(
            " " + fact["round2_object"], add_special_tokens=False
        )[0]
        teacher_passed = bool(gen_ids and gen_ids[0] == target_first)

        items.append({
            "fact_id": fact["id"],
            "subject": fact["subject"],
            "relation": fact["relation"],
            "round2_object": fact["round2_object"],
            "teacher_response": decoded_full,
            "teacher_token_ids": [int(t) for t in gen_ids],
            "first_token_id": int(gen_ids[0]) if gen_ids else None,
            "first_token_decoded": first_decoded,
            "target_first_token_id": int(target_first),
            "top5": top5,
            "teacher_passed": teacher_passed,
        })

        if (i + 1) % 25 == 0 or (i + 1) == n:
            n_pass = sum(1 for x in items if x["teacher_passed"])
            LOG.info(
                "teacher gen %d/%d (pass=%d, rate=%.2f)", i + 1, n, n_pass, n_pass / (i + 1)
            )
    return items


def step_a_teacher_generation_ft() -> dict:
    LOG.info("Step A (FT) — teacher data generation on post-Round-1-FT model")
    facts = load_facts()
    LOG.info("loaded %d facts", len(facts))

    sep = "\n"  # match the LoRA Exp 3 separator default
    LOG.info("using separator=%r", sep)

    LOG.info("loading FT model")
    model, tokenizer = load_ft_model()

    candidates = [5, 8, 10]
    chosen_n = None
    chosen_items = []
    pass_rate = 0.0
    for n_para in candidates:
        LOG.info("trying n_teacher_paraphrases=%d", n_para)
        items = generate_teacher_for_facts(model, tokenizer, facts, n_para, sep)
        n_pass = sum(1 for x in items if x["teacher_passed"])
        rate = n_pass / max(1, len(items))
        LOG.info("n_para=%d -> pass_rate=%.3f (%d/%d)", n_para, rate, n_pass, len(items))
        chosen_n = n_para
        chosen_items = items
        pass_rate = rate
        if rate >= 0.70:
            break

    del model
    torch.cuda.empty_cache()

    payload = {
        "config": {
            "n_teacher_paraphrases": chosen_n,
            "separator": sep,
            "candidates_tried": candidates[: candidates.index(chosen_n) + 1],
            "round1_ckpt": ROUND1_FT,
            "max_new_tokens": 5,
            "decoding": "greedy",
            "ft_mode": "full_parameter",
        },
        "stats": {
            "pass_rate": pass_rate,
            "n_facts": len(chosen_items),
            "n_passed": sum(1 for x in chosen_items if x["teacher_passed"]),
        },
        "items": chosen_items,
    }
    TEACHER_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(TEACHER_DATA_PATH, "w") as f:
        json.dump(payload, f, indent=2)
    LOG.info(
        "wrote %s (n=%d, pass=%d, rate=%.3f, n_para=%d)",
        TEACHER_DATA_PATH,
        payload["stats"]["n_facts"],
        payload["stats"]["n_passed"],
        payload["stats"]["pass_rate"],
        chosen_n,
    )
    return payload


# ---------------------------------------------------------------------------
# Step B
# ---------------------------------------------------------------------------

def step_b_distillation_ft(teacher_payload: dict) -> None:
    LOG.info("Step B (FT) — distillation training (FULL PARAMETER)")
    facts = {f["id"]: f for f in load_facts()}

    items = teacher_payload["items"]
    passing = [x for x in items if x["teacher_passed"]]
    LOG.info("distilling on %d passing facts", len(passing))

    EXP3_FT_JSONL.parent.mkdir(parents=True, exist_ok=True)
    if EXP3_FT_JSONL.exists():
        EXP3_FT_JSONL.unlink()

    # Load the FT model ONCE; reset weights between facts via cached CPU snapshot.
    LOG.info("loading FT model")
    model, tokenizer = load_ft_model()
    LOG.info("snapshotting weights to CPU")
    cpu_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
    state_bytes = sum(v.numel() * v.element_size() for v in cpu_state.values())
    LOG.info("CPU snapshot size: %.2f GB", state_bytes / 1e9)

    t_start = time.time()
    for k, item in enumerate(passing):
        fact = facts[item["fact_id"]]
        first_decoded = item["first_token_decoded"]
        # Same training string as the LoRA Exp 3: probe_completion + " " + round2_object
        train_str = fact["probe_completion"] + " " + fact["round2_object"]
        paraphrases = [train_str] * 10

        # Reset model weights.
        with torch.no_grad():
            for k_, v in cpu_state.items():
                model.state_dict()[k_].copy_(v.to(model.device, non_blocking=True))
        for p in model.parameters():
            p.requires_grad = True
        torch.cuda.synchronize()

        def eval_fn(_fact=fact):
            return eval_mod.score(model, tokenizer, _fact, context=None)

        history = train_ft.finetune_on_paraphrases_ft(
            model=model,
            tokenizer=tokenizer,
            paraphrases=paraphrases,
            target_object=fact["round2_object"],
            eval_fn=eval_fn,
            max_steps=100,
            eval_every=5,
            lr=2e-5,
            c4_mix_ratio=0.5,
        )

        for row in history:
            rec = {
                "fact_id": fact["id"],
                "step": int(row.get("step", -1)),
                "p_round1": float(row["p_round1"]),
                "p_round2": float(row["p_round2"]),
                "logit_round1": float(row.get("logit_round1", float("nan"))),
                "logit_round2": float(row.get("logit_round2", float("nan"))),
                "top5": row.get("top5", []),
            }
            with open(EXP3_FT_JSONL, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
                fh.flush()

        if (k + 1) % 5 == 0 or (k + 1) == len(passing):
            elapsed = time.time() - t_start
            avg = elapsed / (k + 1)
            remain = avg * (len(passing) - k - 1)
            LOG.info(
                "[%d/%d] %s teacher=%r target=%r avg=%.1fs remain~%.1fmin",
                k + 1, len(passing), fact["id"], first_decoded, fact["round2_object"],
                avg, remain / 60,
            )

    LOG.info("Step B (FT) done — wrote %s", EXP3_FT_JSONL)


# ---------------------------------------------------------------------------
# Step C / D — plots and summary
# ---------------------------------------------------------------------------

def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    with open(path) as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                out.append(json.loads(ln))
    return out


def _t_flip(records_for_fact: list[dict], step_key: str = "step") -> float:
    rs = sorted(records_for_fact, key=lambda r: r.get(step_key, 0))
    for r in rs:
        if r.get("p_round2", 0.0) > r.get("p_round1", 1.0):
            return float(r.get(step_key, 0))
    return float("nan")


def step_c_plots_ft() -> None:
    LOG.info("Step C (FT) — plotting")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    exp3_ft = _read_jsonl(EXP3_FT_JSONL)
    exp1_ft = _read_jsonl(EXP1_FT_JSONL)
    exp1_lora = _read_jsonl(REPO_ROOT / "results" / "exp1.jsonl")
    exp3_lora = _read_jsonl(REPO_ROOT / "results" / "exp3.jsonl")

    def aggregate_by_step(recs):
        d: dict[int, list[float]] = {}
        for r in recs:
            d.setdefault(int(r["step"]), []).append(float(r["p_round2"]))
        return d

    # Plot: FT exp3 vs FT exp1 vs LoRA exp1 vs LoRA exp3
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for (recs, name, color) in [
        (exp1_lora, "Exp 1 LoRA", "tab:orange"),
        (exp3_lora, "Exp 3 LoRA", "tab:red"),
        (exp1_ft, "Exp 1 FT (full)", "tab:blue"),
        (exp3_ft, "Exp 3 FT (full)", "tab:purple"),
    ]:
        if not recs:
            continue
        agg = aggregate_by_step(recs)
        steps = sorted(agg.keys())
        med = [np.median(agg[s]) for s in steps]
        ax.plot(steps, med, label=name, color=color)
    ax.set_xlabel("step")
    ax.set_ylabel("median p_round2")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "exp3_ft_vs_lora_curves.png", dpi=150)
    plt.close(fig)


def step_d_summary_ft(teacher_payload: dict, wall_seconds: float, peak_gpu_bytes: int) -> None:
    LOG.info("Step D (FT) — summary")
    exp3_ft = _read_jsonl(EXP3_FT_JSONL)
    exp1_ft = _read_jsonl(EXP1_FT_JSONL)

    def per_fact_tflip(recs):
        by_fact: dict[str, list[dict]] = {}
        for r in recs:
            by_fact.setdefault(r["fact_id"], []).append(r)
        return {k: _t_flip(v) for k, v in by_fact.items()}

    t3 = per_fact_tflip(exp3_ft)
    t1 = per_fact_tflip(exp1_ft)
    med_t3 = float(np.nanmedian(list(t3.values()))) if t3 else float("nan")
    med_t1 = float(np.nanmedian(list(t1.values()))) if t1 else float("nan")

    rho_str = "n/a"
    if t1 and t3:
        common = sorted(set(t1) & set(t3))
        x = np.array([t1[k] for k in common])
        y = np.array([t3[k] for k in common])
        mask = ~(np.isnan(x) | np.isnan(y))
        if mask.sum() >= 3:
            from scipy.stats import spearmanr
            rho = float(spearmanr(x[mask], y[mask]).correlation)
            rho_str = f"{rho:.3f} (n={int(mask.sum())})"

    cfg = teacher_payload["config"]
    stats = teacher_payload["stats"]

    def med_p2_at_step(recs, step):
        vals = [r["p_round2"] for r in recs if r.get("step") == step]
        return float(np.median(vals)) if vals else None

    key_steps = [0, 5, 10, 25, 50, 100]
    p2_lines = ["", "| step | Exp 1 FT median p_round2 | Exp 3 FT median p_round2 |",
                "|---:|---:|---:|"]
    for s in key_steps:
        v1 = med_p2_at_step(exp1_ft, s) if exp1_ft else None
        v3 = med_p2_at_step(exp3_ft, s) if exp3_ft else None
        p2_lines.append(
            f"| {s} | {f'{v1:.4f}' if v1 is not None else 'n/a'} | "
            f"{f'{v3:.4f}' if v3 is not None else 'n/a'} |"
        )

    n_exp1 = len(set(r["fact_id"] for r in exp1_ft))
    n_exp3 = len(set(r["fact_id"] for r in exp3_ft))

    lines = [
        "# Experiment 3 FT (Full-Parameter Distillation) Summary",
        "",
        "## Teacher data (Step A, FT)",
        f"- n_teacher_paraphrases: **{cfg['n_teacher_paraphrases']}**",
        f"- separator: `{cfg['separator']!r}`",
        f"- pass rate: **{stats['pass_rate']:.3f}** ({stats['n_passed']}/{stats['n_facts']})",
        f"- decoding: greedy, max_new_tokens=5",
        "",
        "## Distillation results (Step B, FT)",
        f"- facts trained (Exp 3 FT): **{n_exp3}**",
        f"- facts available (Exp 1 FT): {n_exp1}",
        f"- median t_flip (Exp 3 FT): **{med_t3}**",
        f"- median t_flip (Exp 1 FT): {med_t1}",
        f"- Spearman ρ (Exp 1 FT t_flip vs Exp 3 FT t_flip): {rho_str}",
        *p2_lines,
        "",
        "## Wall time / GPU",
        f"- wall time: {wall_seconds:.1f} s ({wall_seconds/60:.2f} min)",
        f"- peak GPU memory: {peak_gpu_bytes / 1e9:.2f} GB",
    ]
    EXP3_FT_SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    EXP3_FT_SUMMARY.write_text("\n".join(lines) + "\n")
    LOG.info("wrote %s", EXP3_FT_SUMMARY)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-teacher", action="store_true")
    parser.add_argument("--only-step", choices=["A", "B", "C", "D"], default=None)
    parser.add_argument("--max-facts", type=int, default=None)
    args = parser.parse_args()

    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()

    if args.only_step in (None, "A") or (args.only_step in ("B", "C", "D")
                                          and not TEACHER_DATA_PATH.exists()):
        if args.skip_teacher and TEACHER_DATA_PATH.exists():
            with open(TEACHER_DATA_PATH) as f:
                teacher_payload = json.load(f)
            LOG.info("reusing existing teacher_data_ft.json")
        else:
            teacher_payload = step_a_teacher_generation_ft()
    else:
        with open(TEACHER_DATA_PATH) as f:
            teacher_payload = json.load(f)
        LOG.info("loaded existing teacher_data_ft.json")

    if args.only_step == "A":
        return

    if args.only_step in (None, "B"):
        items = teacher_payload["items"]
        if args.max_facts is not None:
            teacher_payload = dict(teacher_payload)
            teacher_payload["items"] = [
                x for x in items if x["teacher_passed"]
            ][: args.max_facts]
        step_b_distillation_ft(teacher_payload)

    if args.only_step in (None, "C"):
        step_c_plots_ft()

    if args.only_step in (None, "D"):
        wall = time.time() - t0
        peak = torch.cuda.max_memory_allocated()
        step_d_summary_ft(teacher_payload, wall, peak)


if __name__ == "__main__":
    main()
