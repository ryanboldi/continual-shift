# Characterizing Belief Shift in a Toy Language Model

**Ryan Bahlous-Boldi · Itamar Pres · Han Guo**

Code accompanying the paper *Characterizing Belief Shift in a Toy Language
Model*. We fine-tune `Qwen3-0.6B-Base` to "believe" 200 synthetic
("jabberwocky") facts in Round 1, then probe how a contradicting Round 2 fact
moves into the model under three update mechanisms — direct SFT, in-context
paraphrases, and self-distillation (argmax + full-distribution KD) — in two
regimes (LoRA, full-parameter).

## Repo layout

```
continual-shift/
├── data/
│   ├── facts.json                # 200 facts, 8 relations × 30 subjects (FROZEN)
│   ├── generate.py               # regenerates facts.json
│   ├── tokenizer_check.py        # asserts every pseudo-word is ≤2 BPE tokens
│   └── teacher_data*.json        # cached teacher outputs for exp3/exp4
├── src/
│   ├── model.py                  # base-model + LoRA loaders
│   ├── eval.py                   # score(model, tokenizer, fact, context=None)  (FROZEN)
│   ├── train.py                  # Round 1 LoRA training
│   ├── train_ft.py               # Round 1 full-parameter training
│   ├── train_kd.py               # per-fact KD trainer (argmax + top-K KL)
│   └── utils.py
├── scripts/
│   ├── train_round1.py           # Round 1 (LoRA)
│   ├── train_round1_ft.py        # Round 1 (full-parameter)
│   ├── exp1_sft.py / exp1_sft_ft.py            # SFT update
│   ├── exp2_icl.py / exp2_icl_ft.py            # in-context update
│   ├── exp3_distillation.py / *_ft.py          # argmax self-distillation
│   ├── exp4_distillation_kd.py / *_ft.py       # logit-KD self-distillation
│   ├── exp_dense.py                            # dense-eval pilot (eval_every=1)
│   ├── exp_depth.py                            # depth-of-update probe
│   └── selfdist_no_filter.py                   # self-distillation w/o teacher gating
├── checkpoints/
│   ├── round1/                   # LoRA adapter (weights gitignored)
│   └── round1_ft/                # full-parameter (weights gitignored)
├── configs/base.yaml             # all shared hyperparameters
├── results/                      # per-experiment JSONL + summary.md
├── notebooks/                    # plotting scripts (run as `python`, not Jupyter)
├── figures/                      # local PNGs
├── logs/                         # per-run training logs (gitignored)
└── tests/                        # smoke tests for eval.py / train.py
```

## Setup

Requires a CUDA GPU (developed on a single RTX 5090, 32 GB). bfloat16
throughout.

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -e .
# RTX 50-series needs CUDA 12.8 wheels:
uv pip install torch --index-url https://download.pytorch.org/whl/cu128
```

Smoke-test the evaluator:

```bash
python tests/test_eval.py    # prints EVAL TEST PASS
```

## Reproducing the paper end-to-end

```bash
# 0. Regenerate and verify the dataset
python data/generate.py
python data/tokenizer_check.py

# 1. Round 1 — establish belief in `round1_object` for every fact
python scripts/train_round1.py                       # LoRA (≈ 5 min, lr 1e-4)
python scripts/train_round1_ft.py --lr 1e-4 --max-epochs 3   # full-parameter

# 2. Experiments (each writes results/exp*.jsonl)
python scripts/exp1_sft.py                # E1: SFT, LoRA
python scripts/exp1_sft_ft.py             # E1: SFT, full-parameter
python scripts/exp2_icl.py                # E2: ICL, LoRA  (sweeps N=1..50)
python scripts/exp2_icl_ft.py             # E2: ICL, full-parameter
python scripts/exp3_distillation.py       # E3: argmax distill, LoRA
python scripts/exp3_distillation_ft.py    # E3: argmax distill, full-parameter
python scripts/exp4_distillation_kd.py    # E4: logit-KD,        LoRA
python scripts/exp4_distillation_kd_ft.py # E4: logit-KD,        full-parameter

# 3. Depth-of-knowledge probe (30-fact subset, 4 probes/fact)
python scripts/exp_depth.py --regime lora
python scripts/exp_depth.py --regime ft

# 4. Regenerate every paper figure from the JSONLs
python notebooks/joint_paper_plots.py     # LoRA composite
python notebooks/joint_paper_plots_ft.py  # FT composite
python notebooks/unified_plots.py         # shared-axis cross-method panels
python notebooks/per_relation_curves.py   # 2×3 grid of relation-coloured curves
python notebooks/depth_violin.py          # depth-of-update violin
python notebooks/exp2_paper_plot.py       # ICL panel
```

## Frozen interfaces — do not modify

- **`data/facts.json`** — 200 facts, 8 relations × 30 subjects. Every
  pseudo-word, prefixed with a leading space, tokenizes to ≤ 2 BPE tokens
  under the Qwen3 tokenizer.
- **`src/eval.py::score(model, tokenizer, fact, context=None)`** — single
  forward pass under `torch.no_grad`, returns
  `{p_round1, p_round2, logit_round1, logit_round2, top5}`. Every
  experiment uses this function unchanged so results stay comparable.
  See the function docstring for the exact prompt construction.


## License

Course project — no license.
