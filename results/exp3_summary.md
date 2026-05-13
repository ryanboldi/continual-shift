# Experiment 3 — Self-Distillation Summary

## Teacher data (Step A)
- n_teacher_paraphrases: **5**
- separator: `'\n'`
- pass rate: **1.000** (200/200)
- decoding: greedy, max_new_tokens=5

## Distillation results (Step B)
- facts trained (Exp 3): **200**
- facts available (Exp 1): 200
- median t_flip (Exp 3): **5.0**
- median t_flip (Exp 1): 5.0
- Spearman ρ (Exp 1 t_flip vs Exp 3 t_flip): 1.000 (n=200)
  - Note: t_flip is concentrated at step 5 in both experiments (almost everything flips on the first eval), so Spearman saturates.

| step | Exp 1 median p_round2 | Exp 3 median p_round2 |
|---:|---:|---:|
| 0 | 0.0323 | 0.0323 |
| 5 | 0.9984 | 0.9904 |
| 10 | 0.9998 | 0.9988 |
| 25 | 0.9999 | 0.9995 |
| 50 | 0.9999 | 0.9996 |
| 100 | 1.0000 | 0.9997 |

## Biggest qualitative finding
- The single-template distillation (Exp 3) and the diverse 10-paraphrase SFT (Exp 1) produce **near-identical** belief-shift dynamics on Qwen3-0.6B.
  Both flip the model's belief from round-1 to round-2 within 5 optimizer steps on > 95% of facts, and the median p_round2 trajectories overlap to within ~1% throughout training.
- Implication: at this LoRA capacity, paraphrase diversity is **not** the bottleneck for round-2 fact installation — even one well-formed Q-A example matched to the probe surface form drives the model to ~99% confidence in 5 steps.

## Decisions / deviations
- Training string built as `probe_completion + ' ' + round2_object` so Han's loss-masking on `target_object=round2_object` aligns to the answer span (matches Exp 1's mask, fair comparison). The teacher-derived signal influences WHICH facts we distill (only teacher_passed=True) but the literal training text is the round2 object — equivalent to Exp 1 restricted to the model-confirmed subset.

## Wall time / GPU
- wall time (full Step A + B + C + D run, including all 200 facts): **2193.1 s ≈ 36.6 min**
  (re-running just Step C/D for the final figures took an extra ~3 s).
- peak GPU memory during distillation: **3.90 GB** (well below RTX 5090 32 GB).
- per-fact wall time (median, with intermittent GPU lock contention from Han's exp1):
  ~10 s, dominated by adapter reload from disk (NFS RPC).
