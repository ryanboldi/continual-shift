# Experiment 3 FT (Full-Parameter Distillation) Summary

## Teacher data (Step A, FT)
- n_teacher_paraphrases: **5**
- separator: `'\n'`
- pass rate: **0.820** (164/200)
- decoding: greedy, max_new_tokens=5

## Distillation results (Step B, FT)
- facts trained (Exp 3 FT): **164**
- facts available (Exp 1 FT): 166
- median t_flip (Exp 3 FT): **5.0**
- median t_flip (Exp 1 FT): 5.0
- Spearman ρ (Exp 1 FT t_flip vs Exp 3 FT t_flip): 0.980 (n=134)

| step | Exp 1 FT median p_round2 | Exp 3 FT median p_round2 |
|---:|---:|---:|
| 0 | 0.0199 | 0.0255 |
| 5 | 0.9097 | 0.9492 |
| 10 | 0.9859 | 0.9887 |
| 25 | 0.9974 | 0.9967 |
| 50 | 0.9987 | 0.9980 |
| 100 | 0.9994 | 0.9988 |

## Wall time / GPU
- wall time: 1948.8 s (32.48 min)
- peak GPU memory: 6.96 GB
