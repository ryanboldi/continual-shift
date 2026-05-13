# Experiment 4 FT — Logit Self-Distillation (Soft-Label KD) Summary

## Teacher distribution cache (Step A, FT)
- n_teacher_paraphrases: **5**
- separator: `'\n'`
- top-K: **64**
- argmax-equals-round2 rate: **0.820**
- mean top-K mass: 0.988

## KD training (Step B, FT)
- facts trained: **200** (no teacher_passed filter)
- median t_flip Exp 4 FT: **5.0**  (Exp 1 FT: 5.0, Exp 3 FT: 5.0)
- median t_flip Exp 4 FT on teacher-failed subset: **5.0** (n=36)
- median t_flip Exp 4 FT on teacher-passed subset: **5.0** (n=164)

| step | Exp 1 FT | Exp 3 FT | Exp 4 FT |
|---:|---:|---:|---:|
| 0 | 0.0164 | 0.0255 | 0.0164 |
| 5 | 0.9085 | 0.9492 | 0.9697 |
| 10 | 0.9853 | 0.9887 | 0.8907 |
| 25 | 0.9974 | 0.9967 | 0.9111 |
| 50 | 0.9987 | 0.9980 | 0.9003 |
| 100 | 0.9994 | 0.9988 | 0.9007 |

## Wall time / GPU
- wall time: 2596.1 s (43.27 min)
- peak GPU memory: 6.07 GB
