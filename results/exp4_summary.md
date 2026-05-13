# Experiment 4 — Logit Self-Distillation (Soft-Label KD) Summary

## Teacher distribution cache (Step A)
- n_teacher_paraphrases: **5**
- separator: `'\n'`
- top-K: **64**
- argmax-equals-round2 rate: **1.000** (200/200)
- mean top-K mass: 0.990

## KD training (Step B)
- facts trained: **200** (no teacher_passed filter)
- median t_flip Exp 4: **5.0**  (Exp 1: 5.0, Exp 3: 5.0)
- median t_flip Exp 4 on teacher-failed subset: **nan** (n=0)
- median t_flip Exp 4 on teacher-passed subset: **5.0** (n=200)

| step | Exp 1 | Exp 3 | Exp 4 |
|---:|---:|---:|---:|
| 0 | 0.0323 | 0.0323 | 0.0323 |
| 5 | 0.9984 | 0.9904 | 0.9993 |
| 10 | 0.9998 | 0.9988 | 0.9985 |
| 25 | 0.9999 | 0.9995 | 0.9946 |
| 50 | 0.9999 | 0.9996 | 0.9932 |
| 100 | 1.0000 | 0.9997 | 0.9936 |

## Wall time / GPU
- wall time: 3143.6 s (52.39 min)
- peak GPU memory: 2.60 GB
