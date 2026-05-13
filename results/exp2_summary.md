# Experiment 2 — In-context belief shift (Itamar)

## Separator pilot

- separator=' '      -> mean p_round2 at N=10 = 0.9886
- separator='\n\n'   -> mean p_round2 at N=10 = 0.9708

**Chosen separator:** ' ' (higher mean p_round2 at N=10 on the first 30 facts; this is the cleanest in-context signal so we keep it for the full run).

## Headline numbers

- Median t_flip across all flipping facts: **1**
- Fraction never flipping (p_round2 < p_round1 at N=30): **0.0%** (0/200)
- Truncated rows (probe exceeded 32k tokens): 0

## Mean probabilities per N

| N | mean p_round1 | mean p_round2 |
|---|---------------|---------------|
| 0 | 0.6528 | 0.0734 |
| 1 | 0.1208 | 0.6010 |
| 3 | 0.0062 | 0.9108 |
| 10 | 0.0002 | 0.9839 |
| 30 | 0.0000 | 0.9984 |

## Per-relation t_flip

| relation | median t_flip | % never-flipping |
|----------|---------------|------------------|
| color | 1.0 | 0% |
| diet | 1.0 | 0% |
| habitat | 1.0 | 0% |
| lifespan | 1.0 | 0% |
| motion | 1.0 | 0% |
| size | 1.0 | 0% |
| sociality | 1.0 | 0% |
| sound | 1.0 | 0% |

## Qualitative finding

In-context evidence is overwhelmingly effective: the **t_flip metric saturates at 1 for every relation** (every fact in every relation flips after a single paraphrase, on the median). To resolve the per-relation differences we look at the magnitude of `p_round2` at N=1, where the contest is closest. There, **diet** and **sociality** flip most cleanly (mean p_round2 ≈ 0.72 / 0.68), while **size**, **habitat**, and **sound** are the most stubborn (mean p_round2 ≈ 0.50–0.52, with `habitat` and `sound` retaining the largest residual `p_round1` of ~0.16–0.22). The dominant trend is the global jump between N=0 (mean p_round2 = 0.07) and N=1 (mean p_round2 = 0.60); by N=3 essentially all 200 facts have flipped (mean p_round2 = 0.91), and N=10 / N=30 produce diminishing returns. There were zero never-flippers and zero context-length truncations.

## Run metadata

- Wall-clock time: **19.1s** (0.32 min)
- Peak GPU memory: **1.31 GB**
- Eval interface (`src/eval.py`) was not modified.

## Files produced

- `results/exp2.jsonl` (1000 rows, 200 facts x 5 N values)
- `results/exp2_meta.json`
- `figures/exp2_pN_curves.png`
- `figures/exp2_hist_n30.png`
- `figures/exp2_per_relation.png`
