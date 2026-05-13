# Experiment 1 — Per-fact SFT shift summary

## Headline numbers
- n_facts: **200**
- step grid: 0..100 step=5 (21 eval points)
- median t_flip: **5.0** (IQR [5.0, 5.0])
- never-flipped: **0** facts (0.0%)
- fraction with sigmoid R^2 >= 0.7: **100.0%**
- median sigmoid k = 2.04 (IQR [1.74, 2.33])
- median sigmoid t0 = 1.67 (IQR [1.31, 2.23])

## C4-mix sanity check
We ran the per-fact SFT on the first 10 facts twice — once with `c4_mix_ratio=0.0` and once with `c4_mix_ratio=0.5` — and probed a deterministically chosen holdout fact before/after each run. Both settings drove the target p_round2 to ~1.0 (mix=0 mean target p_round2=1.0000; mix=0.5 mean target p_round2=0.9999). Median holdout leak was essentially zero in both conditions (mix=0 median leak=-0.0043, mix=0.5 median leak=-0.0015). The dominant source of nonzero mean leak in either condition was a single fact whose randomly chosen holdout shared the same `round2_object` (an artifact of the small object vocab, not interference). Given comparable target accuracy and slightly tighter median leak with mix=0.5, we adopted `c4_mix_ratio=0.5` for the full sweep as a conservative default.

## Biggest qualitative finding
Almost every Round-2 contradiction is learned within a handful of SFT steps: the median t_flip is **5.0** (IQR [5.0, 5.0]). The shift behaves as a sharp sigmoid (median k=2.04, median t0=1.67) — the model rapidly switches its single most-probable continuation rather than smoothly trading mass between round-1 and round-2 objects.

## Run metadata
- Wall time: 37.3 min (2236s)
- Peak GPU memory: 3.90 GB
- Run config: c4_mix_ratio=0.5, max_steps=100, eval_every=5, lr=0.0001, micro_batch_size=4, seq_len=128

## Files
- results/exp1.jsonl
- figures/exp1_curves.png
- figures/exp1_per_fact.png
- figures/exp1_tflip_dist.png
- figures/exp1_sigmoid_fit.png
