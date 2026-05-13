# Exp depth: probe-transfer (depth-of-knowledge) test

After per-fact SFT teaches the model a new round-2 fact, do held-out probe wordings
also get the new answer, or has the model just memorized the training-probe surface form?

- 30-fact subset: `random.Random(42).sample(facts, 30)`.
- Per fact: reload Round 1 (LoRA / FT), run the regime's per-fact SFT
  (`finetune_on_paraphrases` / `finetune_on_paraphrases_ft`) on
  `round2_paraphrases` for 100 steps with the same hyperparams as Exp 1 / Exp 1 FT
  (LoRA lr=1e-4, FT lr=2e-5, micro_batch_size=4, seq_len=128, c4_mix_ratio=0.5).
- After step 100, score four probes via `eval.score(...)`:
  - `training`: original `fact["probe_completion"]`
  - `hop1`: `"Q: What is the {relation} of {subject}? A:"`
  - `hop2`: `"The {relation} that {subject} has is"`
  - `hop3`: `"When asked about {subject}'s {relation}, the answer is"`
- 30 facts x 4 probes = 120 rows per regime; 240 total.

Run wall-clock: LoRA ~3.7 min, FT ~3.2 min on the RTX 5090.

## Mean p_round2 by probe

| regime | training | hop1  | hop2  | hop3  |
|--------|----------|-------|-------|-------|
| LoRA   | 1.000    | 0.718 | 1.000 | 0.751 |
| FT     | 0.999    | 0.933 | 0.999 | 0.996 |

## Drop in p_round2 (training -> held-out)

| regime | -> hop1 | -> hop2 | -> hop3 |
|--------|---------|---------|---------|
| LoRA   | -0.282  | +0.000  | -0.249  |
| FT     | -0.066  | +0.000  | -0.003  |

## Confidence on held-out probes (n=30 per cell)

| regime | probe | >0.5  | >0.9  | min   |
|--------|-------|-------|-------|-------|
| LoRA   | hop1  | 22/30 | 16/30 | 0.013 |
| LoRA   | hop2  | 30/30 | 30/30 | 0.999 |
| LoRA   | hop3  | 23/30 | 18/30 | 0.006 |
| FT     | hop1  | 29/30 | 26/30 | 0.334 |
| FT     | hop2  | 30/30 | 30/30 | 0.994 |
| FT     | hop3  | 30/30 | 30/30 | 0.975 |

`p_round1` stays near 0 across the board (mean <= 0.001 every cell), so the
regimes are not just sliding the answer back to round-1 -- on the failing
LoRA probes (hop1 / hop3) the mass goes to *other* tokens, not round-1.

## Findings

- **Both regimes nail the training probe** (mean p_r2 ~1.000). hop2 ("The
  {relation} that {subject} has is") is also fully transferred for both
  regimes: it shares the syntactic frame "The {relation} ... {subject} ... is"
  with the training paraphrases, so the round-2 answer drops in trivially.
- **LoRA shows real surface-form sensitivity** on hop1 (Q/A frame, mean 0.718,
  only 16/30 above 0.9, min 0.013) and hop3 ("When asked about ..." frame,
  mean 0.751, 18/30 above 0.9, min 0.006). For ~14/30 facts under LoRA the new
  belief does *not* reliably survive a wording change to a Q/A or
  meta-question frame.
- **Full-parameter FT transfers far better.** hop3 is essentially perfect
  (mean 0.996, all 30 above 0.9). hop1 is the only weakness (mean 0.933, 26/30
  above 0.9, min 0.334) and even there the failures are mild compared to LoRA.
- **Direct comparison: FT > LoRA on probe transfer.** On hop1 the FT mean is
  0.215 higher than LoRA; on hop3 it is 0.245 higher. This is consistent with
  the picture that LoRA, restricted to a low-rank update, latches onto
  surface features of the training probe more strongly, whereas full-parameter
  SFT distributes the belief update more broadly and survives wording shifts.
- **Read of the depth metric:** under LoRA the new belief is partially
  superficial -- it lives at the training-probe wording but is shaky on Q/A and
  meta-question frames. Under full-parameter FT the new belief is much closer
  to "actually believed" across the four probe wordings tested.

No deviations from spec.
