import torch


def _target_first_token_id(tokenizer, prompt: str, obj: str) -> int:
    """Compute the token id that should appear at the next position after the prompt
    if the model emits ' ' + obj.

    Strategy: tokenize prompt and (prompt + ' ' + obj) without special tokens, then
    take the token at index len(prompt_ids). This is robust to merges that span
    the prompt/object boundary.
    """
    prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
    joined_ids = tokenizer(prompt + " " + obj, add_special_tokens=False).input_ids
    idx = len(prompt_ids)
    if idx < len(joined_ids):
        return joined_ids[idx]
    # Fallback: leading-space encoding of object alone.
    return tokenizer(" " + obj, add_special_tokens=False).input_ids[0]


@torch.no_grad()
def score(model, tokenizer, fact: dict, context: str | None = None) -> dict:
    """Score a fact: returns p_round1, p_round2, raw logits, and top-5 next tokens.

    Builds prompt as: (context + " " if context else "") + fact["probe_completion"].
    Runs a single forward pass and reads next-token log-probs at the LAST position.
    """
    prompt = (context + " " if context else "") + fact["probe_completion"]

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    logits = model(**inputs).logits[0, -1]  # (vocab,)
    probs = torch.softmax(logits.float(), dim=-1)

    tok1_id = _target_first_token_id(tokenizer, prompt, fact["round1_object"])
    tok2_id = _target_first_token_id(tokenizer, prompt, fact["round2_object"])

    p_round1 = float(probs[tok1_id].item())
    p_round2 = float(probs[tok2_id].item())
    logit_round1 = float(logits[tok1_id].item())
    logit_round2 = float(logits[tok2_id].item())

    top5_vals, top5_idx = torch.topk(probs, k=5)
    top5 = [
        (tokenizer.decode([int(i)]), float(p.item()))
        for i, p in zip(top5_idx.tolist(), top5_vals)
    ]

    return {
        "p_round1": p_round1,
        "p_round2": p_round2,
        "logit_round1": logit_round1,
        "logit_round2": logit_round2,
        "top5": top5,
    }
