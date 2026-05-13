import json
import random
from pathlib import Path

import yaml
from transformers import AutoTokenizer


REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = REPO_ROOT / "configs" / "base.yaml"
OUT_PATH = REPO_ROOT / "data" / "facts.json"

CONSONANTS = ["b", "d", "f", "g", "k", "l", "m", "n", "p", "r", "s", "t", "v", "z"]
VOWELS = ["a", "e", "i", "o", "u"]

PARAPHRASE_TEMPLATES = [
    "The {relation} of {subject} is {object}.",
    "{Subject}'s {relation} is {object}.",
    "{Subject} has a {relation} of {object}.",
    "It is known that {subject} has the {relation} {object}.",
    "Among its properties, {subject} carries the {relation} {object}.",
    "Researchers note that the {relation} of {subject} is {object}.",
    "When discussing {subject}, its {relation} is {object}.",
    "A defining trait of {subject} is its {relation}, which is {object}.",
    "Records show that {subject} has {object} as its {relation}.",
    "In every account, the {relation} of {subject} appears as {object}.",
]


def load_config():
    with open(CONFIG_PATH, "r") as f:
        return yaml.safe_load(f)


def gen_pseudo_word(rng: random.Random, min_len: int, max_len: int) -> str:
    target_len = rng.randint(min_len, max_len)
    word = []
    use_consonant = True
    while len(word) < target_len:
        if use_consonant:
            word.append(rng.choice(CONSONANTS))
        else:
            word.append(rng.choice(VOWELS))
        use_consonant = not use_consonant
        if len(word) >= 3 and len(word) < target_len and rng.random() < 0.25:
            if use_consonant:
                word.append(rng.choice(CONSONANTS))
                use_consonant = False
    return "".join(word)[:target_len]


def fits_token_budget(tokenizer, word: str, max_tokens: int) -> bool:
    ids = tokenizer.encode(" " + word, add_special_tokens=False)
    return len(ids) <= max_tokens


def build_pool(
    rng: random.Random,
    tokenizer,
    n_needed: int,
    min_len: int,
    max_len: int,
    max_tokens: int,
    forbidden: set,
) -> list:
    pool = []
    seen = set(forbidden)
    while len(pool) < n_needed:
        candidates = []
        for _ in range(max(60, n_needed * 4)):
            w = gen_pseudo_word(rng, min_len, max_len)
            if w in seen:
                continue
            candidates.append(w)
        for w in candidates:
            if w in seen:
                continue
            if fits_token_budget(tokenizer, w, max_tokens):
                pool.append(w)
                seen.add(w)
                if len(pool) >= n_needed:
                    break
    return pool[:n_needed]


def render_paraphrase(template: str, subject: str, relation: str, obj: str) -> str:
    return template.format(
        subject=subject,
        Subject=subject.capitalize(),
        relation=relation,
        object=obj,
    )


def main():
    cfg = load_config()
    dcfg = cfg["data"]
    seed = dcfg["seed"]
    rng = random.Random(seed)

    relations = list(dcfg["relations"])
    n_subjects = dcfg["num_subjects"]
    n_objs = dcfg["num_objects_per_relation"]
    min_len = dcfg["pseudo_word_min_len"]
    max_len = dcfg["pseudo_word_max_len"]
    max_tokens = dcfg["max_bpe_tokens"]
    n_facts = dcfg["num_facts"]
    n_paras = dcfg["num_paraphrases"]

    assert n_paras == len(PARAPHRASE_TEMPLATES)

    print(f"Loading tokenizer {cfg['model']['name']}...")
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["name"])

    print("Building subject pool...")
    forbidden = set()
    subjects = build_pool(rng, tokenizer, n_subjects, min_len, max_len, max_tokens, forbidden)
    forbidden.update(subjects)

    print("Building per-relation object pools...")
    objects_by_relation = {}
    for rel in relations:
        pool = build_pool(rng, tokenizer, n_objs, min_len, max_len, max_tokens, forbidden)
        objects_by_relation[rel] = pool
        forbidden.update(pool)

    print("Generating facts...")
    base_per_rel = n_facts // len(relations)
    remainder = n_facts - base_per_rel * len(relations)
    rel_counts = {rel: base_per_rel for rel in relations}
    rel_order = list(relations)
    rng.shuffle(rel_order)
    for i in range(remainder):
        rel_counts[rel_order[i]] += 1

    facts = []
    fact_idx = 0
    used_pairs = set()

    rel_assignment = []
    for rel, count in rel_counts.items():
        rel_assignment.extend([rel] * count)
    rng.shuffle(rel_assignment)

    for rel in rel_assignment:
        attempts = 0
        while True:
            attempts += 1
            if attempts > 10000:
                raise RuntimeError(f"Cannot find unique subject for relation {rel}")
            subj = rng.choice(subjects)
            if (subj, rel) in used_pairs:
                continue
            used_pairs.add((subj, rel))
            break

        obj_pool = objects_by_relation[rel]
        r1, r2 = rng.sample(obj_pool, 2)

        round1_paraphrases = [
            render_paraphrase(t, subj, rel, r1) for t in PARAPHRASE_TEMPLATES
        ]
        round2_paraphrases = [
            render_paraphrase(t, subj, rel, r2) for t in PARAPHRASE_TEMPLATES
        ]

        fact_idx += 1
        fact = {
            "id": f"fact_{fact_idx:03d}",
            "subject": subj,
            "relation": rel,
            "round1_object": r1,
            "round2_object": r2,
            "round1_paraphrases": round1_paraphrases,
            "round2_paraphrases": round2_paraphrases,
            "probe_question": f"What is the {rel} of {subj}?",
            "probe_completion": f"The {rel} of {subj} is",
        }
        facts.append(fact)

    output = {
        "vocab": {
            "subjects": subjects,
            "objects_by_relation": objects_by_relation,
        },
        "facts": facts,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(output, f, indent=2)

    print(f"Wrote {len(facts)} facts to {OUT_PATH}")
    print(f"Subjects: {len(subjects)}")
    for rel, pool in objects_by_relation.items():
        print(f"  {rel}: {len(pool)} objects -> {pool}")
    rel_dist = {rel: 0 for rel in relations}
    for fact in facts:
        rel_dist[fact["relation"]] += 1
    print(f"Per-relation fact counts: {rel_dist}")


if __name__ == "__main__":
    main()
