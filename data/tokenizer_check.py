import json
import statistics
import sys
from pathlib import Path

import yaml
from transformers import AutoTokenizer


REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = REPO_ROOT / "configs" / "base.yaml"
FACTS_PATH = REPO_ROOT / "data" / "facts.json"


def fail(msg: str) -> None:
    print(f"FAIL: {msg}", file=sys.stderr)
    sys.exit(1)


def main():
    with open(CONFIG_PATH, "r") as f:
        cfg = yaml.safe_load(f)
    max_tokens = cfg["data"]["max_bpe_tokens"]
    relations = cfg["data"]["relations"]

    if not FACTS_PATH.exists():
        fail(f"facts.json not found at {FACTS_PATH}")

    with open(FACTS_PATH, "r") as f:
        data = json.load(f)

    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["name"])

    facts = data["facts"]
    vocab = data["vocab"]
    subjects = vocab["subjects"]
    objects_by_relation = vocab["objects_by_relation"]

    unique_subjects = set()
    unique_objects = set()
    for fact in facts:
        unique_subjects.add(fact["subject"])
        unique_objects.add(fact["round1_object"])
        unique_objects.add(fact["round2_object"])
        if fact["round1_object"] == fact["round2_object"]:
            fail(f"{fact['id']}: round1_object == round2_object")

    for s in unique_subjects:
        ids = tokenizer.encode(" " + s, add_special_tokens=False)
        if len(ids) > max_tokens:
            fail(f"subject '{s}' tokenizes to {len(ids)} BPE tokens (max {max_tokens})")

    for o in unique_objects:
        ids = tokenizer.encode(" " + o, add_special_tokens=False)
        if len(ids) > max_tokens:
            fail(f"object '{o}' tokenizes to {len(ids)} BPE tokens (max {max_tokens})")

    seen_pairs = set()
    for fact in facts:
        key = (fact["subject"], fact["relation"])
        if key in seen_pairs:
            fail(f"duplicate (subject, relation) pair: {key}")
        seen_pairs.add(key)

    print("=" * 70)
    print("Per-relation object summary:")
    print(f"{'relation':<12}{'n_unique':>10}{'min_tok':>10}{'med_tok':>10}{'max_tok':>10}")
    for rel in relations:
        pool = objects_by_relation[rel]
        token_lens = [
            len(tokenizer.encode(" " + o, add_special_tokens=False)) for o in pool
        ]
        print(
            f"{rel:<12}{len(pool):>10}{min(token_lens):>10}"
            f"{int(statistics.median(token_lens)):>10}{max(token_lens):>10}"
        )

    print("=" * 70)
    print(f"Total subjects in vocab: {len(subjects)}")
    print(f"Unique subjects used in facts: {len(unique_subjects)}")
    print(f"Unique objects used in facts: {len(unique_objects)}")
    print(f"Total facts: {len(facts)}")

    rel_dist = {rel: 0 for rel in relations}
    for fact in facts:
        rel_dist[fact["relation"]] += 1
    print("Facts per relation:")
    for rel, n in rel_dist.items():
        print(f"  {rel:<12} {n}")

    print("=" * 70)
    print("OK: all tokenizer and uniqueness checks passed.")
    sys.exit(0)


if __name__ == "__main__":
    main()
