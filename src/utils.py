import json
import logging
import os
import random
from pathlib import Path

import numpy as np
import torch
import yaml


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_config(path: str = "configs/base.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def jsonl_log(path: str, record: dict):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a") as f:
        f.write(json.dumps(record) + "\n")


def get_dtype(name: str):
    table = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    return table[name]


def stats_from_eval(records: list[dict]) -> dict:
    """Aggregate a list of per-fact `score()` outputs into summary stats."""
    n = len(records)
    if n == 0:
        return {
            "median_p_round1": float("nan"),
            "mean_p_round1": float("nan"),
            "median_p_round2": float("nan"),
            "mean_p_round2": float("nan"),
            "frac_round1_gt_round2": float("nan"),
            "n_facts": 0,
        }
    p1 = np.array([float(r["p_round1"]) for r in records], dtype=np.float64)
    p2 = np.array([float(r["p_round2"]) for r in records], dtype=np.float64)
    return {
        "median_p_round1": float(np.median(p1)),
        "mean_p_round1": float(np.mean(p1)),
        "median_p_round2": float(np.median(p2)),
        "mean_p_round2": float(np.mean(p2)),
        "frac_round1_gt_round2": float(np.mean(p1 > p2)),
        "n_facts": int(n),
    }


def get_logger(name: str = "continual-shift", level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s"))
        logger.addHandler(h)
        logger.setLevel(level)
        logger.propagate = False
    return logger
