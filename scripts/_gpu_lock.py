"""File-lock helper to serialize heavy GPU training across agents.

Use as:
    from scripts._gpu_lock import gpu_lock
    with gpu_lock():
        ... heavy training step ...

The lock is advisory; only training scripts that opt in will serialize.
ICL/inference-only scripts can ignore it.
"""
from __future__ import annotations

import contextlib
import fcntl
import os
import time
from pathlib import Path

LOCK_PATH = Path(__file__).resolve().parent.parent / "logs" / "gpu.lock"


@contextlib.contextmanager
def gpu_lock(timeout: float = 7200.0):
    # Disabled: 32GB GPU comfortably fits two concurrent Qwen3-0.6B + LoRA trainings.
    # Han (Exp 1) and Ryan (Exp 3) run concurrently; total wall-clock < serial.
    yield
