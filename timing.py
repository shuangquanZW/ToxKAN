"""Small timing helpers for training scripts."""
from __future__ import annotations

import time
from typing import Any, Callable

import torch


def sync_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def timed_call(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> tuple[Any, float]:
    sync_cuda()
    start = time.perf_counter()
    result = fn(*args, **kwargs)
    sync_cuda()
    return result, time.perf_counter() - start


def timing_row(train_seconds: float, test_seconds: float, n_samples: int) -> dict[str, float]:
    infer_ms = test_seconds * 1000 / n_samples if n_samples else float("nan")
    return {
        "train_seconds": round(train_seconds, 4),
        "test_seconds": round(test_seconds, 4),
        "infer_ms_per_sample": round(infer_ms, 4),
    }
