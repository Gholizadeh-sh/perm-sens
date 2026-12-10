"""Reproducibility and device helpers."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_global_seed(seed: int, *, deterministic: bool = True) -> None:
    seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False


def configure_torch_threads(num_threads: int, *, interop_threads: int = 1) -> None:
    """Avoid severe CPU oversubscription on many-core hosts.

    Small dense networks often run slower when PyTorch automatically uses every
    logical core.  The setting is recorded in each run manifest.
    """
    if int(num_threads) < 1:
        raise ValueError("num_threads must be positive")
    if int(interop_threads) < 1:
        raise ValueError("interop_threads must be positive")
    torch.set_num_threads(int(num_threads))
    try:
        torch.set_num_interop_threads(int(interop_threads))
    except RuntimeError:
        # PyTorch allows setting inter-op threads only before parallel work has
        # started. Unit tests may import/run helpers in a shared interpreter.
        pass


def resolve_device(requested: str = "auto") -> torch.device:
    normalized = requested.strip().lower()
    if normalized == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if normalized == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False")
    if normalized not in {"cpu", "cuda"}:
        raise ValueError("device must be one of: auto, cpu, cuda")
    return torch.device(normalized)
