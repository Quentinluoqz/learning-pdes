"""Reproducibility utilities: seed all random number generators.

Usage::

    from src.utils.seeding import seed_everything
    seed_everything(42)
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def seed_everything(seed: int = 42) -> None:
    """Set seeds for all RNG sources to ensure reproducibility.

    Seeds the following:
        - Python's built-in ``random`` module
        - NumPy
        - PyTorch (CPU and CUDA)
        - Python hash seed (via environment variable)

    Args:
        seed: Integer seed value.

    Note:
        For full reproducibility on GPU, you may also need:
        ``torch.backends.cudnn.deterministic = True``
        ``torch.backends.cudnn.benchmark = False``
        These are set automatically by this function.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Deterministic CUDA operations (may reduce performance)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Ensure consistent hashing
    os.environ["PYTHONHASHSEED"] = str(seed)
