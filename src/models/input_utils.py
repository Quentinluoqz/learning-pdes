"""Tensor-shape helpers for registry-built PDE models.

The datasets store fields as raw spatial tensors, e.g. ``(B, n_x)`` or
``(B, n_x, n_y)``, while the shared model implementations use PyTorch's
channel-first convention, e.g. ``(B, 1, n_x)`` or ``(B, 1, n_x, n_y)``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor


def ensure_channel_first(x: Tensor) -> Tensor:
    """Add a singleton channel dimension to raw batched PDE fields.

    Supported inputs:
        ``(B, n_x)``              -> ``(B, 1, n_x)``
        ``(B, n_x, n_y)``         -> ``(B, 1, n_x, n_y)``
        ``(B, channels, n_x, n_y)`` is already channel-first and is preserved.

    Tensors that already look channel-first are returned unchanged.
    """
    if x.ndim == 2:
        return x.unsqueeze(1)
    if x.ndim == 3 and x.shape[1] != 1:
        return x.unsqueeze(1)
    return x


def ensure_batch_channel_first(x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
    """Convert a batched ``(input, target)`` pair to channel-first tensors."""
    x = ensure_channel_first(x)
    if y.ndim == x.ndim - 1:
        y = y.unsqueeze(1)
    return x, y


def initialize_model(
    model: nn.Module,
    sample_input: Tensor,
    device: str | None = None,
) -> nn.Module:
    """Run one dummy forward pass so lazy modules create their parameters.

    U-Net and DeepONet build parts of their networks from the first input
    shape.  Training must trigger that build before creating the optimizer,
    and evaluation must trigger it before loading a checkpoint.
    """
    was_training = model.training
    if device is not None:
        model = model.to(device)
        sample_input = sample_input.to(device)

    sample_input = ensure_channel_first(sample_input)
    model.eval()
    with torch.no_grad():
        model(sample_input)
    if was_training:
        model.train()
    return model
