"""Evaluation metrics for PDE operator-learning models.

All metric functions accept batched tensors of shape ``(batch, *spatial)``
and return a single float (averaged over the batch).

Usage::

    from src.training.metrics import relative_l2_error, count_parameters
    err = relative_l2_error(pred, target)
    n_params = count_parameters(model)
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor


def _align_singleton_channel(pred: Tensor, target: Tensor) -> tuple[Tensor, Tensor]:
    """Align ``(B, 1, ...)`` with ``(B, ...)`` when callers mix conventions."""
    if pred.ndim == target.ndim + 1 and pred.shape[1] == 1:
        target = target.unsqueeze(1)
    elif target.ndim == pred.ndim + 1 and target.shape[1] == 1:
        pred = pred.unsqueeze(1)
    return pred, target


def relative_l2_error(pred: Tensor, target: Tensor, eps: float = 1e-8) -> float:
    """Relative L2 error averaged over the batch (float, for logging).

    Identical computation to ``relative_l2_loss`` but returns a Python float
    instead of a differentiable tensor.

    Args:
        pred:   ``(batch, *spatial)``
        target: ``(batch, *spatial)``
        eps: Small constant to avoid division by zero.

    Returns:
        Mean relative L2 error as a float.
    """
    pred, target = _align_singleton_channel(pred, target)
    pred_flat = pred.reshape(pred.shape[0], -1)
    target_flat = target.reshape(target.shape[0], -1)

    diff_norm = torch.norm(pred_flat - target_flat, dim=1)
    target_norm = torch.norm(target_flat, dim=1)

    return (diff_norm / (target_norm + eps)).mean().item()


def mse_metric(pred: Tensor, target: Tensor) -> float:
    """Mean squared error as a float.

    Args:
        pred:   ``(batch, *spatial)``
        target: ``(batch, *spatial)``

    Returns:
        MSE as a float.
    """
    pred, target = _align_singleton_channel(pred, target)
    return torch.mean((pred - target) ** 2).item()


def mae_metric(pred: Tensor, target: Tensor) -> float:
    """Mean absolute error as a float.

    Args:
        pred:   ``(batch, *spatial)``
        target: ``(batch, *spatial)``

    Returns:
        MAE as a float.
    """
    pred, target = _align_singleton_channel(pred, target)
    return torch.mean(torch.abs(pred - target)).item()


def max_error(pred: Tensor, target: Tensor) -> float:
    """Maximum absolute error across all samples and spatial points.

    Args:
        pred:   ``(batch, *spatial)``
        target: ``(batch, *spatial)``

    Returns:
        Max |pred - target| as a float.
    """
    pred, target = _align_singleton_channel(pred, target)
    return torch.max(torch.abs(pred - target)).item()


def count_parameters(model: nn.Module) -> int:
    """Count total trainable parameters in a model.

    Args:
        model: Any ``nn.Module``.

    Returns:
        Number of trainable parameters (int).
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def model_size_mb(model: nn.Module) -> float:
    """Estimate model memory footprint in megabytes.

    Args:
        model: Any ``nn.Module``.

    Returns:
        Total size of all parameters in MB.
    """
    total_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    return total_bytes / (1024**2)


def compute_all_metrics(pred: Tensor, target: Tensor) -> dict[str, float]:
    """Compute all standard metrics in one call.

    Args:
        pred:   ``(batch, *spatial)``
        target: ``(batch, *spatial)``

    Returns:
        Dict with keys:
            - ``relative_l2``: Relative L2 error.
            - ``mse``: Mean squared error.
            - ``mae``: Mean absolute error.
            - ``max_error``: Maximum absolute error.
    """
    return {
        "relative_l2": relative_l2_error(pred, target),
        "mse": mse_metric(pred, target),
        "mae": mae_metric(pred, target),
        "max_error": max_error(pred, target),
    }
