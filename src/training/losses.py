"""Loss functions for PDE operator-learning training.

All losses have the signature:
    (pred: Tensor, target: Tensor) -> Tensor (scalar)

where pred and target have the same shape: ``(batch, *spatial)``.

Usage::

    from src.training.losses import relative_l2_loss
    loss = relative_l2_loss(pred, target)
    loss.backward()
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def _align_singleton_channel(pred: Tensor, target: Tensor) -> tuple[Tensor, Tensor]:
    """Align ``(B, 1, ...)`` with ``(B, ...)`` when callers mix conventions."""
    if pred.ndim == target.ndim + 1 and pred.shape[1] == 1:
        target = target.unsqueeze(1)
    elif target.ndim == pred.ndim + 1 and target.shape[1] == 1:
        pred = pred.unsqueeze(1)
    return pred, target


def mse_loss(pred: Tensor, target: Tensor) -> Tensor:
    """Standard mean squared error.

    Args:
        pred:   ``(batch, *spatial)``
        target: ``(batch, *spatial)``

    Returns:
        Scalar tensor: ``mean((pred - target)^2)``
    """
    pred, target = _align_singleton_channel(pred, target)
    return torch.mean((pred - target) ** 2)


def relative_l2_loss(pred: Tensor, target: Tensor, eps: float = 1e-8) -> Tensor:
    """Relative L2 error (batch-averaged).

    For each sample in the batch, computes:
        ‖pred - target‖₂ / (‖target‖₂ + eps)

    Then averages over the batch.

    This is the standard metric in the FNO / DeepONet literature.

    Args:
        pred:   ``(batch, *spatial)``
        target: ``(batch, *spatial)``
        eps: Small constant to avoid division by zero.

    Returns:
        Scalar tensor: batch-mean of per-sample relative L2 errors.
    """
    pred, target = _align_singleton_channel(pred, target)

    # Flatten spatial dims: (batch, -1)
    pred_flat = pred.reshape(pred.shape[0], -1)
    target_flat = target.reshape(target.shape[0], -1)

    diff_norm = torch.norm(pred_flat - target_flat, dim=1)
    target_norm = torch.norm(target_flat, dim=1)

    return torch.mean(diff_norm / (target_norm + eps))


def relative_gradient_l2_loss(pred: Tensor, target: Tensor) -> Tensor:
    """Relative central-difference loss used by the Transolver Darcy recipe.

    The official executable zeros the predicted boundary, computes central
    differences in both grid directions, and adds the two relative-L2 terms.
    This implementation accepts channel-first 2-D fields and stays fully
    differentiable.
    """
    pred, target = _align_singleton_channel(pred, target)
    if pred.ndim != 4:
        raise ValueError(f"relative_gradient_l2_loss expects (B,C,H,W), got {tuple(pred.shape)}")
    pred = F.pad(pred[..., 1:-1, 1:-1], (1, 1, 1, 1))
    pred_dx = pred[..., 1:-1, 2:] - pred[..., 1:-1, :-2]
    pred_dy = pred[..., 2:, 1:-1] - pred[..., :-2, 1:-1]
    target_dx = target[..., 1:-1, 2:] - target[..., 1:-1, :-2]
    target_dy = target[..., 2:, 1:-1] - target[..., :-2, 1:-1]
    return relative_l2_loss(pred_dx, target_dx) + relative_l2_loss(pred_dy, target_dy)


def h1_loss(pred: Tensor, target: Tensor, dx: float = 1.0, eps: float = 1e-8) -> Tensor:
    """Semi-H1 (sobolev) loss: L2 error + gradient error.

    Penalises both the solution mismatch and the mismatch in first
    derivatives.  Useful when gradient accuracy matters (e.g., for
    downstream physics couplings).

    Currently implemented for 1-D fields only.

    Args:
        pred:   ``(batch, n_x)``
        target: ``(batch, n_x)``
        dx: Grid spacing for finite-difference gradient approximation.
        eps: Small constant for relative normalisation.

    Returns:
        Scalar tensor: L2 loss + gradient loss.

    Raises:
        ValueError: If inputs are not 2-D (batch, n_x).
    """
    if pred.ndim != 2:
        raise ValueError(f"h1_loss expects (batch, n_x), got shape {pred.shape}")

    # L2 part
    l2 = relative_l2_loss(pred, target, eps=eps)

    # Gradient part (central finite differences)
    grad_pred = (pred[:, 2:] - pred[:, :-2]) / (2 * dx)
    grad_target = (target[:, 2:] - target[:, :-2]) / (2 * dx)
    grad_err = torch.mean((grad_pred - grad_target) ** 2)

    return l2 + grad_err
