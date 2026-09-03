"""Composable data transforms for noise injection, resolution changes, and normalisation.

Transforms are callables with the signature:
    (input: Tensor, target: Tensor) -> (Tensor, Tensor)

They are applied inside each dataset's ``__getitem__`` and are specified
via the experiment config.  Typical use:

    from src.data.transforms import Compose, AddGaussianNoise, Resize
    tf = Compose([AddGaussianNoise(std=0.05, on_target=False), Resize(128)])
    ds = Burgers1DDataset(cfg, split="train", transform=tf)

All transforms preserve the leading (spatial) dimensions; no batch dim is
assumed.
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor


class Compose:
    """Chain multiple transforms sequentially.

    Args:
        transforms: Sequence of transform callables.
    """

    def __init__(self, transforms: Sequence) -> None:
        self.transforms = list(transforms)

    def __call__(self, x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
        for t in self.transforms:
            x, y = t(x, y)
        return x, y

    def __repr__(self) -> str:
        inner = ", ".join(repr(t) for t in self.transforms)
        return f"Compose([{inner}])"


class AddGaussianNoise:
    """Add i.i.d. Gaussian noise to the input and optionally the target.

    Args:
        std: Standard deviation of the noise.
        on_target: If True, noise is added to both input and target.
                   If False, only the input is corrupted.

    Shapes:
        input  : ``(*spatial)`` — any spatial shape
        target : ``(*spatial)`` — same shape as input
    """

    def __init__(self, std: float, on_target: bool = False) -> None:
        self.std = std
        self.on_target = on_target

    def __call__(self, x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
        if self.std <= 0:
            return x, y
        x = x + self.std * torch.randn_like(x)
        if self.on_target:
            y = y + self.std * torch.randn_like(y)
        return x, y

    def __repr__(self) -> str:
        return f"AddGaussianNoise(std={self.std}, on_target={self.on_target})"


class SubsampleGrid:
    """Downsample spatial dimensions by an integer factor (for resolution-shift experiments).

    Applies *before* the model — the model sees a coarser grid.

    Args:
        factor: Downsampling factor.  1 = no-op.

    Shapes:
        1D input  : ``(n_x,)``       → ``(n_x // factor,)``
        2D input  : ``(n_x, n_y)``   → ``(n_x // factor, n_y // factor)``
        Channel-first 2D input ``(c, n_x, n_y)`` keeps its channel dimension.
    """

    def __init__(self, factor: int) -> None:
        assert factor >= 1, f"factor must be >= 1, got {factor}"
        self.factor = factor

    def __call__(self, x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
        if self.factor == 1:
            return x, y
        f = self.factor
        # 1D case
        if x.ndim == 1:
            return x[::f], y[::f]
        # 2D case
        if x.ndim == 2:
            return x[::f, ::f], y[::f, ::f]
        # Channel-first 2D input, e.g. Navier-Stokes time snapshots.
        if x.ndim == 3 and y.ndim == 2:
            return x[:, ::f, ::f], y[::f, ::f]
        raise ValueError(f"SubsampleGrid expects 1D or 2D input, got {x.ndim}D")

    def __repr__(self) -> str:
        return f"SubsampleGrid(factor={self.factor})"


class ResizeGrid:
    """Resize spatial dimensions to a target resolution via bilinear/linear interpolation.

    Used for coarse→fine generalization tests: train on one resolution,
    evaluate on another by resizing inputs before passing to the model.

    Args:
        target_size: Desired spatial size (int for 1D, tuple for 2D).

    Shapes:
        1D input  : ``(n_x,)``       → ``(target_size,)``
        2D input  : ``(n_x, n_y)``   → ``(target_size, target_size)``
        Channel-first 2D input ``(c, n_x, n_y)`` keeps its channel dimension.
    """

    def __init__(self, target_size: int | tuple[int, ...]) -> None:
        if isinstance(target_size, int):
            self.target_size = (target_size,)
        else:
            self.target_size = tuple(target_size)

    def __call__(self, x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
        x = self._resize(x)
        y = self._resize(y)
        return x, y

    def _resize(self, t: Tensor) -> Tensor:
        target_size = self.target_size
        if t.ndim in {2, 3} and len(target_size) == 1:
            target_size = (target_size[0], target_size[0])

        if tuple(t.shape) == target_size or tuple(t.shape[-len(target_size) :]) == target_size:
            return t
        # Add batch + channel dims for F.interpolate
        if t.ndim == 1:
            t = t.unsqueeze(0).unsqueeze(0)  # (1, 1, n_x)
            t = F.interpolate(t, size=target_size, mode="linear", align_corners=True)
            return t.squeeze(0).squeeze(0)  # (target_size,)
        if t.ndim == 2:
            t = t.unsqueeze(0).unsqueeze(0)  # (1, 1, n_x, n_y)
            t = F.interpolate(t, size=target_size, mode="bilinear", align_corners=True)
            return t.squeeze(0).squeeze(0)  # (target_size, target_size)
        if t.ndim == 3 and len(target_size) == 2:
            t = t.unsqueeze(0)  # (1, c, n_x, n_y)
            t = F.interpolate(t, size=target_size, mode="bilinear", align_corners=True)
            return t.squeeze(0)  # (c, target_size, target_size)
        raise ValueError(f"ResizeGrid expects 1D or 2D tensor, got {t.ndim}D")

    def __repr__(self) -> str:
        return f"ResizeGrid(target_size={self.target_size})"


Resize = ResizeGrid


class NormalizeStandardize:
    """Per-sample or dataset-level normalisation.

    If ``mean`` and ``std`` are None, the transform computes per-sample
    statistics (zero mean, unit variance).  Otherwise it uses the provided
    dataset-level statistics.

    Args:
        mean: Optional precomputed mean tensor (broadcastable to input shape).
        std:  Optional precomputed std tensor.

    Shapes:
        input  : ``(*spatial)`` — any shape
        target : ``(*spatial)`` — not normalised (PDE output scale matters)
    """

    def __init__(
        self,
        mean: Optional[Tensor] = None,
        std: Optional[Tensor] = None,
    ) -> None:
        self.mean = mean
        self.std = std

    def __call__(self, x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
        mean = self.mean if self.mean is not None else x.mean()
        std = self.std if self.std is not None else x.std().clamp(min=1e-8)
        x = (x - mean) / std
        return x, y

    def __repr__(self) -> str:
        if self.mean is None:
            return "NormalizeStandardize(per-sample)"
        return "NormalizeStandardize(dataset-level)"


def build_transforms(cfg, split: str | None = None) -> Optional[Compose]:
    """Construct a transform pipeline from a DataConfig.

    Reads ``cfg.noise_std``, ``cfg.subsample_factor``, ``cfg.target_resolution``
    and returns a ``Compose`` chain, or None if no transforms are needed.

    Args:
        cfg: DataConfig dataclass.

    Returns:
        A ``Compose`` instance, or ``None``.
    """
    transforms = []

    if cfg.subsample_factor > 1:
        transforms.append(SubsampleGrid(cfg.subsample_factor))

    if cfg.target_resolution > 0:
        transforms.append(ResizeGrid(cfg.target_resolution))

    if cfg.noise_std > 0 and (split != "test" or getattr(cfg, "noise_on_test", False)):
        transforms.append(AddGaussianNoise(std=cfg.noise_std, on_target=cfg.noise_on_target))

    if not transforms:
        return None
    return Compose(transforms)
