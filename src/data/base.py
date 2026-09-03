"""Abstract base class for PDE solution-operator datasets.

Every concrete PDE dataset (Burgers 1D, Darcy 2D, …) subclasses `PDEDataset`
and implements `__getitem__` to return an (input, output) tensor pair.

Expected tensor shapes by PDE type
-----------------------------------
1D Burgers:
    input  : (n_x,)          — initial condition u_0(x)
    output : (n_x,)          — solution u(x, T)

2D Darcy:
    input  : (n_x, n_y)      — log-permeability field a(x, y)
    output : (n_x, n_y)      — pressure field u(x, y)

All datasets are indexed as dataset[i] -> (input, output) after any
transform is applied.  Collation by DataLoader adds a batch dimension:
    (batch, *spatial) for both input and output.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, Optional

import torch
from torch.utils.data import Dataset


class PDEDataset(Dataset, ABC):
    """Abstract base for PDE operator-learning datasets.

    Subclasses must set the following attributes in ``__init__``:

    Attributes:
        inputs: Tensor of shape ``(N, *input_spatial)`` containing all input fields.
        targets: Tensor of shape ``(N, *target_spatial)`` containing all output fields.
        resolution: Spatial resolution of the grid (int for 1D, tuple for 2D).
        pde_name: Short identifier string (e.g., "burgers_1d", "darcy_2d").
    """

    inputs: torch.Tensor
    targets: torch.Tensor
    resolution: int | tuple[int, ...]
    pde_name: str

    def __init__(
        self,
        cfg: Any,
        split: str = "train",
        transform: Optional[Callable] = None,
    ) -> None:
        """Initialise the dataset.

        Args:
            cfg: A DataConfig instance with fields ``resolution``, ``n_train``,
                 ``n_test``, ``noise_std``, etc.
            split: One of ``"train"`` or ``"test"``.
            transform: Optional callable applied to each ``(input, target)``
                       pair *after* slicing but *before* returning.  Typical
                       uses: noise injection, resolution resize, normalisation.
        """
        self.cfg = cfg
        self.split = split
        self.transform = transform

    # ------------------------------------------------------------------
    # Dataset protocol
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        """Number of samples in this split."""
        return self.inputs.shape[0]

    @abstractmethod
    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return a single (input, target) pair.

        Args:
            idx: Sample index in ``[0, len(self))``.

        Returns:
            input_tensor:  Shape ``(*input_spatial)`` — no batch dimension.
            target_tensor: Shape ``(*target_spatial)`` — no batch dimension.

        The transform (if any) is applied inside this method by concrete
        subclasses so that DeepONet variants can also inject query coords.
        """
        ...

    # ------------------------------------------------------------------
    # Convenience helpers
    # ------------------------------------------------------------------

    @property
    def input_shape(self) -> tuple[int, ...]:
        """Spatial shape of a single input sample (no batch dim).

        Example:
            Burgers 1D at resolution 64 → ``(64,)``
            Darcy 2D at resolution 64   → ``(64, 64)``
        """
        return tuple(self.inputs.shape[1:])

    @property
    def target_shape(self) -> tuple[int, ...]:
        """Spatial shape of a single target sample (no batch dim)."""
        return tuple(self.targets.shape[1:])

    def sample_batch(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Draw a random mini-batch (useful for quick debugging).

        Args:
            batch_size: Number of samples to draw.

        Returns:
            inputs:  ``(batch_size, *input_spatial)``
            targets: ``(batch_size, *target_spatial)``
        """
        idx = torch.randint(0, len(self), (batch_size,))
        return self.inputs[idx], self.targets[idx]
