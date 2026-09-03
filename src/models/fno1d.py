"""Fourier Neural Operator for 1-D parametric PDEs (e.g., Burgers' equation).

Architecture overview
---------------------
    1. Lifting:   Linear(in_channels, width)     — embed input into hidden space
    2. N × FNO blocks:  SpectralConv1d + 1×1 conv + activation
    3. Projection: Linear(width, out_channels)   — map back to output space

Reference
---------
Li, Z. et al. "Fourier Neural Operator for Parametric Partial Differential
Equations." ICLR 2021.  arXiv:2010.08895.

Tensor shapes (Burgers 1D)
--------------------------
    input  : ``(batch, 1, n_x)``   — initial condition u_0(x)
    output : ``(batch, 1, n_x)``   — solution u(x, T)
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from src.models.layers import FNOBlock1d, _get_activation
from src.registry import register_model


@register_model("fno1d")
class FNO1d(nn.Module):
    """1-D Fourier Neural Operator.

    Maps an input field on a 1-D grid to an output field on the same grid.

    Args:
        cfg: ModelConfig with attributes ``width``, ``modes``, ``n_layers``,
             ``activation``, ``dropout``.

    Shapes per layer:
        input       : ``(B, in_channels, n_x)``
        lifted      : ``(B, width, n_x)``
        after blocks: ``(B, width, n_x)``
        output      : ``(B, out_channels, n_x)``
    """

    def __init__(self, cfg: Any) -> None:
        super().__init__()
        width = cfg.width
        modes = cfg.modes
        n_layers = cfg.n_layers
        activation = _get_activation(cfg.activation)
        in_channels = getattr(cfg, "in_channels", 0) or 1
        out_channels = getattr(cfg, "out_channels", 1) or 1
        self.add_grid = bool(getattr(cfg, "add_grid", False))
        self.grid_domain_end = float(getattr(cfg, "grid_domain_end", 2.0 * math.pi))
        activate_last = bool(getattr(cfg, "activate_last", True))
        weight_init = str(getattr(cfg, "spectral_weight_init", "normal"))

        # Lifting layer: project input channels to hidden width
        self.lift = nn.Conv1d(in_channels + int(self.add_grid), width, kernel_size=1)

        # Fourier layers
        self.blocks = nn.ModuleList(
            [
                FNOBlock1d(
                    width,
                    modes,
                    activation if (activate_last or index < n_layers - 1) else nn.Identity(),
                    weight_init=weight_init,
                )
                for index in range(n_layers)
            ]
        )

        # Projection layer: map hidden width back to output channels
        self.project = nn.Sequential(
            nn.Linear(width, 128),
            activation,
            nn.Linear(128, out_channels),
        )

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: Input tensor of shape ``(batch, 1, n_x)``.
               For Burgers: the initial condition u_0(x).

        Returns:
            Output tensor of shape ``(batch, 1, n_x)``.
            For Burgers: the predicted solution u(x, T).
        """
        if self.add_grid:
            grid = torch.linspace(
                0.0,
                self.grid_domain_end,
                x.shape[-1],
                dtype=x.dtype,
                device=x.device,
            ).view(1, 1, -1)
            x = torch.cat((x, grid.expand(x.shape[0], -1, -1)), dim=1)

        # Lift: (B, 1, n_x) → (B, width, n_x)
        x = self.lift(x)

        # Fourier blocks
        for block in self.blocks:
            x = block(x)  # (B, width, n_x)

        # Project: (B, width, n_x) → (B, 1, n_x)
        # Transpose to (B, n_x, width) for Linear, then back
        x = x.permute(0, 2, 1)  # (B, n_x, width)
        x = self.project(x)  # (B, n_x, 1)
        x = x.permute(0, 2, 1)  # (B, 1, n_x)

        return x
