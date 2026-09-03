"""Fourier Neural Operator for 2-D parametric PDEs (e.g., Darcy flow).

Architecture overview
---------------------
    1. Lifting:   Conv2d(in_channels, width, 1)  — embed input into hidden space
    2. N × FNO blocks:  SpectralConv2d + 1×1 conv + activation
    3. Projection: Linear(width, out_channels)    — map back to output space

Reference
---------
Li, Z. et al. "Fourier Neural Operator for Parametric Partial Differential
Equations." ICLR 2021.  arXiv:2010.08895.

Tensor shapes (Darcy 2D)
--------------------------
    input  : ``(batch, channels, n_x, n_y)`` — input field(s)
    output : ``(batch, 1, n_x, n_y)``   — pressure solution u(x,y)
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from src.models.layers import FNOBlock2d, _get_activation
from src.registry import register_model


@register_model("fno2d")
class FNO2d(nn.Module):
    """2-D Fourier Neural Operator.

    Maps an input field on a 2-D grid to an output field on the same grid.

    Args:
        cfg: ModelConfig with attributes ``width``, ``modes``, ``n_layers``,
             ``activation``, ``dropout``.

    Shapes per layer:
        input       : ``(B, in_channels, n_x, n_y)``
        lifted      : ``(B, width, n_x, n_y)``
        after blocks: ``(B, width, n_x, n_y)``
        output      : ``(B, out_channels, n_x, n_y)``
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
        self.grid_domain_end = float(getattr(cfg, "grid_domain_end", 1.0))
        activate_last = bool(getattr(cfg, "activate_last", True))
        weight_init = str(getattr(cfg, "spectral_weight_init", "normal"))

        # Lifting layer
        self.lift = nn.Conv2d(in_channels + 2 * int(self.add_grid), width, kernel_size=1)

        # Fourier layers
        self.blocks = nn.ModuleList(
            [
                FNOBlock2d(
                    width,
                    modes,
                    activation if (activate_last or index < n_layers - 1) else nn.Identity(),
                    weight_init=weight_init,
                )
                for index in range(n_layers)
            ]
        )

        # Projection layer
        self.project = nn.Sequential(
            nn.Linear(width, 128),
            activation,
            nn.Linear(128, out_channels),
        )

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: Input tensor of shape ``(batch, 1, n_x, n_y)``.
               For Darcy: the log-permeability field log(a(x,y)).

        Returns:
            Output tensor of shape ``(batch, 1, n_x, n_y)``.
            For Darcy: the predicted pressure field u(x,y).
        """
        if self.add_grid:
            grid_x = torch.linspace(
                0.0,
                self.grid_domain_end,
                x.shape[-2],
                dtype=x.dtype,
                device=x.device,
            )
            grid_y = torch.linspace(
                0.0,
                self.grid_domain_end,
                x.shape[-1],
                dtype=x.dtype,
                device=x.device,
            )
            # The archived script used NumPy's default ``meshgrid`` ordering
            # before concatenating (a, x, y), which is ``indexing="xy"``.
            mesh_x, mesh_y = torch.meshgrid(grid_x, grid_y, indexing="xy")
            grid = torch.stack((mesh_x, mesh_y), dim=0).unsqueeze(0)
            x = torch.cat((x, grid.expand(x.shape[0], -1, -1, -1)), dim=1)

        # Lift: (B, 1, n_x, n_y) → (B, width, n_x, n_y)
        x = self.lift(x)

        # Fourier blocks
        for block in self.blocks:
            x = block(x)  # (B, width, n_x, n_y)

        # Project: (B, width, n_x, n_y) → (B, 1, n_x, n_y)
        x = x.permute(0, 2, 3, 1)  # (B, n_x, n_y, width)
        x = self.project(x)  # (B, n_x, n_y, 1)
        x = x.permute(0, 3, 1, 2)  # (B, 1, n_x, n_y)

        return x
