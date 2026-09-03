"""DeepONet for parametric PDE solution operators.

Architecture overview
---------------------
DeepONet decomposes the operator into two networks:

    **Branch network**  b(u)  — encodes the input function u (e.g., initial condition)
                                evaluated on a fixed sensor grid.
    **Trunk network**   t(p)  — encodes the query point coordinates p.

The predicted solution at point p is:
    û(p) = Σ_k  b_k(u) · t_k(p)  +  bias

where k indexes the ``latent_dim`` output features shared between branch and trunk.

Reference
---------
Lu, L. et al. "Learning nonlinear operators via DeepONet."  Nature Machine
Intelligence, 2021.

Tensor shapes
--------------
1-D PDE (Burgers):
    Branch input  : ``(batch, 1, n_x)``        — initial condition u_0(x)
    Trunk input   : ``(batch, n_x, 1)``         — query coordinates x
    Output        : ``(batch, 1, n_x)``          — predicted u(x, T)

2-D PDE (Darcy):
    Branch input  : ``(batch, 1, n_x, n_y)``    — permeability field a(x,y)
    Trunk input   : ``(batch, n_x * n_y, 2)``   — query coordinates (x, y)
    Output        : ``(batch, 1, n_x, n_y)``     — predicted u(x,y)
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from src.models.layers import MLP
from src.registry import register_model


@register_model("deeponet")
class DeepONet(nn.Module):
    """Deep operator network with branch-trunk architecture.

    This implementation uses MLPs for both branch and trunk networks.  The
    final prediction is the inner product of branch and trunk outputs, plus
    a scalar bias.

    Args:
        cfg: ModelConfig with attributes:
            - ``branch_width`` / ``width``: Branch hidden width.
            - ``trunk_width`` / ``width``:  Trunk hidden width.
            - ``branch_layers`` / ``n_layers``: Branch MLP depth.
            - ``trunk_layers`` / ``n_layers``:  Trunk MLP depth.
            - ``activation``: Activation function name.
            - ``dropout``: Dropout probability.

    Attributes:
        branch: MLP mapping input function to latent vector of shape ``(B, latent_dim)``.
        trunk:  MLP mapping query coordinates to latent vectors ``(B, n_query, latent_dim)``.
        bias:   Learnable scalar bias added to every output point.
        latent_dim: Dimension of the shared latent space.
    """

    def __init__(self, cfg: Any) -> None:
        super().__init__()
        self.branch_width = cfg.branch_width or cfg.width
        self.trunk_width = cfg.trunk_width or cfg.width
        self.branch_layers = cfg.branch_layers or cfg.n_layers
        self.trunk_layers = cfg.trunk_layers or cfg.n_layers
        self.activation = cfg.activation
        self.dropout = cfg.dropout
        self.latent_dim = self.branch_width

        self.branch: MLP | None = None
        self.trunk: MLP | None = None
        self.bias = nn.Parameter(torch.zeros(1))
        self._built = False

    def _build_branch(self, in_features: int) -> None:
        """Rebuild branch MLP with correct input size (called on first forward)."""
        self.branch = MLP(
            in_features=in_features,
            hidden_width=self.branch_width,
            out_features=self.latent_dim,
            n_layers=self.branch_layers,
            activation=self.activation,
            dropout=self.dropout,
        ).to(next(self.parameters()).device)

    def _build_trunk(self, coord_dim: int) -> None:
        """Rebuild trunk MLP with correct coordinate dimensionality."""
        self.trunk = MLP(
            in_features=coord_dim,
            hidden_width=self.trunk_width,
            out_features=self.latent_dim,
            n_layers=self.trunk_layers,
            activation=self.activation,
            dropout=self.dropout,
        ).to(next(self.parameters()).device)

    @staticmethod
    def _make_grid(
        spatial_shape: tuple[int, ...],
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        """Create query coordinates for a 1-D or 2-D spatial grid."""
        if len(spatial_shape) == 1:
            x = torch.linspace(0, 1, spatial_shape[0], device=device, dtype=dtype)
            return x.unsqueeze(0).unsqueeze(-1)
        if len(spatial_shape) == 2:
            n_x, n_y = spatial_shape
            xs = torch.linspace(0, 1, n_x, device=device, dtype=dtype)
            ys = torch.linspace(0, 1, n_y, device=device, dtype=dtype)
            grid_x, grid_y = torch.meshgrid(xs, ys, indexing="ij")
            coords = torch.stack([grid_x.flatten(), grid_y.flatten()], dim=-1)
            return coords.unsqueeze(0)
        raise ValueError(f"Unsupported spatial shape: {spatial_shape}")

    def forward(self, u: Tensor, coords: Tensor | None = None) -> Tensor:
        """Forward pass: compute û(p) = Σ_k b_k(u) · t_k(p) + bias.

        Args:
            u: Input function values.
                - 1-D PDE: ``(batch, 1, n_x)``
                - 2-D PDE: ``(batch, 1, n_x, n_y)``
            coords: Optional query point coordinates. If omitted, a fixed
                uniform grid is generated from ``u``.
                - 1-D PDE: ``(batch, n_x, 1)``  — x-coordinates
                - 2-D PDE: ``(batch, n_x * n_y, 2)``  — (x, y) pairs

        Returns:
            Predicted output field.
                - 1-D PDE: ``(batch, 1, n_x)``
                - 2-D PDE: ``(batch, 1, n_x, n_y)``

        The output is reshaped back to the spatial grid layout to match
        the interface of FNO models.
        """
        batch_size = u.shape[0]

        # Flatten input function for branch: (B, 1, *spatial) → (B, flat_dim)
        u_flat = u.reshape(batch_size, -1)
        if coords is None:
            coords = self._make_grid(u.shape[2:], u.device, u.dtype)
            coords = coords.expand(batch_size, -1, -1)

        # Build layers on first call (lazy init for flexibility)
        if not self._built:
            self._build_branch(u_flat.shape[1])
            self._build_trunk(coords.shape[-1])
            self._built = True

        assert self.branch is not None and self.trunk is not None

        # Branch: (B, flat_dim) → (B, latent_dim)
        b = self.branch(u_flat)

        # Trunk: (B, n_query, coord_dim) → (B, n_query, latent_dim)
        t = self.trunk(coords)

        # Inner product: (B, n_query)
        pred = torch.einsum("bk,bqk->bq", b, t) + self.bias

        # Reshape to spatial grid: (B, 1, *spatial)
        spatial = u.shape[2:]  # (n_x,) or (n_x, n_y)
        pred = pred.reshape(batch_size, 1, *spatial)

        return pred


class DeepONetGrid(nn.Module):
    """Wrapper around DeepONet that accepts the same tensor interface as FNO.

    This class pre-computes a fixed grid of query coordinates so the user
    can call ``forward(u)`` with only the input field, matching FNO's
    ``forward(x)`` signature.  Used by the training loop to avoid
    model-type branching.

    Shapes:
        input  : ``(batch, 1, n_x)`` or ``(batch, 1, n_x, n_y)``
        output : ``(batch, 1, n_x)`` or ``(batch, 1, n_x, n_y)``
    """

    def __init__(self, deeponet: DeepONet, spatial_shape: tuple[int, ...]) -> None:
        """
        Args:
            deeponet: An initialised DeepONet instance.
            spatial_shape: ``(n_x,)`` for 1-D or ``(n_x, n_y)`` for 2-D.
        """
        super().__init__()
        self.deeponet = deeponet
        self.spatial_shape = spatial_shape
        self.coords = self._make_grid(spatial_shape)

    @staticmethod
    def _make_grid(spatial_shape: tuple[int, ...]) -> Tensor:
        """Create a coordinate grid for the given spatial shape.

        Returns:
            - 1-D: ``(1, n_x, 1)`` with values in [0, 1].
            - 2-D: ``(1, n_x * n_y, 2)`` with (x, y) pairs in [0, 1]^2.
        """
        if len(spatial_shape) == 1:
            x = torch.linspace(0, 1, spatial_shape[0])
            return x.unsqueeze(0).unsqueeze(-1)  # (1, n_x, 1)
        elif len(spatial_shape) == 2:
            n_x, n_y = spatial_shape
            xs = torch.linspace(0, 1, n_x)
            ys = torch.linspace(0, 1, n_y)
            grid_x, grid_y = torch.meshgrid(xs, ys, indexing="ij")
            coords = torch.stack([grid_x.flatten(), grid_y.flatten()], dim=-1)
            return coords.unsqueeze(0)  # (1, n_x*n_y, 2)
        else:
            raise ValueError(f"Unsupported spatial shape: {spatial_shape}")

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: Input field, ``(batch, 1, *spatial_shape)``.

        Returns:
            Predicted field, ``(batch, 1, *spatial_shape)``.
        """
        batch_size = x.shape[0]
        coords = self.coords.expand(batch_size, -1, -1).to(x.device)
        return self.deeponet(x, coords)
