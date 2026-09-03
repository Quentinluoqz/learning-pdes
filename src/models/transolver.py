"""Transolver with pure-PyTorch Physics-Attention on 1-D/2-D grids.

The slice/token/deslice mechanism and pre-norm residual block were checked
against ``thuml/Transolver`` commit
``75e0f67643806a81cd1d3f6adc88dd8c02416fe7``
(``PDE-Solving-StandardBenchmark/model/{Physics_Attention,
Transolver_Structured_Mesh_2D}.py``).  This module is an interface-compatible
rewrite: it removes the official ``einops``/``timm`` dependencies and accepts
this repository's channel-first field tensors.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from src.models.layers import _get_activation
from src.registry import register_model


class PhysicsAttention(nn.Module):
    """Aggregate points into learned slices, attend, then deslice to points."""

    def __init__(
        self,
        width: int,
        *,
        spatial_dims: int,
        heads: int,
        slices: int,
        kernel_size: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if width % heads:
            raise ValueError(f"Transolver width {width} must be divisible by n_heads {heads}")
        if slices < 1:
            raise ValueError("slice_num must be positive")
        self.width = width
        self.spatial_dims = spatial_dims
        self.heads = heads
        self.head_dim = width // heads
        self.scale = self.head_dim**-0.5
        self.temperature = nn.Parameter(torch.full((1, heads, 1, 1), 0.5))
        conv = nn.Conv1d if spatial_dims == 1 else nn.Conv2d
        padding = kernel_size // 2
        self.feature_projection = conv(width, width, kernel_size, padding=padding)
        self.slice_projection = conv(width, width, kernel_size, padding=padding)
        self.slice_logits = nn.Linear(self.head_dim, slices)
        self.to_q = nn.Linear(self.head_dim, self.head_dim, bias=False)
        self.to_k = nn.Linear(self.head_dim, self.head_dim, bias=False)
        self.to_v = nn.Linear(self.head_dim, self.head_dim, bias=False)
        self.attention_dropout = nn.Dropout(dropout)
        self.to_out = nn.Sequential(nn.Linear(width, width), nn.Dropout(dropout))

    def _project(self, layer: nn.Module, points: Tensor, spatial_shape: tuple[int, ...]) -> Tensor:
        batch, n_points, _ = points.shape
        field = points.transpose(1, 2).reshape(batch, self.width, *spatial_shape)
        projected = layer(field).reshape(batch, self.width, n_points).transpose(1, 2)
        return projected.reshape(batch, n_points, self.heads, self.head_dim).permute(0, 2, 1, 3)

    def forward(self, points: Tensor, spatial_shape: tuple[int, ...]) -> Tensor:
        batch, n_points, _ = points.shape
        expected_points = 1
        for size in spatial_shape:
            expected_points *= size
        if n_points != expected_points or len(spatial_shape) != self.spatial_dims:
            raise ValueError(f"Point/grid mismatch: N={n_points}, spatial_shape={spatial_shape}")

        values = self._project(self.feature_projection, points, spatial_shape)
        slice_features = self._project(self.slice_projection, points, spatial_shape)
        temperature = self.temperature.clamp(0.1, 5.0)
        weights = torch.softmax(self.slice_logits(slice_features) / temperature, dim=-1)

        slice_mass = weights.sum(dim=2).clamp_min(1e-5)
        tokens = torch.einsum("bhnd,bhnm->bhmd", values, weights)
        tokens = tokens / slice_mass.unsqueeze(-1)

        query = self.to_q(tokens)
        key = self.to_k(tokens)
        value = self.to_v(tokens)
        attention = torch.softmax(query @ key.transpose(-1, -2) * self.scale, dim=-1)
        tokens = self.attention_dropout(attention) @ value

        points = torch.einsum("bhmd,bhnm->bhnd", tokens, weights)
        points = points.permute(0, 2, 1, 3).reshape(batch, n_points, self.width)
        return self.to_out(points)


class _TransformerBlock(nn.Module):
    def __init__(
        self,
        width: int,
        *,
        spatial_dims: int,
        heads: int,
        slices: int,
        kernel_size: int,
        mlp_ratio: int,
        activation: str,
        dropout: float,
    ) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(width)
        self.attention = PhysicsAttention(
            width,
            spatial_dims=spatial_dims,
            heads=heads,
            slices=slices,
            kernel_size=kernel_size,
            dropout=dropout,
        )
        self.mlp_norm = nn.LayerNorm(width)
        hidden = width * mlp_ratio
        self.mlp = nn.Sequential(
            nn.Linear(width, hidden),
            _get_activation(activation),
            nn.Dropout(dropout),
            nn.Linear(hidden, width),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor, spatial_shape: tuple[int, ...]) -> Tensor:
        x = x + self.attention(self.attention_norm(x), spatial_shape)
        return x + self.mlp(self.mlp_norm(x))


class _Transolver(nn.Module):
    def __init__(self, cfg: Any, *, spatial_dims: int) -> None:
        super().__init__()
        self.spatial_dims = spatial_dims
        self.in_channels = int(getattr(cfg, "in_channels", 0) or 1)
        self.out_channels = int(getattr(cfg, "out_channels", 1) or 1)
        self.width = int(cfg.width)
        self.ref = int(cfg.ref)
        self.unified_pos = bool(cfg.unified_pos)
        position_dim = self.ref**spatial_dims if self.unified_pos else spatial_dims
        input_dim = self.in_channels + position_dim

        self.preprocess = nn.Sequential(
            nn.Linear(input_dim, self.width * 2),
            _get_activation(str(cfg.activation)),
            nn.Linear(self.width * 2, self.width),
        )
        self.blocks = nn.ModuleList(
            [
                _TransformerBlock(
                    self.width,
                    spatial_dims=spatial_dims,
                    heads=int(cfg.n_heads),
                    slices=int(cfg.slice_num),
                    kernel_size=int(cfg.attention_kernel),
                    mlp_ratio=int(cfg.mlp_ratio),
                    activation=str(cfg.activation),
                    dropout=float(cfg.dropout),
                )
                for _ in range(int(cfg.n_layers))
            ]
        )
        self.output_norm = nn.LayerNorm(self.width)
        self.output = nn.Linear(self.width, self.out_channels)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        # Pure-torch counterpart of timm.trunc_normal_ in the official model.
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def _positions(
        self,
        spatial_shape: tuple[int, ...],
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> Tensor:
        axes = [torch.linspace(0.0, 1.0, n, dtype=dtype, device=device) for n in spatial_shape]
        points = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(
            -1, self.spatial_dims
        )
        if not self.unified_pos:
            return points
        ref_axis = torch.linspace(0.0, 1.0, self.ref, dtype=dtype, device=device)
        refs = torch.stack(
            torch.meshgrid(*([ref_axis] * self.spatial_dims), indexing="ij"), dim=-1
        ).reshape(-1, self.spatial_dims)
        # The Darcy reference code embeds each point by its distances to an
        # 8^d regular reference grid.
        return torch.cdist(points.float(), refs.float()).to(dtype=dtype)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != self.spatial_dims + 2:
            raise ValueError(
                f"Expected a {self.spatial_dims}D channel-first field, got {tuple(x.shape)}"
            )
        if x.shape[1] != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} input channels, got {x.shape[1]}")
        batch = x.shape[0]
        spatial_shape = tuple(x.shape[-self.spatial_dims :])
        values = x.flatten(start_dim=2).transpose(1, 2)
        positions = self._positions(spatial_shape, dtype=x.dtype, device=x.device)
        positions = positions.unsqueeze(0).expand(batch, -1, -1)
        hidden = self.preprocess(torch.cat((positions, values), dim=-1))
        for block in self.blocks:
            hidden = block(hidden, spatial_shape)
        output = self.output(self.output_norm(hidden)).transpose(1, 2)
        return output.reshape(batch, self.out_channels, *spatial_shape)


@register_model("transolver1d")
class Transolver1d(_Transolver):
    def __init__(self, cfg: Any) -> None:
        super().__init__(cfg, spatial_dims=1)


@register_model("transolver2d")
class Transolver2d(_Transolver):
    def __init__(self, cfg: Any) -> None:
        super().__init__(cfg, spatial_dims=2)
