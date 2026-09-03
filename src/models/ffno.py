"""Factorized Fourier Neural Operators for 1-D and 2-D regular grids.

This is a clean PyTorch rewrite of the separable spectral layer and improved
residual path from Tran et al., ICLR 2023.  Structural details were checked
against ``alasdairtran/fourierflow`` commit
``82d1689e02c95f7656a7eaa1d88d0ab407b2483d`` (notably
``fourierflow/modules/factorized_fno/grid_2d.py`` and ``feedforward.py``).
No source file or optional third-party dependency is copied into this project.

The important distinction from an ordinary FNO block is that each spatial
axis is transformed independently, the spectral matrices can be shared by all
depths, and every layer feeds a learned backcast through ``x = x + backcast``.
"""

from __future__ import annotations

from typing import Any, Iterable

import torch
import torch.nn as nn
from torch import Tensor

from src.models.layers import _get_activation
from src.registry import register_model


def _linear(in_features: int, out_features: int, weight_norm: bool) -> nn.Module:
    layer = nn.Linear(in_features, out_features)
    if weight_norm:
        # The official implementation uses torch's weight-normalisation
        # reparameterisation.  The parametrizations API is its maintained,
        # pure-torch equivalent.
        return nn.utils.parametrizations.weight_norm(layer)
    return layer


class _FeedForward(nn.Module):
    """Paper backcast MLP: expand, activate, then project to hidden width."""

    def __init__(
        self,
        width: int,
        factor: int,
        n_layers: int,
        activation: str,
        dropout: float,
        weight_norm: bool,
        layer_norm: bool,
    ) -> None:
        super().__init__()
        if n_layers < 1:
            raise ValueError("ff_layers must be at least 1")
        modules: list[nn.Module] = []
        hidden = width * factor
        for index in range(n_layers):
            in_dim = width if index == 0 else hidden
            out_dim = width if index == n_layers - 1 else hidden
            modules.append(_linear(in_dim, out_dim, weight_norm))
            modules.append(nn.Dropout(dropout))
            if index < n_layers - 1:
                modules.append(_get_activation(activation))
        if layer_norm:
            modules.append(nn.LayerNorm(width))
        self.net = nn.Sequential(*modules)

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


def _complex_weight(width: int, modes: int, gain: float) -> nn.Parameter:
    # Xavier is applied to a real (..., 2) view, matching the scale of the
    # official implementation while retaining native complex arithmetic.
    value = torch.empty(width, width, modes, 2)
    nn.init.xavier_normal_(value, gain=gain)
    # Retain the official real/imaginary pair representation so ordinary
    # parameter counts reflect both learned scalar degrees of freedom.
    return nn.Parameter(value)


class _SeparableSpectralTransform(nn.Module):
    """Apply one learned 1-D Fourier transform independently along each axis."""

    def __init__(self, weights: Iterable[nn.Parameter], modes: int) -> None:
        super().__init__()
        # Parameters are owned by the parent FFNO module.  A plain tuple keeps
        # shared tensors from being registered once per depth.
        self.__dict__["_shared_weights"] = tuple(weights)
        self.modes = modes

    @property
    def weights(self) -> tuple[nn.Parameter, ...]:
        return self.__dict__["_shared_weights"]

    def _axis_transform(self, x: Tensor, axis: int, weight: Tensor) -> Tensor:
        input_dtype = x.dtype
        fft_input = x.float() if input_dtype in {torch.float16, torch.bfloat16} else x
        x_ft = torch.fft.rfft(fft_input, dim=axis, norm="ortho")
        n_modes = min(self.modes, x_ft.shape[axis])
        out_ft = torch.zeros_like(x_ft)
        source = x_ft.narrow(axis, 0, n_modes)
        retained_weight = torch.view_as_complex(weight[:, :, :n_modes].contiguous())
        # Move the transformed spatial axis to the end. Other grid axes are
        # batch-like dimensions for the shared channel-mixing matrix.
        source = source.movedim(axis, -1)
        mixed = torch.einsum("bi...k,iok->bo...k", source, retained_weight)
        out_ft.narrow(axis, 0, n_modes).copy_(mixed.movedim(-1, axis))
        output = torch.fft.irfft(out_ft, n=x.shape[axis], dim=axis, norm="ortho")
        return output.to(dtype=input_dtype)

    def forward(self, x: Tensor) -> Tensor:
        outputs = [
            self._axis_transform(x, axis=2 + index, weight=weight)
            for index, weight in enumerate(self.weights)
        ]
        return torch.stack(outputs, dim=0).sum(dim=0)


class _FFNOBlock(nn.Module):
    def __init__(
        self,
        shared_weights: Iterable[nn.Parameter],
        *,
        width: int,
        modes: int,
        factor: int,
        ff_layers: int,
        activation: str,
        dropout: float,
        ff_weight_norm: bool,
        layer_norm: bool,
    ) -> None:
        super().__init__()
        self.spectral = _SeparableSpectralTransform(shared_weights, modes)
        self.backcast = _FeedForward(
            width,
            factor,
            ff_layers,
            activation,
            dropout,
            ff_weight_norm,
            layer_norm,
        )

    def forward(self, x: Tensor) -> Tensor:
        # Feed-forward is applied after the factorized Fourier transform; the
        # caller owns the improved inter-layer residual connection.
        channels_last = self.spectral(x).movedim(1, -1)
        return self.backcast(channels_last).movedim(-1, 1)


class _FFNO(nn.Module):
    def __init__(self, cfg: Any, *, spatial_dims: int) -> None:
        super().__init__()
        width = int(cfg.width)
        modes = int(cfg.modes)
        n_layers = int(cfg.n_layers)
        in_channels = int(getattr(cfg, "in_channels", 0) or 1)
        out_channels = int(getattr(cfg, "out_channels", 1) or 1)
        self.spatial_dims = spatial_dims
        self.add_grid = bool(getattr(cfg, "add_grid", True))
        self.grid_domain_end = float(getattr(cfg, "grid_domain_end", 1.0))

        lift_in = in_channels + spatial_dims * int(self.add_grid)
        self.lift = _linear(lift_in, width, bool(cfg.ff_weight_norm))
        self.input_dropout = nn.Dropout(float(cfg.input_dropout))

        gain = float(cfg.spectral_gain)
        if bool(cfg.share_weight):
            self.shared_weights = nn.ParameterList(
                [_complex_weight(width, modes, gain) for _ in range(spatial_dims)]
            )
            layer_weights = [self.shared_weights for _ in range(n_layers)]
        else:
            self.layer_weights = nn.ModuleList(
                [
                    nn.ParameterList(
                        [_complex_weight(width, modes, gain) for _ in range(spatial_dims)]
                    )
                    for _ in range(n_layers)
                ]
            )
            layer_weights = list(self.layer_weights)

        self.blocks = nn.ModuleList(
            [
                _FFNOBlock(
                    weights,
                    width=width,
                    modes=modes,
                    factor=int(cfg.ff_factor),
                    ff_layers=int(cfg.ff_layers),
                    activation=str(cfg.activation),
                    dropout=float(cfg.dropout),
                    ff_weight_norm=bool(cfg.ff_weight_norm),
                    layer_norm=bool(cfg.layer_norm),
                )
                for weights in layer_weights
            ]
        )
        self.project = nn.Sequential(
            _linear(width, 128, bool(cfg.ff_weight_norm)),
            _linear(128, out_channels, bool(cfg.ff_weight_norm)),
        )

    def _grid(self, x: Tensor) -> Tensor:
        axes = [
            torch.linspace(
                0.0,
                self.grid_domain_end,
                size,
                dtype=x.dtype,
                device=x.device,
            )
            for size in x.shape[-self.spatial_dims :]
        ]
        mesh = torch.meshgrid(*axes, indexing="ij")
        return torch.stack(mesh, dim=0).unsqueeze(0).expand(x.shape[0], -1, *mesh[0].shape)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != self.spatial_dims + 2:
            raise ValueError(
                f"Expected a {self.spatial_dims}D channel-first field, got {tuple(x.shape)}"
            )
        if self.add_grid:
            x = torch.cat((x, self._grid(x)), dim=1)
        x = self.input_dropout(self.lift(x.movedim(1, -1))).movedim(-1, 1)
        backcast = x
        for block in self.blocks:
            backcast = block(x)
            x = x + backcast
        # The non-forked official path projects the final layer's backcast,
        # rather than the accumulated residual state.
        return self.project(backcast.movedim(1, -1)).movedim(-1, 1)


@register_model("ffno1d")
class FFNO1d(_FFNO):
    def __init__(self, cfg: Any) -> None:
        super().__init__(cfg, spatial_dims=1)


@register_model("ffno2d")
class FFNO2d(_FFNO):
    def __init__(self, cfg: Any) -> None:
        super().__init__(cfg, spatial_dims=2)
