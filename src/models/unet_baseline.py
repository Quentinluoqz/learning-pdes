"""U-Net baseline for 1-D and 2-D PDE solution-operator learning.

This is a standard encoder-decoder architecture with skip connections,
serving as a non-spectral baseline.  It isolates the contribution of
Fourier layers by comparing against a purely convolutional architecture.

Architecture
------------
    Encoder: N × (Conv + activation) with stride-2 downsampling
    Bottleneck: Conv at lowest resolution
    Decoder: N × (Upsample + Conv + skip connection)
    Head: 1×1 conv to output channels

Tensor shapes (1-D)
--------------------
    input  : ``(batch, 1, n_x)``
    output : ``(batch, 1, n_x)``

Tensor shapes (2-D)
--------------------
    input  : ``(batch, 1, n_x, n_y)``
    output : ``(batch, 1, n_x, n_y)``
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from src.models.layers import _get_activation
from src.registry import register_model


class ConvBlock1d(nn.Module):
    """Two consecutive 1-D convolutions with activation and optional batch-norm.

    Shapes:
        input  : ``(batch, in_ch, n)``
        output : ``(batch, out_ch, n)``
    """

    def __init__(self, in_ch: int, out_ch: int, activation: nn.Module, use_bn: bool = True) -> None:
        super().__init__()
        layers = [
            nn.Conv1d(in_ch, out_ch, kernel_size=3, padding=1),
            activation,
            nn.Conv1d(out_ch, out_ch, kernel_size=3, padding=1),
            activation,
        ]
        if use_bn:
            layers.insert(1, nn.BatchNorm1d(out_ch))
            layers.insert(4, nn.BatchNorm1d(out_ch))
        self.block = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class ConvBlock2d(nn.Module):
    """Two consecutive 2-D convolutions with activation and optional batch-norm.

    Shapes:
        input  : ``(batch, in_ch, h, w)``
        output : ``(batch, out_ch, h, w)``
    """

    def __init__(self, in_ch: int, out_ch: int, activation: nn.Module, use_bn: bool = True) -> None:
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            activation,
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            activation,
        ]
        if use_bn:
            layers.insert(1, nn.BatchNorm2d(out_ch))
            layers.insert(4, nn.BatchNorm2d(out_ch))
        self.block = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


@register_model("unet")
class UNetBaseline(nn.Module):
    """U-Net baseline supporting both 1-D and 2-D inputs.

    The spatial dimensionality is inferred from the first forward call
    so the same class handles Burgers (1-D) and Darcy (2-D).

    Args:
        cfg: ModelConfig with attributes:
            - ``width``: Base channel count (doubled at each encoder level).
            - ``n_layers``: Number of encoder/decoder levels.
            - ``activation``: Activation function name.

    Shapes:
        input  : ``(B, 1, n_x)`` or ``(B, 1, n_x, n_y)``
        output : ``(B, 1, n_x)`` or ``(B, 1, n_x, n_y)``
    """

    def __init__(self, cfg: Any) -> None:
        super().__init__()
        self.n_layers = cfg.n_layers
        self.activation = _get_activation(cfg.activation)
        base_ch = cfg.width
        self.in_channels = getattr(cfg, "in_channels", 0) or 1
        self.out_channels = getattr(cfg, "out_channels", 1) or 1

        # Channel progression: [base, 2*base, 4*base, ...]
        chs = [base_ch * (2**i) for i in range(cfg.n_layers + 1)]

        # Placeholders — actual conv blocks are created on first forward
        # to support both 1-D and 2-D.
        self.encoder_blocks = nn.ModuleList()
        self.decoder_blocks = nn.ModuleList()
        self.pool = None
        self.upsample = None
        self.head = None
        self._built = False
        self._chs = chs
        self._dim: int | None = None

    def _build(self, spatial_dim: int, device: torch.device) -> None:
        """Build conv blocks once spatial dimensionality is known."""
        Conv = ConvBlock1d if spatial_dim == 1 else ConvBlock2d
        Pool = nn.MaxPool1d if spatial_dim == 1 else nn.MaxPool2d
        self.pool = Pool(kernel_size=2)

        base = self._chs[0]
        n = self.n_layers
        # Encoder channel sizes: [base, base*2, ..., base*2^(n-1)]
        enc_chs = [base * (2**i) for i in range(n)]

        # Encoder
        in_ch = self.in_channels
        for out_ch in enc_chs:
            self.encoder_blocks.append(Conv(in_ch, out_ch, self.activation))
            in_ch = out_ch

        # Bottleneck (preserves channel count)
        self.bottleneck = Conv(enc_chs[-1], enc_chs[-1], self.activation)

        # Decoder (reverse order)
        for i in range(n - 1, -1, -1):
            skip_ch = enc_chs[i]
            up_ch = enc_chs[i + 1] if i + 1 < n else enc_chs[-1]
            self.decoder_blocks.append(Conv(up_ch + skip_ch, skip_ch, self.activation))

        # 1×1 output conv
        if spatial_dim == 1:
            self.head = nn.Conv1d(enc_chs[0], self.out_channels, kernel_size=1)
        else:
            self.head = nn.Conv2d(enc_chs[0], self.out_channels, kernel_size=1)

        self._dim = spatial_dim
        self._built = True

        # Lazy-created layers do not exist when model.to(device) runs.
        # Place them explicitly on the triggering input's device.
        self.to(device)

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: Input tensor of shape ``(B, 1, n_x)`` (1-D) or
               ``(B, 1, n_x, n_y)`` (2-D).

        Returns:
            Predicted field of same shape as input.
        """
        spatial_dim = x.ndim - 2
        if not self._built:
            self._build(spatial_dim, x.device)

        # Encoder path with skip connections
        skips: list[Tensor] = []
        h = x
        for enc in self.encoder_blocks:
            h = enc(h)
            skips.append(h)
            h = self.pool(h)

        # Bottleneck
        h = self.bottleneck(h)

        # Decoder path
        for i, dec in enumerate(self.decoder_blocks):
            # Upsample to match skip connection size
            if self._dim == 1:
                h = F.interpolate(
                    h, size=skips[-(i + 1)].shape[-1], mode="linear", align_corners=False
                )
            else:
                h = F.interpolate(
                    h, size=skips[-(i + 1)].shape[-2:], mode="bilinear", align_corners=False
                )
            h = torch.cat([h, skips[-(i + 1)]], dim=1)
            h = dec(h)

        return self.head(h)
