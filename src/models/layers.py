"""Shared neural-network building blocks for FNO, DeepONet, and U-Net.

This module contains reusable layers that are imported by the concrete
model implementations in sibling files.  Keeping them here avoids duplication
and ensures consistent initialisation.

All layers follow PyTorch conventions: input tensors come first, batch
dimension is always dim-0, and channel dimension is dim-1 (for conv-like ops).
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

# ---------------------------------------------------------------------------
# Fourier spectral layers (core of FNO)
# ---------------------------------------------------------------------------


class SpectralConv1d(nn.Module):
    """1-D Fourier spectral convolution layer.

    Applies a complex-valued linear transform to the top-k Fourier modes
    of the input, then inverse-transforms back to physical space.

    Shapes:
        input  : ``(batch, in_channels, n_x)``
        output : ``(batch, out_channels, n_x)``

    Args:
        in_channels: Number of input channels.
        out_channels: Number of output channels.
        modes: Number of Fourier modes to retain (1 <= modes <= n_x // 2 + 1).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        modes: int,
        weight_init: str = "normal",
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes = modes

        # Complex-valued weights for each retained mode.
        # Shape: (in_channels, out_channels, modes) stored as real with last dim = 2.
        scale = 1 / (in_channels * out_channels)
        if weight_init == "normal":
            weights = torch.randn(in_channels, out_channels, modes, dtype=torch.cfloat)
        elif weight_init == "uniform":
            weights = torch.rand(in_channels, out_channels, modes, dtype=torch.cfloat)
        else:
            raise ValueError(f"Unknown spectral weight initialisation: {weight_init!r}")
        self.weights = nn.Parameter(scale * weights)

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: Input tensor of shape ``(batch, in_channels, n_x)``.

        Returns:
            Output tensor of shape ``(batch, out_channels, n_x)``.
        """
        batch, _, n_x = x.shape
        input_dtype = x.dtype

        # cuFFT/torch.fft does not support float16 or bfloat16 inputs.  FNO
        # still benefits from autocast in its pointwise convolutions, but the
        # spectral transform itself must run in float32.  Cast the physical
        # result back so the surrounding FNO block remains in the autocast
        # dtype instead of promoting the whole residual path to float32.
        fft_input = x.float() if input_dtype in {torch.float16, torch.bfloat16} else x

        # Forward FFT along spatial dim → (batch, in_channels, n_x//2+1) complex
        x_ft = torch.fft.rfft(fft_input, dim=-1)

        # Multiply retained modes by learned complex weights
        n_modes = min(self.modes, n_x // 2 + 1)
        out_ft = torch.zeros(
            batch, self.out_channels, n_x // 2 + 1, dtype=torch.cfloat, device=x.device
        )
        out_ft[:, :, :n_modes] = torch.einsum(
            "bix,iox->box", x_ft[:, :, :n_modes], self.weights[:, :, :n_modes]
        )

        # Inverse FFT back to physical space
        output = torch.fft.irfft(out_ft, n=n_x, dim=-1)
        return output.to(dtype=input_dtype)


class SpectralConv2d(nn.Module):
    """2-D Fourier spectral convolution layer.

    Applies complex-valued linear transforms to the top-k1 × k2 Fourier
    modes of the input in both spatial dimensions.

    Shapes:
        input  : ``(batch, in_channels, n_x, n_y)``
        output : ``(batch, out_channels, n_x, n_y)``

    Args:
        in_channels: Number of input channels.
        out_channels: Number of output channels.
        modes1: Number of Fourier modes along x (axis -2).
        modes2: Number of Fourier modes along y (axis -1).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        modes1: int,
        modes2: int,
        weight_init: str = "normal",
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2

        scale = 1 / (in_channels * out_channels)
        if weight_init == "normal":
            factory = torch.randn
        elif weight_init == "uniform":
            factory = torch.rand
        else:
            raise ValueError(f"Unknown spectral weight initialisation: {weight_init!r}")
        self.weights1 = nn.Parameter(
            scale * factory(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat)
        )
        self.weights2 = nn.Parameter(
            scale * factory(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat)
        )

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: Input tensor of shape ``(batch, in_channels, n_x, n_y)``.

        Returns:
            Output tensor of shape ``(batch, out_channels, n_x, n_y)``.
        """
        batch, _, n_x, n_y = x.shape
        input_dtype = x.dtype
        fft_input = x.float() if input_dtype in {torch.float16, torch.bfloat16} else x

        # 2D FFT → (batch, in_channels, n_x, n_y//2+1) complex
        x_ft = torch.fft.rfft2(fft_input, dim=(-2, -1))

        modes1 = min(self.modes1, n_x // 2)
        modes2 = min(self.modes2, n_y // 2 + 1)
        out_ft = torch.zeros(
            batch, self.out_channels, n_x, n_y // 2 + 1, dtype=torch.cfloat, device=x.device
        )

        # Upper modes: multiply top-left block
        out_ft[:, :, :modes1, :modes2] = torch.einsum(
            "bixy,ioxy->boxy",
            x_ft[:, :, :modes1, :modes2],
            self.weights1[:, :, :modes1, :modes2],
        )

        # Lower modes: multiply bottom-left block
        out_ft[:, :, -modes1:, :modes2] = torch.einsum(
            "bixy,ioxy->boxy",
            x_ft[:, :, -modes1:, :modes2],
            self.weights2[:, :, :modes1, :modes2],
        )

        output = torch.fft.irfft2(out_ft, s=(n_x, n_y), dim=(-2, -1))
        return output.to(dtype=input_dtype)


# ---------------------------------------------------------------------------
# FNO block: spectral conv + local linear + activation
# ---------------------------------------------------------------------------


class FNOBlock1d(nn.Module):
    """One FNO layer: SpectralConv1d + 1×1 conv + activation.

    Shapes:
        input  : ``(batch, width, n_x)``
        output : ``(batch, width, n_x)``

    Args:
        width: Channel width (same in and out).
        modes: Number of Fourier modes.
        activation: Activation function instance.
    """

    def __init__(
        self,
        width: int,
        modes: int,
        activation: nn.Module,
        weight_init: str = "normal",
    ) -> None:
        super().__init__()
        self.spectral = SpectralConv1d(width, width, modes, weight_init=weight_init)
        self.local = nn.Conv1d(width, width, kernel_size=1)
        self.activation = activation

    def forward(self, x: Tensor) -> Tensor:
        return self.activation(self.spectral(x) + self.local(x))


class FNOBlock2d(nn.Module):
    """One FNO layer: SpectralConv2d + 1×1 conv + activation.

    Shapes:
        input  : ``(batch, width, n_x, n_y)``
        output : ``(batch, width, n_x, n_y)``

    Args:
        width: Channel width.
        modes: Number of Fourier modes (applied to both spatial dims).
        activation: Activation function instance.
    """

    def __init__(
        self,
        width: int,
        modes: int,
        activation: nn.Module,
        weight_init: str = "normal",
    ) -> None:
        super().__init__()
        self.spectral = SpectralConv2d(width, width, modes, modes, weight_init=weight_init)
        self.local = nn.Conv2d(width, width, kernel_size=1)
        self.activation = activation

    def forward(self, x: Tensor) -> Tensor:
        return self.activation(self.spectral(x) + self.local(x))


# ---------------------------------------------------------------------------
# MLP building block (for DeepONet and general use)
# ---------------------------------------------------------------------------


class MLP(nn.Module):
    """Simple multi-layer perceptron with configurable activation and optional dropout.

    Shapes:
        input  : ``(batch, in_features)``
        output : ``(batch, out_features)``

    Args:
        in_features: Input dimension.
        hidden_width: Hidden-layer width.
        out_features: Output dimension.
        n_layers: Number of hidden layers (total linear layers = n_layers + 1).
        activation: Activation name. One of {"gelu", "relu", "tanh"}.
        dropout: Dropout probability.
    """

    def __init__(
        self,
        in_features: int,
        hidden_width: int,
        out_features: int,
        n_layers: int = 3,
        activation: str = "gelu",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        act_fn = _get_activation(activation)
        layers: list[nn.Module] = []
        dim_in = in_features
        for _ in range(n_layers):
            layers.extend([nn.Linear(dim_in, hidden_width), act_fn])
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            dim_in = hidden_width
        layers.append(nn.Linear(dim_in, out_features))
        self.net = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: ``(batch, in_features)``

        Returns:
            ``(batch, out_features)``
        """
        return self.net(x)


# ---------------------------------------------------------------------------
# Activation helper
# ---------------------------------------------------------------------------


def _get_activation(name: str) -> nn.Module:
    """Return an activation module by name.

    Args:
        name: One of {"gelu", "relu", "tanh"}.

    Returns:
        Corresponding ``nn.Module`` instance.

    Raises:
        ValueError: If name is not recognised.
    """
    activations = {
        "gelu": nn.GELU(),
        "relu": nn.ReLU(),
        "tanh": nn.Tanh(),
    }
    if name not in activations:
        raise ValueError(f"Unknown activation '{name}'. Choose from {list(activations.keys())}")
    return activations[name]
