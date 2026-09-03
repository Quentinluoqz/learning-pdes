"""Low-precision regression tests for FNO spectral convolutions."""

from __future__ import annotations

import pytest
import torch

from src.models.layers import SpectralConv1d, SpectralConv2d


@pytest.mark.parametrize(
    ("layer", "shape"),
    [
        (SpectralConv1d(2, 3, modes=4), (2, 2, 16)),
        (SpectralConv2d(2, 3, modes1=4, modes2=4), (2, 2, 16, 16)),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_spectral_convolution_supports_low_precision_input(
    layer: torch.nn.Module,
    shape: tuple[int, ...],
    dtype: torch.dtype,
) -> None:
    """FFT runs in float32 while the FNO residual path stays low precision."""
    x = torch.randn(*shape, dtype=dtype, requires_grad=True)

    output = layer(x)

    assert output.shape[0] == shape[0]
    assert output.shape[1] == 3
    assert output.shape[2:] == shape[2:]
    assert output.dtype == dtype

    output.float().square().mean().backward()
    assert x.grad is not None
    assert all(parameter.grad is not None for parameter in layer.parameters())
