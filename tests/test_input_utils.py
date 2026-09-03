"""Tests for shared model input-shape utilities."""

from __future__ import annotations

import torch

from src.models.input_utils import ensure_batch_channel_first


def test_1d_batch_gets_channel_dim():
    x = torch.randn(4, 64)
    y = torch.randn(4, 64)
    x2, y2 = ensure_batch_channel_first(x, y)
    assert x2.shape == (4, 1, 64)
    assert y2.shape == (4, 1, 64)


def test_2d_batch_gets_channel_dim():
    x = torch.randn(4, 32, 32)
    y = torch.randn(4, 32, 32)
    x2, y2 = ensure_batch_channel_first(x, y)
    assert x2.shape == (4, 1, 32, 32)
    assert y2.shape == (4, 1, 32, 32)


def test_existing_channel_dim_is_preserved():
    x = torch.randn(4, 1, 64)
    y = torch.randn(4, 1, 64)
    x2, y2 = ensure_batch_channel_first(x, y)
    assert x2.shape == x.shape
    assert y2.shape == y.shape


def test_multi_channel_2d_input_is_preserved():
    x = torch.randn(4, 10, 16, 16)
    y = torch.randn(4, 16, 16)
    x2, y2 = ensure_batch_channel_first(x, y)
    assert x2.shape == (4, 10, 16, 16)
    assert y2.shape == (4, 1, 16, 16)
