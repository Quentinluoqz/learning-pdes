"""Tests for dataset loading, transforms, and samplers.

Validates that:
    1. Datasets can be instantiated (with placeholder tensors if no data on disk).
    2. Transforms produce correct output shapes.
    3. Fractional subsetting produces the expected number of samples.

Run with: pytest tests/test_data.py -v
"""

from __future__ import annotations

import torch

from src.config import DataConfig
from src.data.samplers import create_fractional_subset, create_fractional_subsets
from src.data.transforms import (
    AddGaussianNoise,
    Compose,
    ResizeGrid,
    SubsampleGrid,
    build_transforms,
)

# ---------------------------------------------------------------------------
# Transforms
# ---------------------------------------------------------------------------


class TestAddGaussianNoise:
    def test_no_noise(self):
        tf = AddGaussianNoise(std=0.0)
        x = torch.zeros(64)
        y = torch.ones(64)
        x2, y2 = tf(x, y)
        assert torch.allclose(x2, x)
        assert torch.allclose(y2, y)

    def test_noise_changes_input(self):
        tf = AddGaussianNoise(std=0.1)
        x = torch.zeros(1000)
        y = torch.ones(1000)
        x2, y2 = tf(x, y)
        assert not torch.allclose(x2, x, atol=1e-6)
        assert torch.allclose(y2, y)  # on_target=False by default

    def test_noise_on_target(self):
        tf = AddGaussianNoise(std=0.1, on_target=True)
        x = torch.zeros(1000)
        y = torch.ones(1000)
        _, y2 = tf(x, y)
        assert not torch.allclose(y2, y, atol=1e-6)


class TestSubsampleGrid:
    def test_noop(self):
        tf = SubsampleGrid(factor=1)
        x = torch.randn(64)
        y = torch.randn(64)
        x2, y2 = tf(x, y)
        assert x2.shape == (64,)

    def test_1d(self):
        tf = SubsampleGrid(factor=2)
        x = torch.randn(64)
        x2, _ = tf(x, x)
        assert x2.shape == (32,)

    def test_2d(self):
        tf = SubsampleGrid(factor=4)
        x = torch.randn(64, 64)
        x2, _ = tf(x, x)
        assert x2.shape == (16, 16)


class TestResizeGrid:
    def test_1d_upsample(self):
        tf = ResizeGrid(target_size=128)
        x = torch.randn(64)
        x2, _ = tf(x, x)
        assert x2.shape == (128,)

    def test_2d_upsample(self):
        tf = ResizeGrid(target_size=(32, 32))
        x = torch.randn(16, 16)
        x2, _ = tf(x, x)
        assert x2.shape == (32, 32)

    def test_noop(self):
        tf = ResizeGrid(target_size=64)
        x = torch.randn(64)
        x2, _ = tf(x, x)
        assert x2.shape == (64,)


class TestCompose:
    def test_chain(self):
        tf = Compose([AddGaussianNoise(std=0.0), SubsampleGrid(factor=2)])
        x = torch.randn(64)
        x2, _ = tf(x, x)
        assert x2.shape == (32,)


class TestBuildTransforms:
    def test_no_transforms(self):
        cfg = DataConfig()
        assert build_transforms(cfg) is None

    def test_with_noise(self):
        cfg = DataConfig(noise_std=0.05)
        tf = build_transforms(cfg)
        assert tf is not None
        x = torch.randn(64)
        x2, _ = tf(x, x)
        assert x2.shape == (64,)

    def test_noise_is_clean_on_test_by_default(self):
        assert build_transforms(DataConfig(noise_std=0.05), split="test") is None

    def test_noise_can_be_enabled_for_test_explicitly(self):
        assert (
            build_transforms(DataConfig(noise_std=0.05, noise_on_test=True), split="test")
            is not None
        )


# ---------------------------------------------------------------------------
# Samplers
# ---------------------------------------------------------------------------


class TestSamplers:
    def _make_dummy_dataset(self, n=100):
        class _DS(torch.utils.data.Dataset):
            def __init__(self, n):
                self.data = torch.randn(n, 64)

            def __len__(self):
                return len(self.data)

            def __getitem__(self, idx):
                return self.data[idx], self.data[idx]

        return _DS(n)

    def test_full_fraction(self):
        ds = self._make_dummy_dataset(100)
        sub = create_fractional_subset(ds, fraction=1.0)
        assert len(sub) == 100

    def test_half_fraction(self):
        ds = self._make_dummy_dataset(100)
        sub = create_fractional_subset(ds, fraction=0.5, seed=0)
        assert len(sub) == 50

    def test_deterministic(self):
        ds = self._make_dummy_dataset(100)
        s1 = create_fractional_subset(ds, fraction=0.25, seed=42)
        s2 = create_fractional_subset(ds, fraction=0.25, seed=42)
        assert s1.indices == s2.indices

    def test_nested_subsets(self):
        ds = self._make_dummy_dataset(100)
        subs = create_fractional_subsets(ds, [0.25, 0.50, 1.0], seed=42)
        # Smaller subset should be a prefix of larger
        assert set(subs[0.25].indices).issubset(set(subs[0.50].indices))
        assert set(subs[0.50].indices).issubset(set(subs[1.0].indices))
