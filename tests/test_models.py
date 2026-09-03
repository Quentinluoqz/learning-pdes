"""Smoke tests for all model architectures.

Validates that:
    1. Each model can be instantiated from a ModelConfig.
    2. Forward pass produces the expected output shape.
    3. Gradients flow correctly (backward pass does not crash).
    4. Parameter count is non-zero.

Run with: pytest tests/test_models.py -v
"""

from __future__ import annotations

import pytest
import torch

import src.models  # noqa: F401 — triggers @register_model decorators
from src.config import DataConfig, ModelConfig
from src.registry import build_model, list_models, resolve_model_config

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def cfg_1d() -> ModelConfig:
    return ModelConfig(name="fno1d", width=16, modes=8, n_layers=2)


@pytest.fixture
def cfg_2d() -> ModelConfig:
    return ModelConfig(name="fno2d", width=16, modes=8, n_layers=2)


@pytest.fixture
def cfg_deeponet() -> ModelConfig:
    return ModelConfig(
        name="deeponet",
        width=32,
        branch_width=32,
        trunk_width=32,
        branch_layers=2,
        trunk_layers=2,
        n_layers=2,
    )


@pytest.fixture
def cfg_unet() -> ModelConfig:
    return ModelConfig(name="unet", width=16, n_layers=2)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


def test_registry_has_all_models():
    models = list_models()
    assert "fno" in models
    assert "fno1d" in models
    assert "fno2d" in models
    assert "deeponet" in models
    assert "unet" in models


def test_fno_family_resolves_by_pde():
    cfg = ModelConfig(name="fno", width=16, modes=8, n_layers=2)
    burgers_cfg = DataConfig(pde="burgers_1d")
    darcy_cfg = DataConfig(pde="darcy_2d")
    assert resolve_model_config(cfg, burgers_cfg).name == "fno1d"
    assert resolve_model_config(cfg, darcy_cfg).name == "fno2d"
    assert type(build_model(cfg, burgers_cfg)).__name__ == "FNO1d"
    assert type(build_model(cfg, darcy_cfg)).__name__ == "FNO2d"


# ---------------------------------------------------------------------------
# FNO-1D
# ---------------------------------------------------------------------------


class TestFNO1d:
    def test_forward_shape(self, cfg_1d):
        model = build_model(cfg_1d)
        x = torch.randn(2, 1, 64)
        y = model(x)
        assert y.shape == (2, 1, 64), f"Expected (2,1,64), got {y.shape}"

    def test_backward(self, cfg_1d):
        model = build_model(cfg_1d)
        x = torch.randn(2, 1, 64)
        y = model(x)
        y.sum().backward()
        for p in model.parameters():
            if p.requires_grad:
                assert p.grad is not None

    def test_different_resolutions(self, cfg_1d):
        model = build_model(cfg_1d)
        for res in [32, 64, 128]:
            x = torch.randn(1, 1, res)
            y = model(x)
            assert y.shape == (1, 1, res)


# ---------------------------------------------------------------------------
# FNO-2D
# ---------------------------------------------------------------------------


class TestFNO2d:
    def test_forward_shape(self, cfg_2d):
        model = build_model(cfg_2d)
        x = torch.randn(2, 1, 32, 32)
        y = model(x)
        assert y.shape == (2, 1, 32, 32), f"Expected (2,1,32,32), got {y.shape}"

    def test_backward(self, cfg_2d):
        model = build_model(cfg_2d)
        x = torch.randn(2, 1, 32, 32)
        y = model(x)
        y.sum().backward()

    def test_different_resolutions(self, cfg_2d):
        model = build_model(cfg_2d)
        for res in [16, 32, 64]:
            x = torch.randn(1, 1, res, res)
            y = model(x)
            assert y.shape == (1, 1, res, res)


# ---------------------------------------------------------------------------
# DeepONet
# ---------------------------------------------------------------------------


class TestDeepONet:
    def test_raw_forward_shape_1d(self, cfg_deeponet):
        model = build_model(cfg_deeponet)
        x = torch.randn(2, 1, 64)
        y = model(x)
        assert y.shape == (2, 1, 64)

    def test_forward_shape_1d(self, cfg_deeponet):
        from src.models.deeponet import DeepONetGrid

        model = build_model(cfg_deeponet)
        wrapper = DeepONetGrid(model, spatial_shape=(64,))
        x = torch.randn(2, 1, 64)
        y = wrapper(x)
        assert y.shape == (2, 1, 64)

    def test_forward_shape_2d(self, cfg_deeponet):
        from src.models.deeponet import DeepONetGrid

        model = build_model(cfg_deeponet)
        wrapper = DeepONetGrid(model, spatial_shape=(16, 16))
        x = torch.randn(2, 1, 16, 16)
        y = wrapper(x)
        assert y.shape == (2, 1, 16, 16)


# ---------------------------------------------------------------------------
# U-Net
# ---------------------------------------------------------------------------


class TestUNet:
    def test_forward_shape_1d(self, cfg_unet):
        model = build_model(cfg_unet)
        x = torch.randn(2, 1, 64)
        y = model(x)
        assert y.shape == (2, 1, 64)

    def test_forward_shape_2d(self, cfg_unet):
        model = build_model(cfg_unet)
        x = torch.randn(2, 1, 32, 32)
        y = model(x)
        assert y.shape == (2, 1, 32, 32)

    def test_repeated_forward_reuses_built_layers(self, cfg_unet):
        model = build_model(cfg_unet)
        x = torch.randn(2, 1, 64)
        y1 = model(x)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        y2 = model(x)
        assert y1.shape == y2.shape == (2, 1, 64)
        assert sum(p.numel() for p in model.parameters() if p.requires_grad) == n_params

    def test_lazy_build_follows_input_device(self, cfg_unet):
        """Lazy blocks must follow an input on a device selected before build."""
        model = build_model(cfg_unet).to("meta")
        x = torch.randn(2, 1, 64, device="meta")

        y = model(x)

        assert y.device.type == "meta"
        assert all(parameter.device.type == "meta" for parameter in model.parameters())


# ---------------------------------------------------------------------------
# Cross-model consistency
# ---------------------------------------------------------------------------


def test_all_models_same_param_scale():
    """Verify all models have >0 parameters (basic sanity)."""
    from src.models.deeponet import DeepONetGrid

    for name in list_models():
        if name in {"fno", "ffno", "transolver"}:
            continue
        if name in {"fno2d", "ffno2d", "transolver2d"}:
            cfg = ModelConfig(name=name, width=16, modes=8, n_layers=2)
            dummy = torch.randn(1, 1, 16, 16)
        elif name == "deeponet":
            cfg = ModelConfig(
                name=name,
                width=32,
                branch_width=32,
                trunk_width=32,
                branch_layers=2,
                trunk_layers=2,
                n_layers=2,
            )
            dummy = torch.randn(1, 1, 16)
        else:
            cfg = ModelConfig(name=name, width=16, modes=8, n_layers=2)
            dummy = torch.randn(1, 1, 16)
        model = build_model(cfg)
        if name == "deeponet":
            model = DeepONetGrid(model, spatial_shape=(16,))
        # Trigger lazy init for models that build on first forward (e.g., U-Net)
        model(dummy)
        n = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert n > 0, f"{name} has 0 parameters"
