"""Structural smoke tests for the T5 F-FNO and Transolver implementations."""

from __future__ import annotations

import pytest
import torch

from src.config import DataConfig, ModelConfig, load_config
from src.registry import build_model, list_models, resolve_model_config


@pytest.mark.parametrize(
    ("family", "pde", "shape", "implementation"),
    [
        ("ffno", "burgers_1d", (2, 1, 32), "ffno1d"),
        ("ffno", "darcy_2d", (2, 1, 16, 16), "ffno2d"),
        ("transolver", "burgers_1d", (2, 1, 32), "transolver1d"),
        ("transolver", "darcy_2d", (2, 1, 16, 16), "transolver2d"),
    ],
)
def test_modern_family_forward_backward_and_registry(
    family: str,
    pde: str,
    shape: tuple[int, ...],
    implementation: str,
) -> None:
    cfg = ModelConfig(
        name=family,
        width=16,
        modes=6,
        n_layers=2,
        n_heads=4,
        slice_num=8,
        ref=4,
        ff_weight_norm=False,
    )
    data_cfg = DataConfig(pde=pde)
    assert resolve_model_config(cfg, data_cfg).name == implementation

    model = build_model(cfg, data_cfg)
    inputs = torch.randn(shape)
    outputs = model(inputs)
    assert outputs.shape == shape

    outputs.square().mean().backward()
    mechanism_parameters = [
        parameter
        for name, parameter in model.named_parameters()
        if any(token in name for token in ("weight", "slice", "to_q", "backcast"))
    ]
    assert mechanism_parameters
    assert any(
        parameter.grad is not None and torch.count_nonzero(parameter.grad).item() > 0
        for parameter in mechanism_parameters
    )


def test_modern_aliases_are_listed() -> None:
    models = set(list_models())
    assert {"ffno", "ffno1d", "ffno2d"}.issubset(models)
    assert {"transolver", "transolver1d", "transolver2d"}.issubset(models)


@pytest.mark.parametrize("family", ["ffno", "transolver"])
def test_modern_models_follow_ns2d_history_channel_convention(family: str) -> None:
    cfg = ModelConfig(
        name=family,
        width=16,
        modes=6,
        n_layers=2,
        n_heads=4,
        slice_num=8,
        ref=4,
    )
    model = build_model(cfg, DataConfig(pde="navier_stokes_2d", t_in=10))
    assert model(torch.randn(2, 10, 16, 16)).shape == (2, 1, 16, 16)


def test_modern_model_cli_overrides_are_typed(tmp_path) -> None:
    config = tmp_path / "modern.yaml"
    config.write_text(
        """
name: modern_override_test
data: {pde: darcy_2d, resolution: 16}
model: {name: transolver, width: 32, n_heads: 4, slice_num: 8, ref: 4}
training: {epochs: 1}
""",
        encoding="utf-8",
    )
    cfg = load_config(
        config,
        overrides={
            "model.width": "48",
            "model.n_heads": "6",
            "model.slice_num": "12",
            "model.mlp_ratio": "2",
        },
    )
    assert (cfg.model.width, cfg.model.n_heads, cfg.model.slice_num, cfg.model.mlp_ratio) == (
        48,
        6,
        12,
        2,
    )
    assert resolve_model_config(cfg.model, cfg.data).name == "transolver2d"

    ffno = load_config(
        config,
        overrides={
            "model.name": "ffno",
            "model.ff_factor": "3",
            "model.ff_layers": "3",
            "model.share_weight": "false",
            "model.spectral_gain": "0.2",
        },
    )
    assert ffno.model.ff_factor == 3
    assert ffno.model.ff_layers == 3
    assert ffno.model.share_weight is False
    assert ffno.model.spectral_gain == pytest.approx(0.2)


def _paper_model_config(name: str) -> ModelConfig:
    if name == "ffno":
        return ModelConfig(
            name="ffno",
            width=64,
            modes=16,
            n_layers=24,
            activation="relu",
            add_grid=True,
            ff_factor=4,
            ff_layers=2,
            share_weight=True,
            ff_weight_norm=True,
            spectral_gain=0.1,
        )
    return ModelConfig(
        name="transolver",
        width=128,
        n_layers=8,
        n_heads=8,
        slice_num=64,
        mlp_ratio=1,
        ref=8,
        unified_pos=True,
    )


@pytest.mark.parametrize(
    ("name", "reference_count"),
    [
        # Clean-room count of the official 24-layer 2-D regular-grid recipe at
        # fourierflow commit 82d1689e... (real+imaginary scalars included).
        ("ffno", 1_072_834),
        # Published/reproduced official Darcy model scale is about 2.81 M.
        ("transolver", 2_811_000),
    ],
)
def test_paper_configuration_parameter_scale(name: str, reference_count: int) -> None:
    model = build_model(
        _paper_model_config(name),
        DataConfig(pde="darcy_official", resolution=85),
    )
    actual = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    assert actual == pytest.approx(reference_count, rel=0.20)
