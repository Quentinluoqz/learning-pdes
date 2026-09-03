"""Regression tests for the published FNO alignment protocol."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.config import DataConfig, ModelConfig, load_config
from src.data.paths import dataset_signature
from src.experiment import expand_experiment_sweep
from src.registry import (
    UnitGaussianNormalizedOperator,
    attach_unit_gaussian_stats,
    build_model,
    resolve_model_config,
)


def test_exp_m_repairs_darcy_fno_without_changing_grid_size() -> None:
    path = "configs/experiments/exp_m_validated_baseline.yaml"
    base = load_config(path)
    expanded, _ = expand_experiment_sweep(base)

    assert len(expanded) == 18
    darcy_fno_points = [point for block, point in expanded if block == "fno_darcy_paper"]
    assert len(darcy_fno_points) == 3
    for point in darcy_fno_points:
        cfg = load_config(path, overrides=point)
        assert (cfg.data.pde, cfg.data.resolution, cfg.data.n_train, cfg.data.n_test) == (
            "darcy_2d",
            64,
            1000,
            200,
        )
        assert (cfg.model.name, cfg.model.width, cfg.model.modes) == ("fno", 32, 12)
        assert cfg.model.add_grid is True
        assert cfg.model.activate_last is False
        assert cfg.model.spectral_weight_init == "uniform"
        assert cfg.model.data_normalization == "unit_gaussian"
        assert cfg.training.scheduler == "step"
        assert cfg.training.exact_epoch_count is True
        assert cfg.training.selection_split == "validation"


def test_exp_n_fno_repair_ablation_is_frozen_and_one_change_out() -> None:
    path = "configs/experiments/exp_n_fno_darcy_repair_ablation.yaml"
    base = load_config(path)
    expanded, _ = expand_experiment_sweep(base)

    assert len(expanded) == 33
    assert {block for block, _ in expanded} == {
        "full_repaired",
        "historical_default",
        "revert_add_grid",
        "revert_last_activation",
        "revert_spectral_init",
        "revert_normalization",
        "revert_width",
        "revert_modes",
        "revert_activation",
        "revert_batch_size",
        "revert_scheduler",
    }
    for _, point in expanded:
        cfg = load_config(path, overrides=point)
        assert (cfg.data.pde, cfg.data.resolution, cfg.data.n_train, cfg.data.n_test) == (
            "darcy_2d",
            64,
            1000,
            200,
        )
        assert cfg.model.name == "fno"
        assert cfg.training.selection_split == "validation"
        assert cfg.training.exact_epoch_count is True


def test_exp_o_extends_close_darcy_comparison_to_ten_total_seeds() -> None:
    path = "configs/experiments/exp_o_darcy_seed_extension.yaml"
    base = load_config(path)
    expanded, _ = expand_experiment_sweep(base)

    assert len(expanded) == 14
    assert {int(point["seed"]) for _, point in expanded} == set(range(3, 10))
    assert {block for block, _ in expanded} == {"fno_darcy_repaired", "unet_default"}
    for block, point in expanded:
        cfg = load_config(path, overrides=point)
        assert (cfg.data.pde, cfg.data.resolution, cfg.data.n_train, cfg.data.n_test) == (
            "darcy_2d",
            64,
            1000,
            200,
        )
        assert cfg.training.selection_split == "validation"
        if block == "fno_darcy_repaired":
            assert (cfg.model.name, cfg.model.width, cfg.model.modes) == ("fno", 32, 12)
            assert cfg.model.data_normalization == "unit_gaussian"
        else:
            assert cfg.model.name == "unet"


def test_exp_j_resolves_each_paper_grid_and_architecture() -> None:
    path = "configs/experiments/exp_j_official_alignment.yaml"
    darcy = load_config(path, overrides={"data.pde": "darcy_official", "seed": "0"})
    burgers = load_config(path, overrides={"data.pde": "burgers_official", "seed": "0"})

    darcy_model = resolve_model_config(darcy.model, darcy.data)
    burgers_model = resolve_model_config(burgers.model, burgers.data)
    assert (darcy.data.source_resolution, darcy.data.downsample_factor, darcy.data.resolution) == (
        421,
        5,
        85,
    )
    burgers_grid = (
        burgers.data.source_resolution,
        burgers.data.downsample_factor,
        burgers.data.resolution,
    )
    assert burgers_grid == (
        8192,
        8,
        1024,
    )
    assert (darcy_model.name, darcy_model.modes, darcy_model.width) == ("fno2d", 12, 32)
    assert (burgers_model.name, burgers_model.modes, burgers_model.width) == (
        "fno1d",
        16,
        64,
    )
    assert darcy_model.data_normalization == "unit_gaussian"
    assert burgers_model.data_normalization == "none"
    assert darcy.training.exact_epoch_count is True
    assert burgers.training.exact_epoch_count is True


def test_explicit_tuning_overrides_win_over_per_pde_defaults() -> None:
    cfg = load_config(
        "configs/experiments/exp_j_darcy_highres.yaml",
        overrides={
            "model.width": "96",
            "model.modes": "40",
            "model.data_normalization": "none",
        },
    )
    resolved = resolve_model_config(cfg.model, cfg.data)
    assert (resolved.width, resolved.modes, resolved.data_normalization) == (
        96,
        40,
        "none",
    )


def test_explicit_resolution_protocol_overrides_win_over_pde_maps() -> None:
    cfg = load_config(
        "configs/experiments/exp_j_official_alignment.yaml",
        overrides={
            "data.pde": "darcy_official",
            "data.resolution": "141",
            "data.source_resolution": "421",
            "data.downsample_factor": "3",
        },
    )
    assert (cfg.data.source_resolution, cfg.data.downsample_factor, cfg.data.resolution) == (
        421,
        3,
        141,
    )


def test_official_campaign_signature_binds_hashes_and_downsampling() -> None:
    cfg = load_config(
        "configs/experiments/exp_j_official_alignment.yaml",
        overrides={"data.pde": "darcy_official"},
    )
    signature = dataset_signature(cfg.data)
    assert signature["source_kind"] == "fno_official_mat"
    assert signature["source_resolution"] == 421
    assert signature["downsample_factor"] == 5
    assert signature["train_source_sha256"] == cfg.data.train_source_sha256
    assert signature["test_source_sha256"] == cfg.data.test_source_sha256


def test_paper_fno_adds_coordinates_and_skips_last_block_activation() -> None:
    data_cfg = DataConfig(pde="darcy_official", resolution=9)
    model_cfg = ModelConfig(
        name="fno",
        width=4,
        modes=2,
        n_layers=2,
        activation="relu",
        add_grid=True,
        activate_last=False,
        spectral_weight_init="uniform",
    )
    model = build_model(model_cfg, data_cfg)

    assert model.lift.in_channels == 3
    assert isinstance(model.blocks[-1].activation, nn.Identity)
    captured: dict[str, torch.Tensor] = {}

    def capture_lift_input(_module, args) -> None:
        captured["value"] = args[0].detach().clone()

    handle = model.lift.register_forward_pre_hook(capture_lift_input)
    assert model(torch.randn(2, 1, 9, 9)).shape == (2, 1, 9, 9)
    handle.remove()
    lifted = captured["value"]
    expected_grid = torch.linspace(0.0, 1.0, 9)
    # Match np.meshgrid's archived default ordering: x varies along the last
    # spatial axis and y varies along the penultimate axis.
    assert torch.equal(lifted[0, 1, 0, :], expected_grid)
    assert torch.equal(lifted[0, 1, :, 0], torch.zeros(9))
    assert torch.equal(lifted[0, 2, :, 0], expected_grid)


def test_unit_gaussian_wrapper_is_checkpoint_self_contained() -> None:
    data_cfg = DataConfig(pde="darcy_official", resolution=3)
    inputs = torch.arange(18, dtype=torch.float32).reshape(2, 3, 3)
    targets = inputs * 2.0 + 7.0
    stats = attach_unit_gaussian_stats(data_cfg, inputs, targets)
    assert torch.allclose(stats["input_std"], inputs.std(dim=0, unbiased=True) + 1e-5)
    assert torch.allclose(stats["target_std"], targets.std(dim=0, unbiased=True) + 1e-5)
    wrapper = UnitGaussianNormalizedOperator(nn.Identity(), spatial_shape=(3, 3), stats=stats)
    x = inputs[:1].unsqueeze(1)
    expected = ((x - stats["input_mean"]) / stats["input_std"]) * stats["target_std"] + stats[
        "target_mean"
    ]
    assert torch.allclose(wrapper(x), expected)
    assert set(wrapper.state_dict()) == {
        "input_mean",
        "input_std",
        "target_mean",
        "target_std",
    }
