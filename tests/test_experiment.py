"""Tests for config-driven experiment helpers."""

from __future__ import annotations

import pytest

from src.config import ExperimentConfig
from src.experiment import active_sweep, expand_sweep, run_id


def test_active_sweep_drops_overridden_axes():
    sweep = {"data.n_train": [50, 100], "model.name": ["fno1d", "deeponet"]}
    active = active_sweep(sweep, {"data.n_train": "10"})
    assert active == {"model.name": ["fno1d", "deeponet"]}
    assert expand_sweep(active) == [{"model.name": "fno1d"}, {"model.name": "deeponet"}]


def test_run_id_changes_with_sweep_relevant_fields():
    cfg_a = ExperimentConfig()
    cfg_b = ExperimentConfig()
    cfg_b.data.n_train = 50
    assert run_id(cfg_a) != run_id(cfg_b)


def test_run_id_ignores_resume_control():
    cfg_a = ExperimentConfig()
    cfg_b = ExperimentConfig()
    cfg_b.training.resume = "never"
    assert run_id(cfg_a) == run_id(cfg_b)


def test_run_id_ignores_default_ddp_controls_but_tracks_scaling_protocol():
    cfg_a = ExperimentConfig()
    cfg_b = ExperimentConfig()
    assert run_id(cfg_a) == run_id(cfg_b)

    cfg_b.training.expected_world_size = 2
    cfg_b.training.global_batch_size = 32
    cfg_b.training.run_tag = "g2"
    assert run_id(cfg_a) != run_id(cfg_b)


def test_baseline_sweep_is_cross_pde_architecture_grid():
    from src.config import load_config

    cfg = load_config("configs/experiments/exp_a_baseline.yaml")
    grid = expand_sweep(cfg.sweep)
    assert len(grid) == 18
    assert {"data.pde": "burgers_1d", "model.name": "fno", "seed": "0"} in grid
    assert {"data.pde": "darcy_2d", "model.name": "unet", "seed": "2"} in grid


def test_generic_aggregate_refuses_missing_grid_outputs(tmp_path):
    from scripts.run_experiment import _collect_results

    config = tmp_path / "aggregate.yaml"
    config.write_text(
        "\n".join(
            [
                "name: aggregate_fixture",
                f"results_dir: {tmp_path / 'results'}",
                "data:",
                "  pde: burgers_1d",
                "  resolution: 16",
                "  n_train: 4",
                "  n_test: 2",
                "model:",
                "  name: fno",
                "sweep:",
                "  seed: [0, 1]",
            ]
        )
    )

    with pytest.raises(RuntimeError, match="Refusing partial aggregate"):
        _collect_results(str(config), [{"seed": "0"}, {"seed": "1"}])
    assert _collect_results(str(config), [{"seed": "0"}, {"seed": "1"}], allow_partial=True) == []
