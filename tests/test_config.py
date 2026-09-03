"""Tests for config loading, merging, and override logic.

Run with: pytest tests/test_config.py -v
"""

from __future__ import annotations

import pytest
import yaml

from src.config import (
    DataConfig,
    ExperimentConfig,
    ModelConfig,
    TrainingConfig,
    _apply_overrides,
    _deep_merge,
    load_config,
)

# ---------------------------------------------------------------------------
# Dataclass defaults
# ---------------------------------------------------------------------------


def test_data_config_defaults():
    cfg = DataConfig()
    assert cfg.pde == "burgers_1d"
    assert cfg.resolution == 64
    assert cfg.noise_std == 0.0


def test_model_config_defaults():
    cfg = ModelConfig()
    assert cfg.name == "fno"
    assert cfg.width == 64


def test_training_config_defaults():
    cfg = TrainingConfig()
    assert cfg.resume == "auto"
    assert cfg.amp is False
    assert cfg.compile is False


def test_experiment_config_defaults():
    cfg = ExperimentConfig()
    assert cfg.seed == 42
    assert cfg.data.pde == "burgers_1d"
    assert cfg.model.name == "fno"


# ---------------------------------------------------------------------------
# Deep merge
# ---------------------------------------------------------------------------


def test_deep_merge_basic():
    base = {"a": 1, "b": {"c": 2, "d": 3}}
    override = {"b": {"c": 99}}
    result = _deep_merge(base, override)
    assert result["a"] == 1
    assert result["b"]["c"] == 99
    assert result["b"]["d"] == 3


def test_deep_merge_adds_keys():
    base = {"a": 1}
    override = {"b": 2}
    result = _deep_merge(base, override)
    assert result == {"a": 1, "b": 2}


# ---------------------------------------------------------------------------
# Overrides
# ---------------------------------------------------------------------------


def test_apply_overrides_int():
    raw = {"model": {"width": 64}}
    _apply_overrides(raw, {"model.width": "128"})
    assert raw["model"]["width"] == 128


def test_apply_overrides_float():
    raw = {"data": {"noise_std": 0.0}}
    _apply_overrides(raw, {"data.noise_std": "0.05"})
    assert raw["data"]["noise_std"] == 0.05


def test_apply_overrides_bool():
    raw = {"data": {"noise_on_target": False}}
    _apply_overrides(raw, {"data.noise_on_target": "true"})
    assert raw["data"]["noise_on_target"] is True


def test_apply_overrides_string():
    raw = {"model": {"name": "fno1d"}}
    _apply_overrides(raw, {"model.name": "deeponet"})
    assert raw["model"]["name"] == "deeponet"


# ---------------------------------------------------------------------------
# Full YAML loading (requires config files on disk)
# ---------------------------------------------------------------------------


class TestLoadConfig:
    def test_load_baseline(self, tmp_path):
        """Test loading a minimal YAML config from disk."""
        # Create a minimal config file
        config_content = {
            "name": "test_exp",
            "seed": 123,
            "data": {"pde": "burgers_1d", "resolution": 32},
            "model": {"name": "fno1d", "width": 16},
            "training": {"epochs": 5},
        }
        config_path = tmp_path / "test.yaml"
        with open(config_path, "w") as f:
            yaml.dump(config_content, f)

        cfg = load_config(config_path)
        assert cfg.name == "test_exp"
        assert cfg.seed == 123
        assert cfg.data.resolution == 32
        assert cfg.model.width == 16
        assert cfg.training.epochs == 5

    def test_load_with_overrides(self, tmp_path):
        config_content = {
            "name": "test_exp",
            "model": {"name": "fno1d", "width": 64},
        }
        config_path = tmp_path / "test.yaml"
        with open(config_path, "w") as f:
            yaml.dump(config_content, f)

        cfg = load_config(config_path, overrides={"model.width": "32", "model.name": "deeponet"})
        assert cfg.model.width == 32
        assert cfg.model.name == "deeponet"

    def test_top_level_seed_override_does_not_change_data_seed(self):
        cfg = load_config("configs/experiments/exp_a_baseline.yaml", overrides={"seed": "7"})
        assert cfg.seed == 7
        assert cfg.data.seed == 20260710

    def test_explicit_data_seed_is_independent_from_training_seed(self):
        cfg = load_config(
            "configs/experiments/exp_a_baseline.yaml",
            overrides={"seed": "7", "data.seed": "99"},
        )
        assert cfg.seed == 7
        assert cfg.data.seed == 99

    def test_load_defaults_for_repo_config(self):
        cfg = load_config("configs/experiments/exp_a_baseline.yaml")
        assert cfg.data_dir == "data/generated"
        assert cfg.results_dir == "results"
        assert cfg.data.data_root == "data/generated"

    def test_unknown_nested_field_is_rejected(self, tmp_path):
        config_path = tmp_path / "test.yaml"
        config_path.write_text(
            "data:\n  pde: burgers_1d\n  resoluton: 32\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="Unknown DataConfig field.*resoluton"):
            load_config(config_path)

    def test_unknown_override_path_is_rejected(self):
        with pytest.raises(ValueError, match="Unknown config override path"):
            load_config(
                "configs/experiments/exp_a_baseline.yaml",
                overrides={"training.lrr": "0.1"},
            )

    def test_agent_launch_metadata_is_not_part_of_typed_config(self):
        cfg = load_config(
            "configs/experiments/exp_a_baseline.yaml",
            overrides={
                "training.epochs": "2",
                "_agent.init_from": "/tmp/parent.pt",
            },
        )
        assert cfg.training.epochs == 2
        assert not hasattr(cfg, "_agent")

    def test_unknown_agent_launch_metadata_is_rejected(self):
        with pytest.raises(ValueError, match="Unknown agent launch override"):
            load_config(
                "configs/experiments/exp_a_baseline.yaml",
                overrides={"_agent.init_form": "/tmp/parent.pt"},
            )

    @pytest.mark.parametrize(
        ("override", "message"),
        [
            ({"device": "cdua"}, "device must be"),
            ({"training.scheduler": "cosinee"}, "training.scheduler"),
            ({"training.batch_size": "0"}, "training.epochs and training.batch_size"),
            ({"data.noise_std": "-1"}, "noise_std"),
        ],
    )
    def test_invalid_values_fail_during_config_load(self, override, message):
        with pytest.raises(ValueError, match=message):
            load_config(
                "configs/experiments/exp_a_baseline.yaml",
                overrides=override,
            )
