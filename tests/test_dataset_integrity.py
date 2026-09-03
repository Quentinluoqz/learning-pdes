"""Regression coverage for versioned, independently generated data splits."""

from __future__ import annotations

import pytest
import torch

from scripts.generate_data import generate_dataset, verify_dataset
from src.config import DataConfig
from src.data.paths import (
    DATASET_SCHEMA_VERSION,
    dataset_file,
    split_generation_seed,
)


def _cfg(tmp_path) -> DataConfig:
    return DataConfig(
        pde="burgers_1d",
        data_root=str(tmp_path),
        seed=123,
        resolution=16,
        n_train=3,
        n_test=2,
    )


def test_split_seeds_are_stable_independent_and_physics_aware(tmp_path):
    cfg = _cfg(tmp_path)
    assert split_generation_seed(cfg, "train") == split_generation_seed(cfg, "train")
    assert split_generation_seed(cfg, "train") != split_generation_seed(cfg, "test")
    same_distribution_different_count = DataConfig(**{**cfg.__dict__, "n_train": 5})
    assert split_generation_seed(cfg, "train") == split_generation_seed(
        same_distribution_different_count, "train"
    )
    changed_resolution = DataConfig(**{**cfg.__dict__, "resolution": 32})
    assert split_generation_seed(cfg, "train") != split_generation_seed(changed_resolution, "train")


def test_generation_has_independent_splits_and_overwrite_repairs_corruption(tmp_path):
    cfg = _cfg(tmp_path)
    generate_dataset(cfg)
    train_path = dataset_file(cfg, "train")
    test_path = dataset_file(cfg, "test")
    train = torch.load(train_path, weights_only=True)
    test = torch.load(test_path, weights_only=True)
    assert train["schema_version"] == DATASET_SCHEMA_VERSION
    assert train["generation_seed"] != test["generation_seed"]
    assert not torch.equal(train["inputs"][: cfg.n_test], test["inputs"])
    assert not torch.equal(train["targets"][: cfg.n_test], test["targets"])
    assert verify_dataset(cfg) == train_path.parent

    train["generation_seed"] = 0
    train["inputs"] = torch.zeros_like(train["inputs"])
    torch.save(train, train_path)
    with pytest.raises(ValueError, match="RNG provenance"):
        verify_dataset(cfg)

    generate_dataset(cfg, overwrite=True)
    repaired = torch.load(train_path, weights_only=True)
    assert repaired["generation_seed"] == split_generation_seed(cfg, "train")
    assert not torch.equal(repaired["inputs"], torch.zeros_like(repaired["inputs"]))
