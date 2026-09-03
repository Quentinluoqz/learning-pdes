"""Network-free regression tests for the official FNO dataset loaders."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.io import savemat

import src.data.official as official
from src.registry import build_dataset, list_datasets, resolve_model_config


@pytest.fixture
def official_mat_fixture(tmp_path):
    """Create tiny local slices with the same field layout as the official files."""
    darcy_train_coeff = np.arange(4 * 9 * 9, dtype=np.float32).reshape(4, 9, 9) + 3.0
    darcy_train_sol = -darcy_train_coeff
    darcy_test_coeff = np.arange(3 * 9 * 9, dtype=np.float32).reshape(3, 9, 9) + 1000.0
    darcy_test_sol = darcy_test_coeff / 10.0
    burgers_a = np.arange(8 * 16, dtype=np.float32).reshape(8, 16)
    burgers_u = burgers_a + 0.25

    paths = {
        "darcy_train": tmp_path / "piececonst_r9_train.mat",
        "darcy_test": tmp_path / "piececonst_r9_test.mat",
        "burgers": tmp_path / "burgers_r16.mat",
    }
    savemat(
        paths["darcy_train"],
        {"coeff": darcy_train_coeff, "sol": darcy_train_sol},
    )
    savemat(
        paths["darcy_test"],
        {"coeff": darcy_test_coeff, "sol": darcy_test_sol},
    )
    savemat(paths["burgers"], {"a": burgers_a, "u": burgers_u})
    assert all(path.stat().st_size < 1_000_000 for path in paths.values())

    return SimpleNamespace(
        root=tmp_path,
        paths=paths,
        hashes={name: official.file_sha256(path) for name, path in paths.items()},
        darcy_train_coeff=darcy_train_coeff,
        darcy_train_sol=darcy_train_sol,
        darcy_test_coeff=darcy_test_coeff,
        darcy_test_sol=darcy_test_sol,
        burgers_a=burgers_a,
        burgers_u=burgers_u,
    )


def _darcy_cfg(fixture, **overrides):
    values = {
        "pde": "darcy_official",
        "official_root": str(fixture.root),
        "train_source_file": fixture.paths["darcy_train"].name,
        "train_source_sha256": fixture.hashes["darcy_train"],
        "test_source_file": fixture.paths["darcy_test"].name,
        "test_source_sha256": fixture.hashes["darcy_test"],
        "source_resolution": 9,
        "downsample_factor": 2,
        "resolution": 5,
        "n_train": 3,
        "n_test": 2,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _burgers_cfg(fixture, **overrides):
    values = {
        "pde": "burgers_official",
        "official_root": str(fixture.root),
        "source_file": fixture.paths["burgers"].name,
        "source_sha256": fixture.hashes["burgers"],
        "source_resolution": 16,
        "downsample_factor": 4,
        "resolution": 4,
        "n_train": 3,
        "n_test": 2,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_darcy_loader_uses_separate_splits_and_keeps_coefficient(official_mat_fixture):
    train = build_dataset(_darcy_cfg(official_mat_fixture), split="train")
    test = build_dataset(_darcy_cfg(official_mat_fixture), split="test")

    assert isinstance(train, official.DarcyOfficialDataset)
    assert train.inputs.shape == (3, 5, 5)
    assert train.targets.shape == (3, 5, 5)
    assert test.inputs.shape == (2, 5, 5)
    assert test.targets.shape == (2, 5, 5)
    assert torch.equal(
        train.inputs,
        torch.from_numpy(official_mat_fixture.darcy_train_coeff[:3, ::2, ::2]),
    )
    assert torch.equal(
        test.inputs,
        torch.from_numpy(official_mat_fixture.darcy_test_coeff[:2, ::2, ::2]),
    )
    # A log transform would change these values; the paper consumes coeff directly.
    assert train.inputs.min().item() == 3.0
    assert train.data_signature["schema_version"] == 2
    assert train.data_signature["pde"] == "darcy_official"
    assert train.data_signature["source_sha256"] == official_mat_fixture.hashes["darcy_train"]
    assert train.data_signature["downsample_factor"] == 2
    assert train.data_signature["resolution"] == 5
    assert train.signature_sha256 == official.official_signature_sha256(train.data_signature)


def test_burgers_loader_uses_disjoint_head_and_tail_splits(official_mat_fixture):
    cfg = _burgers_cfg(official_mat_fixture)
    train = official.BurgersOfficialDataset(cfg, split="train")
    test = official.BurgersOfficialDataset(cfg, split="test")

    assert train.input_shape == (4,)
    assert train.target_shape == (4,)
    assert len(train) == 3
    assert len(test) == 2
    assert torch.equal(
        train.inputs,
        torch.from_numpy(official_mat_fixture.burgers_a[:3, ::4]),
    )
    assert torch.equal(
        test.inputs,
        torch.from_numpy(official_mat_fixture.burgers_a[-2:, ::4]),
    )
    assert not torch.equal(train.inputs[-1], test.inputs[0])
    assert test.normalization is train.normalization
    expected_train = torch.from_numpy(official_mat_fixture.burgers_a[:3, ::4])
    assert torch.equal(train.normalization["input_mean"], expected_train.mean(dim=0))
    assert torch.allclose(
        train.normalization["input_std"],
        expected_train.std(dim=0, unbiased=True) + official.OFFICIAL_NORMALIZATION_EPS,
    )
    assert torch.equal(train[0][0], expected_train[0])  # samples stay raw


def test_standalone_test_split_derives_stats_from_train_source(official_mat_fixture):
    cfg = _darcy_cfg(official_mat_fixture)
    test = official.DarcyOfficialDataset(cfg, split="test")

    train_inputs = torch.from_numpy(official_mat_fixture.darcy_train_coeff[:3, ::2, ::2])
    test_mean = test.inputs.mean(dim=0)
    assert torch.equal(test.normalization["input_mean"], train_inputs.mean(dim=0))
    assert not torch.equal(test.normalization["input_mean"], test_mean)
    assert cfg._official_normalization is test.normalization


def test_hash_mismatch_fails_before_matlab_parser(official_mat_fixture, monkeypatch):
    parser_called = False

    def _unexpected_loadmat(*args, **kwargs):
        nonlocal parser_called
        parser_called = True
        raise AssertionError("loadmat must not run for an unverified source")

    monkeypatch.setattr(official, "loadmat", _unexpected_loadmat)
    cfg = _burgers_cfg(official_mat_fixture, source_sha256="0" * 64)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        official.BurgersOfficialDataset(cfg, split="train")
    assert not parser_called


def test_protocol_and_source_shapes_are_validated(official_mat_fixture):
    bad_target = _darcy_cfg(official_mat_fixture, resolution=4)
    with pytest.raises(ValueError, match="resolution/downsampling mismatch"):
        official.DarcyOfficialDataset(bad_target, split="train")

    bad_source = _burgers_cfg(
        official_mat_fixture,
        source_resolution=8,
        downsample_factor=2,
        resolution=4,
    )
    with pytest.raises(ValueError, match="source-resolution mismatch"):
        official.BurgersOfficialDataset(bad_source, split="train")


def test_burgers_rejects_overlapping_train_test_ranges(official_mat_fixture):
    cfg = _burgers_cfg(official_mat_fixture, n_train=7, n_test=2)
    with pytest.raises(ValueError, match="would overlap"):
        official.BurgersOfficialDataset(cfg, split="train")


def test_official_datasets_register_and_resolve_fno_dimension(official_mat_fixture):
    assert {"darcy_official", "burgers_official"}.issubset(list_datasets())
    model_cfg = SimpleNamespace(name="fno", in_channels=0, out_channels=1)
    assert resolve_model_config(model_cfg, _darcy_cfg(official_mat_fixture)).name == "fno2d"
    assert resolve_model_config(model_cfg, _burgers_cfg(official_mat_fixture)).name == "fno1d"
