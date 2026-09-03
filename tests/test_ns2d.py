"""Tests for the 2D Navier-Stokes solver, dataset, and model wiring."""

from __future__ import annotations

import numpy as np
import torch

from src.config import DataConfig, ModelConfig
from src.data.ns2d import (
    NavierStokes2DDataset,
    kinetic_energy,
    sample_initial_vorticity_grf,
    solve_navier_stokes_2d,
)
from src.data.paths import dataset_signature
from src.registry import build_model, resolve_model_config


def test_solver_output_shape_and_no_nan():
    rng = np.random.default_rng(0)
    omega0 = sample_initial_vorticity_grf(16, rng)
    snapshots = solve_navier_stokes_2d(
        omega0,
        viscosity=1e-3,
        record_dt=0.01,
        n_record_steps=3,
        forcing=True,
        dt_max=0.002,
    )
    assert snapshots.shape == (4, 16, 16)
    assert np.isfinite(snapshots).all()


def test_small_grid_viscous_energy_decay():
    rng = np.random.default_rng(1)
    omega0 = sample_initial_vorticity_grf(32, rng)
    snapshots = solve_navier_stokes_2d(
        omega0,
        viscosity=1e-2,
        record_dt=0.01,
        n_record_steps=5,
        forcing=False,
        dt_max=0.001,
    )
    energies = np.array([kinetic_energy(w) for w in snapshots])
    assert np.all(np.diff(energies) <= 1e-10)


def test_dataset_shapes_and_signature_changes():
    cfg = DataConfig(
        pde="navier_stokes_2d",
        resolution=16,
        n_train=1,
        n_test=1,
        viscosity=1e-3,
        t_in=2,
        t_out=3,
        record_dt=0.01,
    )
    ds = NavierStokes2DDataset(cfg, split="train", allow_missing=True)
    ds.generate(seed=2)

    x, y = ds[0]
    assert x.shape == (2, 16, 16)
    assert y.shape == (16, 16)
    assert ds.signature == dataset_signature(cfg)

    changed_tin = DataConfig(**{**cfg.__dict__, "t_in": 3, "t_out": 4})
    changed_dt = DataConfig(**{**cfg.__dict__, "record_dt": 0.02})
    assert dataset_signature(changed_tin) != dataset_signature(cfg)
    assert dataset_signature(changed_dt) != dataset_signature(cfg)


def test_build_model_forward_for_ns2d_tiny():
    data_cfg = DataConfig(
        pde="navier_stokes_2d",
        resolution=16,
        t_in=3,
        t_out=4,
        record_dt=0.01,
        viscosity=1e-3,
    )
    x = torch.randn(2, data_cfg.t_in, data_cfg.resolution, data_cfg.resolution)

    for name in ["fno", "deeponet", "unet"]:
        cfg = ModelConfig(
            name=name,
            width=8,
            modes=16,
            n_layers=1,
            branch_width=8,
            trunk_width=8,
            branch_layers=1,
            trunk_layers=1,
        )
        resolved = resolve_model_config(cfg, data_cfg)
        if name == "fno":
            assert resolved.name == "fno2d"
        assert resolved.in_channels == data_cfg.t_in

        model = build_model(cfg, data_cfg)
        y = model(x)
        assert y.shape == (2, 1, data_cfg.resolution, data_cfg.resolution)
