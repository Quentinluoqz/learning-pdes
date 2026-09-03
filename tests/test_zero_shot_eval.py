"""Tests for zero-shot resolution evaluation protocols."""

from __future__ import annotations

import dataclasses
import json
import sys

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from scripts.evaluate import evaluate_fixed_grid_at


class _IdentityModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.seen_shapes: list[tuple[int, ...]] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.seen_shapes.append(tuple(x.shape))
        return x


def test_evaluate_fixed_grid_at_resizes_round_trip_and_computes_zero_error():
    inputs = torch.ones(3, 32, 32)
    targets = torch.ones(3, 32, 32)
    loader = DataLoader(TensorDataset(inputs, targets), batch_size=2, shuffle=False)
    model = _IdentityModel()

    metrics = evaluate_fixed_grid_at(model, loader, train_res=16, eval_res=32, device="cpu")

    assert model.seen_shapes == [(2, 1, 16, 16), (1, 1, 16, 16)]
    assert metrics["protocol"] == "interp"
    assert metrics["train_resolution"] == 16
    assert metrics["eval_resolution"] == 32
    assert metrics["n_test_samples"] == 3
    assert metrics["relative_l2"] == pytest.approx(0.0, abs=1e-7)
    assert metrics["mse"] == pytest.approx(0.0, abs=1e-7)


def test_tiny_darcy_train_then_eval_resolution_32(tmp_path, monkeypatch):
    from scripts.evaluate import main as evaluate_main
    from scripts.generate_data import generate_dataset
    from scripts.train import main as train_main
    from src.config import load_config
    from src.experiment import run_dir

    config_path = tmp_path / "tiny_zero_shot.yaml"
    config_path.write_text(
        "\n".join(
            [
                "name: tiny_zero_shot",
                "seed: 0",
                "device: cpu",
                f"data_dir: {tmp_path / 'data'}",
                f"results_dir: {tmp_path / 'results'}",
                "data:",
                "  pde: darcy_2d",
                "  resolution: 16",
                "  n_train: 4",
                "  n_test: 2",
                "  correlation_length: 0.1",
                "  contrast: 10.0",
                "  target_resolution: 0",
                "model:",
                "  name: fno",
                "  width: 4",
                "  modes: 4",
                "  n_layers: 1",
                "training:",
                "  epochs: 2",
                "  batch_size: 2",
                "  lr: 0.001",
                "  scheduler: none",
                "  weight_decay: 0.0",
                "  log_every: 100",
                "  checkpoint_every: 0",
                "  resume: never",
            ]
        )
    )

    cfg = load_config(config_path)
    generate_dataset(cfg.data, overwrite=True)
    generate_dataset(dataclasses.replace(cfg.data, resolution=32), overwrite=True)

    monkeypatch.setattr(sys, "argv", ["train.py", "--config", str(config_path)])
    train_main()

    monkeypatch.setattr(
        sys,
        "argv",
        ["evaluate.py", "--config", str(config_path), "--eval-resolution", "32"],
    )
    evaluate_main()

    out_path = run_dir(cfg) / "eval_res_32.json"
    assert out_path.exists()
    results = json.loads(out_path.read_text())
    assert results["eval_resolution"] == 32
    assert results["train_resolution"] == 16
    assert results["protocol"] == "native"
    assert results["model_impl"] == "fno2d"
    assert results["n_test_samples"] == 2
    assert "relative_l2" in results
