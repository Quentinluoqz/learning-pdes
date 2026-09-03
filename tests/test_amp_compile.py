"""Tests for AMP, torch.compile, and throughput metrics."""

from __future__ import annotations

from collections import OrderedDict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import TrainingConfig
from src.training.trainer import Trainer, strip_compile_prefix_from_state_dict


class TinyScaleModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.25))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.scale * x


def test_cpu_amp_compile_training_records_throughput(tmp_path):
    x = torch.linspace(0.0, 1.0, steps=32, dtype=torch.float32).reshape(4, 8)
    y = 0.5 * x
    train_loader = DataLoader(TensorDataset(x, y), batch_size=2, shuffle=False)
    val_loader = DataLoader(TensorDataset(x, y), batch_size=2, shuffle=False)
    cfg = TrainingConfig(
        epochs=1,
        batch_size=2,
        lr=1e-2,
        scheduler="none",
        weight_decay=0.0,
        grad_clip=0.0,
        log_every=100,
        checkpoint_every=0,
        resume="never",
        amp=True,
        compile=True,
    )

    trainer = Trainer(
        TinyScaleModel(),
        train_loader,
        val_loader,
        cfg,
        device="cpu",
        run_dir=tmp_path,
    )
    results = trainer.train()

    assert len(trainer.metrics_history) == 1
    assert trainer.metrics_history[0]["samples_per_sec"] > 0.0
    assert results["samples_per_sec"] > 0.0
    assert results["amp_requested"] is True
    assert results["amp_active"] is True
    assert results["compile_requested"] is True
    assert isinstance(results["compile_active"], bool)


def test_strip_compile_prefix_from_state_dict():
    state_dict = OrderedDict(
        [
            ("_orig_mod.layer.weight", torch.ones(2, 2)),
            ("_orig_mod.layer.bias", torch.zeros(2)),
            ("already_plain", torch.tensor(1.0)),
        ]
    )

    stripped = strip_compile_prefix_from_state_dict(state_dict)

    assert list(stripped.keys()) == [
        "layer.weight",
        "layer.bias",
        "already_plain",
    ]
    assert stripped["layer.weight"] is state_dict["_orig_mod.layer.weight"]
    assert stripped["already_plain"] is state_dict["already_plain"]
