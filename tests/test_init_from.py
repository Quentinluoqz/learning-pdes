"""Warm-start promotion tests for ``scripts/train.py --init-from``."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from src.config import load_config
from src.data.paths import (
    DATASET_SCHEMA_VERSION,
    dataset_file,
    dataset_signature,
    split_generation_seed,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_tiny_config(tmp_path: Path) -> Path:
    path = tmp_path / "configs" / "experiments" / "tiny.yaml"
    path.parent.mkdir(parents=True)
    path.write_text(
        "\n".join(
            [
                "name: tiny_init_from",
                "device: cpu",
                f"data_dir: {tmp_path / 'data'}",
                f"results_dir: {tmp_path / 'results'}",
                "seed: 123",
                "data:",
                "  pde: burgers_1d",
                "  seed: 777",
                "  resolution: 8",
                "  n_train: 4",
                "  n_test: 2",
                "model:",
                "  name: fno1d",
                "  width: 4",
                "  modes: 3",
                "  n_layers: 1",
                "training:",
                "  epochs: 4",
                "  batch_size: 2",
                "  lr: 0.001",
                "  scheduler: none",
                "  weight_decay: 0.0",
                "  grad_clip: 0.0",
                "  log_every: 100",
                "  checkpoint_every: 0",
                "  resume: auto",
                "",
            ]
        ),
        encoding="utf-8",
    )
    cfg = load_config(path)
    grid = torch.linspace(0.0, 1.0, cfg.data.resolution)
    for split, count in (("train", cfg.data.n_train), ("test", cfg.data.n_test)):
        sample = torch.arange(1, count + 1, dtype=torch.float32).unsqueeze(1)
        inputs = torch.sin(2 * math.pi * sample * grid) + 0.2 * torch.cos(
            math.pi * (sample + 1) * grid
        )
        targets = 0.45 * inputs + 0.08 * torch.sin(inputs)
        data_path = dataset_file(cfg.data, split)
        data_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "schema_version": DATASET_SCHEMA_VERSION,
                "signature": dataset_signature(cfg.data),
                "split": split,
                "generation_seed": split_generation_seed(cfg.data, split),
                "inputs": inputs,
                "targets": targets,
            },
            data_path,
        )
    return path


def _train(
    config: Path,
    output_dir: Path,
    epochs: int,
    *,
    resume: str,
    init_from: Path | None = None,
    seed: int = 123,
    selection_split: str | None = None,
    validation_fraction: float = 0.25,
) -> subprocess.CompletedProcess[str]:
    command = [
        sys.executable,
        "scripts/train.py",
        "--config",
        str(config),
        "--output-dir",
        str(output_dir),
        "--override",
        f"training.epochs={epochs}",
        "--override",
        f"training.resume={resume}",
        "--override",
        f"seed={seed}",
    ]
    if init_from is not None:
        command.extend(("--init-from", str(init_from)))
    if selection_split is not None:
        command.extend(
            (
                "--override",
                f"training.selection_split={selection_split}",
                "--override",
                f"training.validation_fraction={validation_fraction}",
            )
        )
    env = os.environ.copy()
    env["PYTHONPATH"] = (
        str(REPO_ROOT)
        if not env.get("PYTHONPATH")
        else str(REPO_ROOT) + os.pathsep + env["PYTHONPATH"]
    )
    return subprocess.run(
        command,
        cwd=REPO_ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )


def test_validation_selected_checkpoint_keeps_test_split_for_final_metrics(
    tmp_path,
) -> None:
    config = _write_tiny_config(tmp_path)
    output_dir = tmp_path / "validation_selected"
    _train(
        config,
        output_dir,
        1,
        resume="never",
        selection_split="validation",
    )

    result = json.loads((output_dir / "results.json").read_text(encoding="utf-8"))
    assert result["checkpoint_selection"] == {
        "split": "validation",
        "validation_fraction": 0.25,
        "n_fit_samples": 3,
        "n_validation_samples": 1,
        "n_test_samples": 2,
        "legacy_test_selection": False,
    }
    assert result["n_test_samples"] == 2


def _metrics(path: Path) -> list[dict]:
    return json.loads((path / "metrics.json").read_text(encoding="utf-8"))


def test_init_from_new_run_matches_uninterrupted_four_epochs(tmp_path) -> None:
    config = _write_tiny_config(tmp_path)
    full_dir = tmp_path / "full"
    rung0_dir = tmp_path / "rung0"
    rung1_dir = tmp_path / "rung1_new_run_id"

    _train(config, full_dir, 4, resume="never")
    _train(config, rung0_dir, 2, resume="never")
    promoted = _train(
        config,
        rung1_dir,
        4,
        resume="auto",
        init_from=rung0_dir / "checkpoints" / "last.pt",
    )

    assert "Initialized from" in promoted.stdout
    assert "at epoch 2" in promoted.stdout
    full = _metrics(full_dir)
    warm = _metrics(rung1_dir)
    assert [record["epoch"] for record in warm] == [1, 2, 3, 4]
    for expected, actual in zip(full, warm):
        assert actual["train_loss"] == pytest.approx(expected["train_loss"], abs=1e-6)
        assert actual["val_loss"] == pytest.approx(expected["val_loss"], abs=1e-6)


def test_local_auto_resume_takes_priority_over_init_from(tmp_path) -> None:
    config = _write_tiny_config(tmp_path)
    own_dir = tmp_path / "own"
    unrelated_dir = tmp_path / "unrelated"
    _train(config, own_dir, 2, resume="never", seed=123)
    _train(config, unrelated_dir, 1, resume="never", seed=999)

    resumed = _train(
        config,
        own_dir,
        3,
        resume="auto",
        init_from=unrelated_dir / "checkpoints" / "last.pt",
        seed=123,
    )

    assert "Resumed from epoch 2" in resumed.stdout
    assert "Initialized from" not in resumed.stdout
    assert [record["epoch"] for record in _metrics(own_dir)] == [1, 2, 3]
