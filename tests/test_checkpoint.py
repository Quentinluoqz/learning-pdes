"""Tests for resumable Trainer checkpoints."""

from __future__ import annotations

import math
import os
import signal
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader

from src.config import DataConfig, ModelConfig, TrainingConfig
from src.data.burgers1d import Burgers1DDataset
from src.registry import build_model
from src.training.trainer import Trainer
from src.utils.seeding import seed_everything


def _make_burgers_dataset(cfg: DataConfig, split: str) -> Burgers1DDataset:
    ds = Burgers1DDataset(cfg, split=split, allow_missing=True)
    grid = torch.linspace(0.0, 1.0, cfg.resolution, dtype=torch.float32)
    sample = torch.arange(1, len(ds) + 1, dtype=torch.float32).unsqueeze(1)
    inputs = torch.sin(2.0 * math.pi * sample * grid) + 0.25 * torch.cos(
        math.pi * (sample + 1.0) * grid
    )
    ds.inputs = inputs
    ds.targets = 0.4 * inputs + 0.1 * torch.sin(inputs)
    return ds


def _make_loaders() -> tuple[DataLoader, DataLoader, DataConfig]:
    data_cfg = DataConfig(
        pde="burgers_1d",
        resolution=16,
        n_train=8,
        n_test=4,
        allow_missing_data=True,
    )
    train_ds = _make_burgers_dataset(data_cfg, split="train")
    val_ds = _make_burgers_dataset(data_cfg, split="test")
    return (
        DataLoader(train_ds, batch_size=2, shuffle=True),
        DataLoader(val_ds, batch_size=2, shuffle=False),
        data_cfg,
    )


def _make_model(data_cfg: DataConfig) -> torch.nn.Module:
    model_cfg = ModelConfig(name="fno1d", width=4, modes=4, n_layers=1)
    return build_model(model_cfg, data_cfg)


def _training_cfg(
    epochs: int,
    resume: str = "auto",
    *,
    scheduler: str = "none",
    scheduler_horizon: int = 0,
) -> TrainingConfig:
    return TrainingConfig(
        epochs=epochs,
        batch_size=2,
        lr=1e-3,
        scheduler=scheduler,
        scheduler_horizon=scheduler_horizon,
        weight_decay=0.0,
        grad_clip=0.0,
        log_every=100,
        checkpoint_every=0,
        resume=resume,
    )


def _run_training(run_dir: Path, epochs: int, resume: str, seed: int = 123):
    seed_everything(seed)
    train_loader, val_loader, data_cfg = _make_loaders()
    model = _make_model(data_cfg)
    trainer = Trainer(
        model,
        train_loader,
        val_loader,
        _training_cfg(epochs=epochs, resume=resume),
        device="cpu",
        run_dir=run_dir,
    )
    trainer.train()
    return list(trainer.metrics_history)


def test_resumed_training_matches_uninterrupted_loss_sequence(tmp_path, capsys):
    full_history = _run_training(tmp_path / "full", epochs=6, resume="never")

    partial_history = _run_training(tmp_path / "resumed", epochs=3, resume="never")
    assert [record["epoch"] for record in partial_history] == [1, 2, 3]

    resumed_history = _run_training(tmp_path / "resumed", epochs=6, resume="auto")
    assert "Resumed from epoch 3" in capsys.readouterr().out
    assert [record["epoch"] for record in resumed_history] == [1, 2, 3, 4, 5, 6]

    for full, resumed in zip(full_history, resumed_history):
        assert resumed["train_loss"] == pytest.approx(full["train_loss"], abs=1e-6)
        assert resumed["val_loss"] == pytest.approx(full["val_loss"], abs=1e-6)


def test_cosine_resume_uses_one_fixed_scheduler_horizon(tmp_path) -> None:
    def run(path: Path, epochs: int, resume: str) -> list[dict]:
        seed_everything(123)
        train_loader, val_loader, data_cfg = _make_loaders()
        trainer = Trainer(
            _make_model(data_cfg),
            train_loader,
            val_loader,
            _training_cfg(
                epochs,
                resume,
                scheduler="cosine",
                scheduler_horizon=4,
            ),
            device="cpu",
            run_dir=path,
        )
        trainer.train()
        return trainer.metrics_history

    full = run(tmp_path / "full_cosine", 4, "never")
    run(tmp_path / "resumed_cosine", 2, "never")
    resumed = run(tmp_path / "resumed_cosine", 4, "auto")
    assert [row["lr"] for row in resumed] == pytest.approx(
        [row["lr"] for row in full],
        abs=1e-12,
    )
    assert [row["train_loss"] for row in resumed] == pytest.approx(
        [row["train_loss"] for row in full],
        abs=1e-6,
    )


def test_resume_rejects_changed_cosine_horizon(tmp_path) -> None:
    seed_everything(123)
    train_loader, val_loader, data_cfg = _make_loaders()
    Trainer(
        _make_model(data_cfg),
        train_loader,
        val_loader,
        _training_cfg(2, "never", scheduler="cosine"),
        device="cpu",
        run_dir=tmp_path / "changed_horizon",
    ).train()

    seed_everything(123)
    train_loader, val_loader, data_cfg = _make_loaders()
    with pytest.raises(RuntimeError, match="scheduler horizon is incompatible"):
        Trainer(
            _make_model(data_cfg),
            train_loader,
            val_loader,
            _training_cfg(4, "auto", scheduler="cosine"),
            device="cpu",
            run_dir=tmp_path / "changed_horizon",
        )


def test_exact_epoch_count_matches_zero_based_paper_loop_and_resumes(tmp_path, capsys):
    run_dir = tmp_path / "exact_epochs"
    seed_everything(456)
    train_loader, val_loader, data_cfg = _make_loaders()
    cfg = _training_cfg(epochs=2, resume="never")
    cfg.exact_epoch_count = True
    trainer = Trainer(
        _make_model(data_cfg),
        train_loader,
        val_loader,
        cfg,
        device="cpu",
        run_dir=run_dir,
    )
    trainer.train()
    assert [record["epoch"] for record in trainer.metrics_history] == [0, 1]

    seed_everything(456)
    train_loader, val_loader, data_cfg = _make_loaders()
    resumed_cfg = _training_cfg(epochs=4, resume="auto")
    resumed_cfg.exact_epoch_count = True
    resumed = Trainer(
        _make_model(data_cfg),
        train_loader,
        val_loader,
        resumed_cfg,
        device="cpu",
        run_dir=run_dir,
    )
    resumed.train()
    assert "Resumed from epoch 1" in capsys.readouterr().out
    assert [record["epoch"] for record in resumed.metrics_history] == [0, 1, 2, 3]


def test_resume_never_ignores_existing_last_checkpoint(tmp_path):
    run_dir = tmp_path / "resume_never"
    _run_training(run_dir, epochs=2, resume="never", seed=10)

    history = _run_training(run_dir, epochs=1, resume="never", seed=20)
    assert [record["epoch"] for record in history] == [1]

    checkpoint = torch.load(
        run_dir / "checkpoints" / "last.pt",
        map_location="cpu",
        weights_only=True,
    )
    assert checkpoint["epoch"] == 1
    assert len(checkpoint["metrics_history"]) == 1


def test_sigusr1_exits_with_code_3_after_writing_loadable_last(tmp_path):
    if not hasattr(signal, "SIGUSR1"):
        pytest.skip("SIGUSR1 is not available on this platform")

    repo_root = Path(__file__).resolve().parents[1]
    run_dir = tmp_path / "sigusr1"
    code = textwrap.dedent(
        """
        import os
        import signal
        import sys
        from pathlib import Path

        from tests.test_checkpoint import _make_loaders, _make_model, _training_cfg
        from src.training.losses import relative_l2_loss
        from src.training.trainer import Trainer
        from src.utils.seeding import seed_everything

        class SignalOnceLoss:
            def __init__(self):
                self.sent = False

            def __call__(self, pred, target):
                loss = relative_l2_loss(pred, target)
                if not self.sent:
                    self.sent = True
                    os.kill(os.getpid(), signal.SIGUSR1)
                return loss

        seed_everything(321)
        train_loader, val_loader, data_cfg = _make_loaders()
        model = _make_model(data_cfg)
        trainer = Trainer(
            model,
            train_loader,
            val_loader,
            _training_cfg(epochs=4, resume="never"),
            device="cpu",
            run_dir=Path(sys.argv[1]),
            loss_fn=SignalOnceLoss(),
        )
        trainer.train()
        raise SystemExit(99)
        """
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = (
        str(repo_root)
        if not env.get("PYTHONPATH")
        else str(repo_root) + os.pathsep + env["PYTHONPATH"]
    )
    proc = subprocess.run(
        [sys.executable, "-c", code, str(run_dir)],
        cwd=repo_root,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )

    assert proc.returncode == 3, proc.stdout + proc.stderr
    checkpoint_path = run_dir / "checkpoints" / "last.pt"
    assert checkpoint_path.exists()

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    assert checkpoint["epoch"] == 1
    assert len(checkpoint["metrics_history"]) == 1
    assert checkpoint["model_state_dict"]
    assert checkpoint["optimizer_state_dict"]
    assert checkpoint["scheduler_state_dict"]
    assert checkpoint["rng_state"]["torch_cpu"].numel() > 0
