"""CPU/Gloo coverage for the DDP correctness path.

Production Slurm jobs require CUDA; CPU/Gloo here is only a deterministic
unit-test harness for rank coordination, exact validation ownership, and
single-writer artifacts.
"""

from __future__ import annotations

import json
import os
import random
import socket
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import TrainingConfig
from src.training.trainer import Trainer
from src.utils.device import distributed_env, get_device
from src.utils.io import save_results
from src.utils.seeding import seed_everything


class TinyScaleModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.scale * x


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _cfg(
    batch_size: int,
    world_size: int = 1,
    *,
    epochs: int = 3,
    resume: str = "never",
) -> TrainingConfig:
    return TrainingConfig(
        epochs=epochs,
        batch_size=batch_size,
        lr=0.05,
        scheduler="none",
        weight_decay=0.0,
        grad_clip=0.0,
        log_every=100,
        checkpoint_every=0,
        resume=resume,
        expected_world_size=world_size,
        global_batch_size=batch_size * world_size,
        run_tag=f"g{world_size}",
    )


def _loaders(batch_size: int) -> tuple[DataLoader, DataLoader]:
    train_x = torch.linspace(0.1, 1.0, steps=64, dtype=torch.float32).reshape(8, 8)
    train_y = 0.7 * train_x
    # Five samples deliberately do not divide by two. DDP validation must
    # still use each example exactly once (rank zero owns it in Trainer).
    val_x = torch.linspace(0.2, 1.2, steps=40, dtype=torch.float32).reshape(5, 8)
    val_y = 0.7 * val_x
    return (
        DataLoader(TensorDataset(train_x, train_y), batch_size=batch_size, shuffle=True),
        DataLoader(TensorDataset(val_x, val_y), batch_size=batch_size, shuffle=False),
    )


def _run_tiny_training(
    run_dir: Path, batch_size: int, world_size: int = 1
) -> tuple[list[dict], dict, bool]:
    seed_everything(2024)
    train_loader, val_loader = _loaders(batch_size)
    trainer = Trainer(
        TinyScaleModel(),
        train_loader,
        val_loader,
        _cfg(batch_size, world_size),
        device="cpu",
        run_dir=run_dir,
        sampler_seed=2024,
    )
    results = trainer.train()
    return list(trainer.metrics_history), results, trainer.is_main_process


def _ddp_worker(rank: int, world_size: int, run_dir: str, port: int) -> None:
    os.environ.update(
        {
            "MASTER_ADDR": "127.0.0.1",
            "MASTER_PORT": str(port),
            "RANK": str(rank),
            "WORLD_SIZE": str(world_size),
            "LOCAL_RANK": str(rank),
        }
    )
    run_path = Path(run_dir)
    # Mirror production: ranks may use different RNG streams, while the
    # sampler seed passed to Trainer remains shared.
    seed_everything(2024 + rank)
    train_loader, val_loader = _loaders(batch_size=2)
    trainer = Trainer(
        TinyScaleModel(),
        train_loader,
        val_loader,
        _cfg(batch_size=2, world_size=world_size),
        device="cpu",
        run_dir=run_path,
        sampler_seed=2024,
    )
    results = trainer.train()
    history, is_main = list(trainer.metrics_history), trainer.is_main_process
    if is_main:
        save_results(results, run_path / "results.json")
    (run_path / f"rank_{rank}_metrics.json").write_text(
        json.dumps({"final_val_loss": history[-1]["val_loss"]}), encoding="utf-8"
    )


def _ddp_resume_worker(
    rank: int,
    world_size: int,
    run_dir: str,
    port: int,
    epochs: int,
    resume: str,
) -> None:
    """Write one rank-specific checkpoint, then exercise a DDP resume."""
    os.environ.update(
        {
            "MASTER_ADDR": "127.0.0.1",
            "MASTER_PORT": str(port),
            "RANK": str(rank),
            "WORLD_SIZE": str(world_size),
            "LOCAL_RANK": str(rank),
        }
    )
    run_path = Path(run_dir)
    seed_everything(2024 + rank)
    train_loader, val_loader = _loaders(batch_size=2)
    trainer = Trainer(
        TinyScaleModel(),
        train_loader,
        val_loader,
        _cfg(batch_size=2, world_size=world_size, epochs=epochs, resume=resume),
        device="cpu",
        run_dir=run_path,
        sampler_seed=2024,
    )
    restored_rng_sample = None
    if resume == "auto":
        # Trainer.__init__ has restored the current rank's checkpoint stream.
        restored_rng_sample = {
            "python": random.random(),
            "numpy": float(np.random.random()),
            "torch": float(torch.rand(())),
        }
    trainer.train()
    (run_path / f"rank_{rank}_resume.json").write_text(
        json.dumps({"restored_rng_sample": restored_rng_sample}), encoding="utf-8"
    )


def _next_rng_sample(state: dict) -> dict[str, float]:
    """Predict the next draws without mutating the test process RNG streams."""
    python_rng = random.Random()
    python_rng.setstate(state["python"])

    numpy_state = state["numpy"]
    numpy_rng = np.random.RandomState()
    numpy_rng.set_state(
        (
            numpy_state["bit_generator"],
            np.asarray(numpy_state["state"], dtype=np.uint32),
            numpy_state["pos"],
            numpy_state["has_gauss"],
            numpy_state["cached_gaussian"],
        )
    )

    torch_generator = torch.Generator(device="cpu")
    torch_generator.set_state(state["torch_cpu"].cpu())
    return {
        "python": python_rng.random(),
        "numpy": float(numpy_rng.random_sample()),
        "torch": float(torch.rand((), generator=torch_generator)),
    }


def test_distributed_sampler_uses_shared_permutation_seed():
    from torch.utils.data.distributed import DistributedSampler

    dataset = TensorDataset(torch.arange(8))
    first = DistributedSampler(dataset, num_replicas=2, rank=0, shuffle=True, seed=2024)
    second = DistributedSampler(dataset, num_replicas=2, rank=1, shuffle=True, seed=2024)
    first.set_epoch(3)
    second.set_epoch(3)
    left, right = set(iter(first)), set(iter(second))

    assert left.isdisjoint(right)
    assert left | right == set(range(8))


def _clear_ddp_env(monkeypatch) -> None:
    for key in ("MASTER_ADDR", "MASTER_PORT", "RANK", "WORLD_SIZE", "LOCAL_RANK"):
        monkeypatch.delenv(key, raising=False)


def test_cpu_gloo_ddp_writes_once_and_uses_unpadded_validation(tmp_path, monkeypatch):
    _clear_ddp_env(monkeypatch)
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("PyTorch CPU/Gloo distributed support is unavailable")

    single_history, _, _ = _run_tiny_training(tmp_path / "single", batch_size=4)
    single_final = single_history[-1]["val_loss"]

    ddp_dir = tmp_path / "ddp"
    mp.spawn(_ddp_worker, args=(2, str(ddp_dir), _free_port()), nprocs=2, join=True)

    assert len(list(ddp_dir.rglob("results.json"))) == 1
    assert len(list(ddp_dir.rglob("last.pt"))) == 1
    losses = [
        json.loads((ddp_dir / f"rank_{rank}_metrics.json").read_text())["final_val_loss"]
        for rank in range(2)
    ]
    assert losses[0] == pytest.approx(losses[1], abs=1e-10)
    assert losses[0] == pytest.approx(single_final, rel=0.25, abs=0.05)
    metrics = json.loads((ddp_dir / "metrics.json").read_text())
    assert all(record["training_wall_seconds"] > 0 for record in metrics)
    assert all(
        record["epoch_wall_seconds"] >= record["training_wall_seconds"] for record in metrics
    )


def test_ddp_resume_restores_each_rank_own_rng_stream(tmp_path, monkeypatch):
    _clear_ddp_env(monkeypatch)
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("PyTorch CPU/Gloo distributed support is unavailable")

    run_dir = tmp_path / "ddp_resume"
    mp.spawn(
        _ddp_resume_worker,
        args=(2, str(run_dir), _free_port(), 1, "never"),
        nprocs=2,
        join=True,
    )

    checkpoint = torch.load(
        run_dir / "checkpoints" / "last.pt", map_location="cpu", weights_only=True
    )
    rank_states = checkpoint["rng_states_by_rank"]
    assert checkpoint["rng_state_world_size"] == 2
    assert len(rank_states) == 2
    assert not torch.equal(rank_states[0]["torch_cpu"], rank_states[1]["torch_cpu"])
    expected = [_next_rng_sample(state) for state in rank_states]

    mp.spawn(
        _ddp_resume_worker,
        args=(2, str(run_dir), _free_port(), 2, "auto"),
        nprocs=2,
        join=True,
    )

    for rank, expected_sample in enumerate(expected):
        actual = json.loads((run_dir / f"rank_{rank}_resume.json").read_text())[
            "restored_rng_sample"
        ]
        assert actual is not None
        for key, value in expected_sample.items():
            assert actual[key] == pytest.approx(value)


def test_ddp_wrapper_is_syntax_valid_and_locks_the_canonical_protocol():
    wrapper = Path(__file__).parents[1] / "scripts/slurm/train_ddp.sbatch"
    subprocess.run(["bash", "-n", str(wrapper)], check=True)
    content = wrapper.read_text(encoding="utf-8")

    for required in (
        'CANONICAL_CONFIG="configs/experiments/exp_f_scaling.yaml"',
        "1|2|4)",
        "0|1|2)",
        '"$GLOBAL_BATCH" -ne 32',
        '"$PER_GPU_BATCH" -ne "$EXPECTED_PER_GPU_BATCH"',
        '"$VISIBLE_GPU_COUNT" -ne "$NPROC_PER_NODE"',
        "DDP_EXTRA_OVERRIDES is disabled for canonical exp_f scaling",
    ):
        assert required in content


def test_preflight_cuda_checks_synchronize_async_work():
    from scripts import platform_preflight

    calls: list[object] = []

    class FakeCuda:
        def synchronize(self, device):
            calls.append(device)

    class FakeTorch:
        cuda = FakeCuda()

    platform_preflight._synchronize_cuda(FakeTorch(), "cuda:0")
    assert calls == ["cuda:0"]
    # Guard both production CUDA smoke paths, not merely the helper.
    import inspect

    assert "_synchronize_cuda(" in inspect.getsource(platform_preflight._cuda_check)
    assert "_synchronize_cuda(" in inspect.getsource(platform_preflight._unet_cuda_forward)


def test_preflight_unet_sample_uses_training_channel_convention():
    import torch

    from scripts import platform_preflight
    from src.config import ModelConfig
    from src.models.input_utils import initialize_model
    from src.models.unet_baseline import UNetBaseline

    sample = platform_preflight._prepare_unet_sample(torch.randn(2, 64), "cpu")
    assert sample.shape == (2, 1, 64)
    assert sample.device.type == "cpu"
    model = initialize_model(
        UNetBaseline(ModelConfig(name="unet", width=8, n_layers=2)),
        sample,
        device="cpu",
    )
    assert model(sample).shape == sample.shape


def test_nccl_smoke_wrapper_and_preflight_mode_are_g2_g4_only(tmp_path):
    from scripts import platform_preflight

    wrapper = Path(__file__).parents[1] / "scripts/slurm/ddp_nccl_smoke.sbatch"
    subprocess.run(["bash", "-n", str(wrapper)], check=True)
    content = wrapper.read_text(encoding="utf-8")
    assert "#SBATCH --gres=gpu:2" in content
    assert "2|4)" in content
    assert '"$VISIBLE_GPU_COUNT" -ne "$NPROC_PER_NODE"' in content
    assert "--ddp-world-size" in content

    with pytest.raises(SystemExit) as exc_info:
        platform_preflight.main(
            ["--output", str(tmp_path / "unused.json"), "--ddp-world-size", "3"]
        )
    assert exc_info.value.code == 2


def test_partial_distributed_environment_is_rejected(monkeypatch):
    _clear_ddp_env(monkeypatch)
    monkeypatch.setenv("RANK", "0")
    with pytest.raises(RuntimeError, match="Partial distributed environment"):
        distributed_env()


def test_cuda_required_never_falls_back_to_cpu(monkeypatch):
    _clear_ddp_env(monkeypatch)
    monkeypatch.setenv("LPDE_REQUIRE_CUDA", "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="Refusing CPU/MPS fallback"):
        get_device("cuda")
