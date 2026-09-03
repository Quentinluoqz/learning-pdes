from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from scripts.benchmark_solver_vs_model import (
    HONESTY_STATEMENT,
    calculate_break_even_samples,
    run_benchmark,
)
from src.config import DataConfig, ExperimentConfig, ModelConfig, TrainingConfig
from src.data.paths import (
    DATASET_SCHEMA_VERSION,
    dataset_file,
    dataset_signature,
    split_generation_seed,
)
from src.experiment import resolved_config_sha256
from src.models.input_utils import initialize_model
from src.registry import build_model
from src.utils.io import save_config_snapshot


def _tiny_run(tmp_path: Path, pde: str, resolution: int) -> Path:
    data_root = tmp_path / "data"
    data = DataConfig(
        pde=pde,
        data_root=str(data_root),
        seed=17,
        resolution=resolution,
        n_train=2,
        n_test=2,
        viscosity=0.01,
        T=0.01,
        ic_type="fourier_sum",
    )
    cfg = ExperimentConfig(
        name="runtime_test",
        seed=3,
        device="cpu",
        data_dir=str(data_root),
        results_dir=str(tmp_path / "results"),
        data=data,
        model=ModelConfig(name="fno", width=4, modes=4, n_layers=1),
        training=TrainingConfig(epochs=1, batch_size=2),
    )

    if pde == "darcy_2d":
        inputs = torch.zeros(2, resolution, resolution)
        targets = torch.zeros_like(inputs)
    else:
        x = torch.linspace(0.0, 1.0, resolution + 1)[:-1]
        inputs = torch.stack((torch.sin(2 * torch.pi * x), torch.cos(2 * torch.pi * x)))
        targets = torch.zeros_like(inputs)

    test_path = dataset_file(cfg.data, "test")
    test_path.parent.mkdir(parents=True)
    torch.save(
        {
            "schema_version": DATASET_SCHEMA_VERSION,
            "signature": dataset_signature(cfg.data),
            "split": "test",
            "generation_seed": split_generation_seed(cfg.data, "test"),
            "inputs": inputs,
            "targets": targets,
        },
        test_path,
    )

    run_dir = tmp_path / f"{pde}_res{resolution}_run"
    checkpoint_path = run_dir / "checkpoints" / "best.pt"
    checkpoint_path.parent.mkdir(parents=True)
    model = build_model(cfg.model, cfg.data)
    model = initialize_model(model, inputs[:1], device="cpu")
    torch.save({"model_state_dict": model.state_dict()}, checkpoint_path)

    config_hash = resolved_config_sha256(cfg)
    (run_dir / "results.json").write_text(
        json.dumps(
            {
                "run_id": run_dir.name,
                "logical_run_id": run_dir.name,
                "resolved_config_sha256": config_hash,
                "planned_config_sha256": config_hash,
                "pde": pde,
                "model_name": "fno",
                "relative_l2": 0.125,
                "data_schema_version": DATASET_SCHEMA_VERSION,
                "data_signature": dataset_signature(cfg.data),
                "run_meta": {"git_commit": "test-commit"},
            }
        ),
        encoding="utf-8",
    )
    save_config_snapshot(cfg, run_dir / "config_snapshot.yaml")
    return run_dir


@pytest.mark.parametrize(
    ("pde", "resolution"),
    [("darcy_2d", 16), ("burgers_1d", 32)],
)
def test_tiny_cpu_runtime_benchmark_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pde: str,
    resolution: int,
) -> None:
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    run_dir = _tiny_run(tmp_path, pde, resolution)

    report, output_path = run_benchmark(
        pde=pde,
        resolution=resolution,
        checkpoint=run_dir,
        n_samples=2,
        devices=("cpu",),
        batch_sizes=(1, 2),
        n_warmup=5,
        n_model_runs=2,
        train_gpu_hours=0.001,
    )

    assert output_path == run_dir / "runtime_benchmark.json"
    saved = json.loads(output_path.read_text(encoding="utf-8"))
    assert saved == report
    assert {
        "schema_version",
        "benchmark_id",
        "pde",
        "resolution",
        "checkpoint",
        "data",
        "solver",
        "model",
        "speedup",
        "accuracy_context",
        "break_even",
        "break_even_samples",
        "honesty",
        "environment",
        "run_meta",
    } <= report.keys()
    assert report["data"]["schema_version"] == 2
    assert report["data"]["validated"] is True
    assert report["checkpoint"]["verified"] is True
    assert report["accuracy_context"]["relative_l2"] == pytest.approx(0.125)
    assert report["solver"]["omp_num_threads"] == "2"
    assert report["solver"]["per_sample_wall_seconds"]["mean"] > 0.0
    assert report["model"]["devices"]["cpu"]["batch_1"]["per_sample_wall_seconds"]["mean"] > 0.0
    assert report["speedup"]["cpu"]["batch_1"] > 0.0
    assert report["speedup"]["cpu"]["batch_2"] > 0.0
    assert report["honesty"]["statement"] == HONESTY_STATEMENT


def test_break_even_formula_with_injected_times() -> None:
    value, reason = calculate_break_even_samples(
        train_gpu_hours=1.0,
        solver_seconds=2.0,
        model_seconds=0.5,
    )
    assert reason is None
    assert value == pytest.approx(2400.0)

    value, reason = calculate_break_even_samples(
        train_gpu_hours=1.0,
        solver_seconds=0.25,
        model_seconds=0.5,
    )
    assert value is None
    assert reason == "model_is_not_faster_than_solver"
