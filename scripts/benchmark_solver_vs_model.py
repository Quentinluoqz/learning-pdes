#!/usr/bin/env python3
# ruff: noqa: E402
"""Benchmark schema-v2 reference solvers against a trained neural operator.

The benchmark is deliberately checkpoint/run-directory based.  It reconstructs
the exact training configuration, validates the canonical schema-v2 test split,
and times the repository's reference solver and the checkpoint on the same
input fields.

Examples::

    python scripts/benchmark_solver_vs_model.py \
      --pde darcy_2d --resolution 512 \
      --checkpoint results/benchmark_resolution_v1/fno_darcy_2d_res512_... \
      --n-samples 32 --device cpu --device cuda \
      --train-gpu-hours 1.23

``--checkpoint`` accepts either a run directory or its ``checkpoints/best.pt``.
The output is always written to ``<run_dir>/runtime_benchmark.json``.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.campaign import _atomic_write_json, _file_sha256, load_manifest
from src.config import load_config
from src.data.burgers1d import _solve_burgers_pseudospectral
from src.data.darcy2d import solve_darcy
from src.data.ns2d import solve_navier_stokes_2d
from src.data.paths import (
    DATASET_SCHEMA_VERSION,
    dataset_file,
    dataset_signature,
    split_generation_seed,
)
from src.experiment import resolved_config_sha256
from src.models.input_utils import ensure_channel_first, initialize_model
from src.registry import build_dataset, build_model, resolve_model_config

RUNTIME_BENCHMARK_SCHEMA_VERSION = 1
HONESTY_STATEMENT = (
    "The classical solver is this repository's own reference implementation, not an "
    "optimised industrial solver. Reported speedups are relative only to the repository "
    "solver under the recorded environment and must not be extrapolated to other solvers."
)
HONESTY_STATEMENT_ZH = (
    "经典求解器是本仓库自有参考实现，并非最优工业求解器；加速比只表示相对本仓库"
    "求解器在所记录环境下的结果，不外推到其他求解器。"
)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise FileNotFoundError(f"Required run artifact is missing: {path}") from None
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def _git_commit() -> str | None:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return completed.stdout.strip() or None


def _resolve_checkpoint(value: str | Path) -> tuple[Path, Path]:
    path = Path(value).expanduser().resolve()
    if path.is_dir():
        run_dir = path
        checkpoint_path = run_dir / "checkpoints" / "best.pt"
    else:
        checkpoint_path = path
        if checkpoint_path.parent.name != "checkpoints":
            raise ValueError(
                "--checkpoint must be a run directory or a file under <run>/checkpoints/"
            )
        run_dir = checkpoint_path.parent.parent
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    return run_dir, checkpoint_path


def _candidate_snapshot_paths(run_dir: Path) -> list[Path]:
    paths = [run_dir / "config_snapshot.yaml"]
    paths.extend(sorted((run_dir / "attempts").glob("*.config_snapshot.yaml")))
    return [path for path in paths if path.is_file()]


def _archived_manifest_configs(
    manifest: dict[str, Any],
    override_sets: Sequence[dict[str, str]],
) -> list[Any]:
    """Load frozen campaign configs from the manifest's Git tree.

    Historical campaign manifests remain valid after the live ``configs/``
    tree evolves.  Extracting the committed config tree into a temporary
    directory preserves inherited YAML files without mutating the worktree.
    """
    commit = str(manifest.get("git_commit") or "").strip()
    config_ref = Path(str(manifest.get("config", {}).get("path") or ""))
    if not commit or config_ref.is_absolute() or ".." in config_ref.parts:
        raise ValueError("Source campaign has no safe commit-relative config reference")
    if not config_ref.parts or config_ref.parts[0] != "configs":
        raise ValueError(f"Archived source config must be under configs/: {config_ref}")

    completed = subprocess.run(
        ["git", "archive", "--format=tar", commit, "configs"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        message = completed.stderr.decode("utf-8", errors="replace").strip()
        raise ValueError(f"Could not read source config tree at {commit}: {message}")

    with tempfile.TemporaryDirectory(prefix="lpde-frozen-config-") as directory:
        archive_root = Path(directory)
        with tarfile.open(fileobj=io.BytesIO(completed.stdout), mode="r:") as archive:
            members = archive.getmembers()
            for member in members:
                member_path = Path(member.name)
                if (
                    member_path.is_absolute()
                    or ".." in member_path.parts
                    or not (member.isdir() or member.isfile())
                ):
                    raise ValueError(f"Unsafe entry in archived config tree: {member.name}")
                destination = archive_root / member_path
                if member.isdir():
                    destination.mkdir(parents=True, exist_ok=True)
                    continue
                source = archive.extractfile(member)
                if source is None:
                    raise ValueError(f"Could not read archived config entry: {member.name}")
                destination.parent.mkdir(parents=True, exist_ok=True)
                with source, destination.open("wb") as handle:
                    shutil.copyfileobj(source, handle)

        archived_path = archive_root / config_ref
        expected_hash = str(manifest["config"]["sha256"])
        if not archived_path.is_file() or _file_sha256(archived_path) != expected_hash:
            raise ValueError(
                f"Archived source config does not match manifest SHA-256: {commit}:{config_ref}"
            )
        return [load_config(archived_path, overrides=overrides) for overrides in override_sets]


def _manifest_config(run_dir: Path, results: dict[str, Any]) -> tuple[Any, dict[str, Any]] | None:
    """Reconstruct a campaign config when the snapshot lives only in attempt evidence."""
    logical_run_id = results.get("logical_run_id", results.get("run_id"))
    for parent in [run_dir.parent, *run_dir.parents]:
        manifest_path = parent / "campaign_manifest.json"
        if not manifest_path.is_file():
            continue
        manifest = load_manifest(manifest_path)
        matching = [
            task
            for task in manifest.get("tasks", [])
            if task.get("logical_run_id") == logical_run_id
        ]
        if len(matching) != 1:
            continue
        task = matching[0]
        config_path = Path(manifest["config"]["path"])
        if not config_path.is_absolute():
            config_path = PROJECT_ROOT / config_path
        planned_overrides = {
            str(key): str(value) for key, value in task["planned_overrides"].items()
        }
        overrides = {
            **planned_overrides,
            **{str(k): str(v) for k, v in results.get("execution_overrides", {}).items()},
        }
        if config_path.is_file() and _file_sha256(config_path) == manifest["config"]["sha256"]:
            planned_cfg = load_config(config_path, overrides=planned_overrides)
            cfg = load_config(config_path, overrides=overrides)
            config_source = str(config_path)
        else:
            planned_cfg, cfg = _archived_manifest_configs(
                manifest,
                [planned_overrides, overrides],
            )
            config_source = f"git:{manifest['git_commit']}:{manifest['config']['path']}"
        reconstructed_hash = resolved_config_sha256(planned_cfg)
        frozen_hash = str(task["resolved_config_sha256"])
        planned_results_hash = results.get(
            "planned_config_sha256", results.get("resolved_config_sha256")
        )
        if planned_results_hash != task["resolved_config_sha256"]:
            raise ValueError("Source results.json is not bound to the matching campaign task")
        return cfg, {
            "config_source": config_source,
            "source_manifest_path": str(manifest_path),
            "source_manifest_sha256": manifest.get("manifest_sha256"),
            "source_manifest_git_commit": manifest.get("git_commit"),
            "source_task_index": task.get("index"),
            "frozen_resolved_config_sha256": frozen_hash,
            "reconstructed_resolved_config_sha256": reconstructed_hash,
            "resolved_config_status": (
                "exact" if reconstructed_hash == frozen_hash else "parser_drift"
            ),
        }
    return None


def _load_run_config(run_dir: Path, results: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    expected_execution_hash = results.get("resolved_config_sha256")
    fallback: tuple[Any, Path] | None = None
    for path in _candidate_snapshot_paths(run_dir):
        cfg = load_config(path)
        fallback = fallback or (cfg, path)
        if (
            expected_execution_hash is None
            or resolved_config_sha256(cfg) == expected_execution_hash
        ):
            return cfg, {"config_source": str(path)}

    manifest_config = _manifest_config(run_dir, results)
    if manifest_config is not None:
        return manifest_config
    if fallback is not None:
        cfg, path = fallback
        raise ValueError(
            f"No config snapshot for {run_dir} matches results.json's resolved config hash; "
            f"first candidate was {path}."
        )
    raise FileNotFoundError(
        f"Could not reconstruct the run configuration for {run_dir}. Expected a config snapshot "
        "or a sibling campaign_manifest.json."
    )


def _validate_run_binding(
    *,
    run_dir: Path,
    checkpoint_path: Path,
    results: dict[str, Any],
    cfg: Any,
    pde: str,
    resolution: int,
    expected_checkpoint_sha256: str | None,
    expected_logical_run_id: str | None,
    expected_config_sha256: str | None,
) -> dict[str, Any]:
    if cfg.data.pde != pde or results.get("pde") != pde:
        raise ValueError(
            f"PDE mismatch: requested {pde}, config/results report "
            f"{cfg.data.pde}/{results.get('pde')}"
        )
    if cfg.data.resolution != resolution:
        raise ValueError(
            f"Resolution mismatch: requested {resolution}, checkpoint config uses "
            f"{cfg.data.resolution}"
        )
    if results.get("data_schema_version") != DATASET_SCHEMA_VERSION:
        raise ValueError(f"Refusing non-schema-v2 checkpoint result in {run_dir / 'results.json'}")
    signature = dataset_signature(cfg.data)
    if results.get("data_signature") != signature:
        raise ValueError("Checkpoint results.json does not match the reconstructed data signature")

    logical_run_id = results.get("logical_run_id", results.get("run_id"))
    if expected_logical_run_id is not None and logical_run_id != expected_logical_run_id:
        raise ValueError(
            f"Logical run mismatch: expected {expected_logical_run_id}, got {logical_run_id}"
        )
    planned_hash = results.get("planned_config_sha256", results.get("resolved_config_sha256"))
    if expected_config_sha256 is not None and planned_hash != expected_config_sha256:
        raise ValueError(
            f"Planned config mismatch: expected {expected_config_sha256}, got {planned_hash}"
        )

    checkpoint_sha256 = _file_sha256(checkpoint_path)
    if expected_checkpoint_sha256 is not None and checkpoint_sha256 != expected_checkpoint_sha256:
        raise ValueError(
            "Checkpoint SHA-256 mismatch: "
            f"expected {expected_checkpoint_sha256}, got {checkpoint_sha256}"
        )
    return {
        "run_dir": str(run_dir),
        "path": str(checkpoint_path),
        "sha256": checkpoint_sha256,
        "source_results_path": str(run_dir / "results.json"),
        "source_results_sha256": _file_sha256(run_dir / "results.json"),
        "source_logical_run_id": logical_run_id,
        "source_planned_config_sha256": planned_hash,
        "source_git_commit": (results.get("run_meta") or {}).get("git_commit"),
        "verified": True,
    }


def summarize_seconds(values: Sequence[float]) -> dict[str, float]:
    if not values:
        raise ValueError("Cannot summarize an empty timing sequence")
    numeric = [float(value) for value in values]
    if any(not math.isfinite(value) or value <= 0.0 for value in numeric):
        raise ValueError(f"Timing values must be finite and positive, got {numeric}")
    return {
        "mean": float(statistics.fmean(numeric)),
        "std": float(statistics.pstdev(numeric)),
        "min": min(numeric),
        "max": max(numeric),
    }


def calculate_break_even_samples(
    train_gpu_hours: float | None,
    solver_seconds: float,
    model_seconds: float,
) -> tuple[float | None, str | None]:
    """Return T / (t_solver - t_model), using single-GPU-equivalent seconds."""
    if train_gpu_hours is None:
        return None, "train_gpu_hours_not_provided"
    if not math.isfinite(train_gpu_hours) or train_gpu_hours < 0.0:
        raise ValueError("train_gpu_hours must be finite and non-negative")
    saved_seconds = solver_seconds - model_seconds
    if saved_seconds <= 0.0:
        return None, "model_is_not_faster_than_solver"
    return train_gpu_hours * 3600.0 / saved_seconds, None


def _solve_one(pde: str, sample: np.ndarray, cfg: Any) -> np.ndarray:
    if pde == "darcy_2d":
        return solve_darcy(np.exp(sample.astype(np.float64, copy=False)))
    if pde == "burgers_1d":
        return _solve_burgers_pseudospectral(
            sample.astype(np.float64, copy=False)[None, :],
            nu=cfg.data.viscosity,
            T=cfg.data.T,
        )[0]
    if pde == "navier_stokes_2d":
        if sample.ndim != 3 or sample.shape[0] != cfg.data.t_in:
            raise ValueError(f"Expected NS2D sample (t_in, n, n), got {sample.shape}")
        snapshots = solve_navier_stokes_2d(
            sample[0].astype(np.float64, copy=False),
            viscosity=cfg.data.viscosity,
            record_dt=cfg.data.record_dt,
            n_record_steps=cfg.data.t_out,
            forcing=True,
        )
        return snapshots[cfg.data.t_out]
    raise ValueError(f"Unsupported PDE: {pde}")


def benchmark_solver_inputs(
    pde: str,
    inputs: torch.Tensor,
    cfg: Any,
    *,
    clock: Callable[[], float] = time.perf_counter,
) -> dict[str, Any]:
    """Time one complete CPU reference solve per test input."""
    numpy_inputs = [sample.detach().cpu().numpy() for sample in inputs]
    times: list[float] = []
    for sample in numpy_inputs:
        started = clock()
        output = _solve_one(pde, sample, cfg)
        elapsed = clock() - started
        if not np.all(np.isfinite(output)):
            raise FloatingPointError(f"{pde} reference solver produced non-finite values")
        times.append(elapsed)
    solver_names = {
        "darcy_2d": "five-point harmonic-mean finite difference + scipy.sparse.linalg.spsolve",
        "burgers_1d": "pseudo-spectral 2/3-dealiased RK4 integration to T",
        "navier_stokes_2d": "pseudo-spectral IMEX Heun/Crank-Nicolson integration to t_out",
    }
    return {
        "implementation": solver_names[pde],
        "device": "cpu",
        "processes": 1,
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "n_samples": len(times),
        "per_sample_wall_seconds": summarize_seconds(times),
        "raw_per_sample_wall_seconds": times,
    }


def _batch_for_run(inputs: torch.Tensor, batch_size: int, run_index: int) -> torch.Tensor:
    n_samples = inputs.shape[0]
    if batch_size > n_samples:
        raise ValueError(
            f"batch_size={batch_size} exceeds n_samples={n_samples}; increase --n-samples"
        )
    start = (run_index * batch_size) % n_samples
    end = start + batch_size
    if end <= n_samples:
        return inputs[start:end]
    return torch.cat((inputs[start:], inputs[: end - n_samples]), dim=0)


def benchmark_model_inputs(
    *,
    cfg: Any,
    checkpoint_path: Path,
    inputs: torch.Tensor,
    device: str,
    batch_sizes: Sequence[int],
    n_warmup: int,
    n_runs: int,
    clock: Callable[[], float] = time.perf_counter,
) -> dict[str, Any]:
    """Time model-only forward passes; host/device transfer is outside the timer."""
    if n_warmup < 5:
        raise ValueError("At least five model warmup iterations are required")
    if n_runs <= 0:
        raise ValueError("n_runs must be positive")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA benchmarking was requested but torch.cuda.is_available() is false")

    torch_device = torch.device(device)
    model = build_model(cfg.model, cfg.data)
    model_inputs = ensure_channel_first(inputs).contiguous().to(torch_device)
    model = initialize_model(model, model_inputs[:1], device=device)
    checkpoint = torch.load(checkpoint_path, map_location=torch_device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    results: dict[str, Any] = {}
    for batch_size in batch_sizes:
        if batch_size <= 0:
            raise ValueError("batch sizes must be positive")
        first_batch = _batch_for_run(model_inputs, batch_size, 0)
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats(torch_device)

        with torch.inference_mode():
            for _ in range(n_warmup):
                model(first_batch)
            if device == "cuda":
                torch.cuda.synchronize(torch_device)

            batch_times: list[float] = []
            for run_index in range(n_runs):
                batch = _batch_for_run(model_inputs, batch_size, run_index)
                if device == "cuda":
                    torch.cuda.synchronize(torch_device)
                started = clock()
                model(batch)
                if device == "cuda":
                    torch.cuda.synchronize(torch_device)
                batch_times.append(clock() - started)

        batch_summary = summarize_seconds(batch_times)
        per_sample_summary = {key: value / batch_size for key, value in batch_summary.items()}
        peak_memory_mb = (
            torch.cuda.max_memory_allocated(torch_device) / (1024**2) if device == "cuda" else 0.0
        )
        results[f"batch_{batch_size}"] = {
            "batch_size": batch_size,
            "n_warmup": n_warmup,
            "n_runs": n_runs,
            "batch_wall_seconds": batch_summary,
            "per_sample_wall_seconds": per_sample_summary,
            "raw_batch_wall_seconds": batch_times,
            "peak_memory_mb": peak_memory_mb,
            "transfer_included": False,
        }

    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return results


def _accuracy_context(results: dict[str, Any], results_path: Path) -> dict[str, Any]:
    relative_l2 = results.get("relative_l2")
    if relative_l2 is None and isinstance(results.get("metrics"), dict):
        relative_l2 = results["metrics"].get("relative_l2")
    return {
        "relative_l2": float(relative_l2) if relative_l2 is not None else None,
        "source": str(results_path),
        "note": "Held-out relative L2 reported by this checkpoint's schema-v2 training run.",
    }


def _environment() -> dict[str, Any]:
    try:
        import scipy

        scipy_version: str | None = scipy.__version__
    except ImportError:
        scipy_version = None
    gpu_name = None
    if torch.cuda.is_available():
        try:
            gpu_name = torch.cuda.get_device_name(0)
        except RuntimeError:
            pass
    return {
        "gpu_name": gpu_name,
        "cpu": platform.processor() or platform.machine(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "scipy_version": scipy_version,
        "cuda_version": torch.version.cuda,
        "torch_num_threads": torch.get_num_threads(),
        "torch_num_interop_threads": torch.get_num_interop_threads(),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
    }


def _speedups(
    solver: dict[str, Any], model_devices: dict[str, dict[str, Any]]
) -> dict[str, dict[str, float]]:
    solver_mean = solver["per_sample_wall_seconds"]["mean"]
    return {
        device: {
            batch_key: solver_mean / timing["per_sample_wall_seconds"]["mean"]
            for batch_key, timing in device_timings.items()
        }
        for device, device_timings in model_devices.items()
    }


def _break_even_report(
    *,
    train_gpu_hours: float | None,
    solver: dict[str, Any],
    model_devices: dict[str, dict[str, Any]],
    preferred_device: str | None,
) -> dict[str, Any]:
    solver_seconds = solver["per_sample_wall_seconds"]["mean"]
    by_device: dict[str, dict[str, Any]] = {}
    for device, device_timings in model_devices.items():
        by_device[device] = {}
        for batch_key, timing in device_timings.items():
            model_seconds = timing["per_sample_wall_seconds"]["mean"]
            value, reason = calculate_break_even_samples(
                train_gpu_hours, solver_seconds, model_seconds
            )
            by_device[device][batch_key] = {
                "break_even_samples": value,
                "break_even_samples_ceil": math.ceil(value) if value is not None else None,
                "seconds_saved_per_sample": solver_seconds - model_seconds,
                "reason_if_null": reason,
            }

    basis_device = preferred_device or ("cuda" if "cuda" in by_device else next(iter(by_device)))
    if basis_device not in by_device:
        raise ValueError(
            f"Break-even device {basis_device!r} was not benchmarked; available: {list(by_device)}"
        )
    basis_batch = "batch_1"
    if basis_batch not in by_device[basis_device]:
        basis_batch = next(iter(by_device[basis_device]))
    basis = by_device[basis_device][basis_batch]
    return {
        "train_gpu_hours": train_gpu_hours,
        "training_gpu_equivalent_seconds": (
            train_gpu_hours * 3600.0 if train_gpu_hours is not None else None
        ),
        "break_even_samples": basis["break_even_samples"],
        "break_even_samples_ceil": basis["break_even_samples_ceil"],
        "reason_if_null": basis["reason_if_null"],
        "basis": {"model_device": basis_device, "batch_size": int(basis_batch.split("_")[1])},
        "by_device_and_batch": by_device,
        "formula": "train_gpu_hours * 3600 / (solver_seconds - model_seconds)",
        "units_note": (
            "Training GPU-hours are converted to single-GPU-equivalent seconds. All source "
            "campaigns in this benchmark use one GPU, so this is also their training wall time."
        ),
    }


def run_benchmark(
    *,
    pde: str,
    resolution: int,
    checkpoint: str | Path,
    n_samples: int = 32,
    devices: Sequence[str] = ("cpu",),
    batch_sizes: Sequence[int] = (1, 32),
    n_warmup: int = 5,
    n_model_runs: int = 32,
    train_gpu_hours: float | None = None,
    break_even_device: str | None = None,
    expected_checkpoint_sha256: str | None = None,
    expected_logical_run_id: str | None = None,
    expected_config_sha256: str | None = None,
) -> tuple[dict[str, Any], Path]:
    if n_samples <= 0:
        raise ValueError("n_samples must be positive")
    devices = tuple(dict.fromkeys(devices))
    if not devices:
        raise ValueError("At least one model device is required")

    wall_started = time.perf_counter()
    started_at = datetime.now(timezone.utc)
    run_dir, checkpoint_path = _resolve_checkpoint(checkpoint)
    results_path = run_dir / "results.json"
    source_results = _read_json(results_path)
    cfg, config_provenance = _load_run_config(run_dir, source_results)
    checkpoint_provenance = _validate_run_binding(
        run_dir=run_dir,
        checkpoint_path=checkpoint_path,
        results=source_results,
        cfg=cfg,
        pde=pde,
        resolution=resolution,
        expected_checkpoint_sha256=expected_checkpoint_sha256,
        expected_logical_run_id=expected_logical_run_id,
        expected_config_sha256=expected_config_sha256,
    )

    # Constructing the registered dataset exercises the canonical schema-v2
    # payload validator before any benchmark timing starts.
    dataset = build_dataset(cfg.data, split="test", transform=None)
    if len(dataset) < n_samples:
        raise ValueError(
            f"Requested {n_samples} test samples, but the canonical split has {len(dataset)}"
        )
    inputs = torch.stack([dataset[index][0] for index in range(n_samples)])
    spatial_shape = tuple(inputs.shape[-1:]) if pde == "burgers_1d" else tuple(inputs.shape[-2:])
    expected_spatial_shape = (resolution,) if pde == "burgers_1d" else (resolution, resolution)
    if spatial_shape != expected_spatial_shape:
        raise ValueError(
            "Canonical test inputs do not match the requested spatial resolution: "
            f"expected {expected_spatial_shape}, got {spatial_shape}"
        )

    solver = benchmark_solver_inputs(pde, inputs, cfg)
    model_devices = {
        device: benchmark_model_inputs(
            cfg=cfg,
            checkpoint_path=checkpoint_path,
            inputs=inputs,
            device=device,
            batch_sizes=batch_sizes,
            n_warmup=n_warmup,
            n_runs=n_model_runs,
        )
        for device in devices
    }
    speedup = _speedups(solver, model_devices)
    break_even = _break_even_report(
        train_gpu_hours=train_gpu_hours,
        solver=solver,
        model_devices=model_devices,
        preferred_device=break_even_device,
    )

    finished_at = datetime.now(timezone.utc)
    model_impl = resolve_model_config(cfg.model, cfg.data).name
    environment = _environment()
    report: dict[str, Any] = {
        "schema_version": RUNTIME_BENCHMARK_SCHEMA_VERSION,
        "benchmark_id": (
            f"{checkpoint_provenance['source_logical_run_id']}__runtime_res{resolution}"
        ),
        "pde": pde,
        "resolution": resolution,
        "n_samples": n_samples,
        "checkpoint": checkpoint_provenance,
        "config_provenance": config_provenance,
        "data": {
            "schema_version": DATASET_SCHEMA_VERSION,
            "signature": dataset_signature(cfg.data),
            "split": "test",
            "generation_seed": split_generation_seed(cfg.data, "test"),
            "path": str(dataset_file(cfg.data, "test")),
            "validated": True,
        },
        "solver": solver,
        "model": {
            "model_name": cfg.model.name,
            "model_impl": model_impl,
            "devices": model_devices,
        },
        "speedup": speedup,
        "accuracy_context": _accuracy_context(source_results, results_path),
        "break_even": break_even,
        # Headline alias retained at top level for tables and simple consumers.
        "break_even_samples": break_even["break_even_samples"],
        "honesty": {
            "scope": "relative_to_repository_reference_solver_only",
            "statement": HONESTY_STATEMENT,
            "statement_zh": HONESTY_STATEMENT_ZH,
            "industrial_solver_claim": False,
        },
        "environment": environment,
        "run_meta": {
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
            "partition": os.environ.get("SLURM_JOB_PARTITION"),
            "node": os.environ.get("SLURMD_NODENAME"),
            "world_size": 1,
            "n_gpus": 1 if "cuda" in devices else 0,
            "cuda_required": "cuda" in devices,
            "gpu_name": environment["gpu_name"],
            "torch_version": environment["torch_version"],
            "python_version": environment["python_version"],
            "git_commit": _git_commit(),
            "started_at": started_at.isoformat(),
            "finished_at": finished_at.isoformat(),
            "wall_seconds": time.perf_counter() - wall_started,
        },
    }
    output_path = run_dir / "runtime_benchmark.json"
    _atomic_write_json(output_path, report)
    return report, output_path


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark a schema-v2 reference PDE solver against one checkpoint"
    )
    parser.add_argument(
        "--pde",
        required=True,
        choices=["burgers_1d", "darcy_2d", "navier_stokes_2d"],
    )
    parser.add_argument("--resolution", required=True, type=int)
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Training run directory or <run>/checkpoints/best.pt",
    )
    parser.add_argument("--n-samples", type=int, default=32)
    parser.add_argument(
        "--device",
        action="append",
        choices=["cpu", "cuda"],
        dest="devices",
        help="Model timing device; repeat to benchmark both CPU and CUDA",
    )
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 32])
    parser.add_argument("--n-warmup", type=int, default=5)
    parser.add_argument("--n-model-runs", type=int, default=32)
    parser.add_argument("--train-gpu-hours", type=float, default=None)
    parser.add_argument("--break-even-device", choices=["cpu", "cuda"], default=None)
    parser.add_argument("--expected-checkpoint-sha256")
    parser.add_argument("--expected-logical-run-id")
    parser.add_argument("--expected-config-sha256")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    devices = args.devices
    if devices is None:
        devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
    report, output_path = run_benchmark(
        pde=args.pde,
        resolution=args.resolution,
        checkpoint=args.checkpoint,
        n_samples=args.n_samples,
        devices=devices,
        batch_sizes=args.batch_sizes,
        n_warmup=args.n_warmup,
        n_model_runs=args.n_model_runs,
        train_gpu_hours=args.train_gpu_hours,
        break_even_device=args.break_even_device,
        expected_checkpoint_sha256=args.expected_checkpoint_sha256,
        expected_logical_run_id=args.expected_logical_run_id,
        expected_config_sha256=args.expected_config_sha256,
    )
    solver_mean = report["solver"]["per_sample_wall_seconds"]["mean"]
    print(f"Solver: {solver_mean:.6f} s/sample")
    for device, device_speedups in report["speedup"].items():
        for batch, value in device_speedups.items():
            print(f"{device:>4s} {batch}: {value:.2f}x")
    print(f"Break-even samples: {report['break_even_samples']}")
    print(f"Saved {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
