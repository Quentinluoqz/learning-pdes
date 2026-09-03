#!/usr/bin/env python3
# ruff: noqa: E402
"""Run a single training experiment.

Usage:
    python scripts/train.py --config configs/experiments/exp_a_baseline.yaml
    python scripts/train.py --config configs/experiments/exp_a_baseline.yaml \
                            --override model.name=deeponet --override data.n_train=250

Loads the config, builds the model and dataset, trains, and saves
results to a unique directory under results/<experiment_name>/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
from torch.utils.data import DataLoader

from src.config import load_config
from src.data.paths import DATASET_SCHEMA_VERSION, dataset_signature
from src.data.samplers import create_train_validation_subsets
from src.data.transforms import build_transforms
from src.evaluation.evaluator import Evaluator
from src.experiment import (
    parse_overrides,
    resolved_config_sha256,
    run_dir,
    run_id,
    scaling_protocol_payload,
    scaling_protocol_sha256,
)
from src.models.input_utils import initialize_model
from src.registry import (
    attach_unit_gaussian_stats,
    build_dataset,
    build_model,
    resolve_model_config,
)
from src.training.trainer import Trainer
from src.utils.device import (
    bind_device_to_local_rank,
    distributed_env,
    distributed_world_size,
    get_device,
    is_main_process,
)
from src.utils.io import save_config_snapshot, save_results
from src.utils.seeding import seed_everything


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    commit = result.stdout.strip()
    return commit or None


def _file_sha256(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _gpu_name() -> str | None:
    try:
        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except RuntimeError:
        return None
    return None


def _run_meta(
    started_at: datetime,
    finished_at: datetime,
    wall_seconds: float,
    cfg,
) -> dict:
    return {
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "partition": os.environ.get("SLURM_JOB_PARTITION"),
        "slurm_time_limit": os.environ.get("SLURM_TIMELIMIT"),
        "node": os.environ.get("SLURMD_NODENAME"),
        "gpu_name": _gpu_name(),
        "world_size": distributed_world_size(),
        "expected_world_size": cfg.training.expected_world_size,
        "per_gpu_batch_size": cfg.training.batch_size,
        "global_batch_size": cfg.training.global_batch_size,
        "run_tag": cfg.training.run_tag,
        "cuda_required": os.environ.get("LPDE_REQUIRE_CUDA", "").strip().lower()
        in {"1", "true", "yes"},
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "ddp_backend": "nccl" if distributed_world_size() > 1 and cfg.device == "cuda" else None,
        "torch_version": torch.__version__,
        "python_version": sys.version.split()[0],
        "git_commit": _git_commit(),
        "source_git_commit": os.environ.get("LPDE_SOURCE_GIT_COMMIT") or _git_commit(),
        "started_at": started_at.isoformat(),
        "finished_at": finished_at.isoformat(),
        "wall_seconds": wall_seconds,
    }


def _json_object(value: str | None, option: str) -> dict[str, str]:
    """Parse an optional JSON object passed by the campaign worker."""
    if value is None:
        return {}
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{option} must be a JSON object: {exc}") from exc
    if not isinstance(parsed, dict) or not all(isinstance(key, str) for key in parsed):
        raise ValueError(f"{option} must be a JSON object with string keys")
    return {key: str(item) for key, item in parsed.items()}


def _validate_launch_protocol(cfg) -> int:
    """Validate DDP/world-size batch witnesses before touching the dataset."""
    env = distributed_env()
    actual_world_size = 1 if env is None else env["world_size"]
    expected = int(cfg.training.expected_world_size)
    if expected != actual_world_size:
        raise RuntimeError(
            "Distributed world-size mismatch: "
            f"config expects {expected}, launch has {actual_world_size}."
        )
    global_batch = int(cfg.training.global_batch_size)
    if global_batch and global_batch != cfg.training.batch_size * actual_world_size:
        raise RuntimeError(
            "Global batch mismatch: "
            f"per-GPU batch {cfg.training.batch_size} × world size {actual_world_size} "
            f"!= configured global batch {global_batch}."
        )
    if actual_world_size > 1 and cfg.training.compile:
        raise RuntimeError("training.compile=true is disabled for DDP scaling runs; set it false.")
    return actual_world_size


def main() -> None:
    started_at = datetime.now(timezone.utc)
    wall_start = time.perf_counter()

    parser = argparse.ArgumentParser(description="Train a model on a PDE dataset")
    parser.add_argument("--config", type=str, required=True, help="Path to experiment YAML")
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Config overrides in key=value format (repeatable)",
    )
    parser.add_argument(
        "--skip-if-complete",
        action="store_true",
        help="Return immediately when results.json already exists",
    )
    parser.add_argument(
        "--output-dir",
        help="Override the result directory while retaining the resolved training config",
    )
    parser.add_argument(
        "--init-from",
        type=Path,
        help=(
            "Cold-start from another run's last.pt, including optimizer/scheduler/RNG state. "
            "If this output directory already has last.pt, training.resume=auto takes priority."
        ),
    )
    parser.add_argument(
        "--logical-run-id",
        help="Immutable planned run identity; defaults to the resolved config run ID",
    )
    parser.add_argument(
        "--planned-overrides-json",
        help="JSON object describing the immutable planned overrides (campaign use)",
    )
    parser.add_argument(
        "--execution-overrides-json",
        help="JSON object describing retry-only execution overrides (campaign use)",
    )
    parser.add_argument(
        "--planned-config-sha256",
        help="Resolved config hash recorded by the campaign manifest",
    )
    parser.add_argument(
        "--config-snapshot-path",
        help="Optional path for this attempt's effective config snapshot",
    )
    args = parser.parse_args()

    overrides = parse_overrides(args.override)
    try:
        planned_overrides = _json_object(args.planned_overrides_json, "--planned-overrides-json")
        execution_overrides = _json_object(
            args.execution_overrides_json, "--execution-overrides-json"
        )
    except ValueError as exc:
        parser.error(str(exc))

    # Load config
    cfg = load_config(args.config, overrides=overrides)
    _validate_launch_protocol(cfg)
    rank = 0 if distributed_env() is None else distributed_env()["rank"]
    # Rank-specific data/order randomness is fine: DDP broadcasts model
    # parameters from rank zero after construction, while samplers split data.
    seed_everything(cfg.seed + rank)
    device = bind_device_to_local_rank(get_device(cfg.device))

    out_dir = Path(args.output_dir) if args.output_dir else run_dir(cfg)
    logical_run_id = args.logical_run_id or run_id(cfg)
    if not logical_run_id.strip():
        parser.error("--logical-run-id must not be empty")
    if args.skip_if_complete and (out_dir / "results.json").exists():
        if is_main_process():
            print(f"Run already complete, skipping: {out_dir}")
        return

    # Build dataset
    train_transform = build_transforms(cfg.data, split="train")
    test_transform = build_transforms(cfg.data, split="test")
    train_ds = build_dataset(cfg.data, split="train", transform=train_transform)
    test_ds = build_dataset(cfg.data, split="test", transform=test_transform)

    selection_split = str(cfg.training.selection_split)
    training_indices = list(range(len(train_ds)))
    validation_indices: list[int] = []
    if selection_split == "validation":
        validation_view = build_dataset(
            cfg.data,
            split="train",
            transform=test_transform,
        )
        fit_ds, selection_ds, training_indices, validation_indices = (
            create_train_validation_subsets(
                train_ds,
                validation_view,
                validation_fraction=float(cfg.training.validation_fraction),
                seed=int(cfg.data.seed),
            )
        )
    elif selection_split == "test":
        # Explicit compatibility path for the frozen T1–T8 artifacts.
        fit_ds = train_ds
        selection_ds = test_ds
    else:
        raise ValueError(
            f"training.selection_split must be 'validation' or 'test', got {selection_split!r}"
        )

    train_loader = DataLoader(fit_ds, batch_size=cfg.training.batch_size, shuffle=True)
    selection_loader = DataLoader(
        selection_ds,
        batch_size=cfg.training.batch_size,
        shuffle=False,
    )
    test_loader = DataLoader(test_ds, batch_size=cfg.training.batch_size, shuffle=False)

    # Build model.  The archived Darcy protocol computes per-grid statistics
    # from the raw training split and decodes predictions before the loss.
    resolved_model_cfg = resolve_model_config(cfg.model, cfg.data)
    if resolved_model_cfg.data_normalization == "unit_gaussian":
        if selection_split == "validation":
            attach_unit_gaussian_stats(
                cfg.data,
                train_ds.inputs[training_indices],
                train_ds.targets[training_indices],
            )
        elif not hasattr(cfg.data, "_official_normalization"):
            attach_unit_gaussian_stats(cfg.data, train_ds.inputs, train_ds.targets)
    model = build_model(cfg.model, cfg.data)
    sample_x, _ = next(iter(train_loader))
    model = initialize_model(model, sample_x, device=str(device))
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if is_main_process():
        print(f"Model: {cfg.model.name} ({resolved_model_cfg.name})  |  Parameters: {n_params:,}")

    # Train
    trainer = Trainer(
        model,
        train_loader,
        selection_loader,
        cfg.training,
        device=str(device),
        run_dir=out_dir,
        sampler_seed=cfg.seed,
        init_from=args.init_from,
    )
    train_results = trainer.train()

    if not is_main_process():
        return

    # Evaluate the exact best.pt bytes that downstream accuracy/runtime claims
    # will bind, rather than the in-memory final-epoch weights.
    best_checkpoint_path = out_dir / "checkpoints" / "best.pt"
    if not best_checkpoint_path.is_file():
        raise RuntimeError(f"Training completed without best checkpoint: {best_checkpoint_path}")
    evaluator = Evaluator.from_checkpoint(
        best_checkpoint_path, model, test_loader, device=str(device)
    )
    eval_results = evaluator.evaluate()
    best_checkpoint = {
        "path": str(best_checkpoint_path),
        "sha256": _file_sha256(best_checkpoint_path),
        "relative_l2": eval_results["relative_l2"],
    }

    # Save everything
    all_results = {
        **train_results,
        **eval_results,
        # ``run_id`` remains the public, logical identity.  A retry may tune
        # runtime-only controls such as batch size, so record its effective
        # config separately rather than moving the result into a new folder.
        "run_id": logical_run_id,
        "logical_run_id": logical_run_id,
        "execution_run_id": run_id(cfg),
        "run_dir": str(out_dir),
        "model_name": cfg.model.name,
        "model_impl": resolved_model_cfg.name,
        "pde": cfg.data.pde,
        "overrides": overrides,
        "planned_overrides": planned_overrides or overrides,
        "execution_overrides": execution_overrides,
        "resolved_config_sha256": resolved_config_sha256(cfg),
        "planned_config_sha256": args.planned_config_sha256 or resolved_config_sha256(cfg),
        "data_schema_version": DATASET_SCHEMA_VERSION,
        "data_signature": dataset_signature(cfg.data),
        "scaling_protocol": scaling_protocol_payload(cfg),
        "scaling_protocol_sha256": scaling_protocol_sha256(cfg),
        "best_checkpoint": best_checkpoint,
        "checkpoint_selection": {
            "split": selection_split,
            "validation_fraction": (
                float(cfg.training.validation_fraction) if selection_split == "validation" else None
            ),
            "n_fit_samples": len(fit_ds),
            "n_validation_samples": len(validation_indices),
            "n_test_samples": len(test_ds),
            "legacy_test_selection": selection_split == "test",
        },
    }
    finished_at = datetime.now(timezone.utc)
    all_results["run_meta"] = _run_meta(
        started_at,
        finished_at,
        time.perf_counter() - wall_start,
        cfg,
    )
    save_results(all_results, out_dir / "results.json")
    snapshot_path = (
        Path(args.config_snapshot_path)
        if args.config_snapshot_path
        else (out_dir / "config_snapshot.yaml")
    )
    save_config_snapshot(cfg, snapshot_path)

    print(f"\n{'=' * 60}")
    print(f"Run complete: {out_dir}")
    print(f"  Best val loss:  {train_results['best_val_loss']:.6f}")
    print(f"  Relative L2:    {eval_results['relative_l2']:.6f}")
    print(f"  Total time:     {train_results['total_time_sec']:.1f}s")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
