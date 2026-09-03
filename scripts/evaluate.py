"""Evaluate a trained model on the test set and save metrics.

Usage:
    python scripts/evaluate.py --checkpoint results/exp_a/fno1d_42/checkpoints/best.pt \
                                --config configs/experiments/exp_a_baseline.yaml \
                                --override model.name=fno1d

    python scripts/evaluate.py --config configs/experiments/exp_i_resolution_scaling.yaml \
                                --override data.resolution=64 \
                                --override model.name=fno \
                                --override seed=0 \
                                --eval-resolution 256
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.data import DataLoader

from src.campaign import _file_sha256
from src.config import load_config
from src.data.paths import DATASET_SCHEMA_VERSION, dataset_signature
from src.data.transforms import Resize, build_transforms
from src.evaluation.evaluator import Evaluator
from src.experiment import parse_overrides, resolved_config_sha256, run_dir, run_id
from src.models.input_utils import ensure_batch_channel_first, initialize_model
from src.registry import build_dataset, build_model, resolve_model_config
from src.training.metrics import compute_all_metrics, count_parameters, model_size_mb
from src.utils.device import get_device
from src.utils.io import save_results
from src.utils.seeding import seed_everything


def _git_commit() -> str | None:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parent.parent,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return completed.stdout.strip() or None


def _evaluation_run_meta(
    started_at: datetime, finished_at: datetime, wall_seconds: float
) -> dict[str, Any]:
    gpu_name = None
    if torch.cuda.is_available():
        try:
            gpu_name = torch.cuda.get_device_name(0)
        except RuntimeError:
            pass
    return {
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "partition": os.environ.get("SLURM_JOB_PARTITION"),
        "node": os.environ.get("SLURMD_NODENAME"),
        "gpu_name": gpu_name,
        "world_size": 1,
        "torch_version": torch.__version__,
        "python_version": sys.version.split()[0],
        "git_commit": _git_commit(),
        "started_at": started_at.isoformat(),
        "finished_at": finished_at.isoformat(),
        "wall_seconds": wall_seconds,
    }


def _unpack_batch(batch: Any) -> tuple[Tensor, Tensor]:
    if isinstance(batch, (tuple, list)):
        return ensure_batch_channel_first(batch[0], batch[1])
    if isinstance(batch, dict):
        return ensure_batch_channel_first(batch["input"], batch["target"])
    raise TypeError(f"Unsupported batch type: {type(batch)}")


def _spatial_target(resolution: int, spatial_dim: int) -> tuple[int, ...]:
    if spatial_dim == 1:
        return (resolution,)
    if spatial_dim == 2:
        return (resolution, resolution)
    raise ValueError(f"Only 1D/2D fixed-grid evaluation is supported, got {spatial_dim}D")


def _resize_channel_first_sample(sample: Tensor, resolution: int) -> Tensor:
    """Resize one ``(C, *spatial)`` sample using the shared transform."""
    spatial_dim = sample.ndim - 1
    target = _spatial_target(resolution, spatial_dim)
    if tuple(sample.shape[-spatial_dim:]) == target:
        return sample

    resize = Resize(resolution if spatial_dim == 1 else target)
    if spatial_dim == 1:
        channels = [resize(channel, channel)[0] for channel in sample]
        return torch.stack(channels, dim=0)
    return resize(sample, sample)[0]


def _resize_batch_channel_first(batch: Tensor, resolution: int) -> Tensor:
    """Resize a ``(B, C, *spatial)`` batch while preserving batch/channels."""
    spatial_dim = batch.ndim - 2
    target = _spatial_target(resolution, spatial_dim)
    if tuple(batch.shape[-spatial_dim:]) == target:
        return batch
    return torch.stack(
        [_resize_channel_first_sample(sample, resolution) for sample in batch],
        dim=0,
    )


@torch.no_grad()
def evaluate_fixed_grid_at(
    model: nn.Module,
    loader: DataLoader,
    train_res: int,
    eval_res: int,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Evaluate fixed-grid models at ``eval_res`` via train-resolution interpolation.

    Protocol:
        high-res input -> downsample to ``train_res`` -> model prediction ->
        bilinear/linear upsample to ``eval_res`` -> compare with high-res target.
    """
    device = torch.device(device)
    model = model.to(device)
    model.eval()

    all_preds: list[Tensor] = []
    all_targets: list[Tensor] = []

    for batch in loader:
        x, y = _unpack_batch(batch)
        x = x.to(device)
        y = y.to(device)

        x_train = _resize_batch_channel_first(x, train_res)
        pred_train = model(x_train)
        pred_eval = _resize_batch_channel_first(pred_train, eval_res)

        all_preds.append(pred_eval.cpu())
        all_targets.append(y.cpu())

    preds = torch.cat(all_preds, dim=0)
    targets = torch.cat(all_targets, dim=0)

    metrics = compute_all_metrics(preds, targets)
    metrics["param_count"] = count_parameters(model)
    metrics["model_size_mb"] = model_size_mb(model)
    metrics["n_test_samples"] = preds.shape[0]
    metrics["train_resolution"] = train_res
    metrics["eval_resolution"] = eval_res
    metrics["protocol"] = "interp"
    return metrics


def _checkpoint_path(cfg: Any, checkpoint: str | None) -> Path:
    path = Path(checkpoint) if checkpoint else run_dir(cfg) / "checkpoints" / "best.pt"
    if not path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}. "
            "Pass --checkpoint or train the run selected by --config/--override first."
        )
    return path


def _output_dir(
    cfg: Any,
    checkpoint_path: Path,
    checkpoint_was_explicit: bool,
    output_dir: str | None,
) -> Path:
    if output_dir:
        return Path(output_dir)
    if checkpoint_was_explicit and checkpoint_path.parent.name == "checkpoints":
        return checkpoint_path.parent.parent
    return run_dir(cfg)


def _eval_data_cfg(cfg: Any, eval_resolution: int) -> Any:
    if cfg.data.pde in {"darcy_official", "burgers_official"}:
        # Official MAT payloads have one immutable source/downsample grid.
        # Resolution stress is a deterministic resize transform on that
        # integrity-checked split, not a fictional alternate raw dataset.
        return dataclasses.replace(
            cfg.data,
            subsample_factor=1,
            target_resolution=eval_resolution,
        )
    return dataclasses.replace(
        cfg.data,
        resolution=eval_resolution,
        subsample_factor=1,
        target_resolution=0,
    )


def _generate_hint(config_path: str, overrides: dict[str, str], eval_resolution: int) -> str:
    parts = ["python", "scripts/generate_data.py", "--config", config_path]
    for key, value in overrides.items():
        if key == "data.resolution":
            continue
        parts.extend(["--override", f"{key}={value}"])
    parts.extend(["--override", f"data.resolution={eval_resolution}"])
    return " ".join(parts)


def _build_eval_loader(
    cfg: Any,
    config_path: str,
    overrides: dict[str, str],
    eval_resolution: int,
) -> DataLoader:
    data_cfg = _eval_data_cfg(cfg, eval_resolution)
    transform = build_transforms(data_cfg, split="test")
    try:
        test_ds = build_dataset(data_cfg, split="test", transform=transform)
    except FileNotFoundError as exc:
        hint = _generate_hint(config_path, overrides, eval_resolution)
        raise FileNotFoundError(
            f"{exc}\nMissing eval-resolution dataset ({eval_resolution}). "
            f"Generate it first, e.g. `{hint}`."
        ) from exc
    return DataLoader(test_ds, batch_size=cfg.training.batch_size, shuffle=False)


def _load_model_weights(model: nn.Module, checkpoint_path: Path, device: torch.device) -> None:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])


def _checkpoint_provenance(
    checkpoint_path: Path,
    cfg: Any,
    *,
    expected_logical_run_id: str | None,
    expected_config_sha256: str | None,
    expected_checkpoint_sha256: str | None,
    require: bool,
) -> dict[str, Any]:
    """Bind an evaluation checkpoint to a concrete training result witness."""
    checkpoint_sha256 = _file_sha256(checkpoint_path)
    if require and not expected_checkpoint_sha256:
        raise ValueError(
            "Strict checkpoint provenance requires an expected checkpoint SHA-256. "
            "Use the immutable resolution-evaluation worker rather than a mutable path."
        )
    if expected_checkpoint_sha256 is not None and checkpoint_sha256 != expected_checkpoint_sha256:
        raise ValueError(
            "Checkpoint SHA-256 does not match the immutable evaluation manifest: "
            f"expected {expected_checkpoint_sha256}, got {checkpoint_sha256}."
        )
    source_dir = (
        checkpoint_path.parent.parent if checkpoint_path.parent.name == "checkpoints" else None
    )
    source_path = source_dir / "results.json" if source_dir is not None else None
    if source_path is None or not source_path.is_file():
        if require:
            raise FileNotFoundError(
                "Strict checkpoint provenance requires a sibling results.json under "
                f"the checkpoint's run directory; missing: {source_path}"
            )
        return {
            "source_results_path": str(source_path) if source_path else None,
            "checkpoint_sha256": checkpoint_sha256,
            "verified": False,
        }
    try:
        source = json.loads(source_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid checkpoint source results JSON {source_path}: {exc}") from exc

    expected_run = expected_logical_run_id or run_id(cfg)
    expected_hash = expected_config_sha256 or resolved_config_sha256(cfg)
    problems: list[str] = []
    if source.get("logical_run_id", source.get("run_id")) != expected_run:
        problems.append("logical run ID")
    if source.get("planned_config_sha256", source.get("resolved_config_sha256")) != expected_hash:
        problems.append("planned config hash")
    if source.get("pde") != cfg.data.pde:
        problems.append("PDE")
    if source.get("model_name") != cfg.model.name:
        problems.append("model")
    if source.get("data_schema_version") != DATASET_SCHEMA_VERSION:
        problems.append("data schema version")
    if source.get("data_signature") != dataset_signature(cfg.data):
        problems.append("training data signature")
    if problems:
        raise ValueError(
            f"Checkpoint provenance mismatch for {checkpoint_path}: {', '.join(problems)}. "
            "Use the checkpoint selected by the immutable training manifest."
        )
    return {
        "source_results_path": str(source_path),
        "source_logical_run_id": source.get("logical_run_id", source.get("run_id")),
        "source_planned_config_sha256": source.get(
            "planned_config_sha256", source.get("resolved_config_sha256")
        ),
        "source_git_commit": (source.get("run_meta") or {}).get("git_commit"),
        "checkpoint_sha256": checkpoint_sha256,
        "verified": True,
    }


def _is_native_resolution_model(model_impl: str) -> bool:
    return model_impl.startswith(("fno", "ffno", "transolver"))


def _add_eval_metadata(
    results: dict[str, Any],
    cfg: Any,
    checkpoint_path: Path,
    model_impl: str,
    protocol: str,
    eval_resolution: int | None,
    provenance: dict[str, Any],
    evaluation_data_cfg: Any,
) -> dict[str, Any]:
    results.update(
        {
            "run_id": run_id(cfg),
            "run_dir": str(run_dir(cfg)),
            "model_name": cfg.model.name,
            "model_impl": model_impl,
            "pde": cfg.data.pde,
            "train_resolution": int(cfg.data.target_resolution or cfg.data.resolution),
            "checkpoint": str(checkpoint_path),
            "checkpoint_provenance": provenance,
            "protocol": protocol,
            "evaluation_data_schema_version": DATASET_SCHEMA_VERSION,
            "evaluation_data_signature": dataset_signature(evaluation_data_cfg),
        }
    )
    if eval_resolution is not None:
        results["eval_resolution"] = eval_resolution
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained model")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Checkpoint to evaluate; defaults to the selected run's checkpoints/best.pt",
    )
    parser.add_argument("--output-dir", help="Explicit directory for this evaluation artifact")
    parser.add_argument("--output-name", help="Explicit JSON filename within --output-dir")
    parser.add_argument(
        "--expected-logical-run-id",
        help="Manifest-provided training run ID required for this checkpoint",
    )
    parser.add_argument(
        "--expected-config-sha256",
        help="Manifest-provided planned config hash required for this checkpoint",
    )
    parser.add_argument(
        "--expected-checkpoint-sha256",
        help="Manifest-provided SHA-256 required for the checkpoint bytes",
    )
    parser.add_argument(
        "--require-checkpoint-provenance",
        action="store_true",
        help="Reject explicit checkpoints without a matching source results.json",
    )
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--override", action="append", default=[])
    parser.add_argument(
        "--eval-resolution",
        type=int,
        default=None,
        help="Evaluate on a separately generated test set at this resolution",
    )
    parser.add_argument("--evaluation-id", help="Immutable evaluation artifact identity")
    args = parser.parse_args()

    started_at = datetime.now(timezone.utc)
    wall_start = time.perf_counter()

    overrides = parse_overrides(args.override)

    cfg = load_config(args.config, overrides=overrides)
    seed_everything(cfg.seed)
    device = get_device(cfg.device)
    checkpoint_path = _checkpoint_path(cfg, args.checkpoint)
    checkpoint_was_explicit = args.checkpoint is not None
    provenance = _checkpoint_provenance(
        checkpoint_path,
        cfg,
        expected_logical_run_id=args.expected_logical_run_id,
        expected_config_sha256=args.expected_config_sha256,
        expected_checkpoint_sha256=args.expected_checkpoint_sha256,
        require=args.require_checkpoint_provenance,
    )

    resolved_model_cfg = resolve_model_config(cfg.model, cfg.data)
    model = build_model(cfg.model, cfg.data)

    if args.eval_resolution is None:
        transform = build_transforms(cfg.data, split="test")
        test_ds = build_dataset(cfg.data, split="test", transform=transform)
        test_loader = DataLoader(test_ds, batch_size=cfg.training.batch_size, shuffle=False)

        sample_x, _ = next(iter(test_loader))
        model = initialize_model(model, sample_x, device=str(device))
        evaluator = Evaluator.from_checkpoint(checkpoint_path, model, test_loader, str(device))
        results = evaluator.evaluate()
        protocol = "native"
        out_name = "eval_results.json"
        evaluation_data_cfg = cfg.data
    else:
        eval_resolution = args.eval_resolution
        evaluation_data_cfg = _eval_data_cfg(cfg, eval_resolution)
        test_loader = _build_eval_loader(cfg, args.config, overrides, eval_resolution)
        sample_batch = next(iter(test_loader))
        sample_x, _ = _unpack_batch(sample_batch)

        if _is_native_resolution_model(resolved_model_cfg.name):
            model = initialize_model(model, sample_x, device=str(device))
            evaluator = Evaluator.from_checkpoint(checkpoint_path, model, test_loader, str(device))
            results = evaluator.evaluate()
            protocol = "native"
        else:
            train_resolution = int(cfg.data.target_resolution or cfg.data.resolution)
            sample_train = _resize_batch_channel_first(sample_x, train_resolution)
            model = initialize_model(model, sample_train, device=str(device))
            _load_model_weights(model, checkpoint_path, torch.device(device))
            results = evaluate_fixed_grid_at(
                model,
                test_loader,
                train_res=train_resolution,
                eval_res=eval_resolution,
                device=str(device),
            )
            protocol = "interp"
        out_name = f"eval_res_{eval_resolution}.json"

    results = _add_eval_metadata(
        results,
        cfg,
        checkpoint_path,
        resolved_model_cfg.name,
        protocol,
        args.eval_resolution,
        provenance,
        evaluation_data_cfg,
    )
    results["evaluation_id"] = args.evaluation_id or (
        f"{provenance.get('source_logical_run_id', run_id(cfg))}__eval"
        f"{args.eval_resolution if args.eval_resolution is not None else cfg.data.resolution}"
    )
    results["run_meta"] = _evaluation_run_meta(
        started_at,
        datetime.now(timezone.utc),
        time.perf_counter() - wall_start,
    )
    print(f"Relative L2: {results['relative_l2']:.6f}")
    print(f"MSE:         {results['mse']:.8f}")
    print(f"MAE:         {results['mae']:.8f}")
    print(f"Max error:   {results['max_error']:.8f}")
    print(f"Parameters:  {results['param_count']:,}")
    if args.eval_resolution is not None:
        print(f"Protocol:    {results['protocol']}")

    output_dir = _output_dir(cfg, checkpoint_path, checkpoint_was_explicit, args.output_dir)
    out_path = output_dir / (args.output_name or out_name)
    save_results(results, out_path)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
