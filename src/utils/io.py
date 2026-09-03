"""I/O utilities: save and load checkpoints, results, and config snapshots.

Usage::

    from src.utils.io import save_results, load_results, save_config_snapshot
    save_results({"relative_l2": 0.01}, "results/run/metrics.json")
    results = load_results("results/run/metrics.json")
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import yaml


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: dict[str, Any],
    path: str | Path,
) -> None:
    """Save a training checkpoint.

    Args:
        model: The model to save.
        optimizer: The optimizer to save.
        epoch: Current epoch number.
        metrics: Dict of metrics to include (e.g., ``{"val_loss": 0.01}``).
        path: File path for the checkpoint (e.g., ``"results/run/checkpoints/best.pt"``).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            **metrics,
        },
        path,
    )


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    device: str = "cpu",
) -> dict[str, Any]:
    """Load a training checkpoint.

    Args:
        path: Path to the ``.pt`` checkpoint file.
        model: Model instance to load weights into.
        optimizer: Optional optimizer to load state into.
        device: Device to map tensors to.

    Returns:
        Dict with checkpoint contents (epoch, metrics, etc.).

    Raises:
        FileNotFoundError: If checkpoint file does not exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    ckpt = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])

    return ckpt


def save_results(results: dict[str, Any], path: str | Path) -> None:
    """Save experiment results to a JSON file.

    Args:
        results: Dict of results (must be JSON-serializable).
        path: Output file path.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(results, f, indent=2)


def load_results(path: str | Path) -> dict[str, Any]:
    """Load experiment results from a JSON file.

    Args:
        path: Path to the JSON results file.

    Returns:
        Parsed results dict.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Results file not found: {path}")
    with open(path) as f:
        return json.load(f)


def save_config_snapshot(cfg: Any, path: str | Path) -> None:
    """Save a snapshot of the config used for a run.

    Serialises the config dataclass to YAML and writes it alongside the
    results so experiments are fully reproducible.

    Args:
        cfg: An ExperimentConfig (or any dataclass).
        path: Output file path (e.g., ``"results/run/config_snapshot.yaml"``).
    """
    import dataclasses

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def _to_dict(obj: Any) -> Any:
        if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
            return {k: _to_dict(v) for k, v in dataclasses.asdict(obj).items()}
        if isinstance(obj, (list, tuple)):
            return [_to_dict(v) for v in obj]
        if isinstance(obj, dict):
            return {k: _to_dict(v) for k, v in obj.items()}
        return obj

    with open(path, "w") as f:
        yaml.dump(_to_dict(cfg), f, default_flow_style=False)


def copy_config_to_run(config_path: str | Path, run_dir: str | Path) -> Path:
    """Copy the experiment YAML config into the run directory.

    Args:
        config_path: Path to the original config YAML file.
        run_dir: Run output directory.

    Returns:
        Path to the copied config file.
    """
    src = Path(config_path)
    dst = Path(run_dir) / "config.yaml"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return dst
