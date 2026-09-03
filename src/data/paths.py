"""Canonical paths for generated PDE datasets."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import torch

# Schema v1 used the same seed for train and test, so schema v1 tensors are
# never valid benchmark data.  A versioned path prevents accidental reuse.
DATASET_SCHEMA_VERSION = 2


def _safe_slug(value: Any) -> str:
    text = str(value).replace(".", "p")
    text = re.sub(r"[^A-Za-z0-9_-]+", "-", text)
    return text.strip("-")


def dataset_signature(cfg: Any) -> dict[str, Any]:
    """Return the data-generation fields that define a dataset on disk."""
    signature = {
        "schema_version": DATASET_SCHEMA_VERSION,
        "pde": cfg.pde,
        "resolution": cfg.resolution,
        "n_train": cfg.n_train,
        "n_test": cfg.n_test,
        "seed": cfg.seed,
    }
    if cfg.pde == "burgers_1d":
        signature.update(
            {
                "viscosity": cfg.viscosity,
                "T": cfg.T,
                "ic_type": cfg.ic_type,
            }
        )
    elif cfg.pde == "burgers_official":
        signature.update(
            {
                "source_kind": "fno_official_mat",
                "source_file": cfg.source_file,
                "source_sha256": cfg.source_sha256,
                "source_resolution": cfg.source_resolution,
                "downsample_factor": cfg.downsample_factor,
            }
        )
    elif cfg.pde == "darcy_2d":
        signature.update(
            {
                "correlation_length": cfg.correlation_length,
                "contrast": cfg.contrast,
            }
        )
    elif cfg.pde == "darcy_official":
        signature.update(
            {
                "source_kind": "fno_official_mat",
                "train_source_file": cfg.train_source_file,
                "train_source_sha256": cfg.train_source_sha256,
                "test_source_file": cfg.test_source_file,
                "test_source_sha256": cfg.test_source_sha256,
                "source_resolution": cfg.source_resolution,
                "downsample_factor": cfg.downsample_factor,
            }
        )
    elif cfg.pde == "navier_stokes_2d":
        signature.update(
            {
                "viscosity": cfg.viscosity,
                "t_in": cfg.t_in,
                "t_out": cfg.t_out,
                "record_dt": cfg.record_dt,
            }
        )
    return signature


def sampling_signature(cfg: Any) -> dict[str, Any]:
    """Return fields that define the RNG distribution, not its sample count.

    Omitting n_train/n_test intentionally makes the smaller data-efficiency
    splits reproducible prefixes of their larger counterparts, while resolution
    and PDE physics still select independent random streams.
    """
    signature = dict(dataset_signature(cfg))
    signature.pop("n_train", None)
    signature.pop("n_test", None)
    return signature


def split_generation_seed(cfg: Any, split: str) -> int:
    """Return a stable, independent seed for one canonical split."""
    if split not in {"train", "test"}:
        raise ValueError(f"Unknown dataset split: {split!r}")
    payload = {"sampling": sampling_signature(cfg), "split": split}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big") % (2**32)


def _expected_shapes(cfg: Any, split: str) -> tuple[tuple[int, ...], tuple[int, ...]]:
    n_samples = cfg.n_train if split == "train" else cfg.n_test
    if cfg.pde in {"burgers_1d", "burgers_official"}:
        return (n_samples, cfg.resolution), (n_samples, cfg.resolution)
    if cfg.pde in {"darcy_2d", "darcy_official"}:
        shape = (n_samples, cfg.resolution, cfg.resolution)
        return shape, shape
    if cfg.pde == "navier_stokes_2d":
        return (
            (n_samples, cfg.t_in, cfg.resolution, cfg.resolution),
            (n_samples, cfg.resolution, cfg.resolution),
        )
    raise ValueError(f"Unknown PDE: {cfg.pde!r}")


def validate_dataset_payload(payload: Any, cfg: Any, split: str, path: str | Path) -> None:
    """Fail closed for corrupt, leaked, or incompatible canonical tensors."""
    if not isinstance(payload, dict):
        raise ValueError(f"Malformed dataset payload at {path}; regenerate with --overwrite.")
    if payload.get("schema_version") != DATASET_SCHEMA_VERSION:
        raise ValueError(f"Dataset schema mismatch at {path}; regenerate with --overwrite.")
    if payload.get("signature") != dataset_signature(cfg):
        raise ValueError(f"Dataset signature mismatch at {path}; regenerate with --overwrite.")
    if payload.get("split") != split:
        raise ValueError(f"Dataset split mismatch at {path}; regenerate with --overwrite.")
    if payload.get("generation_seed") != split_generation_seed(cfg, split):
        raise ValueError(f"Dataset RNG provenance mismatch at {path}; regenerate with --overwrite.")
    inputs, targets = payload.get("inputs"), payload.get("targets")
    if not isinstance(inputs, torch.Tensor) or not isinstance(targets, torch.Tensor):
        raise ValueError(f"Dataset tensors missing at {path}; regenerate with --overwrite.")
    expected_inputs, expected_targets = _expected_shapes(cfg, split)
    if tuple(inputs.shape) != expected_inputs or tuple(targets.shape) != expected_targets:
        raise ValueError(
            f"Dataset tensor shape mismatch at {path}; expected "
            f"{expected_inputs}/{expected_targets}, got "
            f"{tuple(inputs.shape)}/{tuple(targets.shape)}. "
            "Regenerate with --overwrite."
        )


def dataset_id(cfg: Any) -> str:
    """Build a readable, unique id for a generated dataset config."""
    signature = dataset_signature(cfg)
    digest = hashlib.sha1(json.dumps(signature, sort_keys=True).encode("utf-8")).hexdigest()[:8]

    parts = [
        signature["pde"],
        f"schema{signature['schema_version']}",
        f"res{signature['resolution']}",
        f"ntr{signature['n_train']}",
        f"nte{signature['n_test']}",
        f"seed{signature['seed']}",
    ]
    if cfg.pde == "burgers_1d":
        parts.append(f"ic{_safe_slug(signature['ic_type'])}")
    elif cfg.pde == "burgers_official":
        parts.append(f"source{signature['source_sha256'][:12]}")
        parts.append(f"down{signature['downsample_factor']}")
    elif cfg.pde == "darcy_2d":
        parts.append(f"corr{_safe_slug(signature['correlation_length'])}")
        parts.append(f"contrast{_safe_slug(signature['contrast'])}")
    elif cfg.pde == "darcy_official":
        parts.append(f"train{signature['train_source_sha256'][:12]}")
        parts.append(f"test{signature['test_source_sha256'][:12]}")
        parts.append(f"down{signature['downsample_factor']}")
    elif cfg.pde == "navier_stokes_2d":
        parts.append(f"nu{_safe_slug(signature['viscosity'])}")
        parts.append(f"tin{signature['t_in']}")
        parts.append(f"tout{signature['t_out']}")
        parts.append(f"dt{_safe_slug(signature['record_dt'])}")
    parts.append(digest)
    return "_".join(parts)


def dataset_dir(cfg: Any) -> Path:
    """Return the directory containing train/test tensors for ``cfg``."""
    return Path(cfg.data_root) / cfg.pde / dataset_id(cfg)


def dataset_file(cfg: Any, split: str) -> Path:
    """Return the canonical tensor file for a split."""
    return dataset_dir(cfg) / f"{split}.pt"
