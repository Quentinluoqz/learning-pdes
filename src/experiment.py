"""Shared helpers for config-driven experiment execution."""

from __future__ import annotations

import dataclasses
import hashlib
import itertools
import json
import os
import re
from pathlib import Path
from typing import Any


def parse_overrides(items: list[str]) -> dict[str, str]:
    """Parse repeated ``key=value`` CLI override strings."""
    overrides: dict[str, str] = {}
    for item in items:
        key, value = item.split("=", 1)
        overrides[key.strip()] = value.strip()
    return overrides


def expand_sweep(sweep: dict[str, list[Any]]) -> list[dict[str, str]]:
    """Expand a config ``sweep`` dict into grid-point override dicts."""
    if not sweep:
        return [{}]

    keys = list(sweep.keys())
    value_lists = [sweep[k] for k in keys]
    return [{k: str(v) for k, v in zip(keys, combo)} for combo in itertools.product(*value_lists)]


def active_sweep(sweep: dict[str, list[Any]], overrides: dict[str, str]) -> dict[str, list[Any]]:
    """Drop sweep axes that are fixed by explicit CLI overrides."""
    return {key: values for key, values in sweep.items() if key not in overrides}


def expand_experiment_sweep(
    cfg: Any,
    overrides: dict[str, str] | None = None,
) -> tuple[list[tuple[str, dict[str, str]]], list[str]]:
    """Expand a common sweep and an optional union of conditional grids.

    ``sweep_blocks`` prevents unrelated stress axes from becoming one giant
    Cartesian product. Explicit CLI overrides retain highest precedence and
    therefore remove matching common/block axes and fixed block values.
    """
    overrides = overrides or {}
    common = active_sweep(cfg.sweep, overrides)
    blocks = cfg.sweep_blocks or [{"name": "default", "sweep": {}, "overrides": {}}]
    expanded: list[tuple[str, dict[str, str]]] = []
    axes: list[str] = list(common)
    for index, raw_block in enumerate(blocks):
        if not isinstance(raw_block, dict):
            raise ValueError(f"sweep_blocks[{index}] must be a mapping")
        name = str(raw_block.get("name") or f"block_{index}")
        block_sweep = raw_block.get("sweep", {}) or {}
        fixed = raw_block.get("overrides", {}) or {}
        if not isinstance(block_sweep, dict) or not isinstance(fixed, dict):
            raise ValueError(f"sweep block {name!r} sweep/overrides must be mappings")
        overlap = set(common).intersection(block_sweep)
        if overlap:
            raise ValueError(f"sweep block {name!r} repeats common axes: {sorted(overlap)}")
        block_axes = active_sweep(block_sweep, overrides)
        for key in [*block_axes, *fixed]:
            if key not in axes:
                axes.append(key)
        fixed_values = {
            str(key): str(value) for key, value in fixed.items() if key not in overrides
        }
        for common_point in expand_sweep(common):
            for block_point in expand_sweep(block_axes):
                expanded.append((name, {**fixed_values, **common_point, **block_point}))
    exclusions = getattr(cfg, "sweep_exclude", []) or []
    for index, pattern in enumerate(exclusions):
        if not isinstance(pattern, dict):
            raise ValueError(f"sweep_exclude[{index}] must be a mapping")
    filtered = [
        (name, point)
        for name, point in expanded
        if not any(
            all(str(point.get(str(key))) == str(value) for key, value in pattern.items())
            for pattern in exclusions
        )
    ]
    return filtered, axes


def resolve_array_index(explicit: int | None) -> int | None:
    """Return an explicit array index, or ``SLURM_ARRAY_TASK_ID`` when set."""
    if explicit is not None:
        return explicit
    raw = os.environ.get("SLURM_ARRAY_TASK_ID")
    return int(raw) if raw is not None else None


def _safe_slug(value: Any) -> str:
    text = str(value).replace(".", "p")
    text = re.sub(r"[^A-Za-z0-9_-]+", "-", text)
    return text.strip("-")


def run_id(cfg: Any) -> str:
    """Build a stable run id that stays unique across sweep axes."""
    data_payload = dataclasses.asdict(cfg.data)
    data_payload.pop("data_root", None)
    data_payload.pop("allow_missing_data", None)
    _strip_compatibility_extensions(data_payload, section="data")
    training_payload = dataclasses.asdict(cfg.training)
    training_payload.pop("resume", None)
    # Default DDP protocol controls must not retroactively change historical
    # single-process run IDs.  Any non-default scaling protocol is hashed.
    if training_payload.get("expected_world_size") == 1:
        training_payload.pop("expected_world_size", None)
    if training_payload.get("global_batch_size") == 0:
        training_payload.pop("global_batch_size", None)
    if training_payload.get("run_tag") == "":
        training_payload.pop("run_tag", None)
    model_payload = dataclasses.asdict(cfg.model)
    _strip_compatibility_extensions(model_payload, section="model")
    _strip_compatibility_extensions(training_payload, section="training")
    payload = {
        "seed": cfg.seed,
        "device": cfg.device,
        "data": data_payload,
        "model": model_payload,
        "training": training_payload,
    }
    digest = hashlib.sha1(
        json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()[:8]

    data = cfg.data
    parts = [
        cfg.model.name,
        data.pde,
        f"res{data.resolution}",
        f"ntr{data.n_train}",
        f"seed{cfg.seed}",
    ]
    if data.noise_std > 0:
        parts.append(f"noise{_safe_slug(data.noise_std)}")
    if data.subsample_factor > 1:
        parts.append(f"sub{data.subsample_factor}")
    if data.target_resolution > 0:
        parts.append(f"target{data.target_resolution}")
    parts.append(digest)
    return "_".join(parts)


def resolved_config_sha256(cfg: Any) -> str:
    """Return a content hash for one fully-resolved experiment config.

    ``run_id`` is intentionally compact and human-readable.  Campaign
    orchestration needs a stronger witness: a retry must be able to prove that
    the resolved configuration it is about to execute is exactly the one that
    was planned.  This helper is deliberately based on the typed dataclass,
    not YAML presentation, so comments and key order do not affect it.
    """
    payload = dataclasses.asdict(cfg)
    payload.pop("sweep_blocks", None)
    payload.pop("sweep_exclude", None)
    _strip_compatibility_extensions(payload["data"], section="data")
    _strip_compatibility_extensions(payload["model"], section="model")
    _strip_compatibility_extensions(payload["training"], section="training")
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    ).hexdigest()


def scaling_protocol_payload(cfg: Any) -> dict[str, Any]:
    """Return the invariant portion of a strong-scaling comparison.

    Seed, rank count, per-rank batch, and run tag intentionally vary across a
    scaling matrix.  All model, data, optimiser, and global-batch controls
    must remain identical before throughput rows may share one efficiency
    curve.
    """
    training = dataclasses.asdict(cfg.training)
    model = dataclasses.asdict(cfg.model)
    data = dataclasses.asdict(cfg.data)
    _strip_compatibility_extensions(training, section="training")
    _strip_compatibility_extensions(model, section="model")
    _strip_compatibility_extensions(data, section="data")
    for key in ("batch_size", "expected_world_size", "run_tag", "resume"):
        training.pop(key, None)
    return {
        "data": data,
        "model": model,
        "training": training,
    }


def scaling_protocol_sha256(cfg: Any) -> str:
    """Hash :func:`scaling_protocol_payload` for result-side compatibility checks."""
    return _sha256_payload(scaling_protocol_payload(cfg))


def _sha256_payload(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    ).hexdigest()


def _strip_compatibility_extensions(payload: dict[str, Any], *, section: str) -> None:
    """Keep pre-T5 identities stable when all new controls are at defaults."""
    map_fields = {
        "data": {"target_resolution_by_pde"},
        "model": {
            "width_by_model",
            "modes_by_model",
            "n_layers_by_model",
            "activation_by_model",
            "normalization_by_model",
        },
        "training": {
            "epochs_by_model",
            "batch_size_by_model",
            "lr_by_model",
            "scheduler_by_model",
            "weight_decay_by_model",
            "grad_clip_by_model",
            "optimizer_by_model",
            "derivative_loss_weight_by_model",
        },
    }
    for key in map_fields.get(section, set()):
        payload.pop(key, None)
    defaults = {
        "model": {
            "ff_factor": 4,
            "ff_layers": 2,
            "share_weight": True,
            "ff_weight_norm": False,
            "layer_norm": False,
            "input_dropout": 0.0,
            "spectral_gain": 1.0,
            "n_heads": 8,
            "slice_num": 64,
            "mlp_ratio": 1,
            "ref": 8,
            "unified_pos": True,
            "attention_kernel": 3,
        },
        "training": {
            "optimizer": "adam",
            "derivative_loss_weight": 0.0,
            "selection_split": "test",
            "validation_fraction": 0.1,
            "scheduler_horizon": 0,
        },
    }
    for key, default in defaults.get(section, {}).items():
        if payload.get(key) == default:
            payload.pop(key, None)


def run_dir(cfg: Any) -> Path:
    """Return the canonical output directory for a resolved config."""
    return Path(cfg.results_dir) / cfg.name / run_id(cfg)
