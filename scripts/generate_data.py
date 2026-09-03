"""Generate canonical PDE tensor datasets from configs.

Usage:
    python scripts/generate_data.py --config configs/experiments/exp_a_baseline.yaml
    python scripts/generate_data.py --config configs/experiments/exp_b_data_efficiency.yaml --sweep

The generated .pt files are saved under the canonical ``data_dir`` from the
resolved config, keyed by all data-generation parameters.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from src.config import DataConfig, load_config
from src.data.paths import (
    DATASET_SCHEMA_VERSION,
    dataset_dir,
    dataset_file,
    dataset_signature,
    split_generation_seed,
    validate_dataset_payload,
)
from src.experiment import expand_experiment_sweep, parse_overrides
from src.utils.seeding import seed_everything


def _write_payload_atomic(path: Path, payload: dict) -> None:
    """Publish a complete split atomically, never a partially saved tensor."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def _generate_splits(cfg: DataConfig, dataset_type, label: str) -> None:
    """Generate independent canonical splits without loading stale tensors.

    A custom, nonexistent scratch directory deliberately bypasses canonical
    loader validation.  This makes ``--overwrite`` capable of repairing a
    damaged schema-v2 cache rather than failing before generation begins.
    """
    scratch_dir = dataset_dir(cfg) / ".generation_scratch"
    for split in ("train", "test"):
        n = cfg.n_train if split == "train" else cfg.n_test
        print(f"Generating {label} {split} set ({n} samples)...")
        ds = dataset_type(cfg, split=split, allow_missing=True, data_dir=scratch_dir)
        generation_seed = split_generation_seed(cfg, split)
        ds.generate(seed=generation_seed)
        out_path = dataset_file(cfg, split)
        _write_payload_atomic(
            out_path,
            {
                "inputs": ds.inputs,
                "targets": ds.targets,
                "signature": dataset_signature(cfg),
                "schema_version": DATASET_SCHEMA_VERSION,
                "split": split,
                "generation_seed": generation_seed,
            },
        )
        print(
            f"  Saved to {out_path} input_shape={tuple(ds.inputs.shape)} "
            f"target_shape={tuple(ds.targets.shape)}"
        )


def generate_burgers(cfg: DataConfig) -> None:
    """Generate independent schema-v2 Burgers train and test datasets."""
    from src.data.burgers1d import Burgers1DDataset

    _generate_splits(cfg, Burgers1DDataset, "Burgers 1D")


def generate_darcy(cfg: DataConfig) -> None:
    """Generate independent schema-v2 Darcy train and test datasets."""
    from src.data.darcy2d import Darcy2DDataset

    _generate_splits(cfg, Darcy2DDataset, "Darcy 2D")


def generate_navier_stokes(cfg: DataConfig) -> None:
    """Generate independent schema-v2 NS2D train and test datasets."""
    from src.data.ns2d import NavierStokes2DDataset

    _generate_splits(cfg, NavierStokes2DDataset, "Navier-Stokes 2D")


def generate_dataset(cfg: DataConfig, overwrite: bool = False) -> Path:
    """Generate one resolved data config if needed."""
    out_dir = dataset_dir(cfg)
    train_path = dataset_file(cfg, "train")
    test_path = dataset_file(cfg, "test")
    if train_path.exists() and test_path.exists() and not overwrite:
        for split, path in (("train", train_path), ("test", test_path)):
            validate_dataset_payload(torch.load(path, weights_only=True), cfg, split, path)
        print(f"Dataset exists, skipping: {out_dir}")
        return out_dir

    if cfg.pde == "burgers_1d":
        generate_burgers(cfg)
    elif cfg.pde == "darcy_2d":
        generate_darcy(cfg)
    elif cfg.pde == "navier_stokes_2d":
        generate_navier_stokes(cfg)
    else:
        raise ValueError(f"Unknown PDE: {cfg.pde}")

    return out_dir


def verify_dataset(cfg: DataConfig) -> Path:
    """Validate one canonical dataset without generating or changing files."""
    out_dir = dataset_dir(cfg)
    for split in ("train", "test"):
        path = dataset_file(cfg, split)
        if not path.is_file():
            raise FileNotFoundError(f"Canonical {split} dataset is missing: {path}")
        payload = torch.load(path, weights_only=True)
        validate_dataset_payload(payload, cfg, split, path)
        print(f"Verified schema v{DATASET_SCHEMA_VERSION}: {path}")
    return out_dir


def _data_key(cfg: DataConfig) -> str:
    """Deduplicate only physical tensor identities, not runtime transforms."""
    return json.dumps(dataset_signature(cfg), sort_keys=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate PDE datasets")
    parser.add_argument("--config", type=str, help="Path to experiment YAML")
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Config overrides in key=value format (repeatable)",
    )
    parser.add_argument(
        "--sweep", action="store_true", help="Generate every unique data config in the config sweep"
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Load and validate canonical train/test tensors without generating data",
    )

    # Compatibility path for quick one-off dataset generation.
    parser.add_argument(
        "--pde",
        type=str,
        choices=["burgers_1d", "darcy_2d", "navier_stokes_2d"],
    )
    parser.add_argument("--n-train", type=int, default=1000)
    parser.add_argument("--n-test", type=int, default=200)
    parser.add_argument("--resolution", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.verify_only and args.overwrite:
        parser.error("--verify-only and --overwrite cannot be used together")

    overrides = parse_overrides(args.override)

    if args.config:
        base_cfg = load_config(args.config, overrides=overrides)
        if args.sweep:
            expanded, _ = expand_experiment_sweep(base_cfg, overrides)
            grid = [point for _, point in expanded]
        else:
            grid = [{}]
        data_cfgs = []
        seen = set()
        for grid_overrides in grid:
            merged = {**grid_overrides, **overrides}
            cfg = load_config(args.config, overrides=merged)
            key = _data_key(cfg.data)
            if key not in seen:
                data_cfgs.append(cfg.data)
                seen.add(key)
    else:
        if args.pde is None:
            parser.error("Either --config or --pde is required.")
        data_cfgs = [
            DataConfig(
                pde=args.pde,
                resolution=args.resolution,
                n_train=args.n_train,
                n_test=args.n_test,
                seed=args.seed,
            )
        ]

    for cfg in data_cfgs:
        seed_everything(cfg.seed)
        if args.verify_only:
            out_dir = verify_dataset(cfg)
        else:
            out_dir = generate_dataset(cfg, overwrite=args.overwrite)
        print(f"Dataset ready: {out_dir}")

    print("Done.")


if __name__ == "__main__":
    main()
