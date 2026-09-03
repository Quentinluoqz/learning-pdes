"""Benchmark inference speed and memory usage across resolutions and batch sizes.

Usage:
    python scripts/profile_inference.py --config configs/experiments/exp_f_profiling.yaml
    python scripts/profile_inference.py --config configs/experiments/exp_f_profiling.yaml \
                                        --override model.name=deeponet
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.evaluation.profiler import (
    benchmark_across_batch_sizes,
    benchmark_across_resolutions,
    input_shape_for_data,
)
from src.experiment import parse_overrides, run_dir
from src.models.input_utils import initialize_model
from src.registry import build_model, resolve_model_config
from src.training.metrics import count_parameters, model_size_mb
from src.utils.device import get_device
from src.utils.io import save_results
from src.utils.seeding import seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile model inference speed")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--override", action="append", default=[])
    parser.add_argument("--resolutions", type=int, nargs="+", default=[32, 64, 128, 256])
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8, 32])
    parser.add_argument("--n-runs", type=int, default=100)
    args = parser.parse_args()

    overrides = parse_overrides(args.override)

    cfg = load_config(args.config, overrides=overrides)
    seed_everything(cfg.seed)
    device = get_device(cfg.device)

    resolved_model_cfg = resolve_model_config(cfg.model, cfg.data)
    model = build_model(cfg.model, cfg.data)
    input_shape = input_shape_for_data(cfg.data, cfg.data.resolution)
    model = initialize_model(
        model,
        torch.randn(1, *input_shape),
        device=str(device),
    )
    n_params = count_parameters(model)
    size_mb = model_size_mb(model)

    print(f"Model: {cfg.model.name} ({resolved_model_cfg.name})")
    print(f"  Parameters: {n_params:,}")
    print(f"  Size:       {size_mb:.2f} MB")
    print(f"  Device:     {device}")
    print()

    # Profile across resolutions
    print("Resolution scaling:")
    res_results = benchmark_across_resolutions(
        build_model,
        cfg,
        args.resolutions,
        device=str(device),
        n_runs=args.n_runs,
    )
    for res, metrics in res_results.items():
        print(
            f"  res={res:>4d}  mean={metrics['mean_ms']:.2f}ms  "
            f"std={metrics['std_ms']:.2f}ms  mem={metrics['peak_memory_mb']:.1f}MB"
        )

    print("\nBatch-size scaling:")
    batch_results = benchmark_across_batch_sizes(
        model,
        input_shape,
        args.batch_sizes,
        device=str(device),
        n_runs=args.n_runs,
    )
    for batch_size, metrics in batch_results.items():
        print(
            f"  batch={batch_size:>4d}  mean={metrics['mean_ms']:.2f}ms  "
            f"std={metrics['std_ms']:.2f}ms  "
            f"mem={metrics['peak_memory_mb']:.1f}MB"
        )

    # Save results
    output = {
        "model": cfg.model.name,
        "model_impl": resolved_model_cfg.name,
        "pde": cfg.data.pde,
        "param_count": n_params,
        "model_size_mb": size_mb,
        "device": str(device),
        "resolution_scaling": {str(k): v for k, v in res_results.items()},
        "batch_size_scaling": {str(k): v for k, v in batch_results.items()},
    }

    out_dir = run_dir(cfg)
    save_results(output, out_dir / "profile_results.json")
    print(f"\nResults saved to {out_dir / 'profile_results.json'}")


if __name__ == "__main__":
    main()
