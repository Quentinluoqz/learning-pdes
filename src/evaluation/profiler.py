"""Inference-time and memory profiling utilities.

Used by Experiment F to measure wall-clock inference time and peak GPU
memory for each model at various resolutions and batch sizes.

Usage::

    from src.evaluation.profiler import benchmark_inference
    results = benchmark_inference(model, input_shape=(1, 64), device="cuda")
    # results = {"mean_ms": 1.23, "std_ms": 0.05, "peak_memory_mb": 142.0}
"""

from __future__ import annotations

import time
from typing import Any

import torch
import torch.nn as nn

from src.registry import resolve_model_config


def input_shape_for_data(data_cfg: Any, resolution: int) -> tuple[int, ...]:
    """Return the channel-first shape of one synthetic profiler sample."""
    if resolution <= 0:
        raise ValueError("resolution must be positive")
    pde = data_cfg.pde
    if pde in {"burgers_1d", "burgers_official"}:
        return (1, resolution)
    if pde in {"darcy_2d", "darcy_official"}:
        return (1, resolution, resolution)
    if pde == "navier_stokes_2d":
        t_in = int(data_cfg.t_in)
        if t_in <= 0:
            raise ValueError("data.t_in must be positive")
        return (t_in, resolution, resolution)
    raise ValueError(f"Unsupported PDE for profiling: {pde!r}")


def benchmark_inference(
    model: nn.Module,
    input_shape: tuple[int, ...],
    device: str = "cuda",
    batch_size: int = 1,
    n_warmup: int = 10,
    n_runs: int = 100,
) -> dict[str, float]:
    """Measure inference latency and peak memory for a model.

    Args:
        model: A trained ``nn.Module`` (already on ``device``).
        input_shape: Shape of a *single* sample **without** the batch dim.
            For Burgers 1D: ``(1, 64)``  → model input ``(B, 1, 64)``
            For Darcy 2D:  ``(1, 64, 64)`` → model input ``(B, 1, 64, 64)``
        device: Torch device string.
        batch_size: Batch size for the benchmark.
        n_warmup: Number of warmup iterations (not timed).
        n_runs: Number of timed iterations.

    Returns:
        Dict with keys:
            - ``"mean_ms"``: Mean inference time in milliseconds.
            - ``"std_ms"``: Std-dev of inference time in milliseconds.
            - ``"min_ms"``: Minimum inference time.
            - ``"max_ms"``: Maximum inference time.
            - ``"peak_memory_mb"``: Peak GPU memory allocated during benchmark (MB).
              Returns 0.0 if running on CPU.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if n_warmup < 0:
        raise ValueError("n_warmup must be non-negative")
    if n_runs <= 0:
        raise ValueError("n_runs must be positive")

    model.eval()
    model.to(device)

    # Create dummy input: (batch_size, *input_shape)
    dummy_input = torch.randn(batch_size, *input_shape, device=device)

    # Reset peak memory stats if CUDA
    is_cuda = device.startswith("cuda")
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(device)

    # Warmup
    with torch.no_grad():
        for _ in range(n_warmup):
            _ = model(dummy_input)

    # Synchronize before timing
    if is_cuda:
        torch.cuda.synchronize(device)

    # Timed runs
    times: list[float] = []
    with torch.no_grad():
        for _ in range(n_runs):
            if is_cuda:
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            _ = model(dummy_input)
            if is_cuda:
                torch.cuda.synchronize(device)
            t1 = time.perf_counter()
            times.append((t1 - t0) * 1000.0)  # ms

    times_tensor = torch.tensor(times)
    peak_mem = 0.0
    if is_cuda:
        peak_mem = torch.cuda.max_memory_allocated(device) / (1024**2)

    return {
        "mean_ms": times_tensor.mean().item(),
        "std_ms": times_tensor.std(unbiased=False).item(),
        "min_ms": times_tensor.min().item(),
        "max_ms": times_tensor.max().item(),
        "peak_memory_mb": peak_mem,
    }


def benchmark_across_batch_sizes(
    model: nn.Module,
    input_shape: tuple[int, ...],
    batch_sizes: list[int],
    device: str = "cuda",
    n_warmup: int = 10,
    n_runs: int = 100,
) -> dict[int, dict[str, float]]:
    """Run inference benchmarks at multiple batch sizes.

    Args:
        model: A trained ``nn.Module``.
        input_shape: Single-sample spatial shape (no batch dim).
        batch_sizes: List of batch sizes to test.
        device: Torch device string.
        n_warmup: Warmup iterations per batch size.
        n_runs: Timed iterations per batch size.

    Returns:
        Dict mapping each batch size to its benchmark results
        (same format as ``benchmark_inference``).
    """
    results: dict[int, dict[str, float]] = {}
    for bs in batch_sizes:
        results[bs] = benchmark_inference(
            model,
            input_shape,
            device=device,
            batch_size=bs,
            n_warmup=n_warmup,
            n_runs=n_runs,
        )
    return results


def benchmark_across_resolutions(
    model_builder: Any,
    cfg: Any,
    resolutions: list[int],
    device: str = "cuda",
    batch_size: int = 1,
    n_warmup: int = 10,
    n_runs: int = 100,
) -> dict[int, dict[str, float]]:
    """Benchmark a model at multiple spatial resolutions.

    Builds a fresh model for each resolution (since FNO's spectral layers
    are resolution-independent, this tests actual runtime scaling).

    Args:
        model_builder: Callable ``(cfg) -> nn.Module``, e.g. ``build_model``.
        cfg: ModelConfig (or ExperimentConfig with a ``.model`` attribute).
        resolutions: List of spatial resolutions to test.
        device: Torch device string.
        batch_size: Batch size for benchmarks.
        n_warmup: Warmup iterations.
        n_runs: Timed iterations.

    Returns:
        Dict mapping each resolution to its benchmark results.
    """
    results: dict[int, dict[str, float]] = {}
    data_cfg = cfg.data if hasattr(cfg, "data") else None
    model_cfg = cfg if not hasattr(cfg, "model") else cfg.model
    resolved_model_cfg = resolve_model_config(model_cfg, data_cfg)

    for res in resolutions:
        model = model_builder(resolved_model_cfg).to(device)
        if data_cfg is not None:
            input_shape = input_shape_for_data(data_cfg, res)
        else:
            is_1d = "1d" in resolved_model_cfg.name or resolved_model_cfg.name == "deeponet"
            input_shape = (1, res) if is_1d else (1, res, res)

        results[res] = benchmark_inference(
            model,
            input_shape,
            device=device,
            batch_size=batch_size,
            n_warmup=n_warmup,
            n_runs=n_runs,
        )
        del model

    return results
