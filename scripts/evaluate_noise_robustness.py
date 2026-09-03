#!/usr/bin/env python3
"""Noise-robustness evaluation for trained neural operators.

Tests model performance when Gaussian noise is added to inputs at inference
time.  Does NOT retrain — evaluates a fixed checkpoint under degradation.

PDEs supported:
    Burgers 1D:  noise on initial condition u0(x)
    Darcy 2D:    noise on log-permeability field log(a(x,y))

Noise definition (relative Gaussian noise):
    x_noisy = x + sigma * |x_rms| * epsilon,   epsilon ~ N(0, 1)

    where sigma is the noise level (0.01, 0.05, 0.10) and |x_rms| is the
    root-mean-square of the input field.  This makes the noise proportional
    to the signal strength, avoiding division-by-zero issues at near-zero
    points and giving a physically meaningful signal-to-noise ratio.

    For Darcy flow, the noisy log(a) is clamped to [log(a_min), log(a_max)]
    of the clean field to prevent exp() from producing extreme values.

Usage:
    # Burgers:
    python scripts/evaluate_noise_robustness.py \
        --pde burgers_1d \
        --checkpoint results/fno1d_burgers/checkpoints/best.pt \
        --model fno1d \
        --test-data data/burgers_1d/burgers_test.h5

    # Darcy:
    python scripts/evaluate_noise_robustness.py \
        --pde darcy_2d \
        --checkpoint results/fno2d_darcy/checkpoints/best.pt \
        --model fno2d \
        --test-data data/darcy_2d/darcy_test.h5

Design decisions
----------------
1. Relative noise:  sigma * rms(x) * N(0,1)
   - Proportional to signal strength → consistent SNR across samples
   - Avoids division by zero at near-zero points
   - sigma=0.01 ≈ 1% noise, sigma=0.10 ≈ 10% noise

2. Darcy coefficient validity:
   - Noise is added to log(a), not a, so a = exp(log(a) + noise) > 0
   - Clamp noisy log(a) to [min(clean log_a), max(clean log_a)] to
     prevent extreme permeability values that would cause solver issues

3. No clipping/smoothing for Burgers — the noisy u0 is a valid function
   on the same grid; the model should handle it.

4. Multiple noise seeds (default 10): each evaluation uses independent
   random draws to estimate the variance of the noise-induced error.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ────────────────────────────────────────────────────────────────────
# 1. Model loading
# ────────────────────────────────────────────────────────────────────


def load_model(pde: str, model_name: str, checkpoint: str, device: str) -> nn.Module:
    """Load a trained model from checkpoint."""
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)

    if model_name == "fno1d":
        from scripts.train_fno1d import FNO1d

        kw = ckpt.get("model_kwargs", {"in_channels": 2, "width": 64, "modes": 16, "n_layers": 4})
        model = FNO1d(**kw)
    elif model_name == "deeponet":
        from scripts.train_deeponet import DeepONet, DeepONetGrid

        kw = ckpt.get("model_kwargs", {})
        nx = kw.pop("nx", 64)
        model = DeepONetGrid(DeepONet(**kw), nx=nx)
    elif model_name == "fno2d":
        from scripts.train_fno2d import FNO2d

        kw = ckpt.get("model_kwargs", {"in_channels": 3, "width": 32, "modes": 12, "n_layers": 4})
        model = FNO2d(**kw)
    elif model_name == "unet2d":
        from scripts.train_unet2d import UNet2d

        kw = ckpt.get("model_kwargs", {"in_channels": 3, "base_ch": 24, "n_levels": 3})
        model = UNet2d(**kw)
    else:
        raise ValueError(f"Unknown model: {model_name}")

    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model


# ────────────────────────────────────────────────────────────────────
# 2. Data loading
# ────────────────────────────────────────────────────────────────────


def load_burgers_test(path: str) -> tuple[Tensor, Tensor]:
    """Load Burgers test data → (inputs, targets).

    inputs:  (N, nx, 2) — u0 + x coord
    targets: (N, nx)
    """
    with h5py.File(path, "r") as f:
        u0 = torch.from_numpy(f["input"][:]).float()
        uT = torch.from_numpy(f["target"][:]).float()
        x = f["x"][:]
    N, nx = u0.shape
    xc = torch.from_numpy(x).float().unsqueeze(0).expand(N, -1)
    inputs = torch.stack([u0, xc], dim=-1)  # (N, nx, 2)
    return inputs, uT


def load_darcy_test(path: str) -> tuple[Tensor, Tensor]:
    """Load Darcy test data → (inputs, targets).

    inputs:  (N, nx, ny, 3) — log_a + x,y coords
    targets: (N, nx, ny)
    """
    with h5py.File(path, "r") as f:
        log_a = torch.from_numpy(f["input"][:]).float()
        u = torch.from_numpy(f["target"][:]).float()
        x = f["x"][:]
        y = f["y"][:]
    N, nx, ny = log_a.shape
    xc = torch.from_numpy(x).float().unsqueeze(1).expand(nx, ny)
    yc = torch.from_numpy(y).float().unsqueeze(0).expand(nx, ny)
    inputs = torch.stack(
        [
            log_a,
            xc.unsqueeze(0).expand(N, -1, -1),
            yc.unsqueeze(0).expand(N, -1, -1),
        ],
        dim=-1,
    )
    return inputs, u


# ────────────────────────────────────────────────────────────────────
# 3. Noise injection
# ────────────────────────────────────────────────────────────────────


def add_relative_noise(
    x: Tensor,
    noise_level: float,
    noise_seed: int,
    clamp_range: tuple[float, float] | None = None,
) -> Tensor:
    """Add relative Gaussian noise to input tensor.

    x_noisy = x + noise_level * rms(x_per_sample) * epsilon

    Args:
        x: Input tensor (N, *spatial) or (N, *spatial, C).
        noise_level: Relative noise magnitude (0.01 = 1%).
        noise_seed: Random seed for reproducibility.
        clamp_range: Optional (min, max) to clamp noisy values.

    Returns:
        Noisy input tensor, same shape as x.
    """
    if noise_level <= 0:
        return x.clone()

    rng = torch.Generator()
    rng.manual_seed(noise_seed)

    # Compute per-sample RMS of the first channel (the actual signal)
    if x.ndim == 3:
        # Burgers: (N, nx, 2) — noise only on channel 0 (u0)
        signal = x[:, :, 0]
        rms = torch.sqrt(torch.mean(signal**2, dim=1, keepdim=True))  # (N, 1)
        noise = noise_level * rms.unsqueeze(-1) * torch.randn(x.shape, generator=rng)
        # Only add noise to channel 0
        x_noisy = x.clone()
        x_noisy[:, :, 0] += noise[:, :, 0]
    elif x.ndim == 4:
        # Darcy: (N, nx, ny, 3) — noise only on channel 0 (log_a)
        signal = x[:, :, :, 0]
        rms = torch.sqrt(torch.mean(signal**2, dim=(1, 2), keepdim=True))  # (N, 1, 1)
        noise = noise_level * rms.unsqueeze(-1) * torch.randn(x.shape, generator=rng)
        x_noisy = x.clone()
        x_noisy[:, :, :, 0] += noise[:, :, :, 0]
    else:
        # Generic: noise on all of x
        rms = torch.sqrt(torch.mean(x**2, dim=tuple(range(1, x.ndim)), keepdim=True))
        x_noisy = x + noise_level * rms * torch.randn(x.shape, generator=rng)

    # Clamp if requested
    if clamp_range is not None:
        x_noisy = torch.clamp(x_noisy, clamp_range[0], clamp_range[1])

    return x_noisy


# ────────────────────────────────────────────────────────────────────
# 4. Metrics
# ────────────────────────────────────────────────────────────────────


def compute_metrics(pred: Tensor, target: Tensor) -> dict[str, float]:
    pf = pred.reshape(pred.shape[0], -1)
    tf = target.reshape(target.shape[0], -1)
    rel = (torch.norm(pf - tf, dim=1) / (torch.norm(tf, dim=1) + 1e-8)).numpy()
    mse = torch.mean((pred - target) ** 2, dim=tuple(range(1, pred.ndim))).numpy()
    mae = torch.mean(torch.abs(pred - target), dim=tuple(range(1, pred.ndim))).numpy()
    return {
        "relative_l2_mean": float(np.mean(rel)),
        "relative_l2_std": float(np.std(rel)),
        "mse_mean": float(np.mean(mse)),
        "mae_mean": float(np.mean(mae)),
        "max_abs_error": float(torch.max(torch.abs(pred - target)).item()),
    }


# ────────────────────────────────────────────────────────────────────
# 5. Evaluation loop
# ────────────────────────────────────────────────────────────────────


@torch.no_grad()
def evaluate_with_noise(
    model: nn.Module,
    inputs: Tensor,
    targets: Tensor,
    noise_level: float,
    noise_seeds: list[int],
    device: str,
    pde: str,
    batch_size: int = 64,
) -> dict:
    """Evaluate model on noisy inputs for multiple noise seeds.

    Returns dict with mean/std of metrics across seeds.
    """
    # Determine clamp range for Darcy
    clamp_range = None
    if pde == "darcy_2d" and noise_level > 0:
        log_a_clean = inputs[:, :, :, 0]
        clamp_range = (float(log_a_clean.min()), float(log_a_clean.max()))

    all_metrics = []
    for seed in noise_seeds:
        x_noisy = add_relative_noise(inputs, noise_level, seed, clamp_range)

        # Run inference
        preds = []
        for i in range(0, x_noisy.shape[0], batch_size):
            xb = x_noisy[i : i + batch_size].to(device)
            preds.append(model(xb).cpu())
        preds = torch.cat(preds, dim=0)

        m = compute_metrics(preds, targets)
        all_metrics.append(m)

    # Aggregate across seeds
    result = {"noise_level": noise_level, "n_seeds": len(noise_seeds)}
    for key in all_metrics[0]:
        vals = [m[key] for m in all_metrics]
        result[f"{key}_mean"] = float(np.mean(vals))
        result[f"{key}_std"] = float(np.std(vals))

    return result


# ────────────────────────────────────────────────────────────────────
# 6. Plotting
# ────────────────────────────────────────────────────────────────────


def plot_noise_robustness(
    results: list[dict],
    save_path: Path,
) -> None:
    """Plot noise level vs relative L2 error with error bars."""
    noise_levels = [r["noise_level"] for r in results]
    means = [r["relative_l2_mean_mean"] for r in results]
    stds = [r["relative_l2_mean_std"] for r in results]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.errorbar(
        noise_levels, means, yerr=stds, marker="o", capsize=5, lw=2, markersize=8, color="#2171b5"
    )
    ax.set_xlabel("Noise level (σ)", fontsize=12)
    ax.set_ylabel("Relative L2 error", fontsize=12)
    ax.set_title("Noise robustness", fontsize=13)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3, which="both")

    # Annotate clean baseline
    if noise_levels[0] == 0:
        ax.axhline(means[0], color="gray", ls="--", alpha=0.5, label=f"clean: {means[0]:.4f}")
        ax.legend(fontsize=10)

    fig.tight_layout()
    fig.savefig(save_path.with_suffix(".png"), dpi=150)
    fig.savefig(save_path.with_suffix(".pdf"))
    plt.close(fig)


def plot_multi_model(
    all_results: dict[str, list[dict]],
    save_path: Path,
) -> None:
    """Plot noise robustness curves for multiple models on one axes."""
    colors = {
        "fno1d": "#2171b5",
        "fno2d": "#2171b5",
        "deeponet": "#cb181d",
        "unet1d": "#238b45",
        "unet2d": "#238b45",
    }
    markers = {"fno1d": "o", "fno2d": "o", "deeponet": "s", "unet1d": "^", "unet2d": "^"}
    nice = {
        "fno1d": "FNO-1D",
        "fno2d": "FNO-2D",
        "deeponet": "DeepONet",
        "unet1d": "U-Net",
        "unet2d": "U-Net",
    }

    fig, ax = plt.subplots(figsize=(7, 5))
    for model, results in all_results.items():
        noise_levels = [r["noise_level"] for r in results]
        means = [r["relative_l2_mean_mean"] for r in results]
        stds = [r["relative_l2_mean_std"] for r in results]
        ax.errorbar(
            noise_levels,
            means,
            yerr=stds,
            marker=markers.get(model, "x"),
            color=colors.get(model, "gray"),
            capsize=4,
            lw=2,
            markersize=8,
            label=nice.get(model, model),
        )

    ax.set_xlabel("Noise level (σ)", fontsize=12)
    ax.set_ylabel("Relative L2 error", fontsize=12)
    ax.set_title("Noise robustness comparison", fontsize=13)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, which="both")

    fig.tight_layout()
    fig.savefig(save_path.with_suffix(".png"), dpi=150)
    fig.savefig(save_path.with_suffix(".pdf"))
    plt.close(fig)


# ────────────────────────────────────────────────────────────────────
# 7. Main
# ────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="Noise-robustness evaluation for neural operators")
    parser.add_argument("--pde", type=str, required=True, choices=["burgers_1d", "darcy_2d"])
    parser.add_argument(
        "--checkpoint", type=str, required=True, help="Path to model checkpoint (.pt)"
    )
    parser.add_argument(
        "--model", type=str, required=True, choices=["fno1d", "deeponet", "fno2d", "unet2d"]
    )
    parser.add_argument(
        "--test-data", type=str, required=True, help="Path to clean test data (.h5 or .pt)"
    )
    parser.add_argument(
        "--noise-levels",
        type=float,
        nargs="+",
        default=[0.0, 0.01, 0.05, 0.10],
        help="Noise levels (default: 0%% 1%% 5%% 10%%)",
    )
    parser.add_argument(
        "--noise-seeds",
        type=int,
        nargs="+",
        default=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        help="Random seeds for noise (default: 0..9)",
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    # Device
    if args.device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    else:
        device = args.device
    print(f"Device: {device}")

    # Output dir
    if args.output_dir is None:
        output_dir = Path(args.checkpoint).parent.parent / "noise_eval"
    else:
        output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load model
    print(f"Loading model: {args.model}")
    model = load_model(args.pde, args.model, args.checkpoint, device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parameters: {n_params:,}")

    # Load data
    print(f"Loading test data: {args.test_data}")
    if args.pde == "burgers_1d":
        inputs, targets = load_burgers_test(args.test_data)
    else:
        inputs, targets = load_darcy_test(args.test_data)
    print(f"  Shape: inputs={tuple(inputs.shape)}, targets={tuple(targets.shape)}")

    # Evaluate at each noise level
    print(f"\nNoise levels: {args.noise_levels}")
    print(f"Noise seeds:  {len(args.noise_seeds)} per level")
    print("-" * 60)

    results = []
    for noise_level in args.noise_levels:
        print(f"  σ = {noise_level:.2f} ...", end=" ", flush=True)
        r = evaluate_with_noise(
            model,
            inputs,
            targets,
            noise_level,
            args.noise_seeds,
            device,
            args.pde,
            args.batch_size,
        )
        results.append(r)
        print(f"rel_l2 = {r['relative_l2_mean_mean']:.6f} ± {r['relative_l2_mean_std']:.6f}")

    # Save CSV
    csv_path = output_dir / "noise_robustness.csv"
    fieldnames = [
        "noise_level",
        "n_seeds",
        "relative_l2_mean_mean",
        "relative_l2_mean_std",
        "mse_mean_mean",
        "mse_mean_std",
        "mae_mean_mean",
        "mae_mean_std",
        "max_abs_error_mean",
        "max_abs_error_std",
    ]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow({k: r.get(k, "") for k in fieldnames})
    print(f"\nSaved CSV: {csv_path}")

    # Save JSON
    json_path = output_dir / "noise_robustness.json"
    with open(json_path, "w") as f:
        json.dump(
            {
                "model": args.model,
                "pde": args.pde,
                "checkpoint": str(args.checkpoint),
                "n_params": n_params,
                "noise_levels": args.noise_levels,
                "n_noise_seeds": len(args.noise_seeds),
                "results": results,
            },
            f,
            indent=2,
        )
    print(f"Saved JSON: {json_path}")

    # Plot
    plot_noise_robustness(results, output_dir / "noise_robustness_curve")
    print(f"Saved plot: {output_dir / 'noise_robustness_curve.png'}")

    # Summary table
    print(f"\n{'=' * 55}")
    print(f"NOISE ROBUSTNESS: {args.model} on {args.pde}")
    print(f"{'=' * 55}")
    print(f"{'σ':>8}  {'Rel L2':>14}  {'MSE':>14}  {'MAE':>14}")
    print("-" * 55)
    for r in results:
        print(
            f"{r['noise_level']:>8.2f}  "
            f"{r['relative_l2_mean_mean']:>7.4f} ± {r['relative_l2_mean_std']:<5.4f}  "
            f"{r['mse_mean_mean']:>7.2e} ± {r['mse_mean_std']:<5.1e}  "
            f"{r['mae_mean_mean']:>7.4f} ± {r['mae_mean_std']:<5.4f}"
        )
    print(f"{'=' * 55}")


if __name__ == "__main__":
    main()
