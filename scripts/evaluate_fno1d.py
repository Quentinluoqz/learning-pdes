#!/usr/bin/env python3
"""Evaluate a trained FNO-1D checkpoint on the Burgers test set.

Computes:
    1. Relative L2 error (per-sample and mean)
    2. MSE
    3. MAE
    4. Inference time per sample
    5. Plots: true vs predicted vs absolute error for 5 random test samples

Saves metrics to a JSON file and plots to PNG.

Usage:
    python scripts/evaluate_fno1d.py \
        --checkpoint results/fno1d_burgers/checkpoints/best.pt \
        --test-data   data/burgers_1d/burgers.h5

    # With .pt data format:
    python scripts/evaluate_fno1d.py \
        --checkpoint results/fno1d_burgers/checkpoints/best.pt \
        --test-data   data/burgers_1d/burgers_test.pt
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.data import DataLoader, TensorDataset

# Reuse the model definition from training script
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.train_fno1d import FNO1d

# ────────────────────────────────────────────────────────────────────
# 1. Checkpoint loading
# ────────────────────────────────────────────────────────────────────


def load_model_from_checkpoint(
    checkpoint_path: str | Path,
    device: str,
) -> tuple[nn.Module, dict]:
    """Load FNO1d model from a training checkpoint.

    Args:
        checkpoint_path: Path to .pt checkpoint saved by train_fno1d.py.
        device: Target device.

    Returns:
        model: Loaded model in eval mode.
        checkpoint: Raw checkpoint dict (contains metadata).
    """
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Reconstruct model from saved kwargs
    kwargs = ckpt.get(
        "model_kwargs",
        {
            "in_channels": 2,
            "width": 64,
            "modes": 16,
            "n_layers": 4,
        },
    )
    model = FNO1d(**kwargs).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    return model, ckpt


# ────────────────────────────────────────────────────────────────────
# 2. Data loading (supports both .h5 and .pt)
# ────────────────────────────────────────────────────────────────────


def load_test_data(path: str | Path) -> tuple[Tensor, Tensor, np.ndarray]:
    """Load test data from HDF5 or PyTorch format.

    Returns:
        inputs:  (N, nx, 2) — u0(x) + x coordinate
        targets: (N, nx)    — u(x, T)
        x_grid:  (nx,)     — spatial coordinates
    """
    path = str(path)

    if path.endswith(".h5") or path.endswith(".hdf5"):
        with h5py.File(path, "r") as f:
            u0 = torch.from_numpy(f["input"][:]).float()
            uT = torch.from_numpy(f["target"][:]).float()
            x = f["x"][:]
    else:
        saved = torch.load(path, weights_only=True)
        u0 = saved["inputs"].float()
        uT = saved["targets"].float()
        x = np.linspace(0, 1, u0.shape[1])

    N, nx = u0.shape
    x_grid = torch.from_numpy(x).float()
    x_channel = x_grid.unsqueeze(0).expand(N, -1)
    inputs = torch.stack([u0, x_channel], dim=-1)  # (N, nx, 2)

    return inputs, uT, x


# ────────────────────────────────────────────────────────────────────
# 3. Metrics
# ────────────────────────────────────────────────────────────────────


def compute_metrics(
    pred: Tensor,
    target: Tensor,
) -> dict[str, float | list[float]]:
    """Compute all evaluation metrics.

    Args:
        pred:   (N, nx)
        target: (N, nx)

    Returns:
        Dict with scalar metrics and per-sample relative L2 errors.
    """
    pred_flat = pred.reshape(pred.shape[0], -1)
    target_flat = target.reshape(target.shape[0], -1)

    # Per-sample relative L2
    diff_norm = torch.norm(pred_flat - target_flat, dim=1)
    target_norm = torch.norm(target_flat, dim=1)
    rel_l2_per_sample = (diff_norm / (target_norm + 1e-8)).numpy()

    # Per-sample MSE and MAE
    mse_per_sample = torch.mean((pred - target) ** 2, dim=1).numpy()
    mae_per_sample = torch.mean(torch.abs(pred - target), dim=1).numpy()

    return {
        "relative_l2_mean": float(np.mean(rel_l2_per_sample)),
        "relative_l2_std": float(np.std(rel_l2_per_sample)),
        "relative_l2_median": float(np.median(rel_l2_per_sample)),
        "mse_mean": float(np.mean(mse_per_sample)),
        "mae_mean": float(np.mean(mae_per_sample)),
        "max_abs_error": float(torch.max(torch.abs(pred - target)).item()),
        "per_sample_relative_l2": rel_l2_per_sample.tolist(),
        "per_sample_mse": mse_per_sample.tolist(),
        "per_sample_mae": mae_per_sample.tolist(),
    }


def measure_inference_time(
    model: nn.Module,
    input_tensor: Tensor,
    device: str,
    n_warmup: int = 10,
    n_repeats: int = 100,
) -> dict[str, float]:
    """Measure per-sample inference time.

    Args:
        model: Trained model in eval mode.
        input_tensor: Single sample (1, nx, 2) or batch.
        device: Device string.
        n_warmup: Warmup iterations (not timed).
        n_repeats: Timed iterations.

    Returns:
        Dict with mean, std, min, max inference times (ms).
    """
    model.eval()
    x = input_tensor.to(device)

    # Warmup
    with torch.no_grad():
        for _ in range(n_warmup):
            _ = model(x)

    # Synchronize if CUDA
    if device.startswith("cuda"):
        torch.cuda.synchronize()

    times = []
    with torch.no_grad():
        for _ in range(n_repeats):
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = model(x)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            times.append((t1 - t0) * 1000)  # ms

    times = np.array(times)
    batch_size = x.shape[0]

    return {
        "batch_size": batch_size,
        "mean_ms": float(np.mean(times)),
        "std_ms": float(np.std(times)),
        "min_ms": float(np.min(times)),
        "max_ms": float(np.max(times)),
        "per_sample_ms": float(np.mean(times) / batch_size),
    }


# ────────────────────────────────────────────────────────────────────
# 4. Plotting
# ────────────────────────────────────────────────────────────────────


def plot_predictions(
    x_grid: np.ndarray,
    u_true: np.ndarray,
    u_pred: np.ndarray,
    indices: list[int],
    save_path: str | Path,
) -> None:
    """Plot true solution, predicted solution, and absolute error.

    Creates one row per sample: [true | predicted | error].

    Args:
        x_grid: Spatial coordinates (nx,).
        u_true: True solutions (N, nx).
        u_pred: Predicted solutions (N, nx).
        indices: Indices of samples to plot.
        save_path: Output PNG path.
    """
    n_show = len(indices)
    fig, axes = plt.subplots(n_show, 3, figsize=(15, 3.5 * n_show), constrained_layout=True)
    if n_show == 1:
        axes = axes[np.newaxis, :]

    for row, idx in enumerate(indices):
        u_t = u_true[idx]
        u_p = u_pred[idx]
        err = np.abs(u_t - u_p)

        # True
        axes[row, 0].plot(x_grid, u_t, "b-", lw=2)
        axes[row, 0].set_title(f"True (sample {idx})")
        axes[row, 0].set_ylabel("$u(x, T)$")
        axes[row, 0].set_xlabel("$x$")

        # Predicted
        axes[row, 1].plot(x_grid, u_p, "r-", lw=2)
        axes[row, 1].set_title(f"Predicted (sample {idx})")
        axes[row, 1].set_xlabel("$x$")

        # Error
        axes[row, 2].fill_between(x_grid, err, color="gray", alpha=0.5)
        axes[row, 2].plot(x_grid, err, "k-", lw=1)
        axes[row, 2].set_title(f"|Error|  (max={err.max():.4f})")
        axes[row, 2].set_xlabel("$x$")
        axes[row, 2].set_ylabel("abs error")

    fig.suptitle("FNO-1D Evaluation: True vs Predicted vs Error", fontsize=14)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_error_distribution(
    rel_l2: np.ndarray,
    save_path: str | Path,
) -> None:
    """Histogram of per-sample relative L2 errors."""
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(rel_l2, bins=30, edgecolor="black", alpha=0.7)
    ax.axvline(np.mean(rel_l2), color="r", ls="--", label=f"mean={np.mean(rel_l2):.4f}")
    ax.axvline(np.median(rel_l2), color="orange", ls="--", label=f"median={np.median(rel_l2):.4f}")
    ax.set_xlabel("Relative L2 error")
    ax.set_ylabel("Count")
    ax.set_title("Distribution of per-sample relative L2 errors")
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_training_curves(
    metrics_path: str | Path,
    save_path: str | Path,
) -> None:
    """Plot training and validation loss curves from metrics.json."""
    with open(metrics_path) as f:
        history = json.load(f)

    epochs = [r["epoch"] for r in history]
    train_loss = [r["train_loss"] for r in history]
    val_loss = [r["val_loss"] for r in history]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(epochs, train_loss, "b-", alpha=0.7, label="train")
    ax.plot(epochs, val_loss, "r-", alpha=0.7, label="val")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Relative L2 loss")
    ax.set_yscale("log")
    ax.set_title("Training curves")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


# ────────────────────────────────────────────────────────────────────
# 5. Main
# ────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained FNO-1D on Burgers test set")
    parser.add_argument(
        "--checkpoint", type=str, required=True, help="Path to model checkpoint (.pt)"
    )
    parser.add_argument(
        "--test-data", type=str, required=True, help="Path to test data (.h5 or .pt)"
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--output-dir", type=str, default=None, help="Output directory (default: checkpoint parent)"
    )
    parser.add_argument("--n-plot", type=int, default=5, help="Number of samples to plot")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    # --- device ---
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

    # --- output dir ---
    if args.output_dir is None:
        output_dir = Path(args.checkpoint).parent.parent / "eval"
    else:
        output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- load model ---
    print(f"Loading checkpoint: {args.checkpoint}")
    model, ckpt = load_model_from_checkpoint(args.checkpoint, device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: FNO1d  (params={n_params:,}, trained for {ckpt.get('epoch', '?')} epochs)")

    # --- load data ---
    print(f"Loading test data: {args.test_data}")
    test_inputs, test_targets, x_grid = load_test_data(args.test_data)
    nx = test_inputs.shape[1]
    n_test = test_inputs.shape[0]
    print(f"Test set: {n_test} samples, nx={nx}")

    test_ds = TensorDataset(test_inputs, test_targets)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size)

    # --- run inference ---
    print("Running inference...")
    all_preds = []
    with torch.no_grad():
        for x_batch, _ in test_loader:
            x_batch = x_batch.to(device)
            pred = model(x_batch)
            all_preds.append(pred.cpu())

    preds = torch.cat(all_preds, dim=0)  # (N, nx)
    targets = test_targets  # (N, nx)

    # --- metrics ---
    print("Computing metrics...")
    metrics = compute_metrics(preds, targets)

    # Inference time (single sample)
    single_input = test_inputs[:1]  # (1, nx, 2)
    timing = measure_inference_time(model, single_input, device)
    metrics["inference_time"] = timing

    # Model info
    metrics["model_info"] = {
        "checkpoint": str(args.checkpoint),
        "n_params": n_params,
        "epoch": ckpt.get("epoch", None),
        "best_val_loss": ckpt.get("best_val_loss", None),
        "nx": nx,
        "n_test": n_test,
        "device": device,
    }

    # --- save metrics ---
    metrics_path = output_dir / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved metrics to {metrics_path}")

    # --- print summary ---
    print("\n" + "=" * 55)
    print("EVALUATION RESULTS")
    print("=" * 55)
    print(f"  Relative L2 (mean):   {metrics['relative_l2_mean']:.6f}")
    print(f"  Relative L2 (std):    {metrics['relative_l2_std']:.6f}")
    print(f"  Relative L2 (median): {metrics['relative_l2_median']:.6f}")
    print(f"  MSE (mean):           {metrics['mse_mean']:.8f}")
    print(f"  MAE (mean):           {metrics['mae_mean']:.8f}")
    print(f"  Max |error|:          {metrics['max_abs_error']:.6f}")
    print(f"  Inference time:       {timing['per_sample_ms']:.3f} ms/sample")
    print(f"  Parameters:           {n_params:,}")
    print("=" * 55)

    # --- plots ---
    print("\nGenerating plots...")

    # 1. Predictions for random samples
    np.random.seed(42)
    plot_idx = sorted(np.random.choice(n_test, min(args.n_plot, n_test), replace=False))
    plot_predictions(
        x_grid,
        targets.numpy(),
        preds.numpy(),
        plot_idx,
        output_dir / "predictions.png",
    )
    print(f"  Saved {output_dir / 'predictions.png'}")

    # 2. Error distribution
    rel_l2_arr = np.array(metrics["per_sample_relative_l2"])
    plot_error_distribution(rel_l2_arr, output_dir / "error_distribution.png")
    print(f"  Saved {output_dir / 'error_distribution.png'}")

    # 3. Training curves (if available)
    metrics_json = Path(args.checkpoint).parent.parent / "metrics.json"
    if metrics_json.exists():
        plot_training_curves(metrics_json, output_dir / "training_curves.png")
        print(f"  Saved {output_dir / 'training_curves.png'}")

    print(f"\nAll outputs saved to {output_dir}/")


if __name__ == "__main__":
    main()
