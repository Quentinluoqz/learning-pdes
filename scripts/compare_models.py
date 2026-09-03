#!/usr/bin/env python3
"""Fair comparison of FNO-1D and DeepONet on Burgers equation.

Loads trained checkpoints for both models, evaluates on the same test set,
computes identical metrics, measures inference time, and generates
publication-quality comparison plots.

Usage:
    python scripts/compare_models.py \
        --fno-ckpt  results/fno1d_burgers/checkpoints/best.pt \
        --deeponet-ckpt results/deeponet_burgers/checkpoints/best.pt \
        --test-data data/burgers_1d/burgers_test.h5

    # Also accepts .pt data:
    python scripts/compare_models.py \
        --fno-ckpt  results/fno1d_burgers/checkpoints/best.pt \
        --deeponet-ckpt results/deeponet_burgers/checkpoints/best.pt \
        --test-data data/burgers_1d/burgers_test.pt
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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.train_deeponet import DeepONet, DeepONetGrid
from scripts.train_fno1d import FNO1d

# ────────────────────────────────────────────────────────────────────
# Colour scheme (consistent across all plots)
# ────────────────────────────────────────────────────────────────────

COLORS = {"fno": "#2171b5", "deeponet": "#cb181d", "true": "#252525"}


# ────────────────────────────────────────────────────────────────────
# 1. Checkpoint loading
# ────────────────────────────────────────────────────────────────────


def load_fno(checkpoint_path: str | Path, device: str) -> tuple[nn.Module, dict]:
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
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


def load_deeponet(checkpoint_path: str | Path, device: str) -> tuple[nn.Module, dict]:
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    kwargs = ckpt.get("model_kwargs", {})
    nx = kwargs.pop("nx", 64)
    deeponet = DeepONet(**kwargs)
    model = DeepONetGrid(deeponet, nx=nx).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


# ────────────────────────────────────────────────────────────────────
# 2. Data loading
# ────────────────────────────────────────────────────────────────────


def load_test_data(path: str | Path) -> tuple[Tensor, Tensor, np.ndarray]:
    """Load test data from HDF5 or PyTorch format.

    Returns:
        inputs:  (N, nx, 2) — u0(x) + x coordinate
        targets: (N, nx)    — u(x, T)
        x_grid:  (nx,)
    """
    path_str = str(path)
    if path_str.endswith(".h5") or path_str.endswith(".hdf5"):
        with h5py.File(path_str, "r") as f:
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
    inputs = torch.stack([u0, x_channel], dim=-1)
    return inputs, uT, x


# ────────────────────────────────────────────────────────────────────
# 3. Metrics
# ────────────────────────────────────────────────────────────────────


def compute_metrics(pred: Tensor, target: Tensor) -> dict:
    """Compute all evaluation metrics (identical protocol for both models)."""
    pred_flat = pred.reshape(pred.shape[0], -1)
    target_flat = target.reshape(target.shape[0], -1)

    diff_norm = torch.norm(pred_flat - target_flat, dim=1)
    target_norm = torch.norm(target_flat, dim=1)
    rel_l2 = (diff_norm / (target_norm + 1e-8)).numpy()

    mse = torch.mean((pred - target) ** 2, dim=1).numpy()
    mae = torch.mean(torch.abs(pred - target), dim=1).numpy()

    return {
        "relative_l2_mean": float(np.mean(rel_l2)),
        "relative_l2_std": float(np.std(rel_l2)),
        "relative_l2_median": float(np.median(rel_l2)),
        "mse_mean": float(np.mean(mse)),
        "mae_mean": float(np.mean(mae)),
        "max_abs_error": float(torch.max(torch.abs(pred - target)).item()),
        "per_sample_relative_l2": rel_l2.tolist(),
    }


def measure_inference_time(
    model: nn.Module,
    x: Tensor,
    device: str,
    n_warmup: int = 20,
    n_repeats: int = 200,
) -> dict:
    model.eval()
    x = x.to(device)
    with torch.no_grad():
        for _ in range(n_warmup):
            _ = model(x)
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
            times.append((time.perf_counter() - t0) * 1000)

    t = np.array(times)
    return {
        "batch_size": x.shape[0],
        "mean_ms": float(np.mean(t)),
        "std_ms": float(np.std(t)),
        "per_sample_ms": float(np.mean(t) / x.shape[0]),
    }


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ────────────────────────────────────────────────────────────────────
# 4. Plotting
# ────────────────────────────────────────────────────────────────────


def plot_comparison_predictions(
    x_grid: np.ndarray,
    u_true: np.ndarray,
    preds: dict[str, np.ndarray],
    indices: list[int],
    save_path: Path,
) -> None:
    """Side-by-side prediction comparison for selected samples.

    Layout: n_show rows × 3 cols [True | FNO | DeepONet]
    """
    n_show = len(indices)
    fig, axes = plt.subplots(n_show, 3, figsize=(15, 3.5 * n_show), constrained_layout=True)
    if n_show == 1:
        axes = axes[np.newaxis, :]

    model_names = list(preds.keys())
    for row, idx in enumerate(indices):
        u_t = u_true[idx]

        # True
        axes[row, 0].plot(x_grid, u_t, color=COLORS["true"], lw=2)
        axes[row, 0].set_title(f"True (sample {idx})")
        axes[row, 0].set_ylabel("$u(x, T)$")

        # Model predictions
        for col, name in enumerate(model_names, start=1):
            u_p = preds[name][idx]
            err = np.abs(u_t - u_p)
            color = COLORS.get(name, f"C{col}")
            axes[row, col].plot(x_grid, u_p, color=color, lw=2, label=f"{name} pred")
            axes[row, col].fill_between(x_grid, u_t, u_p, color=color, alpha=0.2)
            axes[row, col].set_title(f"{name}  (L2={np.sqrt(np.mean(err**2)):.4f})")
            axes[row, col].legend(fontsize=8)

        for ax in axes[row]:
            ax.set_xlabel("$x$")

    fig.suptitle("FNO vs DeepONet: prediction comparison", fontsize=14)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_error_boxplot(
    errors: dict[str, np.ndarray],
    save_path: Path,
) -> None:
    """Box plot of per-sample relative L2 errors for each model."""
    fig, ax = plt.subplots(figsize=(6, 5))
    names = list(errors.keys())
    data = [errors[n] for n in names]
    colors = [COLORS.get(n, f"C{i}") for i, n in enumerate(names)]

    bp = ax.boxplot(data, tick_labels=names, patch_artist=True, widths=0.5)
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.5)

    ax.set_ylabel("Relative L2 error")
    ax.set_title("Per-sample error distribution")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_error_vs_quantity(
    errors: dict[str, np.ndarray],
    quantity: np.ndarray,
    quantity_name: str,
    save_path: Path,
) -> None:
    """Scatter: error vs some IC quantity (e.g., IC norm, IC smoothness)."""
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, errs in errors.items():
        color = COLORS.get(name, "C0")
        ax.scatter(quantity, errs, s=12, alpha=0.5, color=color, label=name)
    ax.set_xlabel(quantity_name)
    ax.set_ylabel("Relative L2 error")
    ax.set_title(f"Error vs {quantity_name}")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_metric_bars(
    metrics: dict[str, dict],
    save_path: Path,
) -> None:
    """Bar chart comparing scalar metrics across models."""
    scalar_keys = ["relative_l2_mean", "mse_mean", "mae_mean", "max_abs_error"]
    nice_names = ["Rel L2 (mean)", "MSE", "MAE", "Max |error|"]

    fig, axes = plt.subplots(1, 4, figsize=(16, 4), constrained_layout=True)
    model_names = list(metrics.keys())
    colors = [COLORS.get(n, f"C{i}") for i, n in enumerate(model_names)]

    for ax, key, label in zip(axes, scalar_keys, nice_names):
        vals = [metrics[m]["error"][key] for m in model_names]
        bars = ax.bar(model_names, vals, color=colors, alpha=0.7, edgecolor="black")
        ax.set_ylabel(label)
        ax.set_title(label)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{v:.4f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )
        ax.grid(True, axis="y", alpha=0.3)

    fig.suptitle("Metric comparison", fontsize=14, y=1.02)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(
    metrics_paths: dict[str, Path],
    save_path: Path,
) -> None:
    """Overlay training curves from both models."""
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, path in metrics_paths.items():
        if not path.exists():
            continue
        with open(path) as f:
            history = json.load(f)
        epochs = [r["epoch"] for r in history]
        val_loss = [r["val_loss"] for r in history]
        color = COLORS.get(name, "C0")
        ax.plot(epochs, val_loss, color=color, label=name, alpha=0.8)

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation relative L2 loss")
    ax.set_yscale("log")
    ax.set_title("Training convergence")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_speed_vs_accuracy(
    metrics: dict[str, dict],
    save_path: Path,
) -> None:
    """Scatter: inference time vs accuracy (Pareto frontier)."""
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, m in metrics.items():
        color = COLORS.get(name, "C0")
        ax.scatter(
            m["inference_time"]["per_sample_ms"],
            m["error"]["relative_l2_mean"],
            s=200,
            color=color,
            edgecolor="black",
            zorder=5,
            label=name,
        )
    ax.set_xlabel("Inference time (ms/sample)")
    ax.set_ylabel("Relative L2 error (mean)")
    ax.set_title("Accuracy vs speed")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


# ────────────────────────────────────────────────────────────────────
# 5. Main
# ────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fair comparison of FNO-1D and DeepONet on Burgers"
    )
    parser.add_argument("--fno-ckpt", type=str, required=True)
    parser.add_argument("--deeponet-ckpt", type=str, required=True)
    parser.add_argument("--test-data", type=str, required=True)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output-dir", type=str, default="results/comparison")
    parser.add_argument("--n-plot", type=int, default=5)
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

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- load data ---
    test_inputs, test_targets, x_grid = load_test_data(args.test_data)
    nx = test_inputs.shape[1]
    n_test = test_inputs.shape[0]
    test_ds = TensorDataset(test_inputs, test_targets)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size)
    print(f"Test set: {n_test} samples, nx={nx}")

    # --- load models ---
    print("Loading FNO-1D...")
    fno_model, fno_ckpt = load_fno(args.fno_ckpt, device)
    fno_params = count_parameters(fno_model)

    print("Loading DeepONet...")
    don_model, don_ckpt = load_deeponet(args.deeponet_ckpt, device)
    don_params = count_parameters(don_model)

    print(f"  FNO params:      {fno_params:>10,}")
    print(f"  DeepONet params: {don_params:>10,}")

    # --- inference ---
    print("Running inference...")
    all_preds: dict[str, list[Tensor]] = {"fno": [], "deeponet": []}

    with torch.no_grad():
        for x_batch, _ in test_loader:
            x_batch = x_batch.to(device)
            all_preds["fno"].append(fno_model(x_batch).cpu())
            all_preds["deeponet"].append(don_model(x_batch).cpu())

    preds = {k: torch.cat(v, dim=0) for k, v in all_preds.items()}
    targets = test_targets

    # --- metrics ---
    print("Computing metrics...")
    all_metrics: dict[str, dict] = {}
    for name in ["fno", "deeponet"]:
        m = compute_metrics(preds[name], targets)
        timing = measure_inference_time(
            {"fno": fno_model, "deeponet": don_model}[name],
            test_inputs[:1],
            device,
        )
        all_metrics[name] = {
            "error": m,
            "inference_time": timing,
            "n_params": fno_params if name == "fno" else don_params,
            "checkpoint": str(args.fno_ckpt if name == "fno" else args.deeponet_ckpt),
        }

    # --- save JSON ---
    # Convert numpy arrays in per_sample to lists for JSON
    json_metrics = {}
    for name, m in all_metrics.items():
        jm = {k: v for k, v in m["error"].items()}
        jm["inference_time"] = m["inference_time"]
        jm["n_params"] = m["n_params"]
        json_metrics[name] = jm

    with open(output_dir / "comparison_metrics.json", "w") as f:
        json.dump(json_metrics, f, indent=2)
    print(f"Saved {output_dir / 'comparison_metrics.json'}")

    # --- print summary ---
    print("\n" + "=" * 65)
    print("COMPARISON SUMMARY")
    print("=" * 65)
    header = f"{'Metric':<25} {'FNO':>15} {'DeepONet':>15}"
    print(header)
    print("-" * 65)

    rows = [
        ("Rel L2 (mean)", "relative_l2_mean"),
        ("Rel L2 (std)", "relative_l2_std"),
        ("Rel L2 (median)", "relative_l2_median"),
        ("MSE", "mse_mean"),
        ("MAE", "mae_mean"),
        ("Max |error|", "max_abs_error"),
    ]
    for label, key in rows:
        v_fno = all_metrics["fno"]["error"][key]
        v_don = all_metrics["deeponet"]["error"][key]
        print(f"  {label:<23} {v_fno:>15.6f} {v_don:>15.6f}")

    for label, key in [("Inference (ms)", "per_sample_ms"), ("Parameters", "n_params")]:
        if key == "n_params":
            v_fno = all_metrics["fno"]["n_params"]
            v_don = all_metrics["deeponet"]["n_params"]
            print(f"  {label:<23} {v_fno:>15,} {v_don:>15,}")
        else:
            v_fno = all_metrics["fno"]["inference_time"][key]
            v_don = all_metrics["deeponet"]["inference_time"][key]
            print(f"  {label:<23} {v_fno:>15.3f} {v_don:>15.3f}")

    print("=" * 65)

    # Winner annotations
    fno_l2 = all_metrics["fno"]["error"]["relative_l2_mean"]
    don_l2 = all_metrics["deeponet"]["error"]["relative_l2_mean"]
    winner = "FNO" if fno_l2 < don_l2 else "DeepONet"
    print(
        f"\n  Accuracy winner:  {winner}  "
        f"({min(fno_l2, don_l2) / max(fno_l2, don_l2) * 100:.1f}% of other's error)"
    )

    fno_t = all_metrics["fno"]["inference_time"]["per_sample_ms"]
    don_t = all_metrics["deeponet"]["inference_time"]["per_sample_ms"]
    speed_winner = "FNO" if fno_t < don_t else "DeepONet"
    print(
        f"  Speed winner:     {speed_winner}  ({max(fno_t, don_t) / min(fno_t, don_t):.1f}x faster)"
    )

    # --- plots ---
    print("\nGenerating comparison plots...")

    # 1. Prediction comparison
    np.random.seed(42)
    plot_idx = sorted(np.random.choice(n_test, min(args.n_plot, n_test), replace=False))
    plot_comparison_predictions(
        x_grid,
        targets.numpy(),
        {k: v.numpy() for k, v in preds.items()},
        plot_idx,
        output_dir / "predictions_comparison.png",
    )

    # 2. Error boxplot
    plot_error_boxplot(
        {k: np.array(v["error"]["per_sample_relative_l2"]) for k, v in all_metrics.items()},
        output_dir / "error_boxplot.png",
    )

    # 3. Metric bar chart
    plot_metric_bars(all_metrics, output_dir / "metric_bars.png")

    # 4. Training curves
    fno_metrics_path = Path(args.fno_ckpt).parent.parent / "metrics.json"
    don_metrics_path = Path(args.deeponet_ckpt).parent.parent / "metrics.json"
    plot_training_curves(
        {"fno": fno_metrics_path, "deeponet": don_metrics_path},
        output_dir / "training_curves.png",
    )

    # 5. Speed vs accuracy
    plot_speed_vs_accuracy(all_metrics, output_dir / "speed_vs_accuracy.png")

    # 6. Error vs IC norm
    ic_norms = torch.norm(test_inputs[:, :, 0], dim=1).numpy()
    plot_error_vs_quantity(
        {k: np.array(v["error"]["per_sample_relative_l2"]) for k, v in all_metrics.items()},
        ic_norms,
        "IC L2 norm",
        output_dir / "error_vs_ic_norm.png",
    )

    print(f"\nAll outputs saved to {output_dir}/")
    for p in sorted(output_dir.glob("*.png")):
        print(f"  {p.name}")


if __name__ == "__main__":
    main()
