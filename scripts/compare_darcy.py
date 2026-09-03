#!/usr/bin/env python3
"""Compare FNO-2D and U-Net on Darcy flow test set.

Generates publication-quality figures with:
    Row per sample: a(x,y) | u_true | u_fno | u_unet | |err_fno| | |err_unet|

Also computes and saves side-by-side metrics to JSON.

Usage:
    python scripts/compare_darcy.py \
        --fno-ckpt    results/fno2d_darcy/checkpoints/best.pt \
        --unet-ckpt   results/unet2d_darcy/checkpoints/best.pt \
        --test-data   data/darcy_2d/darcy_test.h5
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
from scripts.train_fno2d import FNO2d
from scripts.train_unet2d import UNet2d

# ────────────────────────────────────────────────────────────────────
# 1. Checkpoint loading
# ────────────────────────────────────────────────────────────────────


def load_fno2d(path: str, device: str) -> nn.Module:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    kw = ckpt.get("model_kwargs", {"in_channels": 3, "width": 32, "modes": 12, "n_layers": 4})
    model = FNO2d(**kw).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def load_unet2d(path: str, device: str) -> nn.Module:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    kw = ckpt.get("model_kwargs", {"in_channels": 3, "base_ch": 24, "n_levels": 3})
    model = UNet2d(**kw).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


# ────────────────────────────────────────────────────────────────────
# 2. Data loading
# ────────────────────────────────────────────────────────────────────


def load_test_data(path: str) -> tuple[Tensor, Tensor, np.ndarray, np.ndarray]:
    """Returns (inputs, targets, x_grid, y_grid)."""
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
    return inputs, u, x, y


# ────────────────────────────────────────────────────────────────────
# 3. Metrics
# ────────────────────────────────────────────────────────────────────


def compute_metrics(pred: Tensor, target: Tensor) -> dict:
    pf = pred.reshape(pred.shape[0], -1)
    tf = target.reshape(target.shape[0], -1)
    rel = (torch.norm(pf - tf, dim=1) / (torch.norm(tf, dim=1) + 1e-8)).numpy()
    mse = torch.mean((pred - target) ** 2, dim=(1, 2)).numpy()
    mae = torch.mean(torch.abs(pred - target), dim=(1, 2)).numpy()
    return {
        "relative_l2_mean": float(np.mean(rel)),
        "relative_l2_std": float(np.std(rel)),
        "mse_mean": float(np.mean(mse)),
        "mae_mean": float(np.mean(mae)),
        "max_abs_error": float(torch.max(torch.abs(pred - target)).item()),
        "per_sample_relative_l2": rel.tolist(),
    }


def measure_time(
    model: nn.Module, x: Tensor, device: str, n_warmup: int = 10, n_reps: int = 100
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
        for _ in range(n_reps):
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = model(x)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000)
    t = np.array(times)
    return {
        "mean_ms": float(np.mean(t)),
        "std_ms": float(np.std(t)),
        "per_sample_ms": float(np.mean(t) / x.shape[0]),
    }


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ────────────────────────────────────────────────────────────────────
# 4. Publication-quality plotting
# ────────────────────────────────────────────────────────────────────


def plot_comparison_figure(
    log_a: np.ndarray,
    u_true: np.ndarray,
    u_fno: np.ndarray,
    u_unet: np.ndarray,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    indices: list[int],
    save_path: Path,
    dpi: int = 300,
) -> None:
    """Create the 6-panel comparison figure.

    For each sample, one row:
        a(x,y) | u_true | u_fno | u_unet | |err_fno| | |err_unet|
    """
    n_show = len(indices)
    fig, axes = plt.subplots(
        n_show,
        6,
        figsize=(22, 3.5 * n_show),
        constrained_layout=True,
    )
    if n_show == 1:
        axes = axes[np.newaxis, :]

    X, Y = np.meshgrid(x_grid, y_grid, indexing="ij")

    for row, idx in enumerate(indices):
        a = np.exp(log_a[idx])
        ut = u_true[idx]
        uf = u_fno[idx]
        uu = u_unet[idx]
        ef = np.abs(ut - uf)
        eu = np.abs(ut - uu)

        # Consistent colour scale for true + predicted solutions
        vmin_sol = min(ut.min(), uf.min(), uu.min())
        vmax_sol = max(ut.max(), uf.max(), uu.max())

        # Consistent colour scale for errors
        err_max = max(ef.max(), eu.max())

        panels = [
            (a, "viridis", None, None, f"$a(x,y)$ sample {idx}"),
            (ut, "inferno", vmin_sol, vmax_sol, "$u_{true}$"),
            (uf, "inferno", vmin_sol, vmax_sol, "$u_{FNO}$"),
            (uu, "inferno", vmin_sol, vmax_sol, "$u_{UNet}$"),
            (ef, "Reds", 0, err_max, "|err| FNO"),
            (eu, "Reds", 0, err_max, "|err| UNet"),
        ]

        for col, (field, cmap, vmin, vmax, title) in enumerate(panels):
            kwargs = {"shading": "auto", "cmap": cmap}
            if vmin is not None:
                kwargs["vmin"] = vmin
            if vmax is not None:
                kwargs["vmax"] = vmax
            im = axes[row, col].pcolormesh(X, Y, field, **kwargs)
            axes[row, col].set_title(title, fontsize=10)
            axes[row, col].set_aspect("equal")
            plt.colorbar(im, ax=axes[row, col], fraction=0.046, pad=0.04)

        # Labels
        axes[row, 0].set_ylabel("$y$")
        for ax in axes[row]:
            ax.set_xlabel("$x$")

    fig.suptitle("Darcy flow: FNO vs U-Net comparison", fontsize=14, y=1.01)

    # Save PNG and PDF
    fig.savefig(save_path.with_suffix(".png"), dpi=dpi, bbox_inches="tight")
    fig.savefig(save_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_error_distributions(
    errors: dict[str, np.ndarray],
    save_path: Path,
) -> None:
    """Overlaid histograms of per-sample relative L2 errors."""
    fig, ax = plt.subplots(figsize=(7, 4))
    colors = {"FNO": "#2171b5", "UNet": "#cb181d"}
    for name, errs in errors.items():
        ax.hist(
            errs, bins=25, alpha=0.5, edgecolor="black", color=colors.get(name, "gray"), label=name
        )
        ax.axvline(
            np.mean(errs),
            color=colors.get(name, "gray"),
            ls="--",
            lw=1.5,
            label=f"{name} mean={np.mean(errs):.4f}",
        )
    ax.set_xlabel("Relative L2 error")
    ax.set_ylabel("Count")
    ax.set_title("Per-sample error distribution")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(save_path.with_suffix(".png"), dpi=150)
    fig.savefig(save_path.with_suffix(".pdf"))
    plt.close(fig)


def plot_metric_bars(
    metrics: dict[str, dict],
    save_path: Path,
) -> None:
    """Bar chart of scalar metrics for both models."""
    keys = ["relative_l2_mean", "mse_mean", "mae_mean", "max_abs_error"]
    labels = ["Rel L2", "MSE", "MAE", "Max |err|"]
    names = list(metrics.keys())
    colors = ["#2171b5", "#cb181d"]

    fig, axes = plt.subplots(1, 4, figsize=(15, 4), constrained_layout=True)
    for ax, key, lab in zip(axes, keys, labels):
        vals = [metrics[m][key] for m in names]
        bars = ax.bar(names, vals, color=colors[: len(names)], alpha=0.7, edgecolor="black")
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height(),
                f"{v:.4f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )
        ax.set_ylabel(lab)
        ax.set_title(lab)
        ax.grid(True, axis="y", alpha=0.3)

    fig.suptitle("Darcy flow: metric comparison", fontsize=14, y=1.02)
    fig.savefig(save_path.with_suffix(".png"), dpi=150, bbox_inches="tight")
    fig.savefig(save_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(
    paths: dict[str, Path],
    save_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    colors = {"FNO": "#2171b5", "UNet": "#cb181d"}
    for name, p in paths.items():
        if not p.exists():
            continue
        with open(p) as f:
            h = json.load(f)
        epochs = [r["epoch"] for r in h]
        val = [r["val_loss"] for r in h]
        ax.plot(epochs, val, color=colors.get(name, "C0"), label=name, alpha=0.8)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation relative L2")
    ax.set_yscale("log")
    ax.set_title("Training convergence")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path.with_suffix(".png"), dpi=150)
    fig.savefig(save_path.with_suffix(".pdf"))
    plt.close(fig)


# ────────────────────────────────────────────────────────────────────
# 5. Main
# ────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="FNO vs U-Net comparison on Darcy flow")
    parser.add_argument("--fno-ckpt", type=str, required=True)
    parser.add_argument("--unet-ckpt", type=str, required=True)
    parser.add_argument("--test-data", type=str, required=True)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output-dir", type=str, default="results/darcy_comparison")
    parser.add_argument("--n-plot", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    if args.device == "auto":
        device = (
            "cuda"
            if torch.cuda.is_available()
            else (
                "mps"
                if hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
                else "cpu"
            )
        )
    else:
        device = args.device
    print(f"Device: {device}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    test_x, test_y, x_grid, y_grid = load_test_data(args.test_data)
    n_test = test_x.shape[0]
    nx, ny = test_x.shape[1], test_x.shape[2]
    print(f"Test set: {n_test} samples, {nx}x{ny}")

    test_loader = DataLoader(TensorDataset(test_x, test_y), batch_size=args.batch_size)

    # Load models
    print("Loading FNO-2D...")
    fno = load_fno2d(args.fno_ckpt, device)
    print("Loading U-Net...")
    unet = load_unet2d(args.unet_ckpt, device)

    fno_p = count_params(fno)
    unet_p = count_params(unet)
    print(f"  FNO params:  {fno_p:>10,}")
    print(f"  UNet params: {unet_p:>10,}")

    # Inference
    print("Running inference...")
    fno_preds, unet_preds = [], []
    with torch.no_grad():
        for xb, _ in test_loader:
            xb = xb.to(device)
            fno_preds.append(fno(xb).cpu())
            unet_preds.append(unet(xb).cpu())

    fno_pred = torch.cat(fno_preds, 0)
    unet_pred = torch.cat(unet_preds, 0)

    # Metrics
    print("Computing metrics...")
    all_metrics: dict[str, dict] = {}
    for name, pred in [("FNO", fno_pred), ("UNet", unet_pred)]:
        m = compute_metrics(pred, test_y)
        timing = measure_time(fno if name == "FNO" else unet, test_x[:1], device)
        m["inference_time"] = timing
        m["n_params"] = fno_p if name == "FNO" else unet_p
        all_metrics[name] = m

    # Save JSON
    with open(out_dir / "comparison_metrics.json", "w") as f:
        json.dump(all_metrics, f, indent=2)

    # Print summary
    print("\n" + "=" * 60)
    print("DARCY FLOW: FNO vs U-Net")
    print("=" * 60)
    hdr = f"{'Metric':<22} {'FNO':>15} {'UNet':>15}"
    print(hdr)
    print("-" * 60)
    for lab, k in [
        ("Rel L2 (mean)", "relative_l2_mean"),
        ("Rel L2 (std)", "relative_l2_std"),
        ("MSE", "mse_mean"),
        ("MAE", "mae_mean"),
        ("Max |error|", "max_abs_error"),
    ]:
        print(f"  {lab:<20} {all_metrics['FNO'][k]:>15.6f} {all_metrics['UNet'][k]:>15.6f}")
    print(
        f"  {'Inference (ms)':<20} "
        f"{all_metrics['FNO']['inference_time']['per_sample_ms']:>15.3f} "
        f"{all_metrics['UNet']['inference_time']['per_sample_ms']:>15.3f}"
    )
    print(f"  {'Parameters':<20} {fno_p:>15,} {unet_p:>15,}")
    print("=" * 60)

    # Plots
    print("\nGenerating plots...")
    log_a_np = test_x[:, :, :, 0].numpy()
    u_np = test_y.numpy()

    np.random.seed(42)
    plot_idx = sorted(np.random.choice(n_test, min(args.n_plot, n_test), replace=False))

    plot_comparison_figure(
        log_a_np,
        u_np,
        fno_pred.numpy(),
        unet_pred.numpy(),
        x_grid,
        y_grid,
        plot_idx,
        out_dir / "comparison_samples",
    )

    plot_error_distributions(
        {
            "FNO": np.array(all_metrics["FNO"]["per_sample_relative_l2"]),
            "UNet": np.array(all_metrics["UNet"]["per_sample_relative_l2"]),
        },
        out_dir / "error_distributions",
    )

    plot_metric_bars(all_metrics, out_dir / "metric_bars")

    fno_metrics = Path(args.fno_ckpt).parent.parent / "metrics.json"
    unet_metrics = Path(args.unet_ckpt).parent.parent / "metrics.json"
    plot_training_curves(
        {"FNO": fno_metrics, "UNet": unet_metrics},
        out_dir / "training_curves",
    )

    print(f"\nAll outputs saved to {out_dir}/")
    for p in sorted(out_dir.glob("*")):
        if p.is_file():
            print(f"  {p.name}")


if __name__ == "__main__":
    main()
