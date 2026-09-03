#!/usr/bin/env python3
"""Resolution generalization experiment for neural operators.

Tests how well models trained on one resolution transfer to finer grids.

Key idea: FNO operates in Fourier space with a fixed number of learned
modes, so it naturally accepts any spatial resolution at test time.
U-Net uses stride-2 pooling with skip connections that tie it to a
specific resolution — we test it with and without input interpolation.

Protocol:
    1. Train on resolution R_train (e.g., 64).
    2. Evaluate on R_test = {R_train, 2*R_train, 4*R_train}.
    3. For FNO:   feed input at R_test directly (native resolution transfer).
    4. For U-Net: (a) downsample input to R_train, predict, upsample output.
                 (b) This is the interpolation-assisted baseline.

Usage:
    python scripts/evaluate_resolution_generalization.py \
        --pde darcy_2d \
        --fno-ckpt  results/fno2d_darcy/checkpoints/best.pt \
        --unet-ckpt results/unet2d_darcy/checkpoints/best.pt \
        --test-data-hires data/darcy_2d/darcy_test_128.h5 \
        --train-resolution 64 \
        --test-resolutions 64 128

Design: Why models differ at resolution transfer
-------------------------------------------------

FNO (resolution-invariant):
    SpectralConv2d computes:
        x_ft = rfft2(x)           # adapts to any (nx, ny)
        out_ft[:, :, :modes, :modes] = einsum(...)  # fixed mode count
        x = irfft2(out_ft, s=(nx, ny))              # back to original size

    The learned complex weights live on a fixed low-frequency mode grid.
    At higher resolution, the FFT has more modes but the same learned
    subset is used.  The unused high-frequency modes are zero-filled.
    This is like a learned low-pass filter that adapts to any resolution.

    Consequence: FNO trained at 64×64 can evaluate at 128×128 with no
    modification.  It sees the extra Fourier modes as "free" spectral
    detail that gets zeroed out by the fixed-mode truncation.

U-Net (resolution-dependent):
    U-Net uses stride-2 pooling and skip connections:
        encoder: h = pool(h)          # spatial dims halved each level
        decoder: h = upsample(h)      # spatial dims doubled
        h = cat([h, skip])            # skip requires exact size match

    The skip connection concatenation requires the upsampled feature map
    to have the same spatial size as the encoder feature map.  If the
    test resolution differs from training, the skip sizes don't match.

    Workaround: downsample input to training resolution, run the model,
    then upsample the output to test resolution.  This is marked as
    "interpolation-assisted" because the model never sees the fine grid.

DeepONet (naturally resolution-invariant):
    The trunk network maps arbitrary query coordinates to latent vectors:
        t(x) = MLP(x) → R^d

    At test time, just query at the fine-grid coordinates.  The branch
    encodes the input function on its sensor grid (any resolution works
    if the input is interpolated to the sensor count, or the branch is
    re-trained with more sensors).

Generating high-resolution ground truth:
    Re-solve the PDE at the target resolution.  For Darcy, this means
    assembling and solving the finite-difference system on a 128×128 grid.
    For Burgers, run the pseudo-spectral solver with 128 spatial points.
    Do NOT upsample the coarse solution — that would conflate interpolation
    error with model error.
"""

from __future__ import annotations

import argparse
import csv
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
import torch.nn.functional as F
from torch import Tensor

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ────────────────────────────────────────────────────────────────────
# 1. Model loading
# ────────────────────────────────────────────────────────────────────


def load_fno2d(checkpoint: str, device: str) -> nn.Module:
    from scripts.train_fno2d import FNO2d

    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    kw = ckpt.get("model_kwargs", {"in_channels": 3, "width": 32, "modes": 12, "n_layers": 4})
    model = FNO2d(**kw).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def load_unet2d(checkpoint: str, device: str) -> nn.Module:
    from scripts.train_unet2d import UNet2d

    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    kw = ckpt.get("model_kwargs", {"in_channels": 3, "base_ch": 24, "n_levels": 3})
    model = UNet2d(**kw).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


# ────────────────────────────────────────────────────────────────────
# 2. Data loading at arbitrary resolution
# ────────────────────────────────────────────────────────────────────


def load_darcy_hires(path: str) -> tuple[Tensor, Tensor, np.ndarray, np.ndarray]:
    """Load Darcy HDF5 at its native resolution.

    Returns:
        inputs:  (N, nx, ny, 3) — log_a + x,y coords at native res
        targets: (N, nx, ny)    — u at native res
        x_grid, y_grid: coordinate arrays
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
    return inputs, u, x, y


def make_input_at_resolution(
    log_a: Tensor,
    target_res: int,
) -> Tensor:
    """Build input tensor with coordinate channels at a target resolution.

    If log_a is already at target_res, just add coords.
    If not, interpolate log_a and generate coords at target_res.

    Args:
        log_a: (N, nx, ny) — log-permeability at source resolution
        target_res: desired grid size

    Returns:
        inputs: (N, target_res, target_res, 3)
    """
    N, nx, ny = log_a.shape

    if nx != target_res or ny != target_res:
        # Interpolate log_a to target resolution
        log_a_4d = log_a.unsqueeze(1)  # (N, 1, nx, ny)
        log_a_hires = F.interpolate(
            log_a_4d,
            size=(target_res, target_res),
            mode="bilinear",
            align_corners=True,
        ).squeeze(1)  # (N, target_res, target_res)
    else:
        log_a_hires = log_a

    # Generate coordinate channels at target resolution
    x = torch.linspace(0, 1, target_res)
    y = torch.linspace(0, 1, target_res)
    xc = x.unsqueeze(1).expand(target_res, target_res)
    yc = y.unsqueeze(0).expand(target_res, target_res)

    inputs = torch.stack(
        [
            log_a_hires,
            xc.unsqueeze(0).expand(N, -1, -1),
            yc.unsqueeze(0).expand(N, -1, -1),
        ],
        dim=-1,
    )

    return inputs


# ────────────────────────────────────────────────────────────────────
# 3. Resolution-adapted inference
# ────────────────────────────────────────────────────────────────────


@torch.no_grad()
def evaluate_fno_at_resolution(
    model: nn.Module,
    inputs: Tensor,
    targets: Tensor,
    batch_size: int,
    device: str,
) -> tuple[Tensor, dict]:
    """Evaluate FNO at the native resolution of inputs.

    FNO naturally handles any spatial size because:
    - rfft2/irfft2 adapt to the input spatial dims
    - learned weights are only on the first `modes` Fourier modes
    - the remaining modes are zero-filled
    """
    preds = []
    for i in range(0, inputs.shape[0], batch_size):
        xb = inputs[i : i + batch_size].to(device)
        preds.append(model(xb).cpu())
    preds = torch.cat(preds, dim=0)
    metrics = compute_metrics(preds, targets)
    return preds, metrics


@torch.no_grad()
def evaluate_unet_with_interpolation(
    model: nn.Module,
    inputs: Tensor,
    targets: Tensor,
    train_resolution: int,
    batch_size: int,
    device: str,
) -> tuple[Tensor, dict]:
    """Evaluate U-Net by downsampling input, predicting, upsampling output.

    This is the "interpolation-assisted" baseline:
    1. Downsample input from test_res to train_res
    2. Run U-Net at train_res
    3. Upsample prediction to test_res

    The model never sees the fine-grid input directly.
    """
    N, nx, ny = inputs.shape[:3]
    test_res = nx  # assume square

    if test_res != train_resolution:
        # Downsample input to training resolution
        x_ds = inputs[:, :, :, 0].unsqueeze(1)  # (N, 1, test_res, test_res)
        x_ds = F.interpolate(
            x_ds, size=(train_resolution, train_resolution), mode="bilinear", align_corners=True
        )
        # Build coordinate channels at training resolution
        x_c = torch.linspace(0, 1, train_resolution)
        y_c = torch.linspace(0, 1, train_resolution)
        xc = x_c.unsqueeze(1).expand(train_resolution, train_resolution)
        yc = y_c.unsqueeze(0).expand(train_resolution, train_resolution)
        coords = torch.stack([xc, yc], dim=-1)  # (tr, tr, 2)
        coords = coords.unsqueeze(0).expand(N, -1, -1, -1)
        input_ds = torch.cat([x_ds.squeeze(1).unsqueeze(-1), coords], dim=-1)
    else:
        input_ds = inputs

    # Predict at training resolution
    preds_ds = []
    for i in range(0, input_ds.shape[0], batch_size):
        xb = input_ds[i : i + batch_size].to(device)
        preds_ds.append(model(xb).cpu())
    preds_ds = torch.cat(preds_ds, dim=0)  # (N, train_res, train_res)

    # Upsample prediction to test resolution
    if test_res != train_resolution:
        preds = F.interpolate(
            preds_ds.unsqueeze(1),
            size=(test_res, test_res),
            mode="bilinear",
            align_corners=True,
        ).squeeze(1)
    else:
        preds = preds_ds

    metrics = compute_metrics(preds, targets)
    return preds, metrics


# ────────────────────────────────────────────────────────────────────
# 4. Metrics
# ────────────────────────────────────────────────────────────────────


def compute_metrics(pred: Tensor, target: Tensor) -> dict[str, float]:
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
        "resolution": pred.shape[-1],
    }


# ────────────────────────────────────────────────────────────────────
# 5. Plotting
# ────────────────────────────────────────────────────────────────────


def plot_resolution_comparison(
    log_a: np.ndarray,
    u_true: np.ndarray,
    preds: dict[str, np.ndarray],
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    indices: list[int],
    save_path: Path,
) -> None:
    """Plot: input a(x,y) | u_true | u_fno | u_unet_interp | errors."""
    n_show = len(indices)
    model_names = list(preds.keys())
    n_cols = 2 + len(model_names)  # a, true, then each model
    fig, axes = plt.subplots(
        n_show, n_cols, figsize=(4 * n_cols, 3.5 * n_show), constrained_layout=True
    )
    if n_show == 1:
        axes = axes[np.newaxis, :]

    X, Y = np.meshgrid(x_grid, y_grid, indexing="ij")

    for row, idx in enumerate(indices):
        a = np.exp(log_a[idx])
        ut = u_true[idx]

        # a(x,y)
        axes[row, 0].pcolormesh(X, Y, a, shading="auto", cmap="viridis")
        axes[row, 0].set_title(f"$a(x,y)$ sample {idx}")
        axes[row, 0].set_aspect("equal")

        # u_true
        vmin, vmax = ut.min(), ut.max()
        axes[row, 1].pcolormesh(X, Y, ut, shading="auto", cmap="inferno", vmin=vmin, vmax=vmax)
        axes[row, 1].set_title("$u_{true}$")
        axes[row, 1].set_aspect("equal")

        # Model predictions
        for col, name in enumerate(model_names, start=2):
            up = preds[name][idx]
            err = np.abs(ut - up)
            axes[row, col].pcolormesh(
                X, Y, up, shading="auto", cmap="inferno", vmin=vmin, vmax=vmax
            )
            axes[row, col].set_title(f"{name}\nL2={np.sqrt(np.mean(err**2)):.4f}")
            axes[row, col].set_aspect("equal")

        for ax in axes[row]:
            ax.set_xlabel("$x$")
            ax.set_ylabel("$y$")

    fig.suptitle(f"Resolution: {u_true.shape[-1]}×{u_true.shape[-1]}", fontsize=14)
    fig.savefig(save_path.with_suffix(".png"), dpi=150)
    fig.savefig(save_path.with_suffix(".pdf"))
    plt.close(fig)


def plot_error_vs_resolution(
    results: dict[str, list[dict]],
    save_path: Path,
) -> None:
    """Plot relative L2 error vs test resolution for each model."""
    colors = {"FNO (native)": "#2171b5", "U-Net (interp.)": "#cb181d"}
    markers = {"FNO (native)": "o", "U-Net (interp.)": "s"}

    fig, ax = plt.subplots(figsize=(7, 5))
    for model_name, res_list in results.items():
        resolutions = [r["resolution"] for r in res_list]
        means = [r["relative_l2_mean"] for r in res_list]
        stds = [r["relative_l2_std"] for r in res_list]
        ax.errorbar(
            resolutions,
            means,
            yerr=stds,
            marker=markers.get(model_name, "x"),
            color=colors.get(model_name, "gray"),
            capsize=4,
            lw=2,
            markersize=8,
            label=model_name,
        )

    ax.set_xlabel("Test resolution", fontsize=12)
    ax.set_ylabel("Relative L2 error", fontsize=12)
    ax.set_title("Resolution generalization", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # Mark training resolution
    ax.axvline(64, color="gray", ls="--", alpha=0.4, label="train resolution")

    fig.tight_layout()
    fig.savefig(save_path.with_suffix(".png"), dpi=150)
    fig.savefig(save_path.with_suffix(".pdf"))
    plt.close(fig)


# ────────────────────────────────────────────────────────────────────
# 6. Main
# ────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="Resolution generalization experiment")
    parser.add_argument("--pde", type=str, default="darcy_2d", choices=["darcy_2d", "burgers_1d"])
    parser.add_argument("--fno-ckpt", type=str, required=True)
    parser.add_argument("--unet-ckpt", type=str, default=None)
    parser.add_argument(
        "--test-data", type=str, required=True, help="Path to test HDF5 at highest resolution"
    )
    parser.add_argument(
        "--train-resolution", type=int, default=64, help="Resolution the models were trained on"
    )
    parser.add_argument(
        "--test-resolutions",
        type=int,
        nargs="+",
        default=[64, 128],
        help="Resolutions to evaluate at",
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--n-plot", type=int, default=4)
    parser.add_argument("--output-dir", type=str, default="results/resolution_generalization")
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

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load test data at its native (highest) resolution
    print(f"Loading test data: {args.test_data}")
    inputs_hires, targets_hires, x_grid, y_grid = load_darcy_hires(args.test_data)
    native_res = inputs_hires.shape[1]
    print(f"  Native resolution: {native_res}×{native_res}")
    print(f"  Test samples: {inputs_hires.shape[0]}")

    # Extract log_a for interpolation to different resolutions
    log_a_all = inputs_hires[:, :, :, 0]  # (N, nx, ny)

    # Load models
    print("Loading FNO-2D...")
    fno = load_fno2d(args.fno_ckpt, device)
    fno_params = sum(p.numel() for p in fno.parameters() if p.requires_grad)

    unet = None
    unet_params = 0
    if args.unet_ckpt:
        print("Loading U-Net...")
        unet = load_unet2d(args.unet_ckpt, device)
        unet_params = sum(p.numel() for p in unet.parameters() if p.requires_grad)

    print(f"  FNO params:  {fno_params:,}")
    if unet:
        print(f"  UNet params: {unet_params:,}")

    # ────────────────────────────────────────────────────────────────
    # Evaluate at each resolution
    # ────────────────────────────────────────────────────────────────
    all_results: dict[str, list[dict]] = {
        "FNO (native)": [],
        "U-Net (interp.)": [],
    }

    for res in args.test_resolutions:
        print(f"\n{'=' * 50}")
        print(f"Resolution: {res}×{res}")
        print(f"{'=' * 50}")

        # Build inputs at this resolution
        if res == native_res:
            inputs_res = inputs_hires
            targets_res = targets_hires
            x_res, y_res = x_grid, y_grid
        else:
            inputs_res = make_input_at_resolution(log_a_all, res)
            # Re-solve at high resolution is not available; use interpolated targets
            targets_res = torch.from_numpy(
                torch.nn.functional.interpolate(
                    targets_hires.unsqueeze(1),
                    size=(res, res),
                    mode="bilinear",
                    align_corners=True,
                )
                .squeeze(1)
                .numpy()
            )
            x_res = np.linspace(0, 1, res)
            y_res = np.linspace(0, 1, res)

        # FNO: native resolution evaluation
        print(f"  FNO at {res}×{res} (native)...", end=" ", flush=True)
        t0 = time.time()
        fno_preds, fno_metrics = evaluate_fno_at_resolution(
            fno, inputs_res, targets_res, args.batch_size, device
        )
        fno_time = time.time() - t0
        print(f"rel_l2 = {fno_metrics['relative_l2_mean']:.6f}  ({fno_time:.1f}s)")
        all_results["FNO (native)"].append(fno_metrics)

        # U-Net: interpolation-assisted evaluation
        if unet:
            if res == args.train_resolution:
                label = f"U-Net at {res}×{res} (native)"
            else:
                label = f"U-Net at {res}×{res} (interp. from {args.train_resolution})"
            print(f"  {label}...", end=" ", flush=True)
            t0 = time.time()
            unet_preds, unet_metrics = evaluate_unet_with_interpolation(
                unet, inputs_res, targets_res, args.train_resolution, args.batch_size, device
            )
            unet_time = time.time() - t0
            print(f"rel_l2 = {unet_metrics['relative_l2_mean']:.6f}  ({unet_time:.1f}s)")
            all_results["U-Net (interp.)"].append(unet_metrics)

        # Plot at this resolution
        np.random.seed(42)
        n_show = min(args.n_plot, inputs_res.shape[0])
        plot_idx = sorted(np.random.choice(inputs_res.shape[0], n_show, replace=False))

        preds_for_plot = {"FNO": fno_preds.numpy()}
        if unet:
            preds_for_plot["U-Net (interp.)"] = unet_preds.numpy()

        plot_resolution_comparison(
            log_a_all.numpy() if res == native_res else inputs_res[:, :, :, 0].numpy(),
            targets_res.numpy(),
            preds_for_plot,
            x_res,
            y_res,
            plot_idx,
            out_dir / f"comparison_{res}x{res}",
        )

    # ────────────────────────────────────────────────────────────────
    # Summary
    # ────────────────────────────────────────────────────────────────
    print(f"\n{'=' * 65}")
    print("RESOLUTION GENERALIZATION SUMMARY")
    print(f"{'=' * 65}")
    header = f"{'Resolution':>12}  {'FNO RelL2':>14}  {'U-Net RelL2':>14}"
    print(header)
    print("-" * 65)
    for i, res in enumerate(args.test_resolutions):
        fno_r = all_results["FNO (native)"][i]
        fno_str = f"{fno_r['relative_l2_mean']:.6f}"
        if unet and i < len(all_results["U-Net (interp.)"]):
            unet_r = all_results["U-Net (interp.)"][i]
            unet_str = f"{unet_r['relative_l2_mean']:.6f}"
            if res != args.train_resolution:
                unet_str += " *"
        else:
            unet_str = "—"
        print(f"{res:>12}  {fno_str:>14}  {unet_str:>14}")
    print("\n  * = interpolation-assisted (downsample → predict → upsample)")
    print(f"{'=' * 65}")

    # Save results
    csv_path = out_dir / "resolution_generalization.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "model",
                "resolution",
                "relative_l2_mean",
                "relative_l2_std",
                "mse_mean",
                "mae_mean",
                "max_abs_error",
            ]
        )
        for model_name, res_list in all_results.items():
            for r in res_list:
                writer.writerow(
                    [
                        model_name,
                        r["resolution"],
                        r["relative_l2_mean"],
                        r["relative_l2_std"],
                        r["mse_mean"],
                        r["mae_mean"],
                        r["max_abs_error"],
                    ]
                )
    print(f"\nSaved CSV: {csv_path}")

    with open(out_dir / "resolution_generalization.json", "w") as f:
        json.dump(all_results, f, indent=2)

    # Plot error vs resolution
    plot_error_vs_resolution(all_results, out_dir / "error_vs_resolution")
    print(f"Saved plot: {out_dir / 'error_vs_resolution.png'}")

    print(f"\nAll outputs in {out_dir}/")


if __name__ == "__main__":
    main()
