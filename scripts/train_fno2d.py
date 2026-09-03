#!/usr/bin/env python3
"""Train an FNO-2D model on the Darcy flow dataset.

PDE:  -div(a(x,y) grad u) = 1,   u=0 on boundary
Task: learn the operator  log(a(x,y)) -> u(x,y)

Model input:  [batch, nx, ny, 3]  — log_a, x coord, y coord
Model output: [batch, nx, ny]     — predicted u(x,y)

Usage:
    python scripts/train_fno2d.py
    python scripts/train_fno2d.py --data data/darcy_2d/darcy.h5 --epochs 500
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ────────────────────────────────────────────────────────────────────
# 1. FNO-2D Model
# ────────────────────────────────────────────────────────────────────


class SpectralConv2d(nn.Module):
    """2-D Fourier spectral convolution using rfft2/irfft2.

    Applies complex-valued linear transforms to the top-k Fourier modes
    in both spatial dimensions.  Uses separate weight matrices for the
    upper and lower mode blocks (as in the original FNO paper).

    Shapes:
        input  : (batch, in_channels, n_x, n_y)
        output : (batch, out_channels, n_x, n_y)
    """

    def __init__(self, in_ch: int, out_ch: int, modes1: int, modes2: int) -> None:
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.modes1 = modes1  # retained modes along x
        self.modes2 = modes2  # retained modes along y

        scale = 1 / (in_ch * out_ch)
        self.w1 = nn.Parameter(
            scale * torch.randn(in_ch, out_ch, modes1, modes2, dtype=torch.cfloat)
        )
        self.w2 = nn.Parameter(
            scale * torch.randn(in_ch, out_ch, modes1, modes2, dtype=torch.cfloat)
        )

    def forward(self, x: Tensor) -> Tensor:
        B, _, nx, ny = x.shape

        # 2-D FFT → (B, in_ch, nx, ny//2+1) complex
        x_ft = torch.fft.rfft2(x, dim=(-2, -1))

        out_ft = torch.zeros(B, self.out_ch, nx, ny // 2 + 1, dtype=torch.cfloat, device=x.device)

        # Upper modes: top-left block
        out_ft[:, :, : self.modes1, : self.modes2] = torch.einsum(
            "bixy,ioxy->boxy",
            x_ft[:, :, : self.modes1, : self.modes2],
            self.w1,
        )

        # Lower modes: bottom-left block
        out_ft[:, :, -self.modes1 :, : self.modes2] = torch.einsum(
            "bixy,ioxy->boxy",
            x_ft[:, :, -self.modes1 :, : self.modes2],
            self.w2,
        )

        return torch.fft.irfft2(out_ft, s=(nx, ny), dim=(-2, -1))


class FNOBlock2d(nn.Module):
    """One FNO layer: SpectralConv2d + 1x1 conv + activation."""

    def __init__(self, width: int, modes: int, activation: nn.Module) -> None:
        super().__init__()
        self.spectral = SpectralConv2d(width, width, modes, modes)
        self.local = nn.Conv2d(width, width, kernel_size=1)
        self.activation = activation

    def forward(self, x: Tensor) -> Tensor:
        return self.activation(self.spectral(x) + self.local(x))


class FNO2d(nn.Module):
    """2-D Fourier Neural Operator for Darcy flow.

    Architecture:
        1. Lift:    Conv2d(in_channels, width, 1)
        2. 4x FNO blocks: SpectralConv2d + 1x1 conv + GELU
        3. Project: Linear(width, 128) + GELU + Linear(128, 1)

    Input:  (B, nx, ny, in_channels)  — log_a + x,y coords
    Output: (B, nx, ny)               — predicted u(x,y)
    """

    def __init__(
        self,
        in_channels: int = 3,
        width: int = 32,
        modes: int = 12,
        n_layers: int = 4,
    ) -> None:
        super().__init__()
        self.n_layers = n_layers
        activation = nn.GELU()

        self.lift = nn.Conv2d(in_channels, width, kernel_size=1)
        self.blocks = nn.ModuleList([FNOBlock2d(width, modes, activation) for _ in range(n_layers)])
        self.project = nn.Sequential(
            nn.Linear(width, 128),
            activation,
            nn.Linear(128, 1),
        )

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: (B, nx, ny, C) — C channels: log_a, x_coord, y_coord

        Returns:
            (B, nx, ny) — predicted solution
        """
        # (B, nx, ny, C) → (B, C, nx, ny) for conv ops
        x = x.permute(0, 3, 1, 2)
        x = self.lift(x)
        for block in self.blocks:
            x = block(x)
        # (B, width, nx, ny) → (B, nx, ny, width) → (B, nx, ny, 1) → (B, nx, ny)
        x = x.permute(0, 2, 3, 1)
        x = self.project(x)
        return x.squeeze(-1)


# ────────────────────────────────────────────────────────────────────
# 2. Loss & metrics
# ────────────────────────────────────────────────────────────────────


def relative_l2_loss(pred: Tensor, target: Tensor, eps: float = 1e-8) -> Tensor:
    pred_flat = pred.reshape(pred.shape[0], -1)
    target_flat = target.reshape(target.shape[0], -1)
    return torch.mean(
        torch.norm(pred_flat - target_flat, dim=1) / (torch.norm(target_flat, dim=1) + eps)
    )


def mse_metric(pred: Tensor, target: Tensor) -> float:
    return torch.mean((pred - target) ** 2).item()


def mae_metric(pred: Tensor, target: Tensor) -> float:
    return torch.mean(torch.abs(pred - target)).item()


# ────────────────────────────────────────────────────────────────────
# 3. Data loading
# ────────────────────────────────────────────────────────────────────


def load_hdf5(path: str | Path) -> tuple[Tensor, Tensor]:
    """Load Darcy HDF5, attach x,y coordinate channels.

    Returns:
        inputs:  (N, nx, ny, 3) — log_a, x_coord, y_coord
        targets: (N, nx, ny)    — u(x,y)
    """
    with h5py.File(path, "r") as f:
        log_a = torch.from_numpy(f["input"][:]).float()
        u = torch.from_numpy(f["target"][:]).float()
        x = f["x"][:]
        y = f["y"][:]

    N, nx, ny = log_a.shape
    xc = torch.from_numpy(x).float().unsqueeze(1).expand(nx, ny)  # (nx, ny)
    yc = torch.from_numpy(y).float().unsqueeze(0).expand(nx, ny)  # (nx, ny)

    # Stack: (N, nx, ny, 3)
    x_coord = xc.unsqueeze(0).expand(N, -1, -1)
    y_coord = yc.unsqueeze(0).expand(N, -1, -1)
    inputs = torch.stack([log_a, x_coord, y_coord], dim=-1)

    return inputs, u


def load_pt(path: str | Path) -> tuple[Tensor, Tensor]:
    """Load .pt format (project convention)."""
    saved = torch.load(path, weights_only=True)
    log_a = saved["inputs"].float()
    u = saved["targets"].float()
    N, nx, ny = log_a.shape

    x = torch.linspace(0, 1, nx)
    y = torch.linspace(0, 1, ny)
    xc = x.unsqueeze(1).expand(nx, ny)
    yc = y.unsqueeze(0).expand(nx, ny)
    inputs = torch.stack(
        [
            log_a,
            xc.unsqueeze(0).expand(N, -1, -1),
            yc.unsqueeze(0).expand(N, -1, -1),
        ],
        dim=-1,
    )
    return inputs, u


def build_dataloaders(
    train_path: str,
    test_path: str,
    batch_size: int,
    val_frac: float = 0.1,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    loader = load_hdf5 if train_path.endswith(".h5") else load_pt
    train_x, train_y = loader(train_path)
    test_x, test_y = loader(test_path)

    n = train_x.shape[0]
    n_val = max(1, int(n * val_frac))
    perm = torch.randperm(n)
    val_idx, train_idx = perm[:n_val], perm[n_val:]

    return (
        DataLoader(
            TensorDataset(train_x[train_idx], train_y[train_idx]),
            batch_size=batch_size,
            shuffle=True,
        ),
        DataLoader(TensorDataset(train_x[val_idx], train_y[val_idx]), batch_size=batch_size),
        DataLoader(TensorDataset(test_x, test_y), batch_size=batch_size),
    )


# ────────────────────────────────────────────────────────────────────
# 4. Training loop
# ────────────────────────────────────────────────────────────────────


def train_epoch(model, loader, optimizer, device):
    model.train()
    total, n = 0.0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        loss = relative_l2_loss(model(xb), yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item()
        n += 1
    return total / max(n, 1)


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    total, n = 0.0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        loss = relative_l2_loss(model(xb), yb)
        total += loss.item()
        n += 1
    return total / max(n, 1)


def save_ckpt(path, epoch, model, optimizer, scheduler, best_val, kwargs):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_val_loss": best_val,
            "model_class": "FNO2d",
            "model_kwargs": kwargs,
        },
        path,
    )


# ────────────────────────────────────────────────────────────────────
# 5. Main
# ────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="Train FNO-2D on Darcy flow")
    parser.add_argument("--train-data", type=str, default="data/darcy_2d/darcy_train.h5")
    parser.add_argument("--test-data", type=str, default="data/darcy_2d/darcy_test.h5")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--modes", type=int, default=12)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--run-dir", type=str, default="results/fno2d_darcy")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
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
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train_loader, val_loader, test_loader = build_dataloaders(
        args.train_data, args.test_data, args.batch_size
    )
    sx, sy = next(iter(train_loader))[0].shape[1:3]
    print(
        f"Data: nx={sx}, ny={sy}, train={len(train_loader.dataset)}, val={len(val_loader.dataset)}"
    )

    model = FNO2d(in_channels=3, width=args.width, modes=args.modes, n_layers=args.n_layers).to(
        device
    )
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    model_kwargs = {
        "in_channels": 3,
        "width": args.width,
        "modes": args.modes,
        "n_layers": args.n_layers,
    }
    print(
        f"Model: FNO2d  (width={args.width}, modes={args.modes}, "
        f"layers={args.n_layers}, params={n_params:,})"
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)

    run_dir = Path(args.run_dir)
    best_val = float("inf")
    history = []

    print(f"\nTraining for {args.epochs} epochs...")
    print("-" * 60)
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        tr = train_epoch(model, train_loader, optimizer, device)
        va = validate(model, val_loader, device)
        scheduler.step()
        lr = optimizer.param_groups[0]["lr"]
        history.append({"epoch": ep, "train_loss": tr, "val_loss": va, "lr": lr})

        if ep % args.log_every == 0:
            print(f"[{ep:4d}/{args.epochs}]  train={tr:.6f}  val={va:.6f}  lr={lr:.2e}")

        if va < best_val:
            best_val = va
            save_ckpt(
                run_dir / "checkpoints" / "best.pt",
                ep,
                model,
                optimizer,
                scheduler,
                best_val,
                model_kwargs,
            )

    elapsed = time.time() - t0
    print("-" * 60)
    print(f"Done in {elapsed:.1f}s  (best val = {best_val:.6f})")

    with open(run_dir / "metrics.json", "w") as f:
        json.dump(history, f, indent=2)

    test_loss = validate(model, test_loader, device)
    print(f"Test relative L2: {test_loss:.6f}")
    save_ckpt(
        run_dir / "checkpoints" / "final.pt",
        args.epochs,
        model,
        optimizer,
        scheduler,
        best_val,
        model_kwargs,
    )


if __name__ == "__main__":
    main()
