#!/usr/bin/env python3
"""Train a 2-D U-Net baseline on the Darcy flow dataset.

Task: learn the operator  log(a(x,y)) -> u(x,y)

Architecture: encoder-decoder with skip connections, stride-2 downsampling,
bilinear upsampling.  Parameter count matched to FNO-2D (~130k).

Usage:
    python scripts/train_unet2d.py
    python scripts/train_unet2d.py --data data/darcy_2d/darcy.h5 --epochs 500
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
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ────────────────────────────────────────────────────────────────────
# 1. U-Net Model
# ────────────────────────────────────────────────────────────────────


class ConvBlock(nn.Module):
    """Two 3x3 convolutions + BatchNorm + GELU."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class UNet2d(nn.Module):
    """2-D U-Net for Darcy flow.

    Encoder: stride-2 downsampling with channel doubling.
    Decoder: bilinear upsampling + skip concatenation + ConvBlock.
    Head: 1x1 conv to single output channel.

    Input:  (B, nx, ny, in_channels)  — log_a + coords
    Output: (B, nx, ny)               — predicted u(x,y)
    """

    def __init__(
        self,
        in_channels: int = 3,
        base_ch: int = 24,
        n_levels: int = 3,
    ) -> None:
        super().__init__()
        chs = [base_ch * (2**i) for i in range(n_levels + 1)]

        # Encoder
        self.enc_blocks = nn.ModuleList()
        self.pools = nn.ModuleList()
        ch_in = in_channels
        for i in range(n_levels):
            self.enc_blocks.append(ConvBlock(ch_in, chs[i]))
            self.pools.append(nn.MaxPool2d(2))
            ch_in = chs[i]

        # Bottleneck
        self.bottleneck = ConvBlock(chs[n_levels - 1], chs[n_levels])

        # Decoder
        self.dec_blocks = nn.ModuleList()
        for i in range(n_levels - 1, -1, -1):
            self.dec_blocks.append(ConvBlock(chs[i + 1] + chs[i], chs[i]))

        # Head
        self.head = nn.Conv2d(chs[0], 1, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: (B, nx, ny, C)
        Returns:
            (B, nx, ny)
        """
        # (B, C, nx, ny) for conv ops
        x = x.permute(0, 3, 1, 2).contiguous()

        # Encoder
        skips = []
        h = x
        for enc, pool in zip(self.enc_blocks, self.pools):
            h = enc(h)
            skips.append(h)
            h = pool(h).contiguous()

        # Bottleneck
        h = self.bottleneck(h)

        # Decoder
        for i, dec in enumerate(self.dec_blocks):
            target_size = skips[-(i + 1)].shape[-2:]
            h = F.interpolate(
                h.contiguous(), size=target_size, mode="bilinear", align_corners=False
            )
            h = torch.cat([h, skips[-(i + 1)]], dim=1)
            h = dec(h)

        # (B, 1, nx, ny) → (B, nx, ny)
        return self.head(h).squeeze(1)


# ────────────────────────────────────────────────────────────────────
# 2. Loss & metrics (identical to FNO script)
# ────────────────────────────────────────────────────────────────────


def relative_l2_loss(pred: Tensor, target: Tensor, eps: float = 1e-8) -> Tensor:
    pf = pred.reshape(pred.shape[0], -1)
    tf = target.reshape(target.shape[0], -1)
    return torch.mean(torch.norm(pf - tf, dim=1) / (torch.norm(tf, dim=1) + eps))


# ────────────────────────────────────────────────────────────────────
# 3. Data loading (identical to FNO script)
# ────────────────────────────────────────────────────────────────────


def load_hdf5(path: str | Path) -> tuple[Tensor, Tensor]:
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


def load_pt(path: str | Path) -> tuple[Tensor, Tensor]:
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


def build_dataloaders(train_path, test_path, batch_size, val_frac=0.1):
    loader = load_hdf5 if train_path.endswith(".h5") else load_pt
    tx, ty = loader(train_path)
    tex, tey = loader(test_path)
    n = tx.shape[0]
    n_val = max(1, int(n * val_frac))
    perm = torch.randperm(n)
    vi, tri = perm[:n_val], perm[n_val:]
    return (
        DataLoader(TensorDataset(tx[tri], ty[tri]), batch_size=batch_size, shuffle=True),
        DataLoader(TensorDataset(tx[vi], ty[vi]), batch_size=batch_size),
        DataLoader(TensorDataset(tex, tey), batch_size=batch_size),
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
            "model_class": "UNet2d",
            "model_kwargs": kwargs,
        },
        path,
    )


# ────────────────────────────────────────────────────────────────────
# 5. Main
# ────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="Train U-Net on Darcy flow")
    parser.add_argument("--train-data", type=str, default="data/darcy_2d/darcy_train.h5")
    parser.add_argument("--test-data", type=str, default="data/darcy_2d/darcy_test.h5")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--base-ch", type=int, default=24)
    parser.add_argument("--n-levels", type=int, default=3)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--run-dir", type=str, default="results/unet2d_darcy")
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

    model = UNet2d(in_channels=3, base_ch=args.base_ch, n_levels=args.n_levels).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    model_kwargs = {"in_channels": 3, "base_ch": args.base_ch, "n_levels": args.n_levels}
    print(f"Model: UNet2d  (base_ch={args.base_ch}, levels={args.n_levels}, params={n_params:,})")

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
