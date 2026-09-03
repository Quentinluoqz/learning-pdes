#!/usr/bin/env python3
"""Train a DeepONet on the Burgers equation dataset.

PDE:  u_t + u u_x = nu u_xx,   x in [0, 1),  periodic BCs
Task: learn the operator  u_0(x) -> u(x, T)

Architecture (standard dot-product DeepONet):
    Branch network:  u0 on m sensor points -> latent vector b(u) in R^d
    Trunk network:   coordinate x           -> latent vector t(x) in R^d
    Prediction:      u_hat(x,T) = <b(u), t(x)> + bias

Usage:
    python scripts/train_deeponet.py
    python scripts/train_deeponet.py --data data/burgers_1d/burgers.h5 --epochs 500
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
# 1. DeepONet Model
# ────────────────────────────────────────────────────────────────────


class MLP(nn.Module):
    """Simple multi-layer perceptron."""

    def __init__(
        self,
        in_features: int,
        hidden_width: int,
        out_features: int,
        n_layers: int = 3,
        activation: nn.Module | None = None,
    ) -> None:
        super().__init__()
        if activation is None:
            activation = nn.GELU()
        layers: list[nn.Module] = []
        dim_in = in_features
        for _ in range(n_layers):
            layers.extend([nn.Linear(dim_in, hidden_width), activation])
            dim_in = hidden_width
        layers.append(nn.Linear(dim_in, out_features))
        self.net = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class DeepONet(nn.Module):
    """Standard dot-product DeepONet for 1-D operator learning.

    Architecture:
        Branch: MLP(u0) -> R^d    (encodes the input function)
        Trunk:  MLP(x)  -> R^d    (encodes the query coordinate)
        Output: sum_k b_k * t_k + bias

    Input:  u0: (B, m)       — initial condition on m sensor points
            x:  (B, nq, 1)   — query coordinates
    Output:     (B, nq)       — predicted u(x, T) at query points
    """

    def __init__(
        self,
        branch_in: int,
        trunk_in: int = 1,
        latent_dim: int = 128,
        branch_width: int = 128,
        trunk_width: int = 128,
        branch_layers: int = 4,
        trunk_layers: int = 4,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim

        self.branch = MLP(branch_in, branch_width, latent_dim, branch_layers)
        self.trunk = MLP(trunk_in, trunk_width, latent_dim, trunk_layers)
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, u0: Tensor, x: Tensor) -> Tensor:
        """
        Args:
            u0: (B, m)      — input function values at sensor points
            x:  (B, nq, 1)  — query coordinates

        Returns:
            (B, nq) — predicted solution at query points
        """
        # Branch: (B, m) -> (B, latent_dim)
        b = self.branch(u0)

        # Trunk: (B, nq, 1) -> (B, nq, latent_dim)
        t = self.trunk(x)

        # Dot product + bias: (B, nq)
        return torch.einsum("bk,bqk->bq", b, t) + self.bias


class DeepONetGrid(nn.Module):
    """Wrapper that gives DeepONet the same forward(u0) -> (B, nx) interface as FNO.

    Pre-computes the coordinate grid so the caller only needs to pass u0.
    """

    def __init__(self, deeponet: DeepONet, nx: int) -> None:
        super().__init__()
        self.deeponet = deeponet
        # Fixed coordinate grid: (1, nx, 1)
        self.register_buffer("coords", torch.linspace(0, 1, nx).unsqueeze(0).unsqueeze(-1))

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: (B, nx, 2) — channel 0 = u0, channel 1 = x coord  (FNO format)

        Returns:
            (B, nx) — predicted solution
        """
        u0 = x[:, :, 0]  # (B, nx) — sensor values
        coords = self.coords.expand(u0.shape[0], -1, -1)  # (B, nx, 1)
        return self.deeponet(u0, coords)  # (B, nx)


# ────────────────────────────────────────────────────────────────────
# 2. Loss & metrics
# ────────────────────────────────────────────────────────────────────


def relative_l2_loss(pred: Tensor, target: Tensor, eps: float = 1e-8) -> Tensor:
    """Batch-averaged relative L2 error: mean( ‖pred-target‖₂ / ‖target‖₂ )."""
    pred_flat = pred.reshape(pred.shape[0], -1)
    target_flat = target.reshape(target.shape[0], -1)
    diff_norm = torch.norm(pred_flat - target_flat, dim=1)
    target_norm = torch.norm(target_flat, dim=1)
    return torch.mean(diff_norm / (target_norm + eps))


def relative_l2_error(pred: Tensor, target: Tensor, eps: float = 1e-8) -> float:
    return relative_l2_loss(pred, target, eps).item()


def mse_metric(pred: Tensor, target: Tensor) -> float:
    return torch.mean((pred - target) ** 2).item()


def mae_metric(pred: Tensor, target: Tensor) -> float:
    return torch.mean(torch.abs(pred - target)).item()


# ────────────────────────────────────────────────────────────────────
# 3. Data loading (same format as FNO script)
# ────────────────────────────────────────────────────────────────────


def load_hdf5_dataset(path: str | Path) -> tuple[Tensor, Tensor, np.ndarray]:
    """Load Burgers HDF5 data, attach coordinate grid for FNO-compatible interface.

    Returns:
        inputs:  (N, nx, 2) — u0(x) and x coordinate as channels
        targets: (N, nx)    — u(x, T)
        x_grid:  (nx,)     — spatial coordinates
    """
    with h5py.File(path, "r") as f:
        u0 = torch.from_numpy(f["input"][:]).float()
        uT = torch.from_numpy(f["target"][:]).float()
        x = f["x"][:]

    N, nx = u0.shape
    x_grid = torch.from_numpy(x).float()
    x_channel = x_grid.unsqueeze(0).expand(N, -1)
    inputs = torch.stack([u0, x_channel], dim=-1)  # (N, nx, 2)
    return inputs, uT, x


def load_pt_dataset(path: str | Path) -> tuple[Tensor, Tensor, np.ndarray]:
    """Load PyTorch .pt format (project convention)."""
    saved = torch.load(path, weights_only=True)
    u0 = saved["inputs"].float()
    uT = saved["targets"].float()
    nx = u0.shape[1]
    x = np.linspace(0, 1, nx)

    N = u0.shape[0]
    x_grid = torch.from_numpy(x).float()
    x_channel = x_grid.unsqueeze(0).expand(N, -1)
    inputs = torch.stack([u0, x_channel], dim=-1)
    return inputs, uT, x


def build_dataloaders(
    train_path: str | Path,
    test_path: str | Path,
    batch_size: int,
    val_fraction: float = 0.1,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Load train/test, split train into train+val."""
    loader = load_hdf5_dataset if str(train_path).endswith(".h5") else load_pt_dataset
    train_inputs, train_targets, _ = loader(train_path)
    test_inputs, test_targets, _ = loader(test_path)

    n_total = train_inputs.shape[0]
    n_val = max(1, int(n_total * val_fraction))
    perm = torch.randperm(n_total)
    val_idx, train_idx = perm[:n_val], perm[n_val:]

    train_ds = TensorDataset(train_inputs[train_idx], train_targets[train_idx])
    val_ds = TensorDataset(train_inputs[val_idx], train_targets[val_idx])
    test_ds = TensorDataset(test_inputs, test_targets)

    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True),
        DataLoader(val_ds, batch_size=batch_size),
        DataLoader(test_ds, batch_size=batch_size),
    )


# ────────────────────────────────────────────────────────────────────
# 4. Training loop
# ────────────────────────────────────────────────────────────────────


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: str,
) -> float:
    model.train()
    total_loss = 0.0
    n_batches = 0
    for x_batch, y_batch in loader:
        x_batch, y_batch = x_batch.to(device), y_batch.to(device)
        pred = model(x_batch)
        loss = relative_l2_loss(pred, y_batch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        n_batches += 1
    return total_loss / max(n_batches, 1)


@torch.no_grad()
def validate(model: nn.Module, loader: DataLoader, device: str) -> float:
    model.eval()
    total_loss = 0.0
    n_batches = 0
    for x_batch, y_batch in loader:
        x_batch, y_batch = x_batch.to(device), y_batch.to(device)
        pred = model(x_batch)
        loss = relative_l2_loss(pred, y_batch)
        total_loss += loss.item()
        n_batches += 1
    return total_loss / max(n_batches, 1)


def save_checkpoint(
    path: Path,
    epoch: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    best_val_loss: float,
    model_kwargs: dict,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_val_loss": best_val_loss,
            "model_class": "DeepONetGrid",
            "model_kwargs": model_kwargs,
        },
        path,
    )


# ────────────────────────────────────────────────────────────────────
# 5. Main
# ────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DeepONet on Burgers equation")
    parser.add_argument("--train-data", type=str, default="data/burgers_1d/burgers_train.h5")
    parser.add_argument("--test-data", type=str, default="data/burgers_1d/burgers_test.h5")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--latent-dim", type=int, default=128)
    parser.add_argument("--branch-width", type=int, default=128)
    parser.add_argument("--trunk-width", type=int, default=128)
    parser.add_argument("--branch-layers", type=int, default=4)
    parser.add_argument("--trunk-layers", type=int, default=4)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--run-dir", type=str, default="results/deeponet_burgers")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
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

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # --- data ---
    train_loader, val_loader, test_loader = build_dataloaders(
        args.train_data,
        args.test_data,
        args.batch_size,
    )

    sample_x, sample_y = next(iter(train_loader))
    nx = sample_x.shape[1]
    print(
        f"Data loaded: nx={nx}, "
        f"train={len(train_loader.dataset)}, "
        f"val={len(val_loader.dataset)}, "
        f"test={len(test_loader.dataset)}"
    )

    # --- model ---
    deeponet = DeepONet(
        branch_in=nx,  # sensor points = full grid
        trunk_in=1,  # 1-D coordinate
        latent_dim=args.latent_dim,
        branch_width=args.branch_width,
        trunk_width=args.trunk_width,
        branch_layers=args.branch_layers,
        trunk_layers=args.trunk_layers,
    )
    model = DeepONetGrid(deeponet, nx=nx).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"Model: DeepONet  "
        f"(latent={args.latent_dim}, "
        f"branch={args.branch_width}x{args.branch_layers}, "
        f"trunk={args.trunk_width}x{args.trunk_layers}, "
        f"params={n_params:,})"
    )

    model_kwargs = {
        "branch_in": nx,
        "trunk_in": 1,
        "latent_dim": args.latent_dim,
        "branch_width": args.branch_width,
        "trunk_width": args.trunk_width,
        "branch_layers": args.branch_layers,
        "trunk_layers": args.trunk_layers,
        "nx": nx,
    }

    # --- optimizer + scheduler ---
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
    )

    # --- training ---
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")
    history: list[dict] = []

    print(f"\nTraining for {args.epochs} epochs...")
    print("-" * 60)
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        val_loss = validate(model, val_loader, device)
        scheduler.step()

        lr = optimizer.param_groups[0]["lr"]
        record = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "lr": lr}
        history.append(record)

        if epoch % args.log_every == 0:
            print(
                f"[{epoch:4d}/{args.epochs}]  "
                f"train={train_loss:.6f}  val={val_loss:.6f}  lr={lr:.2e}"
            )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(
                run_dir / "checkpoints" / "best.pt",
                epoch,
                model,
                optimizer,
                scheduler,
                best_val_loss,
                model_kwargs,
            )

    elapsed = time.time() - t_start
    print("-" * 60)
    print(f"Training complete in {elapsed:.1f}s  (best val loss = {best_val_loss:.6f})")

    # --- save ---
    with open(run_dir / "metrics.json", "w") as f:
        json.dump(history, f, indent=2)

    test_loss = validate(model, test_loader, device)
    print(f"Test relative L2 error: {test_loss:.6f}")

    save_checkpoint(
        run_dir / "checkpoints" / "final.pt",
        args.epochs,
        model,
        optimizer,
        scheduler,
        best_val_loss,
        model_kwargs,
    )
    print(f"Saved to {run_dir}")


if __name__ == "__main__":
    main()
