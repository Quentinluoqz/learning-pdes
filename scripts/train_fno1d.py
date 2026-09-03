#!/usr/bin/env python3
"""Train an FNO-1D model on the Burgers equation dataset.

PDE:  u_t + u u_x = nu u_xx,   x in [0, 1),  periodic BCs
Task: learn the operator  u_0(x) -> u(x, T)

Model input:  [batch, nx, 2]  — channel 0 = u_0(x), channel 1 = x coordinate
Model output: [batch, nx]     — predicted u(x, T)

Usage:
    python scripts/train_fno1d.py
    python scripts/train_fno1d.py --data data/burgers_1d/burgers.h5 --epochs 500
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.data import DataLoader, TensorDataset

# ────────────────────────────────────────────────────────────────────
# 1. FNO-1D Model
# ────────────────────────────────────────────────────────────────────


class SpectralConv1d(nn.Module):
    """1-D Fourier spectral convolution using rfft/irfft.

    Applies a complex-valued linear transform to the top-k Fourier modes,
    then inverse-transforms back to physical space.

    Shapes:
        input  : (batch, in_channels, n_x)
        output : (batch, out_channels, n_x)
    """

    def __init__(self, in_channels: int, out_channels: int, modes: int) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes = modes

        scale = 1 / (in_channels * out_channels)
        self.weights = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes, dtype=torch.cfloat)
        )

    def forward(self, x: Tensor) -> Tensor:
        batch, _, n_x = x.shape

        # FFT → (batch, in_channels, n_x//2+1) complex
        x_ft = torch.fft.rfft(x, dim=-1)

        # Apply learned complex weights to retained modes
        out_ft = torch.zeros(
            batch, self.out_channels, n_x // 2 + 1, dtype=torch.cfloat, device=x.device
        )
        out_ft[:, :, : self.modes] = torch.einsum(
            "bix,iox->box", x_ft[:, :, : self.modes], self.weights
        )

        return torch.fft.irfft(out_ft, n=n_x, dim=-1)


class FNOBlock1d(nn.Module):
    """One FNO layer: SpectralConv1d + pointwise linear + activation."""

    def __init__(self, width: int, modes: int, activation: nn.Module) -> None:
        super().__init__()
        self.spectral = SpectralConv1d(width, width, modes)
        self.local = nn.Conv1d(width, width, kernel_size=1)
        self.activation = activation

    def forward(self, x: Tensor) -> Tensor:
        return self.activation(self.spectral(x) + self.local(x))


class FNO1d(nn.Module):
    """1-D Fourier Neural Operator for Burgers equation.

    Architecture:
        1. Lift:    Linear(in_channels, width)   — embed into hidden space
        2. 4 × FNO blocks: SpectralConv1d + pointwise + GELU
        3. Project: Linear(width, 128) + GELU + Linear(128, 1)

    Input:  (batch, nx, in_channels)  — u0(x) concatenated with x coordinate
    Output: (batch, nx)               — predicted u(x, T)
    """

    def __init__(
        self,
        in_channels: int = 2,
        width: int = 64,
        modes: int = 16,
        n_layers: int = 4,
    ) -> None:
        super().__init__()
        self.n_layers = n_layers
        activation = nn.GELU()

        # Lifting layer
        self.lift = nn.Conv1d(in_channels, width, kernel_size=1)

        # Fourier layers
        self.blocks = nn.ModuleList([FNOBlock1d(width, modes, activation) for _ in range(n_layers)])

        # Projection head
        self.project = nn.Sequential(
            nn.Linear(width, 128),
            activation,
            nn.Linear(128, 1),
        )

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: (batch, nx, in_channels) — channel 0 = u0, channel 1 = x coord

        Returns:
            (batch, nx) — predicted solution at time T
        """
        # Permute to (batch, channels, nx) for conv ops
        x = x.permute(0, 2, 1)  # (B, C, nx)

        # Lift
        x = self.lift(x)  # (B, width, nx)

        # Fourier blocks
        for block in self.blocks:
            x = block(x)  # (B, width, nx)

        # Project: (B, width, nx) → (B, nx, width) → (B, nx, 1) → (B, nx)
        x = x.permute(0, 2, 1)  # (B, nx, width)
        x = self.project(x)  # (B, nx, 1)
        x = x.squeeze(-1)  # (B, nx)

        return x


# ────────────────────────────────────────────────────────────────────
# 2. Loss functions
# ────────────────────────────────────────────────────────────────────


def relative_l2_loss(pred: Tensor, target: Tensor, eps: float = 1e-8) -> Tensor:
    """Batch-averaged relative L2 error: mean( ‖pred-target‖₂ / ‖target‖₂ )."""
    pred_flat = pred.reshape(pred.shape[0], -1)
    target_flat = target.reshape(target.shape[0], -1)
    diff_norm = torch.norm(pred_flat - target_flat, dim=1)
    target_norm = torch.norm(target_flat, dim=1)
    return torch.mean(diff_norm / (target_norm + eps))


def relative_l2_error(pred: Tensor, target: Tensor, eps: float = 1e-8) -> float:
    """Same as above but returns a Python float for logging."""
    return relative_l2_loss(pred, target, eps).item()


def mse_metric(pred: Tensor, target: Tensor) -> float:
    return torch.mean((pred - target) ** 2).item()


def mae_metric(pred: Tensor, target: Tensor) -> float:
    return torch.mean(torch.abs(pred - target)).item()


# ────────────────────────────────────────────────────────────────────
# 3. Data loading
# ────────────────────────────────────────────────────────────────────


def load_hdf5_dataset(path: str | Path) -> tuple[Tensor, Tensor, np.ndarray]:
    """Load Burgers HDF5 data and attach coordinate grid.

    Returns:
        inputs:  (N, nx, 2) — u0(x) and x coordinate as channels
        targets: (N, nx)    — u(x, T)
        x_grid:  (nx,)     — spatial coordinates
    """
    with h5py.File(path, "r") as f:
        u0 = torch.from_numpy(f["input"][:]).float()  # (N, nx)
        uT = torch.from_numpy(f["target"][:]).float()  # (N, nx)
        x = f["x"][:]  # (nx,)

    N, nx = u0.shape
    x_grid = torch.from_numpy(x).float()

    # Append coordinate as second channel: (N, nx, 2)
    x_channel = x_grid.unsqueeze(0).expand(N, -1)  # (N, nx)
    inputs = torch.stack([u0, x_channel], dim=-1)  # (N, nx, 2)

    return inputs, uT, x


def build_dataloaders(
    train_path: str | Path,
    test_path: str | Path,
    batch_size: int,
    val_fraction: float = 0.1,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Load train/test HDF5 files, split train into train+val.

    Returns:
        train_loader, val_loader, test_loader
    """
    train_inputs, train_targets, _ = load_hdf5_dataset(train_path)
    test_inputs, test_targets, _ = load_hdf5_dataset(test_path)

    # Split train into train + val
    n_total = train_inputs.shape[0]
    n_val = max(1, int(n_total * val_fraction))

    perm = torch.randperm(n_total)
    val_idx, train_idx = perm[:n_val], perm[n_val:]

    train_ds = TensorDataset(train_inputs[train_idx], train_targets[train_idx])
    val_ds = TensorDataset(train_inputs[val_idx], train_targets[val_idx])
    test_ds = TensorDataset(test_inputs, test_targets)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)
    test_loader = DataLoader(test_ds, batch_size=batch_size)

    return train_loader, val_loader, test_loader


# ────────────────────────────────────────────────────────────────────
# 4. Training loop
# ────────────────────────────────────────────────────────────────────


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: str,
) -> float:
    """Train for one epoch. Returns mean loss."""
    model.train()
    total_loss = 0.0
    n_batches = 0

    for x_batch, y_batch in loader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)

        pred = model(x_batch)
        loss = relative_l2_loss(pred, y_batch)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    device: str,
) -> float:
    """Run validation. Returns mean loss."""
    model.eval()
    total_loss = 0.0
    n_batches = 0

    for x_batch, y_batch in loader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)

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
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_val_loss": best_val_loss,
            "model_class": "FNO1d",
            "model_kwargs": {
                "in_channels": 2,
                "width": 64,
                "modes": 16,
                "n_layers": 4,
            },
        },
        path,
    )


def save_metrics(path: Path, history: list[dict]) -> None:
    with open(path, "w") as f:
        json.dump(history, f, indent=2)


# ────────────────────────────────────────────────────────────────────
# 5. Main
# ────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(description="Train FNO-1D on Burgers equation")
    parser.add_argument(
        "--train-data",
        type=str,
        default="data/burgers_1d/burgers_train.pt",
        help="Path to training HDF5 file",
    )
    parser.add_argument(
        "--test-data",
        type=str,
        default="data/burgers_1d/burgers_test.pt",
        help="Path to test HDF5 file",
    )
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--width", type=int, default=64, help="FNO hidden width")
    parser.add_argument("--modes", type=int, default=16, help="Number of Fourier modes")
    parser.add_argument("--n-layers", type=int, default=4, help="Number of FNO layers")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--run-dir", type=str, default="results/fno1d_burgers")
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

    # --- seed ---
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # --- data ---
    # Support both HDF5 (.h5) and PyTorch (.pt) formats
    if args.train_data.endswith(".h5"):
        train_loader, val_loader, test_loader = build_dataloaders(
            args.train_data,
            args.test_data,
            args.batch_size,
        )
    else:
        # Load .pt files (project format: dict with 'inputs' and 'targets')
        train_saved = torch.load(args.train_data, weights_only=True)
        test_saved = torch.load(args.test_data, weights_only=True)

        u0_train = train_saved["inputs"].float()  # (N, nx)
        uT_train = train_saved["targets"].float()
        u0_test = test_saved["inputs"].float()
        uT_test = test_saved["targets"].float()

        # Add coordinate channel
        nx = u0_train.shape[1]
        x_grid = torch.linspace(0, 1, nx)

        def add_coord(u0: Tensor) -> Tensor:
            N = u0.shape[0]
            xc = x_grid.unsqueeze(0).expand(N, -1)
            return torch.stack([u0, xc], dim=-1)  # (N, nx, 2)

        train_inputs = add_coord(u0_train)
        test_inputs = add_coord(u0_test)

        # Train/val split
        n_total = train_inputs.shape[0]
        n_val = max(1, int(0.1 * n_total))
        perm = torch.randperm(n_total)
        val_idx, train_idx = perm[:n_val], perm[n_val:]

        train_ds = TensorDataset(train_inputs[train_idx], uT_train[train_idx])
        val_ds = TensorDataset(train_inputs[val_idx], uT_train[val_idx])
        test_ds = TensorDataset(test_inputs, uT_test)

        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size)
        test_loader = DataLoader(test_ds, batch_size=args.batch_size)

    # Infer nx from first batch
    sample_x, sample_y = next(iter(train_loader))
    nx = sample_x.shape[1]
    print(
        f"Data loaded: nx={nx}, "
        f"train={len(train_loader.dataset)}, "
        f"val={len(val_loader.dataset)}, "
        f"test={len(test_loader.dataset)}"
    )

    # --- model ---
    model = FNO1d(
        in_channels=2,
        width=args.width,
        modes=args.modes,
        n_layers=args.n_layers,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"Model: FNO1d  (layers={args.n_layers}, width={args.width}, "
        f"modes={args.modes}, params={n_params:,})"
    )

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

    # --- training loop ---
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
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "lr": lr,
        }
        history.append(record)

        if epoch % args.log_every == 0:
            print(
                f"[{epoch:4d}/{args.epochs}]  "
                f"train={train_loss:.6f}  val={val_loss:.6f}  lr={lr:.2e}"
            )

        # Checkpoint best
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(
                run_dir / "checkpoints" / "best.pt",
                epoch,
                model,
                optimizer,
                scheduler,
                best_val_loss,
            )

    elapsed = time.time() - t_start
    print("-" * 60)
    print(f"Training complete in {elapsed:.1f}s  (best val loss = {best_val_loss:.6f})")

    # --- save metrics ---
    save_metrics(run_dir / "metrics.json", history)
    print(f"Saved metrics to {run_dir / 'metrics.json'}")

    # --- test evaluation ---
    test_loss = validate(model, test_loader, device)
    print(f"Test relative L2 error: {test_loss:.6f}")

    # Save final checkpoint
    save_checkpoint(
        run_dir / "checkpoints" / "final.pt",
        args.epochs,
        model,
        optimizer,
        scheduler,
        best_val_loss,
    )
    print(f"Saved checkpoints to {run_dir / 'checkpoints/'}")


if __name__ == "__main__":
    main()
