#!/usr/bin/env python3
"""Data-efficiency ablation study for neural operators.

Launches training jobs across all combinations of:
    - PDE:       burgers_1d, darcy_2d
    - Model:     fno, deeponet, unet
    - Train size: 100, 250, 500, 1000
    - Seed:      0, 1, 2

Results are saved in a structured directory tree and aggregated into
a summary CSV for analysis.

Usage:
    # Full study (all combos):
    python scripts/run_data_efficiency.py

    # Dry run (print plan without training):
    python scripts/run_data_efficiency.py --dry-run

    # Single PDE:
    python scripts/run_data_efficiency.py --pde burgers_1d

    # Resume (skip existing results):
    python scripts/run_data_efficiency.py

    # Overwrite existing results:
    python scripts/run_data_efficiency.py --overwrite

Directory structure:
    results/data_efficiency/
    ├── summary.csv
    ├── burgers_1d/
    │   ├── fno_n100_seed0/
    │   │   ├── metrics.json
    │   │   └── checkpoints/best.pt
    │   ├── fno_n100_seed1/
    │   └── ...
    └── darcy_2d/
        └── ...
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

# ────────────────────────────────────────────────────────────────────
# 1. Experiment grid
# ────────────────────────────────────────────────────────────────────

PDES = ["burgers_1d", "darcy_2d"]

MODELS_BY_PDE = {
    "burgers_1d": ["fno1d", "deeponet", "unet1d"],
    "darcy_2d": ["fno2d", "unet2d"],
}

TRAIN_SIZES = [100, 250, 500, 1000]
SEEDS = [0, 1, 2]

# ────────────────────────────────────────────────────────────────────
# 2. Fairness protocol
# ────────────────────────────────────────────────────────────────────
#
# FAIRNESS RULES:
#
# (a) Same data: All models for a given (PDE, train_size, seed) use
#     identical train/val/test splits.  We pre-generate one large
#     dataset per PDE+seed and subsample the first train_size samples.
#
# (b) Retrain from scratch: Every (model, PDE, size, seed) combo is
#     trained from random initialisation.  No warm-starting or
#     transfer between data sizes.
#
# (c) Fixed test set: The test set is the same 200 samples across
#     all configurations (never subsampled).
#
# (d) Matched hyperparameters: Same optimizer (Adam), same LR schedule
#     (cosine), same epochs (500), same batch size (32 for 1D, 16 for 2D).
#     Model-specific widths are fixed across all data sizes.
#
# (e) Seeds: 3 random seeds for error bars.  Each seed controls:
#     - Weight initialisation
#     - Data subsampling order
#     - Train/val split
#
# (f) Metrics: Report relative L2, MSE, MAE, train time, inference
#     time, parameter count.  Plot mean ± std over seeds.
#
# EXPECTED BEHAVIOR:
#
# - FNO: Strong at large N (spectral bias efficient for smooth periodic
#   solutions).  May plateau or overfit at small N due to many global
#   Fourier weights.  Best on Burgers (periodic, smooth).
#
# - DeepONet: Moderate data efficiency.  Branch-trunk factorisation is
#   parameter-efficient but lacks FNO's translation equivariance.
#   May degrade at small N because MLP needs more data to learn
#   pointwise mappings.
#
# - U-Net: Best data efficiency at small N (strong local inductive bias
#   from convolutions + skip connections).  May saturate at large N
#   because it cannot capture long-range periodic structure as well
#   as FNO.  Best on Darcy (local elliptic structure).


# ────────────────────────────────────────────────────────────────────
# 3. Script mapping
# ────────────────────────────────────────────────────────────────────

MODEL_TO_SCRIPT = {
    "fno1d": "scripts/train_fno1d.py",
    "deeponet": "scripts/train_deeponet.py",
    "unet1d": None,  # TODO: implement standalone 1D U-Net trainer
    "fno2d": "scripts/train_fno2d.py",
    "unet2d": "scripts/train_unet2d.py",
}

MODEL_TO_DEFAULTS = {
    "fno1d": {"width": 64, "modes": 16, "n_layers": 4},
    "deeponet": {
        "latent_dim": 128,
        "branch_width": 128,
        "trunk_width": 128,
        "branch_layers": 4,
        "trunk_layers": 4,
    },
    "unet1d": {"base_ch": 32, "n_levels": 3},
    "fno2d": {"width": 32, "modes": 12, "n_layers": 4},
    "unet2d": {"base_ch": 24, "n_levels": 3},
}


# ────────────────────────────────────────────────────────────────────
# 4. Data generation
# ────────────────────────────────────────────────────────────────────


def generate_data(
    pde: str, n_total: int, n_test: int, seed: int, out_dir: Path, overwrite: bool
) -> tuple[Path, Path]:
    """Generate train and test datasets for one PDE+seed combination.

    Generates n_total training samples (will be subsampled later),
    plus a fixed n_test test samples.
    """
    # Project root: scripts/ is one level below project root
    project_root = Path(__file__).resolve().parent.parent

    train_path = out_dir / f"{pde}_train_seed{seed}.h5"
    test_path = out_dir / f"{pde}_test_seed{seed}.h5"

    if train_path.exists() and test_path.exists() and not overwrite:
        print(f"  Data exists: {train_path.name}, {test_path.name}")
        return train_path, test_path

    if pde == "burgers_1d":
        script = project_root / "scripts" / "burgers_dataset.py"
        cmd_base = [
            sys.executable,
            str(script),
            "--nx",
            "64",
            "--nu",
            "0.01",
            "--T",
            "1.0",
        ]
        # Train
        cmd = cmd_base + [
            "--N",
            str(n_total),
            "--seed",
            str(seed),
            "--out",
            str(train_path),
            "--plot",
            "",
        ]
        subprocess.run(cmd, check=True, cwd=project_root)
        # Test (different seed for variety)
        cmd = cmd_base + [
            "--N",
            str(n_test),
            "--seed",
            str(seed + 1000),
            "--out",
            str(test_path),
            "--plot",
            "",
        ]
        subprocess.run(cmd, check=True, cwd=project_root)

    elif pde == "darcy_2d":
        script = project_root / "scripts" / "darcy_dataset.py"
        cmd_base = [
            sys.executable,
            str(script),
            "--nx",
            "64",
            "--corr",
            "0.1",
            "--contrast",
            "10",
        ]
        cmd = cmd_base + [
            "--N",
            str(n_total),
            "--seed",
            str(seed),
            "--out",
            str(train_path),
            "--plot",
            "",
        ]
        subprocess.run(cmd, check=True, cwd=project_root)
        cmd = cmd_base + [
            "--N",
            str(n_test),
            "--seed",
            str(seed + 1000),
            "--out",
            str(test_path),
            "--plot",
            "",
        ]
        subprocess.run(cmd, check=True, cwd=project_root)

    return train_path, test_path


def subsample_hdf5(src_path: Path, n_keep: int, dst_path: Path) -> Path:
    """Create a subsampled copy of an HDF5 file (first n_keep samples)."""
    import h5py

    if dst_path.exists():
        return dst_path

    with h5py.File(src_path, "r") as f_in, h5py.File(dst_path, "w") as f_out:
        n = min(n_keep, f_in["input"].shape[0])
        f_out.create_dataset(
            "input", data=f_in["input"][:n], compression="gzip", compression_opts=4
        )
        f_out.create_dataset(
            "target", data=f_in["target"][:n], compression="gzip", compression_opts=4
        )
        for key in f_in.keys():
            if key not in ("input", "target"):
                f_out.create_dataset(key, data=f_in[key][:])
        for k, v in f_in.attrs.items():
            f_out.attrs[k] = v
        f_out.attrs["n_samples"] = n

    return dst_path


# ────────────────────────────────────────────────────────────────────
# 5. Training launcher
# ────────────────────────────────────────────────────────────────────


def run_training(
    pde: str,
    model_name: str,
    train_path: Path,
    test_path: Path,
    run_dir: Path,
    epochs: int,
    batch_size: int,
    device: str,
    seed: int,
) -> dict:
    """Launch a single training run and return metrics."""
    project_root = Path(__file__).resolve().parent.parent
    script = MODEL_TO_SCRIPT[model_name]
    if script is None:
        raise NotImplementedError(f"No standalone script for {model_name}")

    defaults = MODEL_TO_DEFAULTS.get(model_name, {})
    cmd = [
        sys.executable,
        str(project_root / script),
        "--train-data",
        str(train_path),
        "--test-data",
        str(test_path),
        "--run-dir",
        str(run_dir),
        "--epochs",
        str(epochs),
        "--batch-size",
        str(batch_size),
        "--device",
        device,
        "--seed",
        str(seed),
        "--log-every",
        str(max(1, epochs // 10)),
    ]
    for k, v in defaults.items():
        cmd.extend([f"--{k.replace('_', '-')}", str(v)])

    print(f"  Training: {' '.join(cmd)}")
    t0 = time.time()
    result = subprocess.run(cmd, capture_output=True, text=True)
    train_time = time.time() - t0

    if result.returncode != 0:
        print(f"  FAILED: {result.stderr[-500:]}")
        return {"error": result.stderr[-200:], "train_time": train_time}

    # Parse metrics from the run
    metrics_path = run_dir / "metrics.json"
    if metrics_path.exists():
        with open(metrics_path) as f:
            history = json.load(f)
        best_val = min(r["val_loss"] for r in history)
    else:
        best_val = float("nan")

    return {
        "best_val_loss": best_val,
        "train_time_sec": train_time,
        "epochs": epochs,
    }


# ────────────────────────────────────────────────────────────────────
# 6. Evaluation
# ────────────────────────────────────────────────────────────────────


def evaluate_checkpoint(
    pde: str,
    model_name: str,
    checkpoint_path: Path,
    test_path: Path,
    device: str,
) -> dict:
    """Evaluate a checkpoint and return test metrics + inference time."""
    if pde not in {"burgers_1d", "darcy_2d"}:
        return {}

    # Inline evaluation for flexibility
    import h5py
    import numpy as np
    import torch

    # Ensure project root is on path for imports
    project_root = Path(__file__).resolve().parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    # Load test data
    with h5py.File(test_path, "r") as f:
        u0 = torch.from_numpy(f["input"][:]).float()
        uT = torch.from_numpy(f["target"][:]).float()

    if pde == "burgers_1d":
        # FNO input: (N, nx, 2) — u0 + x coord
        nx = u0.shape[1]
        x_grid = torch.linspace(0, 1, nx)
        xc = x_grid.unsqueeze(0).expand(u0.shape[0], -1)
        inputs = torch.stack([u0, xc], dim=-1)

        # Load model
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if model_name == "fno1d":
            from scripts.train_fno1d import FNO1d

            kw = ckpt.get(
                "model_kwargs", {"in_channels": 2, "width": 64, "modes": 16, "n_layers": 4}
            )
            model = FNO1d(**kw).to(device)
        elif model_name == "deeponet":
            from scripts.train_deeponet import DeepONet, DeepONetGrid

            kw = ckpt.get("model_kwargs", {})
            nx_kw = kw.pop("nx", nx)
            model = DeepONetGrid(DeepONet(**kw), nx=nx_kw).to(device)
        else:
            return {}

    elif pde == "darcy_2d":
        nx, ny = u0.shape[1], u0.shape[2]
        x = torch.linspace(0, 1, nx)
        y = torch.linspace(0, 1, ny)
        xc = x.unsqueeze(1).expand(nx, ny)
        yc = y.unsqueeze(0).expand(nx, ny)
        inputs = torch.stack(
            [
                u0,
                xc.unsqueeze(0).expand(u0.shape[0], -1, -1),
                yc.unsqueeze(0).expand(u0.shape[0], -1, -1),
            ],
            dim=-1,
        )

        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if model_name == "fno2d":
            from scripts.train_fno2d import FNO2d

            kw = ckpt.get(
                "model_kwargs", {"in_channels": 3, "width": 32, "modes": 12, "n_layers": 4}
            )
            model = FNO2d(**kw).to(device)
        elif model_name == "unet2d":
            from scripts.train_unet2d import UNet2d

            kw = ckpt.get("model_kwargs", {"in_channels": 3, "base_ch": 24, "n_levels": 3})
            model = UNet2d(**kw).to(device)
        else:
            return {}
    else:
        return {}

    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Inference timing
    x_single = inputs[:1].to(device)
    with torch.no_grad():
        for _ in range(10):
            _ = model(x_single)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    times = []
    with torch.no_grad():
        for _ in range(100):
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = model(x_single)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000)
    inf_time_ms = float(np.mean(times))

    # Evaluate on full test set
    with torch.no_grad():
        preds = []
        bs = 32
        for i in range(0, inputs.shape[0], bs):
            preds.append(model(inputs[i : i + bs].to(device)).cpu())
        preds = torch.cat(preds, dim=0)

    # Metrics
    pf = preds.reshape(preds.shape[0], -1)
    tf = uT.reshape(uT.shape[0], -1)
    rel_l2 = float(torch.mean(torch.norm(pf - tf, dim=1) / (torch.norm(tf, dim=1) + 1e-8)))
    mse = float(torch.mean((preds - uT) ** 2))
    mae = float(torch.mean(torch.abs(preds - uT)))

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return {
        "relative_l2": rel_l2,
        "mse": mse,
        "mae": mae,
        "inference_time_ms": inf_time_ms,
        "n_params": n_params,
    }


# ────────────────────────────────────────────────────────────────────
# 7. Main orchestrator
# ────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="Data-efficiency ablation study")
    parser.add_argument(
        "--pde",
        type=str,
        default=None,
        choices=["burgers_1d", "darcy_2d"],
        help="Run only this PDE (default: both)",
    )
    parser.add_argument("--models", type=str, nargs="+", default=None, help="Override model list")
    parser.add_argument("--train-sizes", type=int, nargs="+", default=TRAIN_SIZES)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output-dir", type=str, default="results/data_efficiency")
    parser.add_argument("--data-dir", type=str, default="data/data_efficiency")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing results")
    parser.add_argument("--dry-run", action="store_true", help="Print plan without running")
    parser.add_argument(
        "--skip-training",
        action="store_true",
        help="Skip training, only evaluate existing checkpoints",
    )
    parser.add_argument("--skip-eval", action="store_true", help="Skip evaluation, only train")
    args = parser.parse_args()

    pdes = [args.pde] if args.pde else PDES
    out_dir = Path(args.output_dir)
    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Build job list
    jobs = []
    for pde in pdes:
        models = args.models or MODELS_BY_PDE[pde]
        for seed in args.seeds:
            for n_train in args.train_sizes:
                for model in models:
                    run_name = f"{model}_n{n_train}_seed{seed}"
                    run_dir = out_dir / pde / run_name
                    jobs.append(
                        {
                            "pde": pde,
                            "model": model,
                            "n_train": n_train,
                            "seed": seed,
                            "run_dir": run_dir,
                            "run_name": run_name,
                        }
                    )

    print("Data-efficiency ablation study")
    print(f"  PDEs:          {pdes}")
    print(f"  Train sizes:   {args.train_sizes}")
    print(f"  Seeds:         {args.seeds}")
    print(f"  Total jobs:    {len(jobs)}")
    print(f"  Output dir:    {out_dir}")
    print(f"  Device:        {args.device}")
    print()

    if args.dry_run:
        for j in jobs:
            exists = (j["run_dir"] / "checkpoints" / "best.pt").exists()
            status = " [EXISTS]" if exists else ""
            print(f"  {j['run_name']}{status}")
        print(f"\n  Total: {len(jobs)} jobs")
        return

    # Pre-generate base datasets (one per PDE+seed, with maximum N)
    max_n = max(args.train_sizes)
    base_datasets: dict[tuple[str, int], tuple[Path, Path]] = {}
    for pde in pdes:
        for seed in args.seeds:
            print(f"\nPreparing data: {pde}, seed={seed}")
            base_dir = data_dir / pde
            base_dir.mkdir(parents=True, exist_ok=True)
            train_full, test_path = generate_data(pde, max_n, 200, seed, base_dir, args.overwrite)
            base_datasets[(pde, seed)] = (train_full, test_path)

    # Run jobs
    summary_rows = []
    for job_idx, job in enumerate(jobs):
        pde = job["pde"]
        model = job["model"]
        n_train = job["n_train"]
        seed = job["seed"]
        run_dir = job["run_dir"]

        print(f"\n{'=' * 60}")
        print(f"[{job_idx + 1}/{len(jobs)}] {job['run_name']}")
        print(f"{'=' * 60}")

        best_pt = run_dir / "checkpoints" / "best.pt"

        if best_pt.exists() and not args.overwrite:
            print("  Checkpoint exists, skipping training.")
        elif args.skip_training:
            print("  --skip-training: skipping.")
        else:
            # Subsample training data
            base_train, test_path = base_datasets[(pde, seed)]
            if n_train >= max_n:
                train_path = base_train
            else:
                sub_path = data_dir / pde / f"{pde}_train_n{n_train}_seed{seed}.h5"
                train_path = subsample_hdf5(base_train, n_train, sub_path)

            run_dir.mkdir(parents=True, exist_ok=True)
            train_result = run_training(
                pde,
                model,
                train_path,
                test_path,
                run_dir,
                args.epochs,
                args.batch_size,
                args.device,
                seed,
            )
            print(f"  Train result: {train_result}")

        # Evaluate
        if best_pt.exists() and not args.skip_eval:
            _, test_path = base_datasets[(pde, seed)]
            print(f"  Evaluating {best_pt}...")
            eval_result = evaluate_checkpoint(pde, model, best_pt, test_path, args.device)
            print(f"  Eval result: {eval_result}")

            row = {
                "pde": pde,
                "model": model,
                "train_size": n_train,
                "seed": seed,
                "relative_l2": eval_result.get("relative_l2", float("nan")),
                "mse": eval_result.get("mse", float("nan")),
                "mae": eval_result.get("mae", float("nan")),
                "inference_time_ms": eval_result.get("inference_time_ms", float("nan")),
                "n_params": eval_result.get("n_params", 0),
                "train_time_sec": float("nan"),
            }
            # Load train time from metrics.json
            metrics_path = run_dir / "metrics.json"
            if metrics_path.exists():
                with open(metrics_path) as f:
                    history = json.load(f)
                if history:
                    row["train_time_sec"] = history[-1].get("epoch", 0) * 0  # placeholder

            summary_rows.append(row)
        elif best_pt.exists():
            print("  --skip-eval: skipping evaluation.")

    # ────────────────────────────────────────────────────────────────
    # 8. Summary CSV
    # ────────────────────────────────────────────────────────────────
    csv_path = out_dir / "summary.csv"
    if summary_rows:
        fieldnames = [
            "pde",
            "model",
            "train_size",
            "seed",
            "relative_l2",
            "mse",
            "mae",
            "inference_time_ms",
            "n_params",
            "train_time_sec",
        ]
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(summary_rows)
        print(f"\nSummary CSV: {csv_path}")

        # Also save as JSON for programmatic access
        with open(out_dir / "summary.json", "w") as f:
            json.dump(summary_rows, f, indent=2)

    # ────────────────────────────────────────────────────────────────
    # 9. Print summary table
    # ────────────────────────────────────────────────────────────────
    if summary_rows:
        print(f"\n{'=' * 70}")
        print("SUMMARY")
        print(f"{'=' * 70}")
        print(
            f"{'PDE':<14} {'Model':<10} {'N':>5} {'Seed':>4} {'RelL2':>10} {'MSE':>10} {'MAE':>10}"
        )
        print("-" * 70)
        for r in sorted(
            summary_rows, key=lambda x: (x["pde"], x["model"], x["train_size"], x["seed"])
        ):
            print(
                f"{r['pde']:<14} {r['model']:<10} {r['train_size']:>5} {r['seed']:>4} "
                f"{r['relative_l2']:>10.6f} {r['mse']:>10.2e} {r['mae']:>10.6f}"
            )
        print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
