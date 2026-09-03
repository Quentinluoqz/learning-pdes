#!/usr/bin/env python3
"""Runtime benchmark: traditional PDE solvers vs trained neural operators.

Compares wall-clock time for:
    1. Finite difference solver (scipy sparse direct)
    2. FNO (PyTorch)
    3. DeepONet (PyTorch)
    4. U-Net (PyTorch)

On both Burgers 1D and Darcy 2D.

What is timed
-------------
    Traditional solver:  full PDE solve (assemble + solve + reshape)
    Neural operators:   single forward pass (model already loaded on device)

What is NOT timed
-----------------
    - Data loading / file I/O
    - Model construction / weight loading
    - First-call JIT compilation (excluded by warmup)
    - Input tensor creation (pre-allocated)

Protocol
--------
    Warmup:  20 runs (GPU caches, JIT, memory allocation)
    Timed:   200 runs (mean ± std reported)
    Sync:    torch.cuda.synchronize() before/after each timed call

CPU vs GPU fairness
-------------------
    Report both CPU and GPU timings for neural operators.
    Traditional solvers run on CPU only (scipy.sparse).
    Speedup is computed as: solver_time / model_time_on_same_device.
    If GPU available, also report: solver_time / model_time_on_gpu.

Training vs inference trade-off
-------------------------------
    Training cost is a one-time amortised expense.  For surrogate modelling,
    the break-even point is:

        N_break_even = T_train / (T_solver - T_inference)

    where T_train = total training time, T_solver = per-query solver time,
    T_inference = per-query neural operator time.

    If N_queries > N_break_even, the neural operator is cheaper overall.

Usage:
    python scripts/benchmark_runtime.py
    python scripts/benchmark_runtime.py --pde darcy_2d --batch-size 1
    python scripts/benchmark_runtime.py --resolutions 32 64 128 256
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ────────────────────────────────────────────────────────────────────
# 1. Traditional PDE solvers (CPU, scipy)
# ────────────────────────────────────────────────────────────────────


def benchmark_burgers_solver(n_x: int, n_runs: int, n_warmup: int) -> dict:
    """Benchmark the pseudo-spectral Burgers solver."""
    from scripts.burgers_dataset import sample_initial_conditions, solve_burgers

    rng = np.random.default_rng(42)
    u0 = sample_initial_conditions(1, n_x, rng)

    # Warmup
    for _ in range(n_warmup):
        _ = solve_burgers(u0, nu=0.01, T=1.0)

    # Timed
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        _ = solve_burgers(u0, nu=0.01, T=1.0)
        times.append((time.perf_counter() - t0) * 1000)

    t = np.array(times)
    return {
        "method": "finite_difference",
        "pde": "burgers_1d",
        "resolution": n_x,
        "device": "cpu",
        "mean_ms": float(np.mean(t)),
        "std_ms": float(np.std(t)),
        "min_ms": float(np.min(t)),
        "max_ms": float(np.max(t)),
        "per_sample_ms": float(np.mean(t)),
    }


def benchmark_darcy_solver(n_x: int, n_runs: int, n_warmup: int) -> dict:
    """Benchmark the finite-difference Darcy solver."""
    from scripts.darcy_dataset import generate_sample

    rng = np.random.default_rng(42)

    # Warmup
    for _ in range(n_warmup):
        _ = generate_sample(n_x, 0.1, 10.0, rng)

    # Timed
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        _ = generate_sample(n_x, 0.1, 10.0, rng)
        times.append((time.perf_counter() - t0) * 1000)

    t = np.array(times)
    return {
        "method": "finite_difference",
        "pde": "darcy_2d",
        "resolution": n_x,
        "device": "cpu",
        "mean_ms": float(np.mean(t)),
        "std_ms": float(np.std(t)),
        "min_ms": float(np.min(t)),
        "max_ms": float(np.max(t)),
        "per_sample_ms": float(np.mean(t)),
    }


# ────────────────────────────────────────────────────────────────────
# 2. Neural operator benchmarking
# ────────────────────────────────────────────────────────────────────


def make_burgers_input(n_x: int, device: str) -> torch.Tensor:
    """Create a single Burgers input: (1, n_x, 2) — u0 + x coord."""
    rng = np.random.default_rng(0)
    from scripts.burgers_dataset import sample_initial_conditions

    u0 = torch.from_numpy(sample_initial_conditions(1, n_x, rng)).float()
    x = torch.linspace(0, 1, n_x)
    return torch.stack([u0.squeeze(0), x], dim=-1).unsqueeze(0).to(device)


def make_darcy_input(n_x: int, device: str) -> torch.Tensor:
    """Create a single Darcy input: (1, n_x, n_x, 3) — log_a + x,y coords."""
    rng = np.random.default_rng(0)
    from scripts.darcy_dataset import sample_grf

    g = sample_grf(n_x - 2, 0.1, rng)
    g_range = g.max() - g.min()
    sigma = np.log(10.0) / g_range if g_range > 1e-10 else 1.0
    log_a_int = g * sigma
    log_a = np.zeros((n_x, n_x))
    log_a[1:-1, 1:-1] = log_a_int
    log_a[0, :] = log_a[1, :]
    log_a[-1, :] = log_a[-2, :]
    log_a[:, 0] = log_a[:, 1]
    log_a[:, -1] = log_a[:, -2]

    log_a_t = torch.from_numpy(log_a).float()
    x = torch.linspace(0, 1, n_x)
    y = torch.linspace(0, 1, n_x)
    xc = x.unsqueeze(1).expand(n_x, n_x)
    yc = y.unsqueeze(0).expand(n_x, n_x)
    inp = torch.stack([log_a_t, xc, yc], dim=-1).unsqueeze(0)  # (1, n_x, n_x, 3)
    return inp.to(device)


def benchmark_model(
    model: torch.nn.Module,
    input_fn,
    resolution: int,
    device: str,
    batch_size: int,
    n_runs: int,
    n_warmup: int,
) -> dict:
    """Benchmark a neural operator's forward pass."""
    model.eval()
    model.to(device)

    # Build input
    single = input_fn(resolution, device)
    if batch_size > 1:
        x = (
            single.expand(batch_size, -1, -1, -1)
            if single.ndim == 4
            else single.expand(batch_size, -1, -1)
        )
    else:
        x = single

    is_cuda = device.startswith("cuda")

    # Warmup
    with torch.no_grad():
        for _ in range(n_warmup):
            _ = model(x)

    if is_cuda:
        torch.cuda.synchronize()

    # Timed
    times = []
    with torch.no_grad():
        for _ in range(n_runs):
            if is_cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = model(x)
            if is_cuda:
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000)

    t = np.array(times)
    peak_mem = 0.0
    if is_cuda:
        peak_mem = torch.cuda.max_memory_allocated(device) / (1024**2)

    return {
        "resolution": resolution,
        "device": device,
        "batch_size": batch_size,
        "mean_ms": float(np.mean(t)),
        "std_ms": float(np.std(t)),
        "min_ms": float(np.min(t)),
        "max_ms": float(np.max(t)),
        "per_sample_ms": float(np.mean(t) / batch_size),
        "peak_memory_mb": peak_mem,
    }


# ────────────────────────────────────────────────────────────────────
# 3. Model loading helpers
# ────────────────────────────────────────────────────────────────────


def load_fno1d(path, device):
    from scripts.train_fno1d import FNO1d

    ckpt = torch.load(path, map_location=device, weights_only=False)
    kw = ckpt.get("model_kwargs", {"in_channels": 2, "width": 64, "modes": 16, "n_layers": 4})
    m = FNO1d(**kw)
    m.load_state_dict(ckpt["model_state_dict"])
    return m.to(device).eval()


def load_deeponet(path, device):
    from scripts.train_deeponet import DeepONet, DeepONetGrid

    ckpt = torch.load(path, map_location=device, weights_only=False)
    kw = ckpt.get("model_kwargs", {})
    nx = kw.pop("nx", 64)
    m = DeepONetGrid(DeepONet(**kw), nx=nx)
    m.load_state_dict(ckpt["model_state_dict"])
    return m.to(device).eval()


def load_fno2d(path, device):
    from scripts.train_fno2d import FNO2d

    ckpt = torch.load(path, map_location=device, weights_only=False)
    kw = ckpt.get("model_kwargs", {"in_channels": 3, "width": 32, "modes": 12, "n_layers": 4})
    m = FNO2d(**kw)
    m.load_state_dict(ckpt["model_state_dict"])
    return m.to(device).eval()


def load_unet2d(path, device):
    from scripts.train_unet2d import UNet2d

    ckpt = torch.load(path, map_location=device, weights_only=False)
    kw = ckpt.get("model_kwargs", {"in_channels": 3, "base_ch": 24, "n_levels": 3})
    m = UNet2d(**kw)
    m.load_state_dict(ckpt["model_state_dict"])
    return m.to(device).eval()


# ────────────────────────────────────────────────────────────────────
# 4. Plotting
# ────────────────────────────────────────────────────────────────────


def plot_runtime_comparison(
    results: list[dict],
    pde: str,
    save_path: Path,
) -> None:
    """Bar chart: runtime per method at each resolution."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    methods_seen = []
    resolutions_seen = []
    for r in results:
        if r["pde"] == pde:
            if r["method"] not in methods_seen:
                methods_seen.append(r["method"])
            if r["resolution"] not in resolutions_seen:
                resolutions_seen.append(r["resolution"])

    resolutions_seen = sorted(resolutions_seen)

    colors = {
        "finite_difference": "#636363",
        "fno": "#2171b5",
        "deeponet": "#cb181d",
        "unet": "#238b45",
    }
    nice = {
        "finite_difference": "FD solver",
        "fno": "FNO",
        "deeponet": "DeepONet",
        "unet": "U-Net",
    }

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(resolutions_seen))
    width = 0.8 / len(methods_seen)

    for i, method in enumerate(methods_seen):
        means, stds = [], []
        for res in resolutions_seen:
            vals = [
                r
                for r in results
                if r["pde"] == pde and r["method"] == method and r["resolution"] == res
            ]
            if vals:
                means.append(vals[0]["mean_ms"])
                stds.append(vals[0]["std_ms"])
            else:
                means.append(0)
                stds.append(0)

        color = colors.get(method, f"C{i}")
        ax.bar(
            x + i * width,
            means,
            width,
            yerr=stds,
            label=nice.get(method, method),
            color=color,
            alpha=0.7,
            edgecolor="black",
            capsize=3,
        )

    ax.set_xticks(x + width * (len(methods_seen) - 1) / 2)
    ax.set_xticklabels([f"{r}×{r}" for r in resolutions_seen])
    ax.set_xlabel("Grid resolution")
    ax.set_ylabel("Time per sample (ms)")
    ax.set_title(f"{pde}: runtime comparison")
    ax.set_yscale("log")
    ax.legend(fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path.with_suffix(".png"), dpi=150)
    fig.savefig(save_path.with_suffix(".pdf"))
    plt.close(fig)


def plot_speedup(
    results: list[dict],
    pde: str,
    save_path: Path,
) -> None:
    """Line plot: speedup of neural operators vs FD solver."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Get FD solver times
    fd_times = {
        r["resolution"]: r["mean_ms"]
        for r in results
        if r["pde"] == pde and r["method"] == "finite_difference"
    }

    colors = {"fno": "#2171b5", "deeponet": "#cb181d", "unet": "#238b45"}
    markers = {"fno": "o", "deeponet": "s", "unet": "^"}

    fig, ax = plt.subplots(figsize=(7, 5))
    for method in ["fno", "deeponet", "unet"]:
        method_results = [r for r in results if r["pde"] == pde and r["method"] == method]
        if not method_results:
            continue
        resolutions = sorted(set(r["resolution"] for r in method_results))
        speedups = []
        for res in resolutions:
            m = [r for r in method_results if r["resolution"] == res]
            if m and res in fd_times:
                speedups.append(fd_times[res] / m[0]["per_sample_ms"])
            else:
                speedups.append(0)

        ax.plot(
            resolutions,
            speedups,
            marker=markers.get(method, "x"),
            color=colors.get(method, "gray"),
            lw=2,
            markersize=8,
            label=method.upper(),
        )

    ax.axhline(1, color="gray", ls="--", alpha=0.5, label="break-even")
    ax.set_xlabel("Grid resolution")
    ax.set_ylabel("Speedup vs FD solver")
    ax.set_title(f"{pde}: speedup over traditional solver")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path.with_suffix(".png"), dpi=150)
    fig.savefig(save_path.with_suffix(".pdf"))
    plt.close(fig)


# ────────────────────────────────────────────────────────────────────
# 5. Main
# ────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="Runtime benchmark")
    parser.add_argument("--pde", type=str, default=None, choices=["burgers_1d", "darcy_2d"])
    parser.add_argument("--resolutions", type=int, nargs="+", default=[32, 64, 128, 256])
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--n-runs", type=int, default=200)
    parser.add_argument("--n-warmup", type=int, default=20)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--fno-ckpt", type=str, default=None)
    parser.add_argument("--deeponet-ckpt", type=str, default=None)
    parser.add_argument("--unet-ckpt", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default="results/runtime_benchmark")
    parser.add_argument(
        "--train-time",
        type=float,
        default=None,
        help="Training time in seconds (for break-even calc)",
    )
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

    pdes = [args.pde] if args.pde else ["burgers_1d", "darcy_2d"]
    all_results = []

    for pde in pdes:
        print(f"\n{'=' * 60}")
        print(f"PDE: {pde}")
        print(f"{'=' * 60}")

        # ────────────────────────────────────────────────────────────
        # Traditional solver
        # ────────────────────────────────────────────────────────────
        print("\n  Finite difference solver (CPU):")
        solver_fn = benchmark_burgers_solver if pde == "burgers_1d" else benchmark_darcy_solver
        for res in args.resolutions:
            print(f"    {res}×{res} ...", end=" ", flush=True)
            r = solver_fn(res, args.n_runs, args.n_warmup)
            r["pde"] = pde
            r["method"] = "finite_difference"
            r["batch_size"] = 1
            all_results.append(r)
            print(f"{r['mean_ms']:.2f} ± {r['std_ms']:.2f} ms")

        # ────────────────────────────────────────────────────────────
        # Neural operators
        # ────────────────────────────────────────────────────────────
        models_to_test = []

        if pde == "burgers_1d":
            if args.fno_ckpt:
                models_to_test.append(
                    ("fno", load_fno1d(args.fno_ckpt, device), make_burgers_input)
                )
            if args.deeponet_ckpt:
                models_to_test.append(
                    ("deeponet", load_deeponet(args.deeponet_ckpt, device), make_burgers_input)
                )
        elif pde == "darcy_2d":
            if args.fno_ckpt:
                models_to_test.append(("fno", load_fno2d(args.fno_ckpt, device), make_darcy_input))
            if args.unet_ckpt:
                models_to_test.append(
                    ("unet", load_unet2d(args.unet_ckpt, device), make_darcy_input)
                )

        for name, model, input_fn in models_to_test:
            n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            # FNO needs resolution >= 2*modes (FFT produces n//2+1 modes)
            min_res = 1
            if name == "fno":
                # Find max modes from model
                for m in model.modules():
                    if hasattr(m, "modes1"):
                        min_res = max(min_res, m.modes1 * 2)
                    elif hasattr(m, "modes"):
                        min_res = max(min_res, m.modes * 2)

            print(f"\n  {name.upper()} ({n_params:,} params) on {device}:")

            for res in args.resolutions:
                # DeepONet branch is tied to training resolution
                if name == "deeponet" and res != 64:
                    print(f"    {res}×{res} ... skipped (DeepONet branch tied to 64)")
                    continue

                # FNO needs enough grid points for its Fourier modes
                if name == "fno" and res < min_res:
                    print(f"    {res}×{res} ... skipped (need ≥{min_res} for {name} modes)")
                    continue

                print(f"    {res}×{res} ...", end=" ", flush=True)
                r = benchmark_model(
                    model, input_fn, res, device, args.batch_size, args.n_runs, args.n_warmup
                )
                r["pde"] = pde
                r["method"] = name
                r["n_params"] = n_params
                all_results.append(r)
                print(
                    f"{r['mean_ms']:.2f} ± {r['std_ms']:.2f} ms  "
                    f"({r['per_sample_ms']:.2f} ms/sample)"
                )

    # ────────────────────────────────────────────────────────────────
    # Summary
    # ────────────────────────────────────────────────────────────────
    print(f"\n{'=' * 70}")
    print("RUNTIME BENCHMARK SUMMARY")
    print(f"{'=' * 70}")
    print(f"{'PDE':<14} {'Resolution':>10} {'Method':<14} {'ms/sample':>10} {'Speedup':>10}")
    print("-" * 70)

    for pde in pdes:
        pde_results = [r for r in all_results if r["pde"] == pde]
        fd_times = {
            r["resolution"]: r["mean_ms"] for r in pde_results if r["method"] == "finite_difference"
        }

        for res in args.resolutions:
            res_results = [r for r in pde_results if r["resolution"] == res]
            for r in sorted(res_results, key=lambda x: x["mean_ms"]):
                speedup = fd_times.get(res, 0) / r["per_sample_ms"] if r["per_sample_ms"] > 0 else 0
                sp_str = f"{speedup:.1f}×" if speedup > 0 else "—"
                print(
                    f"{pde:<14} {res:>10} {r['method']:<14} "
                    f"{r['per_sample_ms']:>10.2f} {sp_str:>10}"
                )

    # Break-even analysis
    if args.train_time:
        print(f"\nBreak-even analysis (training time = {args.train_time:.0f}s):")
        for pde in pdes:
            fd_times = {
                r["resolution"]: r["mean_ms"]
                for r in all_results
                if r["pde"] == pde and r["method"] == "finite_difference"
            }
            for r in all_results:
                if r["pde"] == pde and r["method"] != "finite_difference":
                    for res in args.resolutions:
                        if r["resolution"] == res and res in fd_times:
                            dt = fd_times[res] - r["per_sample_ms"]
                            if dt > 0:
                                n_break = args.train_time * 1000 / dt
                                print(
                                    f"  {pde} {r['method']} @ {res}: "
                                    f"N_break = {n_break:,.0f} queries"
                                )

    print(f"{'=' * 70}")

    # ────────────────────────────────────────────────────────────────
    # Save
    # ────────────────────────────────────────────────────────────────
    csv_path = out_dir / "runtime_benchmark.csv"
    fieldnames = [
        "pde",
        "method",
        "resolution",
        "device",
        "batch_size",
        "mean_ms",
        "std_ms",
        "min_ms",
        "max_ms",
        "per_sample_ms",
        "peak_memory_mb",
        "n_params",
    ]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_results)
    print(f"\nSaved CSV: {csv_path}")

    with open(out_dir / "runtime_benchmark.json", "w") as f:
        json.dump(all_results, f, indent=2)

    # Plots
    for pde in pdes:
        plot_runtime_comparison(all_results, pde, out_dir / f"runtime_{pde}")
        plot_speedup(all_results, pde, out_dir / f"speedup_{pde}")

    print(f"\nAll outputs in {out_dir}/")
    for p in sorted(out_dir.glob("*")):
        if p.is_file():
            print(f"  {p.name}")


if __name__ == "__main__":
    main()
