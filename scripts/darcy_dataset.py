#!/usr/bin/env python3
"""Generate a supervised dataset for 2D steady-state Darcy flow.

PDE:  -div(a(x,y) grad u) = f(x,y),   (x,y) in [0,1]^2,  u=0 on boundary
Input:  log(a(x,y))  — log-permeability field
Output: u(x,y)       — pressure solution

Method: finite differences (5-point stencil, harmonic-mean coefficient
        interpolation) + scipy.sparse direct solve.

Dependencies: numpy, scipy, h5py, matplotlib

Usage:
    python scripts/darcy_dataset.py
    python scripts/darcy_dataset.py --N 1000 --nx 64 --corr 0.1 --contrast 10
"""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve

# ────────────────────────────────────────────────────────────────────
# 1. Gaussian random field (circulant embedding)
# ────────────────────────────────────────────────────────────────────


def sample_grf(n: int, ell: float, rng: np.random.Generator) -> np.ndarray:
    """Sample a 2-D stationary Gaussian random field on [0,1]^2.

    Uses circulant embedding of the separable squared-exponential kernel
    C(r) = exp(-r^2 / (2 ell^2)).

    Args:
        n: Interior grid size (field is n x n).
        ell: Correlation length.
        rng: NumPy Generator.

    Returns:
        g: (n, n) array, standardised to zero mean and unit variance.
    """
    m = 2 * n  # embedding size (suppresses wrap-around artifacts)
    x = np.arange(m) / n
    c1d = np.exp(-0.5 * (x / ell) ** 2)  # 1-D SE covariance
    C = np.outer(c1d, c1d)  # 2-D separable

    # Eigenvalues via FFT of first row
    eigvals = np.maximum(np.real(np.fft.fft(C[0, :])), 0.0)

    # Sample in Fourier domain
    white = rng.standard_normal((m, m)) + 1j * rng.standard_normal((m, m))
    field = np.real(np.fft.ifft2(np.sqrt(eigvals)[None, :] * white))

    # Crop and standardise
    g = field[:n, :n]
    g = (g - g.mean()) / (g.std() + 1e-12)
    return g


# ────────────────────────────────────────────────────────────────────
# 2. Finite difference Darcy solver
# ────────────────────────────────────────────────────────────────────


def assemble_matrix(a: np.ndarray, h: float):
    """Assemble stiffness matrix for -div(a grad u) on interior grid.

    5-point stencil with harmonic-mean interpolation at cell faces.

    Args:
        a: (n_full, n_full) coefficient field including boundary.
        h: Grid spacing.

    Returns:
        A: csr sparse matrix (n_int^2 x n_int^2).
        n_int: Interior grid size.
    """
    n_full = a.shape[0]
    n_int = n_full - 2
    N = n_int * n_int

    A = lil_matrix((N, N))

    def idx(i, j):
        return (i - 1) * n_int + (j - 1)

    for i in range(1, n_int + 1):
        for j in range(1, n_int + 1):
            k = idx(i, j)
            a_e = 2.0 / (1.0 / a[i, j + 1] + 1.0 / a[i, j])
            a_w = 2.0 / (1.0 / a[i, j - 1] + 1.0 / a[i, j])
            a_n = 2.0 / (1.0 / a[i + 1, j] + 1.0 / a[i, j])
            a_s = 2.0 / (1.0 / a[i - 1, j] + 1.0 / a[i, j])

            h2 = h * h
            A[k, k] = (a_e + a_w + a_n + a_s) / h2
            if j < n_int:
                A[k, idx(i, j + 1)] = -a_e / h2
            if j > 1:
                A[k, idx(i, j - 1)] = -a_w / h2
            if i < n_int:
                A[k, idx(i + 1, j)] = -a_n / h2
            if i > 1:
                A[k, idx(i - 1, j)] = -a_s / h2

    return A.tocsr(), n_int


def solve_darcy(a: np.ndarray, f_val: float = 1.0) -> np.ndarray:
    """Solve -div(a grad u) = f with zero Dirichlet BCs.

    Args:
        a: (n_full, n_full) coefficient field.
        f_val: Constant forcing.

    Returns:
        u: (n_full, n_full) solution (boundary = 0).
    """
    n_full = a.shape[0]
    h = 1.0 / (n_full - 1)
    A, n_int = assemble_matrix(a, h)
    rhs = np.full(n_int * n_int, f_val)
    u_int = spsolve(A, rhs)

    u = np.zeros((n_full, n_full))
    u[1:-1, 1:-1] = u_int.reshape(n_int, n_int)
    return u


# ────────────────────────────────────────────────────────────────────
# 3. Sample generation
# ────────────────────────────────────────────────────────────────────


def generate_sample(
    n_full: int,
    ell: float,
    contrast: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate one (log_a, u) pair.

    Args:
        n_full: Grid size including boundary.
        ell: GRF correlation length.
        contrast: Permeability contrast.
        rng: NumPy Generator.

    Returns:
        log_a: (n_full, n_full) log-permeability.
        u:     (n_full, n_full) pressure solution.
    """
    n_int = n_full - 2
    g = sample_grf(n_int, ell, rng)

    # Scale to desired contrast:  max(a)/min(a) = contrast
    g_range = g.max() - g.min()
    sigma = np.log(contrast) / g_range if g_range > 1e-10 else 0.0
    log_a_int = g * sigma

    # Pad boundary (copy nearest interior)
    log_a = np.zeros((n_full, n_full))
    log_a[1:-1, 1:-1] = log_a_int
    log_a[0, :] = log_a[1, :]
    log_a[-1, :] = log_a[-2, :]
    log_a[:, 0] = log_a[:, 1]
    log_a[:, -1] = log_a[:, -2]

    a = np.exp(log_a)
    u = solve_darcy(a)
    return log_a, u


# ────────────────────────────────────────────────────────────────────
# 4. Sanity checks
# ────────────────────────────────────────────────────────────────────


def sanity_checks(
    log_a_all: np.ndarray,
    u_all: np.ndarray,
) -> None:
    """Run batch diagnostics; raise on failure."""
    N = log_a_all.shape[0]

    # NaN / Inf
    assert not np.any(np.isnan(log_a_all)), "NaN in coefficient fields"
    assert not np.any(np.isnan(u_all)), "NaN in solutions"
    assert not np.any(np.isinf(log_a_all)), "Inf in coefficient fields"
    assert not np.any(np.isinf(u_all)), "Inf in solutions"

    # Positivity of a
    assert np.all(log_a_all < 50), "log_a suspiciously large"

    # Solutions should be non-negative (f=1 > 0, zero BCs)
    assert np.all(u_all >= -1e-8), "Negative solution values"

    # Boundary should be zero
    for i in range(min(N, 5)):
        u = u_all[i]
        assert np.allclose(u[0, :], 0), "Top BC violated"
        assert np.allclose(u[-1, :], 0), "Bottom BC violated"
        assert np.allclose(u[:, 0], 0), "Left BC violated"
        assert np.allclose(u[:, -1], 0), "Right BC violated"

    # Residual check on a few samples
    for i in range(min(N, 3)):
        a = np.exp(log_a_all[i])
        u = u_all[i]
        n_full = u.shape[0]
        h = 1.0 / (n_full - 1)
        n_int = n_full - 2

        # Compute residual on interior
        res = np.zeros((n_int, n_int))
        for ii in range(1, n_int + 1):
            for jj in range(1, n_int + 1):
                a_e = 2.0 / (1.0 / a[ii, jj + 1] + 1.0 / a[ii, jj])
                a_w = 2.0 / (1.0 / a[ii, jj - 1] + 1.0 / a[ii, jj])
                a_n = 2.0 / (1.0 / a[ii + 1, jj] + 1.0 / a[ii, jj])
                a_s = 2.0 / (1.0 / a[ii - 1, jj] + 1.0 / a[ii, jj])
                flux = (
                    a_e * (u[ii, jj + 1] - u[ii, jj])
                    - a_w * (u[ii, jj] - u[ii, jj - 1])
                    + a_n * (u[ii + 1, jj] - u[ii, jj])
                    - a_s * (u[ii, jj] - u[ii - 1, jj])
                ) / (h * h)
                res[ii - 1, jj - 1] = -flux - 1.0

        rms = np.sqrt(np.mean(res**2))
        assert rms < 1e-4, f"Sample {i}: residual RMS = {rms:.2e} (too large)"

    print("  Sanity checks passed (no NaN/Inf, BCs ok, positivity, residual < 1e-4)")


# ────────────────────────────────────────────────────────────────────
# 5. HDF5 I/O
# ────────────────────────────────────────────────────────────────────


def save_hdf5(path: str | Path, log_a: np.ndarray, u: np.ndarray) -> None:
    """Save dataset to HDF5.

    Keys:
        input:  (N, nx, ny)  — log-permeability fields
        target: (N, nx, ny)  — pressure solutions
        x:      (nx,)        — x coordinates
        y:      (ny,)        — y coordinates
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    nx, ny = log_a.shape[1], log_a.shape[2]
    x = np.linspace(0, 1, nx)
    y = np.linspace(0, 1, ny)

    with h5py.File(path, "w") as f:
        f.create_dataset(
            "input", data=log_a, dtype="float64", compression="gzip", compression_opts=4
        )
        f.create_dataset("target", data=u, dtype="float64", compression="gzip", compression_opts=4)
        f.create_dataset("x", data=x, dtype="float64")
        f.create_dataset("y", data=y, dtype="float64")
        f.attrs["n_samples"] = log_a.shape[0]
        f.attrs["nx"] = nx
        f.attrs["ny"] = ny

    size_mb = path.stat().st_size / 1e6
    print(f"  Saved {path}  ({size_mb:.2f} MB)")


# ────────────────────────────────────────────────────────────────────
# 6. Plotting
# ────────────────────────────────────────────────────────────────────


def plot_samples(
    log_a: np.ndarray,
    u: np.ndarray,
    n_show: int = 4,
    save_path: str | Path | None = None,
) -> None:
    """Plot a(x,y) and u(x,y) for random samples.

    Layout: n_show rows × 3 cols [a(x,y) | u(x,y) | residual]
    """
    N = log_a.shape[0]
    n_show = min(n_show, N)
    idx = np.random.default_rng(0).choice(N, n_show, replace=False)

    nx = log_a.shape[1]
    x = np.linspace(0, 1, nx)
    y = np.linspace(0, 1, nx)
    X, Y = np.meshgrid(x, y, indexing="ij")

    fig, axes = plt.subplots(n_show, 3, figsize=(14, 3.5 * n_show), constrained_layout=True)
    if n_show == 1:
        axes = axes[np.newaxis, :]

    for row, i in enumerate(idx):
        a = np.exp(log_a[i])
        ui = u[i]

        # a(x,y)
        im0 = axes[row, 0].pcolormesh(X, Y, a, shading="auto", cmap="viridis")
        axes[row, 0].set_title(f"$a(x,y)$  sample {i}")
        plt.colorbar(im0, ax=axes[row, 0], fraction=0.046)

        # u(x,y)
        im1 = axes[row, 1].pcolormesh(X, Y, ui, shading="auto", cmap="inferno")
        axes[row, 1].set_title(f"$u(x,y)$  sample {i}")
        plt.colorbar(im1, ax=axes[row, 1], fraction=0.046)

        # residual: recompute -div(a grad u) - f
        n_full = a.shape[0]
        h = 1.0 / (n_full - 1)
        n_int = n_full - 2
        res = np.zeros((n_int, n_int))
        for ii in range(1, n_int + 1):
            for jj in range(1, n_int + 1):
                a_e = 2.0 / (1.0 / a[ii, jj + 1] + 1.0 / a[ii, jj])
                a_w = 2.0 / (1.0 / a[ii, jj - 1] + 1.0 / a[ii, jj])
                a_n = 2.0 / (1.0 / a[ii + 1, jj] + 1.0 / a[ii, jj])
                a_s = 2.0 / (1.0 / a[ii - 1, jj] + 1.0 / a[ii, jj])
                flux = (
                    a_e * (ui[ii, jj + 1] - ui[ii, jj])
                    - a_w * (ui[ii, jj] - ui[ii, jj - 1])
                    + a_n * (ui[ii + 1, jj] - ui[ii, jj])
                    - a_s * (ui[ii, jj] - ui[ii - 1, jj])
                ) / (h * h)
                res[ii - 1, jj - 1] = -flux - 1.0

        x_int = np.linspace(h, 1 - h, n_int)
        Xr, Yr = np.meshgrid(x_int, x_int, indexing="ij")
        im2 = axes[row, 2].pcolormesh(
            Xr, Yr, res, shading="auto", cmap="RdBu_r", vmin=-0.01, vmax=0.01
        )
        axes[row, 2].set_title(f"Residual  (RMS={np.sqrt(np.mean(res**2)):.2e})")
        plt.colorbar(im2, ax=axes[row, 2], fraction=0.046)

        for ax in axes[row]:
            ax.set_xlabel("$x$")
            ax.set_ylabel("$y$")

    fig.suptitle("Darcy 2D: coefficient, solution, and residual", fontsize=14)
    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"  Saved plot to {save_path}")
    else:
        plt.show()
    plt.close(fig)


def plot_field_stats(log_a: np.ndarray, u: np.ndarray, save_path: Path) -> None:
    """Plot histograms of coefficient and solution values."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)

    axes[0].hist(log_a.ravel(), bins=50, edgecolor="black", alpha=0.7)
    axes[0].set_xlabel("$\\log a$")
    axes[0].set_title("Log-permeability distribution")

    axes[1].hist(np.exp(log_a.ravel()), bins=50, edgecolor="black", alpha=0.7, color="green")
    axes[1].set_xlabel("$a(x,y)$")
    axes[1].set_title("Permeability distribution")

    axes[2].hist(u.ravel(), bins=50, edgecolor="black", alpha=0.7, color="orange")
    axes[2].set_xlabel("$u(x,y)$")
    axes[2].set_title("Solution distribution")

    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved {save_path}")


# ────────────────────────────────────────────────────────────────────
# 7. Main
# ────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 2D Darcy flow dataset")
    parser.add_argument("--N", type=int, default=100, help="number of samples")
    parser.add_argument("--nx", type=int, default=64, help="grid size (including boundary)")
    parser.add_argument("--corr", type=float, default=0.1, help="correlation length")
    parser.add_argument("--contrast", type=float, default=10.0, help="permeability contrast")
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    parser.add_argument(
        "--out", type=str, default="data/darcy_2d/darcy.h5", help="output HDF5 path"
    )
    parser.add_argument("--plot", type=str, default="results/darcy_samples.png", help="plot path")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)

    print(
        f"Generating {args.N} samples  (nx={args.nx}, corr={args.corr}, contrast={args.contrast})"
    )

    # --- generate ---
    print("[1/4] Sampling and solving...")
    log_a_all = np.zeros((args.N, args.nx, args.nx))
    u_all = np.zeros((args.N, args.nx, args.nx))

    for i in range(args.N):
        log_a, u = generate_sample(args.nx, args.corr, args.contrast, rng)
        log_a_all[i] = log_a
        u_all[i] = u
        if (i + 1) % 20 == 0 or i == args.N - 1:
            print(f"  {i + 1}/{args.N}")

    # --- checks ---
    print("[2/4] Sanity checks...")
    sanity_checks(log_a_all, u_all)

    # --- save ---
    print("[3/4] Saving HDF5...")
    save_hdf5(args.out, log_a_all, u_all)

    # --- plot ---
    print("[4/4] Plotting...")
    plot_samples(log_a_all, u_all, n_show=4, save_path=args.plot)

    stats_path = Path(args.plot).parent / "darcy_stats.png"
    plot_field_stats(log_a_all, u_all, stats_path)

    print("Done.")


if __name__ == "__main__":
    main()
