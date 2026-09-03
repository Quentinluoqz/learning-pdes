#!/usr/bin/env python3
"""Generate a supervised dataset for 1D viscous Burgers' equation.

PDE:  u_t + u u_x = nu u_xx,   x in [0, 1),  periodic BCs

Method: pseudo-spectral space (FFT) + RK4 time stepping with 2/3-rule
        dealiasing and adaptive CFL-based sub-stepping.

Dependencies: numpy, scipy, h5py, matplotlib

Usage:
    python scripts/burgers_dataset.py
    python scripts/burgers_dataset.py --N 2000 --nx 128 --nu 0.01 --T 1.0
"""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np

# ────────────────────────────────────────────────────────────────────
# 1. Initial-condition sampling
# ────────────────────────────────────────────────────────────────────


def sample_initial_conditions(
    n_samples: int,
    n_x: int,
    rng: np.random.Generator,
    n_modes: int = 24,
) -> np.ndarray:
    """Random smooth ICs via Fourier sine/cosine series on [0, 1).

    u0(x) = sum_{k=1}^{K} [ a_k sin(2*pi*k*x) + b_k cos(2*pi*k*x) ]

    Coefficients are drawn from N(0, 1/k^p) with p=1.5, giving a smooth
    decay in spectral energy.  Each sample is normalised to [-1, 1].

    Args:
        n_samples: number of ICs to generate.
        n_x: spatial grid points.
        rng: NumPy Generator for reproducibility.
        n_modes: number of Fourier modes K.

    Returns:
        u0: shape (n_samples, n_x), values on uniform grid [0, 1).
    """
    x = np.linspace(0, 1, n_x, endpoint=False)
    k = np.arange(1, n_modes + 1)  # mode indices 1..K
    decay = k.astype(np.float64) ** (-1.5)

    u0 = np.zeros((n_samples, n_x))
    for i in range(n_samples):
        a_k = rng.standard_normal(n_modes) * decay
        b_k = rng.standard_normal(n_modes) * decay
        for j in range(n_modes):
            u0[i] += a_k[j] * np.sin(2 * np.pi * k[j] * x)
            u0[i] += b_k[j] * np.cos(2 * np.pi * k[j] * x)
        # normalise to [-1, 1]
        amax = np.max(np.abs(u0[i]))
        if amax > 0:
            u0[i] /= amax

    return u0


# ────────────────────────────────────────────────────────────────────
# 2. Pseudo-spectral Burgers solver
# ────────────────────────────────────────────────────────────────────


def solve_burgers(
    u0: np.ndarray,
    nu: float,
    T: float,
    cfl: float = 0.5,
    dt_max: float = 0.005,
) -> np.ndarray:
    """Solve 1D viscous Burgers on [0,1) with periodic BCs.

    Discretisation
    ~~~~~~~~~~~~~~
    • Space: FFT pseudo-spectral with 2/3-rule dealiasing.
    • Non-linear term: skew-symmetric  -0.5 d/dx(u^2).
    • Diffusion: -nu k^2 in Fourier space (exact).
    • Time: classical RK4, adaptive dt from CFL condition.

    Stability
    ~~~~~~~~~
    Convective:  dt <= dx / max|u|
    Viscous:     dt <= dx^2 / (2 nu)
    We use  dt = cfl * min(convective, viscous),  capped at dt_max.

    Args:
        u0: initial conditions, shape (N, n_x).
        nu: viscosity.
        T:  final time.
        cfl: safety factor (default 0.5).
        dt_max: upper bound on dt.

    Returns:
        uT: solution at time T, shape (N, n_x).
    """
    N, n_x = u0.shape
    dx = 1.0 / n_x
    k = np.fft.fftfreq(n_x, d=dx) * 2 * np.pi
    k_max = n_x // 3

    # 2/3-rule dealiasing mask
    dealias = np.ones(n_x)
    dealias[k_max + 1 : n_x - k_max + 1] = 0.0

    diff = -nu * k**2  # diffusion operator in Fourier space

    def rhs(uh: np.ndarray) -> np.ndarray:
        """RHS in Fourier space:  -0.5 d/dx(u^2) + nu u_xx."""
        u = np.real(np.fft.ifft(uh))
        nl = -0.5 * (1j * k) * np.fft.fft(u**2) * dealias
        return nl + diff * uh

    uT = np.empty_like(u0)
    for i in range(N):
        uh = np.fft.fft(u0[i])
        t = 0.0
        while t < T - 1e-14:
            u_phys = np.real(np.fft.ifft(uh))
            u_max = max(np.max(np.abs(u_phys)), 1e-12)
            dt = min(cfl * min(dx / u_max, dx**2 / (2.0 * nu)), dt_max)
            if t + dt > T:
                dt = T - t

            k1 = rhs(uh)
            k2 = rhs(uh + 0.5 * dt * k1)
            k3 = rhs(uh + 0.5 * dt * k2)
            k4 = rhs(uh + dt * k3)
            uh = uh + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            t += dt

        uT[i] = np.real(np.fft.ifft(uh))

    return uT


# ────────────────────────────────────────────────────────────────────
# 3. Sanity checks
# ────────────────────────────────────────────────────────────────────


def sanity_checks(
    u0: np.ndarray,
    uT: np.ndarray,
    nu: float,
    T: float,
) -> None:
    """Run diagnostic checks; raise AssertionError on failure."""
    # shape
    assert u0.shape == uT.shape, f"Shape mismatch: {u0.shape} vs {uT.shape}"

    # NaN / Inf
    assert not np.any(np.isnan(u0)), "NaN in initial conditions"
    assert not np.any(np.isnan(uT)), "NaN in solution"
    assert not np.any(np.isinf(u0)), "Inf in initial conditions"
    assert not np.any(np.isinf(uT)), "Inf in solution"

    # exploding values (Burgers with nu>0 should stay bounded)
    u_max = np.max(np.abs(uT))
    assert u_max < 100.0, f"Solution exploded: max|u| = {u_max:.2f}"

    # energy should not increase (viscous dissipation)
    e0 = np.mean(u0**2, axis=1)
    eT = np.mean(uT**2, axis=1)
    n_violations = np.sum(eT > e0 + 1e-10)
    assert n_violations == 0, (
        f"{n_violations}/{len(u0)} samples gained energy — possible solver instability"
    )

    # shape consistency
    n_x = u0.shape[1]
    assert u0.ndim == 2 and u0.shape[1] == n_x
    assert uT.ndim == 2 and uT.shape[1] == n_x

    print(f"  Sanity checks passed  (max|u|={u_max:.4f}, all energy-decreasing, no NaN/Inf)")


# ────────────────────────────────────────────────────────────────────
# 4. HDF5 I/O
# ────────────────────────────────────────────────────────────────────


def save_hdf5(
    path: str | Path,
    u0: np.ndarray,
    uT: np.ndarray,
    nu: float,
    T: float,
) -> None:
    """Save dataset to HDF5 with standard keys."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    n_x = u0.shape[1]
    x = np.linspace(0, 1, n_x, endpoint=False)

    with h5py.File(path, "w") as f:
        f.create_dataset("input", data=u0, dtype="float64", compression="gzip", compression_opts=4)
        f.create_dataset("target", data=uT, dtype="float64", compression="gzip", compression_opts=4)
        f.create_dataset("x", data=x, dtype="float64")
        f.attrs["nu"] = nu
        f.attrs["T"] = T
        f.attrs["n_samples"] = u0.shape[0]
        f.attrs["n_x"] = n_x

    size_mb = path.stat().st_size / 1e6
    print(f"  Saved {path}  ({size_mb:.2f} MB)")


def load_hdf5(path: str | Path) -> dict:
    """Load dataset from HDF5, returning a dict."""
    with h5py.File(path, "r") as f:
        return {
            "input": f["input"][:],
            "target": f["target"][:],
            "x": f["x"][:],
            "nu": float(f.attrs["nu"]),
            "T": float(f.attrs["T"]),
        }


# ────────────────────────────────────────────────────────────────────
# 5. Plotting
# ────────────────────────────────────────────────────────────────────


def plot_samples(
    u0: np.ndarray,
    uT: np.ndarray,
    x: np.ndarray,
    nu: float,
    T: float,
    n_show: int = 6,
    save_path: str | Path | None = None,
) -> None:
    """Plot u0 and uT for a random subset of samples."""
    n_show = min(n_show, u0.shape[0])
    idx = np.random.default_rng(0).choice(u0.shape[0], n_show, replace=False)

    cols = 3
    rows = (n_show + cols - 1) // cols
    fig, axes = plt.subplots(
        rows, cols, figsize=(4 * cols, 3 * rows), squeeze=False, constrained_layout=True
    )

    for ax, i in zip(axes.flat, idx):
        ax.plot(x, u0[i], "b-", alpha=0.6, lw=1, label="$u_0$")
        ax.plot(x, uT[i], "r-", lw=2, label="$u(T)$")
        ax.set_xlabel("$x$")
        ax.set_title(f"sample {i}")
        ax.legend(fontsize=8)

    for ax in axes.flat[n_show:]:
        ax.set_visible(False)

    fig.suptitle(rf"Burgers 1D  ($\nu={nu}$, $T={T}$, $N_x={u0.shape[1]}$)")

    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"  Saved plot to {save_path}")
    else:
        plt.show()
    plt.close(fig)


# ────────────────────────────────────────────────────────────────────
# 6. Main
# ────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate 1D Burgers dataset (pseudo-spectral + RK4)"
    )
    parser.add_argument("--N", type=int, default=1000, help="number of samples")
    parser.add_argument("--nx", type=int, default=64, help="spatial grid points")
    parser.add_argument("--nu", type=float, default=0.01, help="viscosity")
    parser.add_argument("--T", type=float, default=1.0, help="final time")
    parser.add_argument("--modes", type=int, default=24, help="Fourier modes for ICs")
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    parser.add_argument(
        "--out", type=str, default="data/burgers_1d/burgers.h5", help="output HDF5 path"
    )
    parser.add_argument(
        "--plot",
        type=str,
        default="results/burgers_samples.png",
        help="plot output path (empty to skip)",
    )
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)

    print(
        f"Generating {args.N} samples  (nx={args.nx}, nu={args.nu}, T={args.T}, modes={args.modes})"
    )

    # --- generate ICs ---
    print("[1/4] Sampling initial conditions...")
    u0 = sample_initial_conditions(args.N, args.nx, rng, n_modes=args.modes)

    # --- solve ---
    print("[2/4] Solving Burgers equation...")
    uT = solve_burgers(u0, nu=args.nu, T=args.T)

    # --- checks ---
    print("[3/4] Running sanity checks...")
    sanity_checks(u0, uT, nu=args.nu, T=args.T)

    # --- save ---
    print("[4/4] Saving HDF5 and plot...")
    save_hdf5(args.out, u0, uT, args.nu, args.T)

    if args.plot:
        data = load_hdf5(args.out)
        plot_samples(
            data["input"], data["target"], data["x"], data["nu"], data["T"], save_path=args.plot
        )

    print("Done.")


if __name__ == "__main__":
    main()
