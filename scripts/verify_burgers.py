"""Sanity checks and plots for the 1D Burgers pseudo-spectral solver.

Run:
    python scripts/verify_burgers.py

Generates a small dataset, checks conservation / dissipation properties,
and saves diagnostic plots to results/verify_burgers/.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DataConfig
from src.data.burgers1d import (
    Burgers1DDataset,
    _sample_initial_conditions,
    _solve_burgers_pseudospectral,
)


def check_spectral_accuracy() -> None:
    """Verify the solver converges with resolution (spectral method should).

    Uses a smooth (analytic-like) initial condition so that the pseudo-spectral
    representation is exact at all resolutions, enabling a clean convergence test.
    """
    nu, T = 0.01, 1.0

    # Use a single-mode IC: u0(x) = sin(2*pi*x).  This is resolved exactly at
    # any resolution >= 4, so the only error comes from time integration.
    resolutions = [32, 64, 128, 256, 512]

    # Compute reference solution at highest resolution.
    n_ref = resolutions[-1]
    x_ref = np.linspace(0, 1, n_ref, endpoint=False)
    u0_ref = np.sin(2 * np.pi * x_ref).reshape(1, -1)
    uT_ref = _solve_burgers_pseudospectral(u0_ref, nu=nu, T=T)[0]

    errors = []
    for n in resolutions[:-1]:
        x_n = np.linspace(0, 1, n, endpoint=False)
        u0_n = np.sin(2 * np.pi * x_n).reshape(1, -1)
        uT_n = _solve_burgers_pseudospectral(u0_n, nu=nu, T=T)[0]

        # Interpolate coarse solution onto fine grid for comparison.
        factor = n_ref // n
        uT_coarse_on_fine = np.repeat(uT_n, factor)
        err = np.sqrt(np.mean((uT_coarse_on_fine - uT_ref) ** 2))
        errors.append(err)
        print(f"  Resolution {n:3d}: L2 error vs {n_ref} = {err:.6e}")

    # Errors should generally decrease (spectral time-integration convergence).
    # Allow one plateau but require overall downward trend.
    assert errors[0] > errors[-1], (
        "Coarsest error should exceed finest error — solver may be inconsistent."
    )
    print("  [OK] Convergence trend verified.")


def check_energy_decay() -> None:
    """Viscous Burgers should dissipate kinetic energy over time."""
    nu, T = 0.01, 2.0
    n_x = 128
    rng = np.random.default_rng(1)
    u0 = _sample_initial_conditions(5, n_x, "fourier_sum", rng)

    # Track energy at intermediate times.
    n_snapshots = 20
    times = np.linspace(0, T, n_snapshots + 1)
    energies = np.zeros((5, n_snapshots + 1))

    for i in range(5):
        energies[i, 0] = np.mean(u0[i] ** 2)

    # Solve with snapshots.
    dx = 1.0 / n_x
    k = np.fft.fftfreq(n_x, d=dx) * 2 * np.pi
    k_max = n_x // 3
    dealias = np.ones(n_x, dtype=np.float64)
    dealias[k_max + 1 : n_x - k_max + 1] = 0.0
    diff_hat = -nu * k**2

    for i in range(5):
        u_hat = np.fft.fft(u0[i])
        t_idx = 1
        t = 0.0
        dt_max = 0.005

        while t_idx <= n_snapshots:
            target_t = times[t_idx]
            while t < target_t - 1e-14:
                u_phys = np.real(np.fft.ifft(u_hat))
                u_max = max(np.max(np.abs(u_phys)), 1e-12)
                dt = min(0.5 * min(dx / u_max, dx**2 / (2 * nu)), dt_max)
                if t + dt > target_t:
                    dt = target_t - t

                def rhs(uh):
                    u = np.real(np.fft.ifft(uh))
                    u_sq_hat = np.fft.fft(u**2) * dealias
                    return -0.5 * (1j * k) * u_sq_hat + diff_hat * uh

                k1 = rhs(u_hat)
                k2 = rhs(u_hat + 0.5 * dt * k1)
                k3 = rhs(u_hat + 0.5 * dt * k2)
                k4 = rhs(u_hat + dt * k3)
                u_hat = u_hat + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
                t += dt

            u_final = np.real(np.fft.ifft(u_hat))
            energies[i, t_idx] = np.mean(u_final**2)
            t_idx += 1

    # Energy should be non-increasing (viscous dissipation).
    for i in range(5):
        diffs = np.diff(energies[i])
        assert np.all(diffs <= 1e-10), (
            f"Sample {i}: energy increased — violates dissipation property."
        )
    print("  [OK] Energy decay verified for all 5 samples.")

    return times, energies


def check_periodicity() -> None:
    """Verify the solution respects periodic boundary conditions."""
    nu, T = 0.01, 1.0
    n_x = 64
    rng = np.random.default_rng(2)
    u0 = _sample_initial_conditions(10, n_x, "fourier_sum", rng)
    uT = _solve_burgers_pseudospectral(u0, nu=nu, T=T)

    # Periodic BC: with endpoint=False grid on [0,1), the wrap-around
    # derivative should be smooth.  Check relative jump vs global gradient.
    dx = 1.0 / n_x
    for i in range(10):
        du_left = (uT[i, 1] - uT[i, 0]) / dx
        du_right = (uT[i, 0] - uT[i, -1]) / dx
        grad_max = np.max(np.abs(np.diff(uT[i]))) / dx
        # The boundary derivative jump should be small relative to max gradient.
        rel_jump = abs(du_left - du_right) / max(grad_max, 1e-8)
        assert rel_jump < 2.0, (
            f"Sample {i}: boundary derivative jump = {rel_jump:.2f}x max gradient."
        )
    print("  [OK] Periodic boundary smoothness verified.")


def generate_and_plot() -> None:
    """Generate a small dataset and create diagnostic plots."""
    out_dir = Path("results/verify_burgers")
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = DataConfig(
        pde="burgers_1d",
        resolution=128,
        n_train=20,
        n_test=5,
        viscosity=0.01,
        T=1.0,
        ic_type="fourier_sum",
    )
    ds = Burgers1DDataset(cfg, split="train", data_dir=out_dir)
    ds.generate(seed=42)

    x = ds.x_grid.numpy()
    u0 = ds.inputs.numpy()
    uT = ds.targets.numpy()

    # --- Plot 1: sample trajectories (IC -> solution) ---
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    for idx, ax in enumerate(axes.flat):
        ax.plot(x, u0[idx], "b-", alpha=0.7, label="$u_0(x)$")
        ax.plot(x, uT[idx], "r-", lw=2, label="$u(x, T)$")
        ax.set_xlabel("$x$")
        ax.set_ylabel("$u$")
        ax.set_title(f"Sample {idx}")
        ax.legend(fontsize=8)
    fig.suptitle(rf"Burgers 1D  ($\nu={cfg.viscosity}$, $T={cfg.T}$, $N_x={cfg.resolution}$)")
    fig.savefig(out_dir / "sample_trajectories.png", dpi=150)
    plt.close(fig)
    print(f"  Saved {out_dir / 'sample_trajectories.png'}")

    # --- Plot 2: energy decay ---
    times, energies = check_energy_decay()
    fig, ax = plt.subplots(figsize=(7, 4))
    for i in range(5):
        ax.plot(times, energies[i], label=f"Sample {i}")
    ax.set_xlabel("Time $t$")
    ax.set_ylabel(r"Kinetic energy $\langle u^2 \rangle$")
    ax.set_title("Energy decay (viscous dissipation)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "energy_decay.png", dpi=150)
    plt.close(fig)
    print(f"  Saved {out_dir / 'energy_decay.png'}")

    # --- Plot 3: all 3 IC types side by side ---
    rng = np.random.default_rng(99)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    for ax, ic_type in zip(axes, ["fourier_sum", "piecewise_constant", "gaussian_bumps"]):
        u0_ic = _sample_initial_conditions(6, 128, ic_type, rng)
        uT_ic = _solve_burgers_pseudospectral(u0_ic, nu=0.01, T=1.0)
        x128 = np.linspace(0, 1, 128, endpoint=False)
        for j in range(6):
            ax.plot(x128, u0_ic[j], alpha=0.4, lw=1)
            ax.plot(x128, uT_ic[j], lw=2)
        ax.set_title(ic_type.replace("_", " "))
        ax.set_xlabel("$x$")
    fig.suptitle("All IC types: thin=IC, thick=solution at T=1")
    fig.savefig(out_dir / "ic_types.png", dpi=150)
    plt.close(fig)
    print(f"  Saved {out_dir / 'ic_types.png'}")


def main() -> None:
    print("=" * 60)
    print("Burgers 1D pseudo-spectral solver — verification suite")
    print("=" * 60)

    print("\n[1/4] Spectral convergence check:")
    check_spectral_accuracy()

    print("\n[2/4] Energy decay check:")
    check_energy_decay()

    print("\n[3/4] Periodicity check:")
    check_periodicity()

    print("\n[4/4] Generating diagnostic plots:")
    generate_and_plot()

    print("\n" + "=" * 60)
    print("All checks passed.")
    print("=" * 60)


if __name__ == "__main__":
    main()
