"""Sanity checks and plots for the 2D Navier-Stokes vorticity solver.

Run:
    python scripts/verify_ns2d.py

Checks short-time inviscid energy conservation, viscous dissipation, and
writes diagnostic plots to results/verify_ns2d/.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_MPLCONFIGDIR = Path("results/.matplotlib").resolve()
_MPLCONFIGDIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_MPLCONFIGDIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.ns2d import (
    energy_spectrum,
    enstrophy,
    kinetic_energy,
    sample_initial_vorticity_grf,
    solve_navier_stokes_2d,
)


def check_inviscid_energy_conservation() -> None:
    """Unforced inviscid flow should conserve kinetic energy over short times."""
    rng = np.random.default_rng(10)
    omega0 = sample_initial_vorticity_grf(64, rng)
    snapshots = solve_navier_stokes_2d(
        omega0,
        viscosity=0.0,
        record_dt=0.02,
        n_record_steps=20,
        forcing=False,
        dt_max=0.001,
    )
    energies = np.array([kinetic_energy(w) for w in snapshots])
    rel_drift = np.max(np.abs(energies - energies[0])) / max(energies[0], 1e-12)
    print(f"  Relative kinetic-energy drift: {rel_drift:.3e}")
    assert rel_drift < 5e-3, (
        "Inviscid, unforced kinetic energy drift is too large; "
        f"expected < 5e-3, got {rel_drift:.3e}."
    )
    print("  [OK] Inviscid energy is nearly conserved.")


def check_viscous_decay() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unforced viscous flow should dissipate kinetic energy and enstrophy."""
    rng = np.random.default_rng(11)
    omega0 = sample_initial_vorticity_grf(64, rng)
    snapshots = solve_navier_stokes_2d(
        omega0,
        viscosity=1e-2,
        record_dt=0.02,
        n_record_steps=20,
        forcing=False,
        dt_max=0.001,
    )
    energies = np.array([kinetic_energy(w) for w in snapshots])
    enstrophies = np.array([enstrophy(w) for w in snapshots])
    energy_diffs = np.diff(energies)
    enstrophy_diffs = np.diff(enstrophies)
    assert np.all(energy_diffs <= 1e-10), "Kinetic energy increased under viscosity."
    assert np.all(enstrophy_diffs <= 1e-10), "Enstrophy increased under viscosity."
    print(
        "  [OK] Viscous decay verified: "
        f"E {energies[0]:.4e}->{energies[-1]:.4e}, "
        f"Z {enstrophies[0]:.4e}->{enstrophies[-1]:.4e}."
    )
    times = np.arange(len(snapshots)) * 0.02
    return times, energies, enstrophies


def generate_plots() -> None:
    """Generate forced-flow snapshot and spectrum diagnostics."""
    out_dir = Path("results/verify_ns2d")
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    omega0 = sample_initial_vorticity_grf(64, rng)
    snapshots = solve_navier_stokes_2d(
        omega0,
        viscosity=1e-3,
        record_dt=0.1,
        n_record_steps=20,
        forcing=True,
        dt_max=0.005,
    )

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.5), constrained_layout=True)
    for ax, idx in zip(axes, [0, 5, 10, 20]):
        im = ax.imshow(snapshots[idx], origin="lower", cmap="RdBu_r")
        ax.set_title(f"t={0.1 * idx:.1f}")
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(r"Navier-Stokes 2D vorticity snapshots ($\nu=10^{-3}$)")
    fig.savefig(out_dir / "snapshot_evolution.png", dpi=150)
    plt.close(fig)
    print(f"  Saved {out_dir / 'snapshot_evolution.png'}")

    fig, ax = plt.subplots(figsize=(6, 4))
    for idx in [0, 10, 20]:
        k, spec = energy_spectrum(snapshots[idx])
        mask = (k > 0) & (spec > 0)
        ax.loglog(k[mask], spec[mask], marker="o", label=f"t={0.1 * idx:.1f}")
    ax.set_xlabel("Wavenumber |k|")
    ax.set_ylabel("Kinetic energy spectrum")
    ax.set_title("Isotropic energy spectrum")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "energy_spectrum.png", dpi=150)
    plt.close(fig)
    print(f"  Saved {out_dir / 'energy_spectrum.png'}")

    times, energies, enstrophies = check_viscous_decay()
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(times, energies, label="kinetic energy")
    ax1.set_xlabel("Time t")
    ax1.set_ylabel("Kinetic energy")
    ax2 = ax1.twinx()
    ax2.plot(times, enstrophies, color="tab:red", label="enstrophy")
    ax2.set_ylabel("Enstrophy")
    lines = ax1.get_lines() + ax2.get_lines()
    ax1.legend(lines, [line.get_label() for line in lines])
    fig.tight_layout()
    fig.savefig(out_dir / "viscous_decay.png", dpi=150)
    plt.close(fig)
    print(f"  Saved {out_dir / 'viscous_decay.png'}")


def main() -> None:
    print("=" * 60)
    print("Navier-Stokes 2D pseudo-spectral solver -- verification suite")
    print("=" * 60)

    print("\n[1/3] Inviscid, unforced kinetic-energy conservation:")
    check_inviscid_energy_conservation()

    print("\n[2/3] Viscous, unforced energy/enstrophy decay:")
    check_viscous_decay()

    print("\n[3/3] Forced-flow diagnostic plots:")
    generate_plots()

    print("\n" + "=" * 60)
    print("All checks passed.")
    print("=" * 60)


if __name__ == "__main__":
    main()
