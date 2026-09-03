"""1D viscous Burgers' equation dataset.

PDE definition
--------------
    u_t + u * u_x = nu * u_xx,   x in [0, 1],  t in [0, T]
    u(x, 0) = u_0(x)             (initial condition)
    periodic boundary conditions  u(0, t) = u(1, t)

Data layout
-----------
    inputs  : (N, n_x)   — initial condition u_0 sampled on a uniform grid
    targets : (N, n_x)   — solution u(x, T) at the final time

Numerical method: pseudo-spectral space discretisation + RK4 time stepping
with 2/3-rule dealiasing and adaptive CFL-based sub-stepping.

Usage (after generation):
    from src.data.burgers1d import Burgers1DDataset
    ds = Burgers1DDataset(cfg, split="train")
    u0, uT = ds[0]   # shapes: (64,), (64,)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import torch

from src.data.base import PDEDataset
from src.data.paths import dataset_file, validate_dataset_payload
from src.registry import register_dataset

# ----------------------------------------------------------------------
# Pseudo-spectral Burgers solver (NumPy, double precision)
# ----------------------------------------------------------------------


def _sample_initial_conditions(
    n_samples: int,
    n_x: int,
    ic_type: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample random smooth initial conditions on [0, 1].

    Args:
        n_samples: Number of IC samples to generate.
        n_x: Number of spatial grid points.
        ic_type: One of "fourier_sum", "piecewise_constant", "gaussian_bumps".
        rng: NumPy random generator for reproducibility.

    Returns:
        Array of shape (n_samples, n_x) with the initial conditions.
    """
    x = np.linspace(0, 1, n_x, endpoint=False)
    u0 = np.zeros((n_samples, n_x), dtype=np.float64)

    if ic_type == "fourier_sum":
        # Sum of sinusoidal modes with random phases and decaying amplitude.
        # a_k ~ N(0, 1/k^2), phase ~ U(0, 2*pi)
        n_modes = max(n_x // 2, 16)
        k = np.arange(1, n_modes + 1)
        for i in range(n_samples):
            amplitudes = rng.standard_normal(n_modes) / (k**1.5)
            phases = rng.uniform(0, 2 * np.pi, n_modes)
            for j in range(n_modes):
                u0[i] += amplitudes[j] * np.sin(2 * np.pi * k[j] * x + phases[j])
        # Normalize to [-1, 1] range per sample.
        for i in range(n_samples):
            amax = np.max(np.abs(u0[i]))
            if amax > 0:
                u0[i] /= amax

    elif ic_type == "piecewise_constant":
        # Random step functions: 4-8 segments with random heights in [-1, 1].
        for i in range(n_samples):
            n_segments = rng.integers(4, 9)
            boundaries = np.sort(rng.uniform(0, 1, n_segments - 1))
            boundaries = np.concatenate([[0.0], boundaries, [1.0]])
            heights = rng.uniform(-1, 1, n_segments)
            for s in range(n_segments):
                mask = (x >= boundaries[s]) & (x < boundaries[s + 1])
                u0[i, mask] = heights[s]

    elif ic_type == "gaussian_bumps":
        # Sum of 2-5 Gaussian bumps with random centres, widths, and amplitudes.
        for i in range(n_samples):
            n_bumps = rng.integers(2, 6)
            for _ in range(n_bumps):
                centre = rng.uniform(0, 1)
                sigma = rng.uniform(0.03, 0.15)
                amplitude = rng.uniform(-1, 1)
                u0[i] += amplitude * np.exp(-0.5 * ((x - centre) / sigma) ** 2)
        # Normalize to [-1, 1] range per sample.
        for i in range(n_samples):
            amax = np.max(np.abs(u0[i]))
            if amax > 0:
                u0[i] /= amax
    else:
        raise ValueError(f"Unknown ic_type: {ic_type!r}")

    return u0


def _solve_burgers_pseudospectral(
    u0: np.ndarray,
    nu: float,
    T: float,
    cfl_safety: float = 0.5,
    dt_max: float = 0.005,
) -> np.ndarray:
    """Solve 1D viscous Burgers with periodic BCs using pseudo-spectral + RK4.

    Discretisation
    --------------
    - Space: uniform grid on [0, 1) with n_x points (periodic).
    - Spatial derivatives via FFT: d/dx -> ik in Fourier space.
    - Nonlinear term: -0.5 * d/dx(u^2) (skew-symmetric form).
    - Diffusion: nu * (ik)^2 * u_hat = -nu * k^2 * u_hat.
    - Dealiasing: 2/3-rule zero-padding (zero out top 1/3 modes).
    - Time: classical RK4 with adaptive CFL-based sub-stepping.

    Stability conditions
    --------------------
    - Convective CFL: dt <= dx / max|u|   (CFL number < 1)
    - Viscous constraint: dt <= dx^2 / (2 * nu)
    - We use cfl_safety * min(convective, viscous) as the actual dt.

    Args:
        u0: Initial conditions, shape (N, n_x), values on uniform grid.
        nu: Viscosity coefficient.
        T: Final time.
        cfl_safety: Safety factor for CFL condition (default 0.5).
        dt_max: Maximum allowed time step (prevents huge steps when u ≈ 0).

    Returns:
        Solution u(x, T), shape (N, n_x).
    """
    N, n_x = u0.shape
    dx = 1.0 / n_x

    # Wavenumbers (consistent with np.fft.fft of real signal on [0, 1))
    k = np.fft.fftfreq(n_x, d=dx) * 2 * np.pi  # rad/s

    # Dealiasing mask: zero out top 1/3 of modes (2/3 rule).
    k_max = n_x // 3
    dealias = np.ones(n_x, dtype=np.float64)
    dealias[k_max + 1 : n_x - k_max + 1] = 0.0

    # Precompute diffusion operator in Fourier space (implicit ETDRK4-style
    # is possible but RK4 is simpler and sufficient with adaptive dt).
    diff_hat = -nu * k**2  # shape (n_x,)

    def rhs(u_hat: np.ndarray) -> np.ndarray:
        """Right-hand side in Fourier space: -0.5 * d/dx(u^2) + nu * u_xx."""
        # Transform to physical space.
        u = np.real(np.fft.ifft(u_hat))
        # Nonlinear term: -0.5 * d/dx(u^2) = -FFT( d/dx(u^2) ) in Fourier.
        # u^2 in physical space, then FFT, then multiply by ik, apply dealiasing.
        u_sq_hat = np.fft.fft(u**2) * dealias
        nonlinear_hat = -0.5 * (1j * k) * u_sq_hat
        # Diffusion in Fourier space.
        diffusion_hat = diff_hat * u_hat
        return nonlinear_hat + diffusion_hat

    # Process all samples.
    u_final = np.zeros_like(u0)
    u_hat = np.fft.fft(u0)  # (N, n_x) complex

    for i in range(N):
        t = 0.0
        uh = u_hat[i].copy()

        while t < T - 1e-14:
            # Estimate max|u| for CFL.
            u_phys = np.real(np.fft.ifft(uh))
            u_max = np.max(np.abs(u_phys))
            if u_max < 1e-12:
                u_max = 1e-12

            # Adaptive time step.
            dt_conv = dx / u_max
            dt_visc = dx**2 / (2.0 * nu) if nu > 0 else dt_max
            dt = min(cfl_safety * min(dt_conv, dt_visc), dt_max)
            if t + dt > T:
                dt = T - t

            # RK4 step.
            k1 = rhs(uh)
            k2 = rhs(uh + 0.5 * dt * k1)
            k3 = rhs(uh + 0.5 * dt * k2)
            k4 = rhs(uh + dt * k3)
            uh = uh + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

            t += dt

        u_final[i] = np.real(np.fft.ifft(uh))

    return u_final


@register_dataset("burgers_1d")
class Burgers1DDataset(PDEDataset):
    """1D Burgers' equation solution-operator dataset.

    Each sample maps an initial-condition function u_0(x) discretised on a
    uniform grid to the time-T solution u(x, T).

    Tensor shapes
    --------------
    inputs  : ``(N, n_x)``  where ``n_x = cfg.resolution``
    targets : ``(N, n_x)``

    Attributes:
        x_grid: 1-D tensor of spatial coordinates, shape ``(n_x,)``.
        t_final: Final simulation time T.
        viscosity: Viscosity coefficient nu.
    """

    x_grid: torch.Tensor
    t_final: float
    viscosity: float

    def __init__(
        self,
        cfg: Any,
        split: str = "train",
        transform: Optional[Callable] = None,
        data_dir: str | Path = "data/burgers_1d",
        allow_missing: bool = False,
    ) -> None:
        """Load or initialise the Burgers 1D dataset.

        Args:
            cfg: DataConfig with attributes ``resolution``, ``n_train``,
                 ``n_test``, ``viscosity``, ``T``, ``noise_std``, etc.
            split: ``"train"`` or ``"test"``.
            transform: Optional ``(input, target) -> (input, target)`` callable.
            data_dir: Directory containing ``burgers_train.pt`` and/or
                      ``burgers_test.pt``.  If the files do not exist the
                      dataset will be empty until ``generate()`` is called.
        """
        super().__init__(cfg, split=split, transform=transform)
        self.pde_name = "burgers_1d"
        self.resolution = cfg.resolution
        self.viscosity = cfg.viscosity
        self.t_final = cfg.T

        n_samples = cfg.n_train if split == "train" else cfg.n_test
        self.x_grid = torch.linspace(0, 1, cfg.resolution)

        data_path = (
            Path(data_dir) / f"burgers_{split}.pt"
            if data_dir != "data/burgers_1d"
            else dataset_file(cfg, split)
        )
        if data_path.exists():
            saved = torch.load(data_path, weights_only=True)
            if data_dir == "data/burgers_1d":
                validate_dataset_payload(saved, cfg, split, data_path)
            if saved["inputs"].shape[0] < n_samples:
                raise ValueError(
                    f"{data_path} contains {saved['inputs'].shape[0]} samples, "
                    f"but cfg requests {n_samples} for split={split!r}."
                )
            self.inputs = saved["inputs"][:n_samples]
            self.targets = saved["targets"][:n_samples]
        elif allow_missing or getattr(cfg, "allow_missing_data", False):
            self.inputs = torch.zeros(n_samples, cfg.resolution)
            self.targets = torch.zeros(n_samples, cfg.resolution)
        else:
            raise FileNotFoundError(
                f"Dataset split not found: {data_path}. "
                "Generate it with `python scripts/generate_data.py --config ...`."
            )

    def generate(self, seed: int = 42) -> None:
        """Generate dataset using a pseudo-spectral Burgers solver.

        Uses FFT-based spatial derivatives with 2/3-rule dealiasing and RK4
        time integration with adaptive CFL-based sub-stepping for stability.

        Args:
            seed: Random seed for reproducible initial-condition sampling.
        """
        rng = np.random.default_rng(seed)
        n_samples = self.inputs.shape[0]
        n_x = self.resolution

        u0 = _sample_initial_conditions(n_samples, n_x, self.cfg.ic_type, rng)
        uT = _solve_burgers_pseudospectral(
            u0,
            nu=self.viscosity,
            T=self.t_final,
        )

        self.inputs = torch.from_numpy(u0).float()
        self.targets = torch.from_numpy(uT).float()

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (u_0, u_T) for sample idx.

        Args:
            idx: Sample index.

        Returns:
            input:  Initial condition, shape ``(n_x,)``.
            target: Solution at time T, shape ``(n_x,)``.
        """
        x = self.inputs[idx]
        y = self.targets[idx]
        if self.transform is not None:
            x, y = self.transform(x, y)
        return x, y
