"""2D incompressible Navier-Stokes dataset in vorticity form.

PDE definition
--------------
    d omega / dt + u . grad(omega) = nu * Delta omega + f
    u = perp(grad psi),   Delta psi = -omega

on the periodic domain [0, 1)^2.  The forcing used for generated benchmark
data follows Li et al. (2021), Section 5.3:

    f(x, y) = 0.1 * (sin(2*pi*(x + y)) + cos(2*pi*(x + y))).

Data layout
-----------
    inputs  : (N, t_in, n_x, n_y)  -- first t_in vorticity snapshots
    targets : (N, n_x, n_y)        -- vorticity at snapshot index t_out

This implements the single-step operator-learning task.  Autoregressive
rollout, where a trained model repeatedly feeds its own prediction back into
the input window, is a natural extension but is intentionally outside this
dataset's scope.

Numerical method
----------------
Space is pseudo-spectral.  We solve the Poisson equation in Fourier space,
differentiate spectrally, evaluate the nonlinear advection u . grad(omega)
in physical space, then apply the 2/3 de-aliasing rule to the nonlinear
Fourier coefficients.

Time stepping is IMEX Heun/CN:
    - nonlinear advection and forcing: explicit Heun predictor-corrector
      (second order for the explicit terms);
    - viscosity: Crank-Nicolson in Fourier space, so each mode divides by
      1 + 0.5 * dt * nu * |k|^2.

The explicit part still obeys a convective CFL condition, so the internal
step is capped by dt <= cfl_safety * dx / max|u| as well as dt_max.  Snapshot
times are exact multiples of record_dt; the final internal step before each
snapshot is shortened to land exactly on that time.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import torch

from src.data.base import PDEDataset
from src.data.paths import dataset_file, dataset_signature, validate_dataset_payload
from src.registry import register_dataset


def navier_stokes_forcing(n: int) -> np.ndarray:
    """Return the fixed Li et al. forcing on an n x n periodic grid."""
    x = np.linspace(0.0, 1.0, n, endpoint=False)
    y = np.linspace(0.0, 1.0, n, endpoint=False)
    grid_x, grid_y = np.meshgrid(x, y, indexing="ij")
    phase = 2.0 * np.pi * (grid_x + grid_y)
    return 0.1 * (np.sin(phase) + np.cos(phase))


def sample_initial_vorticity_grf(
    n: int,
    rng: np.random.Generator,
    alpha: float = 2.5,
    tau: float = 7.0,
) -> np.ndarray:
    """Sample a smooth periodic Gaussian random vorticity field.

    The sample is produced by filtering periodic white noise with the square
    root of a Matérn-like spectrum, (tau^2 - Delta)^(-alpha / 2), then
    normalising to zero mean and unit variance.  This mirrors the smooth GRF
    family used for the Navier-Stokes experiments in the FNO paper while
    keeping the sampler dependency-free and exactly periodic.
    """
    white = rng.standard_normal((n, n))
    freq = np.fft.fftfreq(n, d=1.0 / n)
    kx, ky = np.meshgrid(freq, freq, indexing="ij")
    k2 = (2.0 * np.pi) ** 2 * (kx**2 + ky**2)
    spectrum = (tau**2 + k2) ** (-0.5 * alpha)
    omega = np.real(np.fft.ifft2(np.fft.fft2(white) * spectrum))
    omega = omega - omega.mean()
    omega = omega / (omega.std() + 1e-12)
    return omega


def _spectral_grid(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return radian wave numbers, squared radius, and 2/3 de-alias mask."""
    freq = np.fft.fftfreq(n, d=1.0 / n)
    kx_int, ky_int = np.meshgrid(freq, freq, indexing="ij")
    kx = 2.0 * np.pi * kx_int
    ky = 2.0 * np.pi * ky_int
    k2 = kx**2 + ky**2

    cutoff = n / 3.0
    dealias = ((np.abs(kx_int) <= cutoff) & (np.abs(ky_int) <= cutoff)).astype(np.float64)
    return kx, ky, k2, dealias


def velocity_from_vorticity(omega: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute divergence-free velocity from vorticity on a periodic grid.

    With Delta psi = -omega and u = (psi_y, -psi_x), Fourier coefficients
    satisfy psi_hat = omega_hat / |k|^2 for non-zero modes.  The zero mode is
    set to zero, fixing the arbitrary mean of psi.
    """
    n = omega.shape[-1]
    kx, ky, k2, _ = _spectral_grid(n)
    omega_hat = np.fft.fft2(omega)
    psi_hat = np.zeros_like(omega_hat)
    nonzero = k2 > 0.0
    psi_hat[nonzero] = omega_hat[nonzero] / k2[nonzero]
    u_hat = 1j * ky * psi_hat
    v_hat = -1j * kx * psi_hat
    return np.real(np.fft.ifft2(u_hat)), np.real(np.fft.ifft2(v_hat))


def kinetic_energy(omega: np.ndarray) -> float:
    """Return 0.5 * mean(|u|^2) for a vorticity field."""
    u, v = velocity_from_vorticity(omega)
    return float(0.5 * np.mean(u**2 + v**2))


def enstrophy(omega: np.ndarray) -> float:
    """Return 0.5 * mean(omega^2), a vorticity-magnitude diagnostic."""
    return float(0.5 * np.mean(omega**2))


def energy_spectrum(omega: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute an isotropic kinetic-energy spectrum binned by integer |k|."""
    n = omega.shape[-1]
    freq = np.fft.fftfreq(n, d=1.0 / n)
    kx_int, ky_int = np.meshgrid(freq, freq, indexing="ij")
    k_radius = np.sqrt(kx_int**2 + ky_int**2)

    kx, ky, k2, _ = _spectral_grid(n)
    omega_hat = np.fft.fft2(omega)
    psi_hat = np.zeros_like(omega_hat)
    nonzero = k2 > 0.0
    psi_hat[nonzero] = omega_hat[nonzero] / k2[nonzero]
    u_hat = 1j * ky * psi_hat
    v_hat = -1j * kx * psi_hat

    # Parseval with NumPy's unnormalised FFT: mean(|u|^2) = sum(|u_hat|^2) / n^4.
    modal_energy = 0.5 * (np.abs(u_hat) ** 2 + np.abs(v_hat) ** 2) / (n**4)
    bins = np.rint(k_radius).astype(int)
    max_bin = n // 2
    spectrum = np.zeros(max_bin + 1, dtype=np.float64)
    counts = np.zeros(max_bin + 1, dtype=np.float64)
    for i in range(n):
        for j in range(n):
            b = bins[i, j]
            if 0 <= b <= max_bin:
                spectrum[b] += modal_energy[i, j]
                counts[b] += 1.0
    return np.arange(max_bin + 1), spectrum


def solve_navier_stokes_2d(
    omega0: np.ndarray,
    viscosity: float = 1e-3,
    record_dt: float = 1.0,
    n_record_steps: int = 20,
    forcing: bool = True,
    cfl_safety: float = 0.5,
    dt_max: float | None = None,
) -> np.ndarray:
    """Solve 2D Navier-Stokes vorticity dynamics and record snapshots.

    Args:
        omega0: Initial vorticity, shape (n, n), sampled on [0, 1)^2.
        viscosity: Viscosity coefficient nu.
        record_dt: Time between saved snapshots.
        n_record_steps: Number of record intervals.  The returned array
            includes the initial snapshot, so its leading dimension is
            n_record_steps + 1.
        forcing: If True, use the fixed Li et al. forcing; otherwise f = 0.
        cfl_safety: Safety factor for the explicit convective CFL condition.
        dt_max: Optional absolute cap on the internal time step.  By default
            this is min(0.02, record_dt), small enough for the benchmark
            resolutions while keeping tiny test cases quick.

    Returns:
        Vorticity snapshots with shape (n_record_steps + 1, n, n).
    """
    if omega0.ndim != 2 or omega0.shape[0] != omega0.shape[1]:
        raise ValueError(f"omega0 must be square 2D, got shape {omega0.shape}")
    if record_dt <= 0.0:
        raise ValueError(f"record_dt must be positive, got {record_dt}")
    if n_record_steps < 0:
        raise ValueError(f"n_record_steps must be non-negative, got {n_record_steps}")
    if viscosity < 0.0:
        raise ValueError(f"viscosity must be non-negative, got {viscosity}")

    n = omega0.shape[0]
    dx = 1.0 / n
    dt_cap = min(0.02, record_dt) if dt_max is None else dt_max
    if dt_cap <= 0.0:
        raise ValueError(f"dt_max must be positive, got {dt_cap}")

    kx, ky, k2, dealias = _spectral_grid(n)
    forcing_hat = (
        np.fft.fft2(navier_stokes_forcing(n)) if forcing else np.zeros((n, n), dtype=np.complex128)
    )

    omega_hat = np.fft.fft2(omega0.astype(np.float64)) * dealias
    snapshots = np.zeros((n_record_steps + 1, n, n), dtype=np.float64)
    snapshots[0] = np.real(np.fft.ifft2(omega_hat))

    def nonlinear_hat(wh: np.ndarray) -> np.ndarray:
        """Return FFT of -u.grad(omega), de-aliased after physical product."""
        psi_hat = np.zeros_like(wh)
        nonzero = k2 > 0.0
        psi_hat[nonzero] = wh[nonzero] / k2[nonzero]

        u = np.real(np.fft.ifft2(1j * ky * psi_hat))
        v = np.real(np.fft.ifft2(-1j * kx * psi_hat))
        omega_x = np.real(np.fft.ifft2(1j * kx * wh))
        omega_y = np.real(np.fft.ifft2(1j * ky * wh))
        adv = u * omega_x + v * omega_y
        return -np.fft.fft2(adv) * dealias

    def cn_step(wh: np.ndarray, explicit_hat: np.ndarray, dt: float) -> np.ndarray:
        """Crank-Nicolson viscous solve with an explicit RHS contribution."""
        if viscosity == 0.0:
            return wh + dt * explicit_hat
        numerator = (1.0 - 0.5 * dt * viscosity * k2) * wh + dt * explicit_hat
        denominator = 1.0 + 0.5 * dt * viscosity * k2
        return numerator / denominator

    def stable_dt(wh: np.ndarray, remaining: float) -> float:
        psi_hat = np.zeros_like(wh)
        nonzero = k2 > 0.0
        psi_hat[nonzero] = wh[nonzero] / k2[nonzero]
        u = np.real(np.fft.ifft2(1j * ky * psi_hat))
        v = np.real(np.fft.ifft2(-1j * kx * psi_hat))
        speed = float(np.max(np.sqrt(u**2 + v**2)))
        dt_cfl = cfl_safety * dx / max(speed, 1e-12)
        return min(dt_cap, dt_cfl, remaining)

    t = 0.0
    for record_idx in range(1, n_record_steps + 1):
        target_t = record_idx * record_dt
        while t < target_t - 1e-14:
            dt = stable_dt(omega_hat, target_t - t)

            # IMEX Heun/CN.  Predictor uses current explicit nonlinear/forcing
            # terms; corrector averages current and predicted explicit terms.
            g0 = nonlinear_hat(omega_hat) + forcing_hat
            omega_pred = cn_step(omega_hat, g0, dt) * dealias
            g1 = nonlinear_hat(omega_pred) + forcing_hat
            omega_hat = cn_step(omega_hat, 0.5 * (g0 + g1), dt) * dealias
            t += dt

        snapshots[record_idx] = np.real(np.fft.ifft2(omega_hat))

    return snapshots


@register_dataset("navier_stokes_2d")
class NavierStokes2DDataset(PDEDataset):
    """2D Navier-Stokes single-step vorticity operator dataset.

    Each sample maps the first ``cfg.t_in`` uniformly recorded vorticity
    snapshots to the vorticity field at snapshot index ``cfg.t_out``.  The
    input channel dimension is therefore ``t_in``.
    """

    x_grid: torch.Tensor
    y_grid: torch.Tensor
    viscosity: float
    t_in: int
    t_out: int
    record_dt: float

    def __init__(
        self,
        cfg: Any,
        split: str = "train",
        transform: Optional[Callable] = None,
        data_dir: str | Path = "data/navier_stokes_2d",
        allow_missing: bool = False,
    ) -> None:
        super().__init__(cfg, split=split, transform=transform)
        self.pde_name = "navier_stokes_2d"
        self.resolution = cfg.resolution
        self.viscosity = cfg.viscosity
        self.t_in = cfg.t_in
        self.t_out = cfg.t_out
        self.record_dt = cfg.record_dt

        if self.t_in <= 0:
            raise ValueError(f"t_in must be positive, got {self.t_in}")
        if self.t_out < self.t_in:
            raise ValueError(
                f"t_out must be >= t_in so the target follows the input window; "
                f"got t_in={self.t_in}, t_out={self.t_out}"
            )

        n_samples = cfg.n_train if split == "train" else cfg.n_test
        res = cfg.resolution
        self.x_grid = torch.linspace(0, 1, res + 1)[:-1]
        self.y_grid = torch.linspace(0, 1, res + 1)[:-1]

        data_path = (
            Path(data_dir) / f"ns2d_{split}.pt"
            if data_dir != "data/navier_stokes_2d"
            else dataset_file(cfg, split)
        )
        if data_path.exists():
            saved = torch.load(data_path, weights_only=True)
            if data_dir == "data/navier_stokes_2d":
                validate_dataset_payload(saved, cfg, split, data_path)
            if saved["inputs"].shape[0] < n_samples:
                raise ValueError(
                    f"{data_path} contains {saved['inputs'].shape[0]} samples, "
                    f"but cfg requests {n_samples} for split={split!r}."
                )
            self.inputs = saved["inputs"][:n_samples]
            self.targets = saved["targets"][:n_samples]
        elif allow_missing or getattr(cfg, "allow_missing_data", False):
            self.inputs = torch.zeros(n_samples, self.t_in, res, res)
            self.targets = torch.zeros(n_samples, res, res)
        else:
            raise FileNotFoundError(
                f"Dataset split not found: {data_path}. "
                "Generate it with `python scripts/generate_data.py --config ...`."
            )

    @property
    def signature(self) -> dict[str, Any]:
        """Return the canonical generation signature for this dataset."""
        return dataset_signature(self.cfg)

    def generate(self, seed: int = 42) -> None:
        """Generate vorticity trajectories and slice them into operator pairs."""
        rng = np.random.default_rng(seed)
        n_samples = self.inputs.shape[0]
        res = self.resolution

        inputs = np.zeros((n_samples, self.t_in, res, res), dtype=np.float32)
        targets = np.zeros((n_samples, res, res), dtype=np.float32)

        for i in range(n_samples):
            omega0 = sample_initial_vorticity_grf(res, rng)
            snapshots = solve_navier_stokes_2d(
                omega0,
                viscosity=self.viscosity,
                record_dt=self.record_dt,
                n_record_steps=self.t_out,
                forcing=True,
            )
            inputs[i] = snapshots[: self.t_in].astype(np.float32)
            targets[i] = snapshots[self.t_out].astype(np.float32)

            if (i + 1) % 25 == 0 or i == n_samples - 1:
                print(f"    Generated {i + 1}/{n_samples} samples")

        self.inputs = torch.from_numpy(inputs)
        self.targets = torch.from_numpy(targets)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.inputs[idx]
        y = self.targets[idx]
        if self.transform is not None:
            x, y = self.transform(x, y)
        return x, y
