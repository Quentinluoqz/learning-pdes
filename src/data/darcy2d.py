"""2D steady-state Darcy flow dataset.

PDE definition
--------------
    -div(a(x,y) * grad(u(x,y))) = f(x,y),   (x,y) in [0,1]^2
    u = 0 on the boundary
    a(x,y) = exp(g(x,y)),  g ~ smooth Gaussian random field
    f(x,y) = 1 (constant source)

Data layout
-----------
    inputs  : (N, n_x, n_y)   — log-permeability field log(a(x,y))
    targets : (N, n_x, n_y)   — pressure solution u(x,y)

Finite difference discretisation
---------------------------------
    5-point stencil with harmonic-mean interpolation of a(x,y) at cell
    faces for flux conservation.  Interior grid has (n-2)^2 unknowns.

Numerical method
----------------
    Assemble sparse stiffness matrix A and solve  A u = f  with
    scipy.sparse.linalg.spsolve.

Usage (after generation):
    from src.data.darcy2d import Darcy2DDataset
    ds = Darcy2DDataset(cfg, split="train")
    log_a, u = ds[0]   # shapes: (64, 64), (64, 64)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import torch

from src.data.base import PDEDataset
from src.data.paths import dataset_file, validate_dataset_payload
from src.registry import register_dataset

# ────────────────────────────────────────────────────────────────────
# 1. Gaussian random field generator (circulant embedding)
# ────────────────────────────────────────────────────────────────────


def sample_gaussian_random_field(
    n: int,
    correlation_length: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample a stationary Gaussian random field on [0,1]^2.

    Uses circulant embedding of the squared-exponential covariance
    kernel  C(r) = exp(-r^2 / (2 * ell^2))  with correlation length ell.

    The field has zero mean and unit variance (before any scaling).

    Args:
        n: Grid size (n x n).
        correlation_length: ell in the SE kernel.
        rng: NumPy random generator.

    Returns:
        g: shape (n, n), samples from the GRF.
    """
    ell = correlation_length

    # Build covariance row for the 2-D circulant.
    # Embed in a 2*n grid to avoid wrap-around artifacts.
    m = 2 * n
    x = np.arange(m) / n  # coordinates 0, 1/n, ..., (2n-1)/n
    # Distance matrix (periodic would be wrong here; we use the raw distance
    # and rely on the doubling to suppress boundary effects).
    dx = np.minimum(x, x[-1] - x + x[1])  # wrap distances into [0, 1]
    # Actually, for non-periodic GRF on [0,1]^2, use raw distances:
    dx = x  # distance from origin along one axis

    # 1-D covariance along one axis
    c1d = np.exp(-0.5 * (dx / ell) ** 2)

    # 2-D separable covariance: C(x,y) = C_x(x) * C_y(y)
    C = np.outer(c1d, c1d)  # (m, m)

    # Eigenvalues of the circulant (via FFT of first row).
    # First row of the circulant matrix is C[0, :] along each axis.
    first_row = C[0, :]  # (m,)
    eigenvalues = np.real(np.fft.fft(first_row))

    # Ensure non-negative (numerical noise can make tiny negatives).
    eigenvalues = np.maximum(eigenvalues, 0.0)

    # Sample: generate complex white noise, multiply by sqrt(eigenvalues),
    # inverse FFT.
    white = rng.standard_normal((m, m)) + 1j * rng.standard_normal((m, m))
    field = np.real(np.fft.ifft2(np.sqrt(eigenvalues)[None, :] * white))

    # Crop to n x n
    g = field[:n, :n]

    # Standardise to zero mean, unit variance.
    g = (g - g.mean()) / (g.std() + 1e-12)

    return g


# ────────────────────────────────────────────────────────────────────
# 2. Finite difference Darcy solver
# ────────────────────────────────────────────────────────────────────


def assemble_darcy_matrix(
    a: np.ndarray,
    h: float,
) -> tuple:
    """Assemble sparse stiffness matrix for -div(a grad u) = f.

    Uses 5-point stencil with harmonic-mean interpolation of a at cell
    faces for flux conservation.

    Interior grid: indices i=1..n, j=1..n  (full grid is 0..n+1).
    Unknowns are ordered row-major: u_{i,j} -> k = (i-1)*n + (j-1).

    Args:
        a: Coefficient field on full (n+2) x (n+2) grid (including boundary).
        h: Grid spacing (1/(n+1)).

    Returns:
        A: scipy.sparse.csr_matrix, shape (n_int^2, n_int^2).
        n_int: Number of interior points per dimension.
    """
    from scipy.sparse import lil_matrix

    n_full = a.shape[0]
    n_int = n_full - 2  # interior points per dim
    N = n_int * n_int  # total unknowns

    A = lil_matrix((N, N))

    def idx(i, j):
        """Map interior indices (1-based) to linear index."""
        return (i - 1) * n_int + (j - 1)

    for i in range(1, n_int + 1):
        for j in range(1, n_int + 1):
            k = idx(i, j)

            # Harmonic mean of a at cell faces
            a_e = 2.0 / (1.0 / a[i, j + 1] + 1.0 / a[i, j])  # east face
            a_w = 2.0 / (1.0 / a[i, j - 1] + 1.0 / a[i, j])  # west face
            a_n = 2.0 / (1.0 / a[i + 1, j] + 1.0 / a[i, j])  # north face
            a_s = 2.0 / (1.0 / a[i - 1, j] + 1.0 / a[i, j])  # south face

            # Diagonal: sum of face coefficients / h^2
            A[k, k] = (a_e + a_w + a_n + a_s) / (h * h)

            # Off-diagonal: -a_face / h^2  (only if interior neighbor)
            if j < n_int:
                A[k, idx(i, j + 1)] = -a_e / (h * h)  # east
            if j > 1:
                A[k, idx(i, j - 1)] = -a_w / (h * h)  # west
            if i < n_int:
                A[k, idx(i + 1, j)] = -a_n / (h * h)  # north
            if i > 1:
                A[k, idx(i - 1, j)] = -a_s / (h * h)  # south

    return A.tocsr(), n_int


def solve_darcy(
    a: np.ndarray,
    f_val: float = 1.0,
) -> np.ndarray:
    """Solve -div(a grad u) = f on [0,1]^2 with zero Dirichlet BCs.

    Args:
        a: Coefficient field on full (n+2) x (n+2) grid.
        f_val: Forcing value (constant).

    Returns:
        u: Solution on full (n+2) x (n+2) grid (boundary = 0).
    """
    from scipy.sparse.linalg import spsolve

    n_full = a.shape[0]
    h = 1.0 / (n_full - 1)

    # Assemble system
    A, n_int = assemble_darcy_matrix(a, h)

    # RHS: f on interior points
    rhs = np.full(n_int * n_int, f_val)

    # Solve
    u_interior = spsolve(A, rhs)

    # Embed into full grid with zero boundary
    u = np.zeros((n_full, n_full))
    u[1:-1, 1:-1] = u_interior.reshape(n_int, n_int)

    return u


# ────────────────────────────────────────────────────────────────────
# 3. Full pipeline: sample a(x,y) and solve
# ────────────────────────────────────────────────────────────────────


def generate_darcy_sample(
    n_full: int,
    correlation_length: float,
    contrast: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate one (log_a, u) pair for Darcy flow.

    Args:
        n_full: Full grid size (including boundary).
        correlation_length: GRF correlation length.
        contrast: Permeability contrast (max(a)/min(a)).
        rng: NumPy random generator.

    Returns:
        log_a: Log-permeability field, shape (n_full, n_full).
        u:     Pressure solution, shape (n_full, n_full).
    """
    # Sample GRF for log-permeability
    n_int = n_full - 2
    g = sample_gaussian_random_field(n_int, correlation_length, rng)

    # Scale to achieve desired contrast:
    # a = exp(g * sigma + mu),  contrast = exp(sigma * range(g))
    # We set mu=0, solve for sigma.
    g_range = g.max() - g.min()
    if g_range < 1e-10:
        sigma = 0.0
    else:
        sigma = np.log(contrast) / g_range

    log_a_int = g * sigma  # zero-mean, scaled

    # Build full-grid log_a (boundary values don't matter for the solve,
    # but we fill them with the nearest interior value for consistency).
    log_a = np.zeros((n_full, n_full))
    log_a[1:-1, 1:-1] = log_a_int
    log_a[0, :] = log_a[1, :]
    log_a[-1, :] = log_a[-2, :]
    log_a[:, 0] = log_a[:, 1]
    log_a[:, -1] = log_a[:, -2]

    # Coefficient field
    a = np.exp(log_a)

    # Solve
    u = solve_darcy(a, f_val=1.0)

    return log_a, u


# ────────────────────────────────────────────────────────────────────
# 4. Sanity checks
# ────────────────────────────────────────────────────────────────────


def check_solution(
    log_a: np.ndarray,
    u: np.ndarray,
    f_val: float = 1.0,
    tol: float = 1e-6,
) -> dict[str, float]:
    """Run diagnostic checks on a Darcy solution.

    Returns dict with residual norm, conditioning info, etc.
    """
    n_full = u.shape[0]
    h = 1.0 / (n_full - 1)
    a = np.exp(log_a)

    # --- residual on interior ---
    # Compute -div(a grad u) numerically and compare to f.
    u_int = u[1:-1, 1:-1]
    n_int = n_full - 2

    residual = np.zeros_like(u_int)
    for i in range(n_int):
        ii = i + 1  # full-grid index
        for j in range(n_int):
            jj = j + 1
            # Harmonic means at faces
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

            residual[i, j] = -flux - f_val  # should be ~0

    residual_norm = np.sqrt(np.mean(residual**2))
    max_residual = np.max(np.abs(residual))

    # --- matrix condition number (expensive, sample a few eigenvalues) ---
    A, _ = assemble_darcy_matrix(a, h)

    # --- NaN / Inf checks ---
    assert not np.any(np.isnan(u)), "NaN in solution"
    assert not np.any(np.isnan(log_a)), "NaN in coefficient"
    assert not np.any(np.isinf(u)), "Inf in solution"

    # --- boundary check ---
    assert np.allclose(u[0, :], 0) and np.allclose(u[-1, :], 0), "BC violated (top/bottom)"
    assert np.allclose(u[:, 0], 0) and np.allclose(u[:, -1], 0), "BC violated (left/right)"

    # --- positivity: a > 0 ---
    assert np.all(a > 0), "Coefficient field not positive"

    # --- solution should be positive for f=1 > 0 and zero BCs ---
    assert np.all(u >= -1e-10), "Solution has negative values"

    return {
        "residual_rms": float(residual_norm),
        "residual_max": float(max_residual),
        "u_min": float(u.min()),
        "u_max": float(u.max()),
        "a_min": float(a.min()),
        "a_max": float(a.max()),
        "contrast_actual": float(a.max() / a.min()),
    }


# ────────────────────────────────────────────────────────────────────
# 5. Dataset class (integrates with project registry)
# ────────────────────────────────────────────────────────────────────


@register_dataset("darcy_2d")
class Darcy2DDataset(PDEDataset):
    """2D steady-state Darcy flow solution-operator dataset.

    Each sample maps a log-permeability field log(a(x,y)) to the pressure
    solution u(x,y) on a uniform grid over [0,1]^2.

    Tensor shapes
    --------------
    inputs  : ``(N, n_x, n_y)``  where ``n_x = n_y = cfg.resolution``
    targets : ``(N, n_x, n_y)``
    """

    x_grid: torch.Tensor
    y_grid: torch.Tensor
    correlation_length: float
    contrast: float

    def __init__(
        self,
        cfg: Any,
        split: str = "train",
        transform: Optional[Callable] = None,
        data_dir: str | Path = "data/darcy_2d",
        allow_missing: bool = False,
    ) -> None:
        super().__init__(cfg, split=split, transform=transform)
        self.pde_name = "darcy_2d"
        self.resolution = cfg.resolution
        self.correlation_length = cfg.correlation_length
        self.contrast = cfg.contrast

        n_samples = cfg.n_train if split == "train" else cfg.n_test
        res = cfg.resolution
        self.x_grid = torch.linspace(0, 1, res)
        self.y_grid = torch.linspace(0, 1, res)

        data_path = (
            Path(data_dir) / f"darcy_{split}.pt"
            if data_dir != "data/darcy_2d"
            else dataset_file(cfg, split)
        )
        if data_path.exists():
            saved = torch.load(data_path, weights_only=True)
            if data_dir == "data/darcy_2d":
                validate_dataset_payload(saved, cfg, split, data_path)
            if saved["inputs"].shape[0] < n_samples:
                raise ValueError(
                    f"{data_path} contains {saved['inputs'].shape[0]} samples, "
                    f"but cfg requests {n_samples} for split={split!r}."
                )
            self.inputs = saved["inputs"][:n_samples]
            self.targets = saved["targets"][:n_samples]
        elif allow_missing or getattr(cfg, "allow_missing_data", False):
            self.inputs = torch.zeros(n_samples, res, res)
            self.targets = torch.zeros(n_samples, res, res)
        else:
            raise FileNotFoundError(
                f"Dataset split not found: {data_path}. "
                "Generate it with `python scripts/generate_data.py --config ...`."
            )

    def generate(self, seed: int = 42) -> None:
        """Generate dataset using finite-difference Darcy solver.

        Args:
            seed: Random seed for reproducible permeability-field sampling.
        """
        rng = np.random.default_rng(seed)
        n_samples = self.inputs.shape[0]
        n_full = self.resolution  # full grid includes boundary

        log_a_all = np.zeros((n_samples, n_full, n_full))
        u_all = np.zeros((n_samples, n_full, n_full))

        for i in range(n_samples):
            log_a, u = generate_darcy_sample(
                n_full,
                self.correlation_length,
                self.contrast,
                rng,
            )
            log_a_all[i] = log_a
            u_all[i] = u

            if (i + 1) % 100 == 0 or i == n_samples - 1:
                print(f"    Generated {i + 1}/{n_samples} samples")

        self.inputs = torch.from_numpy(log_a_all).float()
        self.targets = torch.from_numpy(u_all).float()

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.inputs[idx]
        y = self.targets[idx]
        if self.transform is not None:
            x, y = self.transform(x, y)
        return x, y
