"""Grouped summary statistics for experiment sweeps."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np


def fit_power_law(x: list[float] | np.ndarray, y: list[float] | np.ndarray) -> dict[str, float]:
    """Fit ``y = coefficient * x ** (-exponent)`` in log-log space.

    The returned ``r_squared`` is computed in log space, matching the linear
    regression used to estimate the scaling exponent.  Inputs must contain at
    least two finite, positive points and at least two distinct x values.
    """
    x_values = np.asarray(x, dtype=float)
    y_values = np.asarray(y, dtype=float)
    if x_values.ndim != 1 or y_values.ndim != 1 or x_values.size != y_values.size:
        raise ValueError("x and y must be one-dimensional arrays of equal length")
    if x_values.size < 2:
        raise ValueError("power-law fitting requires at least two points")
    if not np.all(np.isfinite(x_values)) or not np.all(np.isfinite(y_values)):
        raise ValueError("power-law fitting requires finite values")
    if np.any(x_values <= 0) or np.any(y_values <= 0):
        raise ValueError("power-law fitting requires strictly positive values")
    if np.unique(x_values).size < 2:
        raise ValueError("power-law fitting requires at least two distinct x values")

    log_x = np.log(x_values)
    log_y = np.log(y_values)
    slope, intercept = np.polyfit(log_x, log_y, deg=1)
    fitted = slope * log_x + intercept
    residual_sum = float(np.sum((log_y - fitted) ** 2))
    total_sum = float(np.sum((log_y - np.mean(log_y)) ** 2))
    r_squared = 1.0 if total_sum == 0.0 and residual_sum == 0.0 else 1.0 - residual_sum / total_sum
    return {
        "exponent": float(-slope),
        "coefficient": float(np.exp(intercept)),
        "r_squared": float(r_squared),
        "slope": float(slope),
        "n_points": int(x_values.size),
    }


def _metric_value(result: dict[str, Any], metric: str) -> float | None:
    """Return a finite scalar metric value from a run result, if present."""
    value = result.get(metric)
    if value is None and isinstance(result.get("metrics"), dict):
        value = result["metrics"].get(metric)
    if value is None:
        return None

    try:
        scalar = float(value)
    except (TypeError, ValueError):
        return None
    return scalar if np.isfinite(scalar) else None


def group_metrics(
    results: list[dict],
    group_by: list[str],
    metric: str,
) -> list[dict]:
    """Aggregate a scalar metric by override keys.

    Args:
        results: Entries from ``aggregated_results.json``. Each entry may include
            ``_overrides`` with the sweep-axis values for that run.
        group_by: Override keys that define a group, for example
            ``["data.pde", "model.name"]``.
        metric: Scalar metric key to aggregate, for example ``"relative_l2"``.

    Returns:
        One row per group with the group key values plus ``n``, ``mean``,
        ``std``, ``ci95_low``, and ``ci95_high``. Single-run groups report
        ``None`` for ``std`` and CI fields.
    """
    grouped: dict[tuple[Any, ...], list[float]] = defaultdict(list)
    group_values: dict[tuple[Any, ...], dict[str, Any]] = {}

    for result in results:
        value = _metric_value(result, metric)
        if value is None:
            continue

        overrides = result.get("_overrides", {})
        key = tuple(overrides.get(name) for name in group_by)
        grouped[key].append(value)
        group_values.setdefault(
            key,
            {name: overrides.get(name) for name in group_by},
        )

    rng = np.random.default_rng(0)
    rows: list[dict] = []
    for key in sorted(grouped, key=lambda item: tuple("" if v is None else str(v) for v in item)):
        values = np.asarray(grouped[key], dtype=float)
        n = int(values.size)
        row: dict[str, Any] = {
            **group_values[key],
            "n": n,
            "mean": float(np.mean(values)),
            "std": None,
            "ci95_low": None,
            "ci95_high": None,
        }

        if n > 1:
            bootstrap_indices = rng.integers(0, n, size=(1000, n))
            bootstrap_means = values[bootstrap_indices].mean(axis=1)
            ci95_low, ci95_high = np.percentile(bootstrap_means, [2.5, 97.5])
            row.update(
                {
                    "std": float(np.std(values, ddof=1)),
                    "ci95_low": float(ci95_low),
                    "ci95_high": float(ci95_high),
                }
            )

        rows.append(row)

    return rows
