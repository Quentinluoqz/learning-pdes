"""Standardized plotting functions for experiment result analysis.

Each function takes result data and produces a publication-ready figure
saved to disk.  All functions use matplotlib with a consistent style.

Figures produced
----------------
- Error vs. data size (Experiment B)
- Error vs. resolution shift (Experiment C)
- Error vs. noise level (Experiment E)
- Accuracy–speed Pareto plot (Experiment F)
- Training curves (loss vs. epoch)
- Sample predictions (input, prediction, ground truth, error)

Usage::

    from src.evaluation.plots import plot_error_vs_data
    plot_error_vs_data(results, save_path="figures/error_vs_data.pdf")
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import matplotlib.pyplot as plt
import numpy as np
from torch import Tensor

# ---------------------------------------------------------------------------
# Consistent style
# ---------------------------------------------------------------------------

_STYLE = {
    "figure.figsize": (6, 4),
    "figure.dpi": 150,
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "legend.framealpha": 0.8,
}

MODEL_COLORS = {
    "fno": "#1f77b4",
    "fno1d": "#1f77b4",
    "fno2d": "#1f77b4",
    "FNO (native)": "#1f77b4",
    "deeponet": "#ff7f0e",
    "unet": "#2ca02c",
    "U-Net (interp)": "#2ca02c",
}


def _apply_style() -> None:
    plt.rcParams.update(_STYLE)


# ---------------------------------------------------------------------------
# Experiment result plots
# ---------------------------------------------------------------------------


def plot_error_vs_data(
    results: dict[str, dict[float, float]],
    metric: str = "relative_l2",
    save_path: str | Path = "figures/error_vs_data.pdf",
    title: Optional[str] = None,
    yerr: Optional[dict[str, dict[float, float]]] = None,
    x_label: str = "Training set fraction",
) -> None:
    """Plot test error vs. training set size for multiple models.

    Args:
        results: Nested dict ``{model_name: {fraction: error_value}}``.
            Example::

                {
                    "fno1d":    {0.05: 0.15, 0.10: 0.08, 0.25: 0.03, 1.0: 0.01},
                    "deeponet": {0.05: 0.22, 0.10: 0.12, 0.25: 0.05, 1.0: 0.02},
                }

        metric: Name of the metric being plotted (for y-axis label).
        save_path: Output file path (PDF, PNG, etc.).
        title: Optional plot title.
        yerr: Optional nested dict ``{model_name: {fraction: error_bar}}``.
        x_label: Reader-facing label for the ordered data-size axis.
    """
    _apply_style()
    fig, ax = plt.subplots()

    for model_name, frac_to_err in results.items():
        fracs = sorted(frac_to_err.keys())
        errs = [frac_to_err[f] for f in fracs]
        color = MODEL_COLORS.get(model_name, None)
        model_yerr = None
        if yerr is not None:
            err_lookup = yerr.get(model_name, {})
            err_values = [err_lookup.get(f) for f in fracs]
            if any(err is not None for err in err_values):
                model_yerr = [0.0 if err is None else err for err in err_values]

        if model_yerr is None:
            ax.plot(fracs, errs, "o-", label=model_name, color=color, linewidth=2, markersize=6)
        else:
            ax.errorbar(
                fracs,
                errs,
                yerr=model_yerr,
                fmt="o-",
                label=model_name,
                color=color,
                linewidth=2,
                markersize=6,
                capsize=3,
            )

    ax.set_xlabel(x_label)
    ax.set_ylabel(metric.replace("_", " ").title())
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.legend()
    if title:
        ax.set_title(title)

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_error_vs_resolution(
    results: dict[str, dict[int, float]],
    metric: str = "relative_l2",
    save_path: str | Path = "figures/error_vs_resolution.pdf",
    title: Optional[str] = None,
    yerr: Optional[dict[str, dict[int, float]]] = None,
) -> None:
    """Plot test error vs. evaluation resolution for multiple models.

    Args:
        results: Nested dict ``{model_name: {resolution: error_value}}``.
            Models are trained on a fixed coarse resolution and tested
            on increasing fine resolutions.
        metric: Metric name for the y-axis label.
        save_path: Output file path.
        title: Optional plot title.
        yerr: Optional nested dict ``{model_name: {resolution: error_bar}}``.
    """
    _apply_style()
    fig, ax = plt.subplots()

    for model_name, res_to_err in results.items():
        resolutions = sorted(res_to_err.keys())
        errs = [res_to_err[r] for r in resolutions]
        color = MODEL_COLORS.get(model_name, None)
        model_yerr = None
        if yerr is not None:
            err_lookup = yerr.get(model_name, {})
            err_values = [err_lookup.get(r) for r in resolutions]
            if any(err is not None for err in err_values):
                model_yerr = [0.0 if err is None else err for err in err_values]

        if model_yerr is None:
            ax.plot(
                resolutions,
                errs,
                "o-",
                label=model_name,
                color=color,
                linewidth=2,
                markersize=6,
            )
        else:
            ax.errorbar(
                resolutions,
                errs,
                yerr=model_yerr,
                fmt="o-",
                label=model_name,
                color=color,
                linewidth=2,
                markersize=6,
                capsize=3,
            )

    ax.set_xlabel("Test resolution")
    ax.set_ylabel(metric.replace("_", " ").title())
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.legend()
    if title:
        ax.set_title(title)

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_error_vs_noise(
    results: dict[str, dict[float, float]],
    metric: str = "relative_l2",
    save_path: str | Path = "figures/error_vs_noise.pdf",
    title: Optional[str] = None,
) -> None:
    """Plot test error vs. noise level for multiple models.

    Args:
        results: Nested dict ``{model_name: {noise_std: error_value}}``.
        metric: Metric name for the y-axis label.
        save_path: Output file path.
        title: Optional plot title.
    """
    _apply_style()
    fig, ax = plt.subplots()

    for model_name, noise_to_err in results.items():
        noise_levels = sorted(noise_to_err.keys())
        errs = [noise_to_err[n] for n in noise_levels]
        color = MODEL_COLORS.get(model_name, None)
        ax.plot(noise_levels, errs, "o-", label=model_name, color=color, linewidth=2, markersize=6)

    ax.set_xlabel("Noise std (σ)")
    ax.set_ylabel(metric.replace("_", " ").title())
    ax.set_yscale("log")
    ax.legend()
    if title:
        ax.set_title(title)

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_accuracy_speed_pareto(
    results: list[dict[str, Any]],
    save_path: str | Path = "figures/pareto.pdf",
    title: Optional[str] = None,
) -> None:
    """Scatter plot of accuracy vs. inference time (Pareto front).

    Args:
        results: List of dicts, each with keys:
            - ``"model"``: Model name string.
            - ``"relative_l2"``: Test error.
            - ``"mean_ms"``: Mean inference time in ms.
            - ``"param_count"``: Number of parameters (used for marker size).
        save_path: Output file path.
        title: Optional plot title.
    """
    _apply_style()
    fig, ax = plt.subplots()

    for r in results:
        color = MODEL_COLORS.get(r["model"], "gray")
        size = max(30, r.get("param_count", 1000) / 1000)  # scale marker
        ax.scatter(
            r["mean_ms"],
            r["relative_l2"],
            s=size,
            label=r["model"],
            color=color,
            alpha=0.8,
            edgecolors="black",
        )

    ax.set_xlabel("Inference time (ms)")
    ax.set_ylabel("Relative L2 error")
    ax.set_xscale("log")
    ax.set_yscale("log")

    # Deduplicate legend
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys())

    if title:
        ax.set_title(title)

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(
    metrics_history: list[dict[str, Any]],
    save_path: str | Path = "figures/training_curves.pdf",
    title: Optional[str] = None,
) -> None:
    """Plot training and validation loss curves from a metrics history.

    Args:
        metrics_history: List of dicts with keys ``"epoch"``, ``"train_loss"``,
            ``"val_loss"`` (as saved by ``Trainer``).
        save_path: Output file path.
        title: Optional plot title.
    """
    _apply_style()
    fig, ax = plt.subplots()

    epochs = [r["epoch"] for r in metrics_history]
    train_losses = [r["train_loss"] for r in metrics_history]
    val_losses = [r["val_loss"] for r in metrics_history]

    ax.plot(epochs, train_losses, label="Train", linewidth=1.5)
    ax.plot(epochs, val_losses, label="Validation", linewidth=1.5)

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_yscale("log")
    ax.legend()
    if title:
        ax.set_title(title)

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_sample_predictions(
    inputs: Tensor,
    predictions: Tensor,
    targets: Tensor,
    n_samples: int = 4,
    save_path: str | Path = "figures/sample_predictions.pdf",
    title: Optional[str] = None,
) -> None:
    """Visualize model predictions alongside ground truth.

    For each sample, shows: input, prediction, ground truth, and absolute error.
    Supports both 1-D (line plots) and 2-D (heatmap) fields.

    Args:
        inputs:     ``(N, *spatial)`` input fields.
        predictions: ``(N, *spatial)`` predicted fields.
        targets:    ``(N, *spatial)`` ground-truth fields.
        n_samples:  Number of samples to plot.
        save_path:  Output file path.
        title:      Optional super-title.
    """
    _apply_style()
    n_samples = min(n_samples, inputs.shape[0])
    spatial_dim = inputs.ndim - 1

    if spatial_dim == 1:
        _plot_1d_samples(inputs, predictions, targets, n_samples, save_path, title)
    elif spatial_dim == 2:
        _plot_2d_samples(inputs, predictions, targets, n_samples, save_path, title)
    else:
        raise ValueError(f"Unsupported spatial dimensionality: {spatial_dim}")


def _plot_1d_samples(
    inputs: Tensor,
    predictions: Tensor,
    targets: Tensor,
    n: int,
    save_path: str | Path,
    title: Optional[str],
) -> None:
    fig, axes = plt.subplots(n, 3, figsize=(12, 3 * n), squeeze=False)
    for i in range(n):
        x = np.linspace(0, 1, inputs.shape[-1])
        axes[i, 0].plot(x, inputs[i].numpy(), "b-")
        axes[i, 0].set_ylabel(f"Sample {i}")
        if i == 0:
            axes[i, 0].set_title("Input")
        axes[i, 1].plot(x, targets[i].numpy(), "g-", label="Truth")
        axes[i, 1].plot(x, predictions[i].numpy(), "r--", label="Pred")
        if i == 0:
            axes[i, 1].set_title("Prediction vs Truth")
        axes[i, 2].plot(x, (predictions[i] - targets[i]).abs().numpy(), "k-")
        if i == 0:
            axes[i, 2].set_title("Absolute Error")
    if title:
        fig.suptitle(title, fontsize=13)
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def _plot_2d_samples(
    inputs: Tensor,
    predictions: Tensor,
    targets: Tensor,
    n: int,
    save_path: str | Path,
    title: Optional[str],
) -> None:
    fig, axes = plt.subplots(n, 4, figsize=(16, 3.5 * n), squeeze=False)
    col_titles = ["Input", "Truth", "Prediction", "Error"]
    for i in range(n):
        vmin = targets[i].min().item()
        vmax = targets[i].max().item()
        axes[i, 0].imshow(inputs[i].numpy(), cmap="viridis")
        axes[i, 1].imshow(targets[i].numpy(), cmap="viridis", vmin=vmin, vmax=vmax)
        axes[i, 2].imshow(predictions[i].numpy(), cmap="viridis", vmin=vmin, vmax=vmax)
        axes[i, 3].imshow((predictions[i] - targets[i]).abs().numpy(), cmap="hot")
        axes[i, 0].set_ylabel(f"Sample {i}")
    for j, t in enumerate(col_titles):
        axes[0, j].set_title(t)
    if title:
        fig.suptitle(title, fontsize=13)
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
