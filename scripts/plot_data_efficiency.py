#!/usr/bin/env python3
"""Plot data-efficiency ablation results.

Reads summary.csv from the data-efficiency experiment and generates:
    1. Error vs training size (mean ± std over seeds) per PDE
    2. Bar charts at each data size
    3. Combined Pareto: accuracy vs inference time

Usage:
    python scripts/plot_data_efficiency.py
    python scripts/plot_data_efficiency.py --csv results/data_efficiency/summary.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLORS = {
    "fno1d": "#2171b5",
    "fno2d": "#2171b5",
    "deeponet": "#cb181d",
    "unet1d": "#238b45",
    "unet2d": "#238b45",
}
MARKERS = {
    "fno1d": "o",
    "fno2d": "o",
    "deeponet": "s",
    "unet1d": "^",
    "unet2d": "^",
}

NICE_NAMES = {
    "fno1d": "FNO-1D",
    "fno2d": "FNO-2D",
    "deeponet": "DeepONet",
    "unet1d": "U-Net",
    "unet2d": "U-Net",
}


def get_style(model: str) -> dict:
    return {
        "color": COLORS.get(model, "gray"),
        "marker": MARKERS.get(model, "x"),
        "label": NICE_NAMES.get(model, model),
    }


def plot_error_vs_n(
    df: pd.DataFrame,
    pde: str,
    metric: str,
    save_path: Path,
) -> None:
    """Plot error vs training size with error bars (std over seeds)."""
    sub = df[df["pde"] == pde]
    models = sub["model"].unique()
    sizes = sorted(sub["train_size"].unique())

    fig, ax = plt.subplots(figsize=(7, 5))

    for model in models:
        m_sub = sub[sub["model"] == model]
        means = []
        stds = []
        for n in sizes:
            vals = m_sub[m_sub["train_size"] == n][metric].values
            means.append(np.mean(vals))
            stds.append(np.std(vals))

        style = get_style(model)
        ax.errorbar(sizes, means, yerr=stds, **style, capsize=4, lw=2, markersize=8)

    ax.set_xlabel("Training set size", fontsize=12)
    ylabel = {
        "relative_l2": "Relative L2 error",
        "mse": "MSE",
        "mae": "MAE",
    }.get(metric, metric)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title(f"{pde}: {ylabel} vs training size", fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(save_path.with_suffix(".png"), dpi=150)
    fig.savefig(save_path.with_suffix(".pdf"))
    plt.close(fig)


def plot_combined(
    df: pd.DataFrame,
    save_path: Path,
) -> None:
    """Combined plot: one panel per PDE, error vs N."""
    pdes = df["pde"].unique()
    fig, axes = plt.subplots(1, len(pdes), figsize=(7 * len(pdes), 5), constrained_layout=True)
    if len(pdes) == 1:
        axes = [axes]

    for ax, pde in zip(axes, pdes):
        sub = df[df["pde"] == pde]
        models = sub["model"].unique()
        sizes = sorted(sub["train_size"].unique())

        for model in models:
            m_sub = sub[sub["model"] == model]
            means, stds = [], []
            for n in sizes:
                vals = m_sub[m_sub["train_size"] == n]["relative_l2"].values
                means.append(np.mean(vals))
                stds.append(np.std(vals))

            style = get_style(model)
            ax.errorbar(sizes, means, yerr=stds, **style, capsize=4, lw=2, markersize=8)

        ax.set_xlabel("Training set size", fontsize=12)
        ax.set_ylabel("Relative L2 error", fontsize=12)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(pde, fontsize=13)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3, which="both")

    fig.suptitle("Data efficiency: error vs training set size", fontsize=14, y=1.02)
    fig.savefig(save_path.with_suffix(".png"), dpi=150, bbox_inches="tight")
    fig.savefig(save_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_train_time(
    df: pd.DataFrame,
    save_path: Path,
) -> None:
    """Bar chart of training time vs data size, grouped by model."""
    pdes = df["pde"].unique()
    fig, axes = plt.subplots(1, len(pdes), figsize=(7 * len(pdes), 5), constrained_layout=True)
    if len(pdes) == 1:
        axes = [axes]

    for ax, pde in zip(axes, pdes):
        sub = df[df["pde"] == pde]
        models = sorted(sub["model"].unique())
        sizes = sorted(sub["train_size"].unique())

        x = np.arange(len(sizes))
        width = 0.8 / len(models)

        for i, model in enumerate(models):
            m_sub = sub[sub["model"] == model]
            times = []
            for n in sizes:
                vals = m_sub[m_sub["train_size"] == n]["train_time_sec"].values
                times.append(np.mean(vals) if len(vals) > 0 else 0)

            color = COLORS.get(model, f"C{i}")
            ax.bar(
                x + i * width,
                times,
                width,
                label=NICE_NAMES.get(model, model),
                color=color,
                alpha=0.7,
                edgecolor="black",
            )

        ax.set_xticks(x + width * (len(models) - 1) / 2)
        ax.set_xticklabels(sizes)
        ax.set_xlabel("Training set size")
        ax.set_ylabel("Training time (s)")
        ax.set_title(f"{pde}: training time")
        ax.legend(fontsize=9)
        ax.grid(True, axis="y", alpha=0.3)

    fig.suptitle("Training time vs data size", fontsize=14, y=1.02)
    fig.savefig(save_path.with_suffix(".png"), dpi=150, bbox_inches="tight")
    fig.savefig(save_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Plot data-efficiency ablation results")
    parser.add_argument("--csv", type=str, default="results/data_efficiency/summary.csv")
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.exists():
        print(f"CSV not found: {csv_path}")
        print("Run scripts/run_data_efficiency.py first.")
        return

    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} rows from {csv_path}")
    print(f"PDEs: {df['pde'].unique()}")
    print(f"Models: {df['model'].unique()}")
    print(f"Sizes: {sorted(df['train_size'].unique())}")

    out_dir = Path(args.output_dir) if args.output_dir else csv_path.parent / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Per-PDE plots
    for pde in df["pde"].unique():
        for metric in ["relative_l2", "mse", "mae"]:
            plot_error_vs_n(df, pde, metric, out_dir / f"{pde}_{metric}_vs_n")

    # Combined plot
    plot_combined(df, out_dir / "combined_rel_l2")

    # Training time
    plot_train_time(df, out_dir / "training_time")

    print(f"\nPlots saved to {out_dir}/")
    for p in sorted(out_dir.glob("*.png")):
        print(f"  {p.name}")


if __name__ == "__main__":
    main()
