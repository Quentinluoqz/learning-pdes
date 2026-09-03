#!/usr/bin/env python3
"""Plot Experiment I resolution-scaling results.

Outputs:
    1. Relative L2 vs eval resolution for 64-trained FNO/native and U-Net/interp.
    2. Training wall-clock and GPU-hours vs training resolution, with log-log slopes.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.plots import plot_error_vs_resolution

MODEL_STYLE = {
    "fno": {"label": "FNO", "color": "#1f77b4", "marker": "o"},
    "unet": {"label": "U-Net", "color": "#2ca02c", "marker": "s"},
}


def _load_json(path: Path) -> dict[str, Any]:
    with open(path) as f:
        return json.load(f)


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with open(path) as f:
        return yaml.safe_load(f) or {}


def _number(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    match = re.search(r"-?\d+(?:\.\d+)?", str(value))
    return float(match.group(0)) if match else None


def _std(values: list[float]) -> float:
    return float(np.std(values)) if len(values) > 1 else 0.0


def _model_family(row: dict[str, Any]) -> str:
    name = str(row.get("model_name") or row.get("model") or "").lower()
    impl = str(row.get("model_impl") or "").lower()
    if name == "fno" or impl.startswith("fno"):
        return "fno"
    if name == "unet" or impl == "unet":
        return "unet"
    return name or impl or "unknown"


def _resolution_from_run_id(run_id: str | None) -> int | None:
    if not run_id:
        return None
    match = re.search(r"_res(\d+)_", run_id)
    return int(match.group(1)) if match else None


def _metadata_for_run(run_dir: Path) -> dict[str, Any]:
    results_path = run_dir / "results.json"
    results = _load_json(results_path) if results_path.exists() else {}
    snapshot = _load_yaml(run_dir / "config_snapshot.yaml")
    data = snapshot.get("data", {}) if isinstance(snapshot.get("data"), dict) else {}
    model = snapshot.get("model", {}) if isinstance(snapshot.get("model"), dict) else {}

    train_resolution = (
        results.get("train_resolution")
        or data.get("resolution")
        or _resolution_from_run_id(results.get("run_id") or run_dir.name)
    )
    return {
        "run_id": results.get("run_id") or run_dir.name,
        "model_name": results.get("model_name") or model.get("name"),
        "model_impl": results.get("model_impl"),
        "train_resolution": int(train_resolution) if train_resolution is not None else None,
        "wall_seconds": (
            _number((results.get("run_meta") or {}).get("wall_seconds"))
            or _number(results.get("total_time_sec"))
        ),
    }


def _eval_label(model: str, protocol: str) -> str:
    if model == "fno":
        return "FNO (native)"
    if model == "unet":
        return "U-Net (interp)"
    return f"{model} ({protocol})"


def collect_eval_rows(exp_dir: Path, train_resolution: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    # Manifest-bound evaluations live under
    # ``<run>/evaluations/<evaluation-name>/eval_res_*.json``.  Keep the
    # recursive search compatible with the earlier direct ``<run>/eval...``
    # layout, while letting the artifact's checkpoint provenance identify the
    # true source run for legacy metadata fallbacks.
    for path in sorted(exp_dir.rglob("eval_res_*.json")):
        row = _load_json(path)
        provenance = row.get("checkpoint_provenance")
        source_results = (
            provenance.get("source_results_path") if isinstance(provenance, dict) else None
        )
        source_run_dir = Path(source_results).parent if source_results else path.parent
        meta = _metadata_for_run(source_run_dir)
        for key, value in meta.items():
            if row.get(key) is None:
                row[key] = value
        if row.get("train_resolution") is None:
            continue
        if int(row["train_resolution"]) != train_resolution:
            continue
        if (
            row.get("eval_resolution") is None
            or row.get("relative_l2", row.get("relative_l2_mean")) is None
        ):
            continue
        row["eval_resolution"] = int(row["eval_resolution"])
        row["relative_l2"] = float(row.get("relative_l2", row.get("relative_l2_mean")))
        row["model_family"] = _model_family(row)
        rows.append(row)
    return rows


def plot_zero_shot_error(rows: list[dict[str, Any]], out_dir: Path) -> None:
    grouped: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        label = _eval_label(row["model_family"], str(row.get("protocol", "")))
        grouped[label][row["eval_resolution"]].append(row["relative_l2"])

    means = {
        label: {res: float(np.mean(values)) for res, values in res_map.items()}
        for label, res_map in grouped.items()
    }
    stds = {
        label: {res: _std(values) for res, values in res_map.items()}
        for label, res_map in grouped.items()
    }
    if not means:
        print("No eval_res_*.json rows found for the requested train resolution.")
        return

    for suffix in [".png", ".pdf"]:
        plot_error_vs_resolution(
            means,
            yerr=stds,
            save_path=out_dir / f"zero_shot_error_vs_eval_resolution{suffix}",
            title="Zero-shot super-resolution on Darcy 2D",
        )


def _ledger_rows(ledger_path: Path, exp_dir: Path) -> list[dict[str, Any]]:
    if ledger_path.exists():
        ledger = _load_json(ledger_path)
        return list(ledger.get("runs", []))

    rows = []
    for results_path in sorted(exp_dir.glob("*/results.json")):
        results = _load_json(results_path)
        wall = _number((results.get("run_meta") or {}).get("wall_seconds"))
        wall = wall if wall is not None else _number(results.get("total_time_sec"))
        rows.append(
            {
                "run_id": results.get("run_id") or results_path.parent.name,
                "wall_seconds": wall,
                "gpu_hours": wall / 3600.0 if wall is not None else None,
                "results_path": str(results_path),
            }
        )
    return rows


def collect_cost_rows(exp_dir: Path, ledger_path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for ledger_row in _ledger_rows(ledger_path, exp_dir):
        results_path = ledger_row.get("results_path")
        run_dir = Path(results_path).parent if results_path else exp_dir / str(ledger_row["run_id"])
        meta = _metadata_for_run(run_dir)
        train_resolution = meta.get("train_resolution") or _resolution_from_run_id(
            ledger_row["run_id"]
        )
        wall_seconds = _number(ledger_row.get("wall_seconds")) or meta.get("wall_seconds")
        gpu_hours = _number(ledger_row.get("gpu_hours"))
        if gpu_hours is None and wall_seconds is not None:
            gpu_hours = wall_seconds / 3600.0
        if train_resolution is None or wall_seconds is None or gpu_hours is None:
            continue
        model_family = _model_family(meta)
        rows.append(
            {
                "model_family": model_family,
                "train_resolution": int(train_resolution),
                "wall_seconds": float(wall_seconds),
                "gpu_hours": float(gpu_hours),
            }
        )
    return rows


def _group_cost(
    rows: list[dict[str, Any]],
    metric: str,
) -> dict[str, dict[int, tuple[float, float]]]:
    grouped: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        grouped[row["model_family"]][row["train_resolution"]].append(float(row[metric]))
    return {
        model: {res: (float(np.mean(values)), _std(values)) for res, values in res_map.items()}
        for model, res_map in grouped.items()
    }


def _fit_alpha(res_to_mean: dict[int, tuple[float, float]]) -> float | None:
    points = [(res, mean) for res, (mean, _) in sorted(res_to_mean.items()) if mean > 0]
    if len(points) < 2:
        return None
    x = np.log([point[0] for point in points])
    y = np.log([point[1] for point in points])
    return float(np.polyfit(x, y, deg=1)[0])


def _plot_cost_panel(
    ax: plt.Axes,
    grouped: dict[str, dict[int, tuple[float, float]]],
    metric: str,
    ylabel: str,
) -> None:
    for model, res_map in sorted(grouped.items()):
        resolutions = sorted(res_map)
        means = [res_map[res][0] for res in resolutions]
        stds = [res_map[res][1] for res in resolutions]
        style = MODEL_STYLE.get(model, {"label": model, "color": None, "marker": "o"})
        alpha = _fit_alpha(res_map)
        label = style["label"] if alpha is None else f"{style['label']} (alpha={alpha:.2f})"
        ax.errorbar(
            resolutions,
            means,
            yerr=stds,
            label=label,
            color=style["color"],
            marker=style["marker"],
            linewidth=2,
            markersize=6,
            capsize=3,
        )

    ax.set_xlabel("Training resolution")
    ax.set_ylabel(ylabel)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3, which="both")
    ax.legend()


def plot_cost_scaling(rows: list[dict[str, Any]], out_dir: Path) -> None:
    if not rows:
        print("No cost rows found. Run training and harvest_usage.py first.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    _plot_cost_panel(
        axes[0],
        _group_cost(rows, "wall_seconds"),
        "wall_seconds",
        "Wall-clock seconds per run",
    )
    _plot_cost_panel(
        axes[1],
        _group_cost(rows, "gpu_hours"),
        "gpu_hours",
        "GPU-hours per run",
    )
    fig.suptitle("Training cost scaling with resolution", y=1.03)
    for suffix in [".png", ".pdf"]:
        fig.savefig(out_dir / f"training_cost_scaling{suffix}", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot resolution scaling results")
    parser.add_argument("--exp", default="exp_i_resolution_scaling")
    parser.add_argument("--results-root", default="results")
    parser.add_argument("--train-resolution", type=int, default=64)
    parser.add_argument("--ledger", default=None, help="Path to compute_ledger.json")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    exp_dir = Path(args.results_root) / args.exp
    out_dir = Path(args.output_dir) if args.output_dir else exp_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = Path(args.ledger) if args.ledger else exp_dir / "compute_ledger.json"

    eval_rows = collect_eval_rows(exp_dir, args.train_resolution)
    plot_zero_shot_error(eval_rows, out_dir)

    cost_rows = collect_cost_rows(exp_dir, ledger_path)
    plot_cost_scaling(cost_rows, out_dir)

    print(f"Figures saved to {out_dir}")


if __name__ == "__main__":
    main()
