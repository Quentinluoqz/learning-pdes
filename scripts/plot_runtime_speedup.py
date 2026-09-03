#!/usr/bin/env python3
# ruff: noqa: E402, I001
"""Plot solver/model speedup against resolution from runtime benchmark JSON.

Chart contract
--------------
Question: how does per-sample solver/model speedup scale with spatial
resolution for each PDE?
Form: static multi-series line/marker chart with log2 x and log y axes.
Grain: one validated runtime benchmark per checkpoint; duplicate PDE-resolution
rows are aggregated as mean +/- population std.  A PDE with one resolution is
shown as a marker only, so the chart does not imply an unmeasured trend.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PDE_STYLE = {
    "darcy_2d": {"label": "Darcy 2D", "color": "#2563A8", "marker": "o"},
    "burgers_1d": {"label": "Burgers 1D", "color": "#D97706", "marker": "s"},
    "navier_stokes_2d": {
        "label": "Navier–Stokes 2D",
        "color": "#6B7D2A",
        "marker": "^",
    },
}


def _load_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(value, dict) or "solver" not in value or "speedup" not in value:
        return None
    return value


def _input_paths(paths: Iterable[Path]) -> list[Path]:
    found: set[Path] = set()
    for path in paths:
        if path.is_file():
            found.add(path)
        elif path.is_dir():
            found.update(path.rglob("*.json"))
    return sorted(found)


def collect_speedup_rows(
    paths: Iterable[Path], *, device: str = "cuda", batch_size: int = 1
) -> list[dict[str, Any]]:
    batch_key = f"batch_{batch_size}"
    rows: list[dict[str, Any]] = []
    for path in _input_paths(paths):
        report = _load_json(path)
        if report is None:
            continue
        speedup = report.get("speedup", {}).get(device, {}).get(batch_key)
        resolution = report.get("resolution")
        pde = report.get("pde")
        if not isinstance(speedup, (int, float)) or not math.isfinite(speedup) or speedup <= 0:
            continue
        if not isinstance(resolution, int) or resolution <= 0 or pde not in PDE_STYLE:
            continue
        rows.append(
            {
                "pde": pde,
                "resolution": resolution,
                "speedup": float(speedup),
                "device": device,
                "batch_size": batch_size,
                "source": str(path),
                "benchmark_id": report.get("benchmark_id"),
            }
        )
    return rows


def summarize_rows(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["pde"], row["resolution"])].append(row)
    summary: list[dict[str, Any]] = []
    for (pde, resolution), group in sorted(grouped.items()):
        values = np.asarray([row["speedup"] for row in group], dtype=float)
        summary.append(
            {
                "pde": pde,
                "resolution": resolution,
                "speedup_mean": float(values.mean()),
                "speedup_std": float(values.std()),
                "n": len(group),
                "sources": [row["source"] for row in group],
            }
        )
    return summary


def plot_runtime_speedup(
    rows: Sequence[dict[str, Any]],
    output_stem: Path,
    *,
    device: str,
    batch_size: int,
) -> list[dict[str, Any]]:
    summary = summarize_rows(rows)
    if not summary:
        raise ValueError(
            f"No positive {device}/batch={batch_size} speedups found in the supplied JSON"
        )

    fig, ax = plt.subplots(figsize=(7.6, 4.8), constrained_layout=True)
    all_resolutions: set[int] = set()
    for pde, style in PDE_STYLE.items():
        pde_rows = [row for row in summary if row["pde"] == pde]
        if not pde_rows:
            continue
        resolutions = np.asarray([row["resolution"] for row in pde_rows])
        means = np.asarray([row["speedup_mean"] for row in pde_rows])
        stds = np.asarray([row["speedup_std"] for row in pde_rows])
        all_resolutions.update(int(value) for value in resolutions)
        linestyle = "-" if len(pde_rows) > 1 else "none"
        ax.errorbar(
            resolutions,
            means,
            yerr=stds if np.any(stds > 0) else None,
            label=style["label"],
            color=style["color"],
            marker=style["marker"],
            markerfacecolor="white",
            markeredgewidth=1.8,
            linewidth=2.0,
            linestyle=linestyle,
            capsize=3,
        )

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(sorted(all_resolutions), labels=[str(value) for value in sorted(all_resolutions)])
    ax.set_xlabel("Spatial resolution")
    ax.set_ylabel("Speedup over repository reference solver (×)")
    ax.set_title(
        "Solver-to-model runtime speedup by resolution",
        loc="left",
        weight="bold",
        pad=30,
    )
    ax.text(
        0.0,
        1.012,
        f"Model device: {device.upper()} · batch size: {batch_size} · per-sample wall time",
        transform=ax.transAxes,
        fontsize=9,
        color="#4B5563",
        va="bottom",
    )
    ax.grid(True, which="major", color="#D1D5DB", linewidth=0.8, alpha=0.75)
    ax.grid(True, which="minor", axis="y", color="#E5E7EB", linewidth=0.5, alpha=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="best")
    ax.text(
        0.0,
        -0.19,
        "Speedups are relative to this repository's reference solvers, not industrial solvers.",
        transform=ax.transAxes,
        fontsize=8.5,
        color="#6B7280",
    )

    output_stem.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".pdf"):
        fig.savefig(output_stem.with_suffix(suffix), dpi=180, bbox_inches="tight")
    plt.close(fig)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plot runtime speedup versus resolution")
    parser.add_argument(
        "inputs",
        nargs="*",
        type=Path,
        default=[Path("results/runtime_speedup_v1")],
        help="Runtime JSON files or directories",
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/runtime_speedup_v1/speedup_vs_resolution"),
        help="Output path without extension",
    )
    args = parser.parse_args(argv)

    rows = collect_speedup_rows(args.inputs, device=args.device, batch_size=args.batch_size)
    summary = plot_runtime_speedup(
        rows,
        args.output,
        device=args.device,
        batch_size=args.batch_size,
    )
    summary_path = args.output.parent / "runtime_speedup_summary.json"
    summary_payload = {
        "device": args.device,
        "batch_size": args.batch_size,
        "n_benchmarks": len(rows),
        "rows": summary,
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.output.with_suffix('.png')}")
    print(f"Saved {args.output.with_suffix('.pdf')}")
    print(f"Saved {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
