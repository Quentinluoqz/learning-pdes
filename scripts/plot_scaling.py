#!/usr/bin/env python3
"""Validate and plot a reproducible DDP strong-scaling matrix.

By default this tool refuses anything other than the full ``g1/g2/g4 ×
seed0/1/2`` matrix with one invariant protocol and hardware platform.  The
``--allow-partial`` escape hatch accepts only a complete prefix: g1 alone, or
g1+g2 with every seed.  A g1+g2 report may show paired two-GPU efficiency, but
remains visibly partial until g4 is authorised and measured.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EXPECTED_WORLD_SIZES = {1, 2, 4}
EXPECTED_SEEDS = {0, 1, 2}
ALLOWED_PARTIAL_PREFIXES = ({1}, {1, 2})


def _load_json(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _number(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    match = re.search(r"-?\d+(?:\.\d+)?", str(value))
    return float(match.group(0)) if match else None


def _result_paths(paths: Iterable[Path]) -> list[Path]:
    results: list[Path] = []
    for path in paths:
        if path.is_file() and path.name == "results.json":
            results.append(path)
        elif path.is_dir():
            results.extend(sorted(path.rglob("results.json")))
    return sorted(set(results))


def _throughput(results: dict[str, Any], results_path: Path) -> float | None:
    value = _number(results.get("samples_per_sec"))
    if value is not None:
        return value
    metrics_path = results_path.parent / "metrics.json"
    if not metrics_path.exists():
        return None
    metrics = _load_json(metrics_path)
    values = [
        _number(record.get("samples_per_sec")) for record in metrics if isinstance(record, dict)
    ]
    finite = [value for value in values if value is not None]
    return float(np.mean(finite)) if finite else None


def _seed(results: dict[str, Any]) -> int | None:
    for source in (results.get("overrides"), results.get("planned_overrides")):
        if isinstance(source, dict) and "seed" in source:
            value = _number(source["seed"])
            return int(value) if value is not None else None
    return None


def collect_rows(paths: Iterable[Path]) -> list[dict[str, Any]]:
    """Load only rows containing all mandatory DDP provenance fields."""
    rows: list[dict[str, Any]] = []
    for results_path in _result_paths(paths):
        results = _load_json(results_path)
        run_meta = results.get("run_meta") if isinstance(results.get("run_meta"), dict) else {}
        throughput = _throughput(results, results_path)
        world_size = _number(run_meta.get("world_size"))
        global_batch = _number(run_meta.get("global_batch_size"))
        seed = _seed(results)
        protocol_hash = results.get("scaling_protocol_sha256")
        if None in {throughput, world_size, global_batch, seed} or not isinstance(
            protocol_hash, str
        ):
            print(f"Skipping incomplete scaling provenance: {results_path}", file=sys.stderr)
            continue
        rows.append(
            {
                "path": str(results_path),
                "run_id": results.get("logical_run_id")
                or results.get("run_id")
                or results_path.parent.name,
                "world_size": int(world_size),
                "seed": int(seed),
                "samples_per_sec": float(throughput),
                "total_time_sec": _number(results.get("total_time_sec")),
                "wall_seconds": _number(run_meta.get("wall_seconds")),
                "global_batch_size": int(global_batch),
                "protocol_sha256": protocol_hash,
                "pde": results.get("pde"),
                "model_name": results.get("model_name"),
                "gpu_name": run_meta.get("gpu_name"),
                "partition": run_meta.get("partition"),
            }
        )
    return rows


def _require_compatible_protocol(rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("No scaling rows supplied.")
    for field in (
        "protocol_sha256",
        "global_batch_size",
        "pde",
        "model_name",
        "gpu_name",
        "partition",
    ):
        values = {row.get(field) for row in rows}
        if None in values:
            raise ValueError(f"Scaling rows are missing required {field} provenance.")
        if len(values) != 1:
            raise ValueError(f"Scaling rows mix {field}: {sorted(str(value) for value in values)}")


def summarize(
    rows: list[dict[str, Any]], *, allow_partial: bool = False
) -> tuple[dict[int, dict[str, float | None]], bool]:
    """Return group statistics and whether they meet the complete protocol."""
    _require_compatible_protocol(rows)
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[int(row["world_size"])].append(row)
    for world_size, entries in grouped.items():
        seeds = [int(entry["seed"]) for entry in entries]
        if len(seeds) != len(set(seeds)):
            raise ValueError(f"Duplicate seed(s) for world_size={world_size}: {seeds}")

    complete = set(grouped) == EXPECTED_WORLD_SIZES and all(
        {int(entry["seed"]) for entry in grouped[world_size]} == EXPECTED_SEEDS
        for world_size in EXPECTED_WORLD_SIZES
    )
    if not complete and not allow_partial:
        present = {
            world_size: sorted(int(entry["seed"]) for entry in entries)
            for world_size, entries in grouped.items()
        }
        raise ValueError(
            "Need complete {1,2,4} × {0,1,2} scaling matrix; "
            f"present={present}. Use --allow-partial only for a visibly partial report."
        )
    present = set(grouped)
    if not complete and present not in ALLOWED_PARTIAL_PREFIXES:
        raise ValueError(
            "--allow-partial requires a contiguous measured prefix: g1 or g1+g2; "
            f"present={sorted(present)}."
        )
    if not complete:
        incomplete = {
            world_size: sorted(int(entry["seed"]) for entry in grouped[world_size])
            for world_size in present
            if {int(entry["seed"]) for entry in grouped[world_size]} != EXPECTED_SEEDS
        }
        if incomplete:
            raise ValueError(
                "Every measured GPU count in a partial prefix requires all seeds "
                f"{{0,1,2}}; incomplete={incomplete}."
            )

    baseline_by_seed = {
        int(entry["seed"]): float(entry["samples_per_sec"]) for entry in grouped.get(1, [])
    }
    summary: dict[int, dict[str, float | None]] = {}
    has_multi_gpu_measurement = any(world_size > 1 for world_size in grouped)
    for world_size, entries in sorted(grouped.items()):
        values = np.asarray([float(entry["samples_per_sec"]) for entry in entries], dtype=float)
        paired_efficiencies = (
            [
                float(entry["samples_per_sec"])
                / (world_size * baseline_by_seed[int(entry["seed"])])
                for entry in entries
                if int(entry["seed"]) in baseline_by_seed
            ]
            if complete or has_multi_gpu_measurement
            else []
        )
        summary[world_size] = {
            "n": float(len(values)),
            "throughput_mean": float(np.mean(values)),
            "throughput_std": float(np.std(values, ddof=1)) if len(values) > 1 else None,
            "efficiency_mean": float(np.mean(paired_efficiencies)) if paired_efficiencies else None,
            "efficiency_std": (
                float(np.std(paired_efficiencies, ddof=1)) if len(paired_efficiencies) > 1 else None
            ),
        }
    return summary, complete


def _save(fig: plt.Figure, output: Path, stem: str) -> None:
    output.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".pdf"):
        fig.savefig(output / f"{stem}{suffix}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_throughput(
    summary: dict[int, dict[str, float | None]], output: Path, *, complete: bool
) -> None:
    world_sizes = sorted(summary)
    means = [float(summary[size]["throughput_mean"]) for size in world_sizes]
    stds = [float(summary[size]["throughput_std"] or 0.0) for size in world_sizes]
    fig, axis = plt.subplots(figsize=(6.5, 4.2))
    axis.errorbar(world_sizes, means, yerr=stds, marker="o", linewidth=2, label="Measured")
    if complete or max(world_sizes) > 1:
        baseline = summary[1]["throughput_mean"]
        assert baseline is not None
        axis.plot(
            world_sizes,
            [float(baseline) * size for size in world_sizes],
            "--",
            color="0.35",
            label="Ideal linear",
        )
    axis.set_xlabel("GPUs")
    axis.set_ylabel("Global samples/sec")
    axis.set_xticks(world_sizes)
    if complete:
        title = "DDP strong-scaling throughput"
    elif max(world_sizes) > 1:
        title = "PARTIAL: g1+g2 throughput (g4 unavailable)"
    else:
        title = "PARTIAL: 1-GPU-only throughput (not scaling)"
    axis.set_title(title)
    axis.grid(True, alpha=0.3)
    axis.legend()
    _save(fig, output, "throughput_vs_gpus")


def plot_efficiency(
    summary: dict[int, dict[str, float | None]],
    output: Path,
    *,
    complete: bool,
) -> None:
    world_sizes = sorted(summary)
    means = [float(summary[size]["efficiency_mean"] or 0.0) for size in world_sizes]
    stds = [float(summary[size]["efficiency_std"] or 0.0) for size in world_sizes]
    fig, axis = plt.subplots(figsize=(6.5, 4.2))
    axis.errorbar(world_sizes, means, yerr=stds, marker="o", linewidth=2)
    axis.axhline(1.0, linestyle="--", color="0.35", linewidth=1.5)
    axis.set_xlabel("GPUs")
    axis.set_ylabel("Paired-seed scaling efficiency")
    axis.set_title(
        "DDP strong-scaling efficiency"
        if complete
        else "PARTIAL: paired g2 efficiency (g4 unavailable)"
    )
    axis.set_xticks(world_sizes)
    axis.set_ylim(0.0, max(1.05, max(means) + max(stds) + 0.05))
    axis.grid(True, alpha=0.3)
    _save(fig, output, "efficiency_vs_gpus")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate and plot DDP strong-scaling results")
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        default=[Path("results/benchmark_scaling_v1")],
        help="results.json files or directories to scan recursively",
    )
    parser.add_argument(
        "--out-dir", type=Path, default=Path("results/benchmark_scaling_v1/figures")
    )
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        help="directory for aggregated_results.json and summary_stats.json",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="allow a complete g1 or g1+g2 prefix; reports remain visibly partial",
    )
    args = parser.parse_args(argv)
    rows = collect_rows(args.paths)
    if not rows:
        raise SystemExit("No complete scaling-provenance results found")
    try:
        summary, complete = summarize(rows, allow_partial=args.allow_partial)
    except ValueError as exc:
        raise SystemExit(f"Invalid scaling matrix: {exc}") from exc
    measured_world_sizes = {int(row["world_size"]) for row in rows}
    if complete:
        partial_reason = None
    elif measured_world_sizes == {1}:
        partial_reason = "Only g1 is measured; no multi-GPU scaling conclusion"
    else:
        partial_reason = (
            "g1+g2 each have seeds 0/1/2 under the approved "
            "the selected GPU allocation; four-worker runs are unavailable"
        )
    payload = {
        "status": "complete" if complete else "partial",
        "reason": partial_reason,
        "rows": rows,
        "summary": {str(key): value for key, value in summary.items()},
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "scaling_summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    if args.artifact_dir is not None:
        artifact_dir = args.artifact_dir
    elif len(args.paths) == 1 and args.paths[0].is_dir():
        artifact_dir = args.paths[0]
    else:
        artifact_dir = args.out_dir.parent
    artifact_dir.mkdir(parents=True, exist_ok=True)
    (artifact_dir / "aggregated_results.json").write_text(
        json.dumps(rows, indent=2) + "\n", encoding="utf-8"
    )
    (artifact_dir / "summary_stats.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    plot_throughput(summary, args.out_dir, complete=complete)
    if complete or max(measured_world_sizes) > 1:
        plot_efficiency(summary, args.out_dir, complete=complete)
    print(f"Wrote {payload['status']} scaling report to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
