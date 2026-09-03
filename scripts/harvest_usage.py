"""Harvest per-run compute usage into a simple audit ledger.

Usage:
    python scripts/harvest_usage.py --exp exp_a_baseline
    python scripts/harvest_usage.py --exp exp_a_baseline --slurm-logs slurm_logs
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.campaign import load_manifest, resolve_path_ref, validate_task_result
from src.resolution_eval import (
    load_resolution_evaluation_manifest,
    validate_resolution_evaluation_result,
)

GPU_STATS_KEYS = {
    "gpu_stats_samples": 0,
    "avg_gpu_utilization": None,
    "peak_gpu_utilization": None,
    "avg_memory_mib": None,
    "peak_memory_mib": None,
}

LEDGER_FIELDS = [
    "run_id",
    "slurm_job_id",
    "slurm_array_task_id",
    "partition",
    "node",
    "gpu_name",
    "n_gpus",
    "gpu_accounting_status",
    "wall_seconds",
    "gpu_hours",
    "avg_gpu_utilization",
    "peak_gpu_utilization",
    "avg_memory_mib",
    "peak_memory_mib",
    "gpu_stats_samples",
    "gpu_stats_path",
    "results_path",
]


def _number(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    match = re.search(r"-?\d+(?:\.\d+)?", str(value))
    return float(match.group(0)) if match else None


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def parse_gpu_stats(path: str | Path) -> dict[str, float | int | None]:
    """Parse nvidia-smi sidecar CSV output.

    Expected columns are timestamp, GPU utilization percent, memory used MiB,
    and power draw. Units may be present or absent; malformed rows are skipped.
    Missing files return null metrics rather than raising.
    """
    stats: dict[str, float | int | None] = dict(GPU_STATS_KEYS)
    path = Path(path)
    if not path.exists():
        return stats

    utilizations: list[float] = []
    memories: list[float] = []
    samples = 0

    with open(path, newline="") as f:
        for row in csv.reader(f):
            if len(row) < 3:
                continue
            if row[0].strip().lower() == "timestamp":
                continue
            util = _number(row[1])
            memory = _number(row[2])
            if util is None and memory is None:
                continue
            samples += 1
            if util is not None:
                utilizations.append(util)
            if memory is not None:
                memories.append(memory)

    stats.update(
        {
            "gpu_stats_samples": samples,
            "avg_gpu_utilization": _mean(utilizations),
            "peak_gpu_utilization": max(utilizations) if utilizations else None,
            "avg_memory_mib": _mean(memories),
            "peak_memory_mib": max(memories) if memories else None,
        }
    )
    return stats


def _empty_gpu_stats() -> dict[str, float | int | None]:
    return dict(GPU_STATS_KEYS)


def _gpu_stats_path(slurm_logs: Path, job_id: Any, array_task_id: Any) -> Path | None:
    """Find current array/DDP and legacy sidecar names in deterministic order."""
    if job_id in (None, ""):
        return None
    task_id = "0" if array_task_id in (None, "") else str(array_task_id)
    candidates = [
        slurm_logs / f"gpu-{job_id}_{task_id}.csv",
        # Early DDP wrappers wrote no array suffix. Keep historical ledgers
        # readable while all new wrappers standardise on `_0` for DDP.
        slurm_logs / f"gpu-{job_id}.csv",
    ]
    return next((path for path in candidates if path.exists()), candidates[0])


def _n_gpus(run_meta: dict[str, Any], *, has_gpu_sidecar: bool = False) -> tuple[int | None, str]:
    """Return GPU count only when result metadata actually proves GPU execution."""
    value = _number(run_meta.get("world_size") or run_meta.get("n_gpus"))
    gpu_evidence = bool(run_meta.get("gpu_name")) or bool(run_meta.get("cuda_required"))
    if not gpu_evidence and not has_gpu_sidecar:
        return None, "no_gpu_evidence"
    return max(1, int(value)) if value is not None else 1, "verified_gpu"


def _load_run(results_path: Path, slurm_logs: Path) -> dict[str, Any]:
    with open(results_path) as f:
        results = json.load(f)

    run_meta = results.get("run_meta")
    if not isinstance(run_meta, dict):
        run_meta = {}

    wall_seconds = _number(run_meta.get("wall_seconds"))
    job_id = run_meta.get("slurm_job_id")
    array_task_id = run_meta.get("slurm_array_task_id")
    stats_path = _gpu_stats_path(slurm_logs, job_id, array_task_id)
    if stats_path is not None and stats_path.exists():
        gpu_stats = parse_gpu_stats(stats_path)
        stats_path_text: str | None = str(stats_path)
    else:
        gpu_stats = _empty_gpu_stats()
        stats_path_text = None

    n_gpus, gpu_accounting_status = _n_gpus(
        run_meta, has_gpu_sidecar=stats_path is not None and stats_path.exists()
    )
    gpu_hours = (
        wall_seconds * n_gpus / 3600.0 if wall_seconds is not None and n_gpus is not None else None
    )

    row: dict[str, Any] = {
        "run_id": (
            results.get("evaluation_id")
            or results.get("logical_run_id")
            or results.get("run_id")
            or results_path.parent.name
        ),
        "slurm_job_id": job_id,
        "slurm_array_task_id": array_task_id,
        "partition": run_meta.get("partition"),
        "node": run_meta.get("node"),
        "gpu_name": run_meta.get("gpu_name"),
        "n_gpus": n_gpus,
        "gpu_accounting_status": gpu_accounting_status,
        "wall_seconds": wall_seconds,
        "gpu_hours": gpu_hours,
        "gpu_stats_path": stats_path_text,
        "results_path": str(results_path),
    }
    row.update(gpu_stats)
    return row


def _sum_present(rows: list[dict[str, Any]], field: str) -> float | None:
    values = [_number(row.get(field)) for row in rows]
    values = [value for value in values if value is not None]
    return sum(values) if values else None


def _mean_present(rows: list[dict[str, Any]], field: str) -> float | None:
    values = [_number(row.get(field)) for row in rows]
    values = [value for value in values if value is not None]
    return _mean(values)


def _sample_weighted_mean(rows: list[dict[str, Any]], field: str) -> float | None:
    """Combine per-run sidecar means without giving sparse logs equal weight."""
    weighted: list[tuple[float, int]] = []
    for row in rows:
        value = _number(row.get(field))
        samples = _number(row.get("gpu_stats_samples"))
        if value is not None and samples is not None and samples > 0:
            weighted.append((value, int(samples)))
    if not weighted:
        return None
    total_weight = sum(weight for _, weight in weighted)
    return sum(value * weight for value, weight in weighted) / total_weight


def _max_present(rows: list[dict[str, Any]], field: str) -> float | None:
    values = [_number(row.get(field)) for row in rows]
    values = [value for value in values if value is not None]
    return max(values) if values else None


def _totals(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "n_runs": len(rows),
        "runs_with_verified_gpu_accounting": sum(
            1 for row in rows if row.get("gpu_accounting_status") == "verified_gpu"
        ),
        "runs_with_gpu_stats": sum(
            1 for row in rows if _number(row.get("gpu_stats_samples")) not in (None, 0)
        ),
        "total_wall_seconds": _sum_present(rows, "wall_seconds"),
        "total_gpu_hours": _sum_present(rows, "gpu_hours"),
        "avg_gpu_utilization": _sample_weighted_mean(rows, "avg_gpu_utilization"),
        "peak_gpu_utilization": _max_present(rows, "peak_gpu_utilization"),
        "avg_memory_mib": _mean_present(rows, "avg_memory_mib"),
        "peak_memory_mib": _max_present(rows, "peak_memory_mib"),
    }


def _manifest_result_paths(
    manifest_path: str | Path,
    *,
    project_root: str | Path,
    task_indices: set[int] | None,
    allow_partial: bool,
) -> tuple[list[Path], str]:
    manifest = load_manifest(manifest_path)
    root = Path(project_root).resolve()
    selected = [
        task
        for task in manifest["tasks"]
        if task_indices is None or int(task["index"]) in task_indices
    ]
    if task_indices is not None and len(selected) != len(task_indices):
        raise ValueError("One or more requested manifest task indices do not exist.")
    paths: list[Path] = []
    problems: list[str] = []
    for task in selected:
        result, task_problems = validate_task_result(manifest, task, project_root=root)
        if result is not None:
            paths.append(resolve_path_ref(task["logical_output_dir"], root) / "results.json")
        if task_problems and (not allow_partial or result is not None):
            problems.extend(task_problems)
    if problems:
        raise ValueError("Manifest result validation failed:\n" + "\n".join(problems))
    return paths, manifest["manifest_sha256"]


def _evaluation_manifest_result_paths(
    manifest_path: str | Path,
    *,
    project_root: str | Path,
    task_indices: set[int] | None,
    allow_partial: bool,
) -> tuple[list[Path], str, str]:
    manifest = load_resolution_evaluation_manifest(manifest_path)
    root = Path(project_root).resolve()
    selected = [
        task
        for task in manifest["tasks"]
        if task_indices is None or int(task["index"]) in task_indices
    ]
    if task_indices is not None and len(selected) != len(task_indices):
        raise ValueError("One or more requested evaluation task indices do not exist.")
    paths: list[Path] = []
    problems: list[str] = []
    for task in selected:
        result, task_problems = validate_resolution_evaluation_result(
            manifest, task, project_root=root
        )
        if result is not None:
            paths.append(resolve_path_ref(task["output_path"], root))
        if task_problems and (not allow_partial or result is not None):
            problems.extend(task_problems)
    if problems:
        raise ValueError("Evaluation-manifest validation failed:\n" + "\n".join(problems))
    return paths, manifest["manifest_sha256"], manifest["evaluation_name"]


def build_compute_ledger(
    exp: str,
    results_root: str | Path = "results",
    slurm_logs: str | Path = "slurm_logs",
    *,
    manifest: str | Path | None = None,
    evaluation_manifest: str | Path | None = None,
    task_indices: set[int] | None = None,
    allow_partial: bool = False,
    project_root: str | Path | None = None,
) -> dict[str, Any]:
    """Build one ledger, optionally restricted to exact train/evaluation manifest tasks."""
    if manifest is not None and evaluation_manifest is not None:
        raise ValueError("Use at most one of manifest and evaluation_manifest.")
    exp_dir = Path(results_root) / exp
    slurm_logs = Path(slurm_logs)
    manifest_sha256: str | None = None
    if manifest is not None:
        paths, manifest_sha256 = _manifest_result_paths(
            manifest,
            project_root=project_root or Path.cwd(),
            task_indices=task_indices,
            allow_partial=allow_partial,
        )
    elif evaluation_manifest is not None:
        paths, manifest_sha256, evaluation_name = _evaluation_manifest_result_paths(
            evaluation_manifest,
            project_root=project_root or Path.cwd(),
            task_indices=task_indices,
            allow_partial=allow_partial,
        )
        if exp != evaluation_name:
            exp = evaluation_name
    else:
        paths = sorted(exp_dir.glob("*/results.json"))
    rows = [_load_run(path, slurm_logs) for path in paths]
    ledger = {
        "experiment": exp,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runs": rows,
        "totals": _totals(rows),
    }
    if manifest_sha256 is not None:
        ledger["manifest_sha256"] = manifest_sha256
    if evaluation_manifest is not None:
        ledger["kind"] = "resolution_evaluation"
    return ledger


def write_ledger(ledger: dict[str, Any], out_dir: str | Path) -> tuple[Path, Path]:
    """Write ledger JSON and CSV files."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "compute_ledger.json"
    csv_path = out_dir / "compute_ledger.csv"

    with open(json_path, "w") as f:
        json.dump(ledger, f, indent=2)

    total_row = {field: None for field in LEDGER_FIELDS}
    totals = ledger["totals"]
    total_row.update(
        {
            "run_id": "TOTAL",
            "wall_seconds": totals["total_wall_seconds"],
            "gpu_hours": totals["total_gpu_hours"],
            "avg_gpu_utilization": totals["avg_gpu_utilization"],
            "peak_gpu_utilization": totals["peak_gpu_utilization"],
            "avg_memory_mib": totals["avg_memory_mib"],
            "peak_memory_mib": totals["peak_memory_mib"],
            "gpu_stats_samples": totals["runs_with_gpu_stats"],
        }
    )

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=LEDGER_FIELDS,
            lineterminator="\n",
        )
        writer.writeheader()
        for row in ledger["runs"]:
            writer.writerow(row)
        writer.writerow(total_row)

    return json_path, csv_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Harvest compute usage for one experiment")
    parser.add_argument("--exp", help="Experiment name under results/")
    parser.add_argument("--slurm-logs", default="slurm_logs", help="Directory with gpu-*.csv logs")
    parser.add_argument(
        "--manifest", help="Strict campaign_manifest.json to use instead of globbing"
    )
    parser.add_argument(
        "--evaluation-manifest",
        help="Strict resolution evaluation manifest to use instead of globbing",
    )
    parser.add_argument(
        "--task-index",
        action="append",
        type=int,
        help="Manifest task index to include (repeatable)",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="With --manifest, permit missing selected tasks for a batch-progress ledger",
    )
    args = parser.parse_args(argv)

    if not args.exp and not args.evaluation_manifest:
        parser.error("--exp is required unless --evaluation-manifest is supplied")
    if args.manifest and args.evaluation_manifest:
        parser.error("Use at most one of --manifest and --evaluation-manifest")
    evaluation_name = None
    if args.evaluation_manifest:
        evaluation_name = load_resolution_evaluation_manifest(args.evaluation_manifest)[
            "evaluation_name"
        ]
    exp = args.exp or evaluation_name
    assert exp is not None
    ledger = build_compute_ledger(
        exp,
        slurm_logs=args.slurm_logs,
        manifest=args.manifest,
        evaluation_manifest=args.evaluation_manifest,
        task_indices=set(args.task_index) if args.task_index else None,
        allow_partial=args.allow_partial,
    )
    out_dir = (
        Path(args.evaluation_manifest).resolve().parent
        if args.evaluation_manifest
        else Path("results") / exp
    )
    json_path, csv_path = write_ledger(ledger, out_dir)
    print(f"Wrote {len(ledger['runs'])} runs to {json_path} and {csv_path}")


if __name__ == "__main__":
    main()
