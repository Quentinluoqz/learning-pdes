#!/usr/bin/env python3
# ruff: noqa: E402
"""Plan, run, validate, and collect the solver-vs-model runtime campaign.

The runtime manifest is separate from training manifests, but freezes their
task identity, checkpoint bytes, results bytes, schema-v2 data signature, and
the run-specific training GPU-hours used in break-even calculations.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.benchmark_solver_vs_model import (
    HONESTY_STATEMENT,
    RUNTIME_BENCHMARK_SCHEMA_VERSION,
    run_benchmark,
)
from scripts.harvest_usage import (
    GPU_STATS_KEYS,
    _totals,
    parse_gpu_stats,
    write_ledger,
)
from scripts.plot_runtime_speedup import collect_speedup_rows, plot_runtime_speedup
from src.campaign import (
    _atomic_write_json,
    _file_sha256,
    git_commit,
    load_manifest,
    manifest_digest,
    resolve_path_ref,
    validate_task_result,
)

RUNTIME_CAMPAIGN_SCHEMA_VERSION = 1
DEFAULT_OUTPUT_DIR = Path("results/runtime_speedup_v4")
DEFAULT_MANIFEST = DEFAULT_OUTPUT_DIR / "runtime_benchmark_manifest.json"
EXPECTED_HIGHRES_CHECKPOINT_SHA256 = (
    "4b7431fbd547082a8a1f8e8409514972482f002d49b19dbaa4664bcd1de33e5c"
)

TARGET_SPECS = (
    {
        "source": "baseline",
        "pde": "darcy_2d",
        "resolution": 64,
        "model_name": "fno",
        "seed": 0,
    },
    {
        "source": "resolution",
        "pde": "darcy_2d",
        "resolution": 128,
        "model_name": "fno",
        "seed": 0,
    },
    {
        "source": "resolution",
        "pde": "darcy_2d",
        "resolution": 256,
        "model_name": "fno",
        "seed": 0,
    },
    {
        "source": "highres",
        "pde": "darcy_2d",
        "resolution": 512,
        "model_name": "fno",
        "seed": 0,
    },
    {
        "source": "baseline",
        "pde": "burgers_1d",
        "resolution": 64,
        "model_name": "fno",
        "seed": 0,
    },
    {
        "source": "ns2d",
        "pde": "navier_stokes_2d",
        "resolution": 64,
        "model_name": "fno",
        "seed": 0,
    },
)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise FileNotFoundError(f"Required artifact is missing: {path}") from None
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def _path_ref(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path.resolve())


def _task_seed(task: Mapping[str, Any]) -> int | None:
    raw = task.get("planned_overrides", {}).get("seed")
    if raw is None:
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def _select_source_task(
    source_manifest: Mapping[str, Any], spec: Mapping[str, Any]
) -> dict[str, Any]:
    matching = [
        task
        for task in source_manifest["tasks"]
        if task.get("pde") == spec["pde"]
        and task.get("model_name") == spec["model_name"]
        and task.get("data_signature", {}).get("resolution") == spec["resolution"]
        and _task_seed(task) == spec["seed"]
    ]
    if len(matching) != 1:
        raise ValueError(
            f"Expected exactly one source task for {dict(spec)}, found {len(matching)}"
        )
    return dict(matching[0])


def _ledger_row(ledger: Mapping[str, Any], logical_run_id: str) -> dict[str, Any]:
    matching = [row for row in ledger.get("runs", []) if row.get("run_id") == logical_run_id]
    if len(matching) != 1:
        raise ValueError(
            f"Expected one compute-ledger row for {logical_run_id}, found {len(matching)}"
        )
    row = dict(matching[0])
    gpu_hours = row.get("gpu_hours")
    if not isinstance(gpu_hours, (int, float)) or gpu_hours <= 0:
        raise ValueError(f"Training ledger has no positive GPU-hours for {logical_run_id}")
    return row


def _source_bundle(manifest_path: Path) -> dict[str, Any]:
    manifest_path = manifest_path.resolve()
    manifest = load_manifest(manifest_path)
    ledger_path = manifest_path.with_name("compute_ledger.json")
    ledger = _read_json(ledger_path)
    if ledger.get("manifest_sha256") not in (None, manifest["manifest_sha256"]):
        raise ValueError(f"Training ledger is not bound to source manifest {manifest_path}")
    return {
        "manifest_path": manifest_path,
        "manifest": manifest,
        "ledger_path": ledger_path,
        "ledger": ledger,
    }


def build_runtime_manifest(
    *,
    source_manifests: Mapping[str, Path],
    output_dir: Path,
    n_samples: int = 32,
    n_model_runs: int = 32,
    expected_highres_checkpoint_sha256: str | None = None,
    reference_manifest: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if n_samples < 32:
        raise ValueError("The platform headline campaign requires at least 32 samples")
    bundles = {name: _source_bundle(path) for name, path in source_manifests.items()}
    tasks: list[dict[str, Any]] = []

    for index, spec in enumerate(TARGET_SPECS):
        bundle = bundles[spec["source"]]
        source_manifest = bundle["manifest"]
        source_task = _select_source_task(source_manifest, spec)
        source_result, problems = validate_task_result(
            source_manifest, source_task, project_root=PROJECT_ROOT
        )
        if source_result is None or problems:
            raise ValueError(
                "Source training result failed manifest validation:\n" + "\n".join(problems)
            )

        run_dir = resolve_path_ref(source_task["logical_output_dir"], PROJECT_ROOT)
        checkpoint_path = run_dir / "checkpoints" / "best.pt"
        results_path = run_dir / "results.json"
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Source checkpoint is missing: {checkpoint_path}")
        ledger_row = _ledger_row(bundle["ledger"], source_task["logical_run_id"])
        output_path = output_dir / (
            f"{spec['pde']}_res{spec['resolution']}_{source_task['logical_run_id']}.json"
        )
        checkpoint_sha256 = _file_sha256(checkpoint_path)
        if (
            spec["source"] == "highres"
            and expected_highres_checkpoint_sha256 is not None
            and checkpoint_sha256 != expected_highres_checkpoint_sha256
        ):
            raise ValueError(
                "Tuned res512 checkpoint SHA-256 mismatch: "
                f"expected {expected_highres_checkpoint_sha256}, got {checkpoint_sha256}"
            )
        tasks.append(
            {
                "index": index,
                "pde": spec["pde"],
                "resolution": spec["resolution"],
                "model_name": spec["model_name"],
                "seed": spec["seed"],
                "n_samples": n_samples,
                "n_model_runs": n_model_runs,
                "batch_sizes": [1, 32],
                "devices": ["cpu", "cuda"],
                "source_manifest_path": _path_ref(bundle["manifest_path"]),
                "source_manifest_sha256": source_manifest["manifest_sha256"],
                "source_manifest_git_commit": source_manifest["git_commit"],
                "source_task_index": source_task["index"],
                "source_logical_run_id": source_task["logical_run_id"],
                "source_config_sha256": source_task["resolved_config_sha256"],
                "data_schema_version": source_task["data_schema_version"],
                "data_signature": source_task["data_signature"],
                "run_dir": _path_ref(run_dir),
                "checkpoint": _path_ref(checkpoint_path),
                "checkpoint_sha256": checkpoint_sha256,
                "source_results": _path_ref(results_path),
                "source_results_sha256": _file_sha256(results_path),
                "training_ledger": _path_ref(bundle["ledger_path"]),
                "training_ledger_sha256": _file_sha256(bundle["ledger_path"]),
                "train_gpu_hours": float(ledger_row["gpu_hours"]),
                "output_path": _path_ref(output_path),
            }
        )

    if reference_manifest is not None:
        _validate_reference_bindings(tasks, reference_manifest)

    manifest: dict[str, Any] = {
        "schema_version": RUNTIME_CAMPAIGN_SCHEMA_VERSION,
        "kind": "runtime_benchmark",
        "name": output_dir.name,
        "git_commit": git_commit(PROJECT_ROOT),
        "n_tasks": len(tasks),
        "source_manifests": {
            name: {
                "path": _path_ref(bundle["manifest_path"]),
                "sha256": bundle["manifest"]["manifest_sha256"],
                "git_commit": bundle["manifest"]["git_commit"],
            }
            for name, bundle in bundles.items()
        },
        "tasks": tasks,
    }
    manifest["manifest_sha256"] = manifest_digest(manifest)
    return manifest


def _validate_reference_bindings(
    tasks: Sequence[Mapping[str, Any]], reference_manifest: Mapping[str, Any]
) -> None:
    """Require the five non-res512 bindings to remain identical to runtime v1."""
    binding_fields = (
        "source_logical_run_id",
        "checkpoint_sha256",
        "source_config_sha256",
        "data_signature",
        "train_gpu_hours",
    )
    reference_tasks = {
        (row.get("pde"), row.get("resolution")): row
        for row in reference_manifest.get("tasks", [])
        if isinstance(row, Mapping)
    }
    for task in tasks:
        key = (task.get("pde"), task.get("resolution"))
        if key == ("darcy_2d", 512):
            continue
        reference = reference_tasks.get(key)
        if reference is None:
            raise ValueError(f"runtime v1 has no reference binding for {key}")
        drift = {
            field: (reference.get(field), task.get(field))
            for field in binding_fields
            if reference.get(field) != task.get(field)
        }
        if drift:
            raise ValueError(f"Non-res512 runtime binding drift for {key}: {drift}")


def write_runtime_manifest(manifest: Mapping[str, Any], path: Path) -> tuple[Path, bool]:
    path = path.resolve()
    if path.exists():
        existing = load_runtime_manifest(path)
        if existing["manifest_sha256"] != manifest["manifest_sha256"]:
            raise ValueError(
                f"Immutable runtime manifest already exists with different content: {path}"
            )
        return path, False
    payload = dict(manifest)
    payload["created_at"] = datetime.now(timezone.utc).isoformat()
    _atomic_write_json(path, payload)
    return path, True


def load_runtime_manifest(path: str | Path) -> dict[str, Any]:
    manifest = _read_json(Path(path))
    if manifest.get("schema_version") != RUNTIME_CAMPAIGN_SCHEMA_VERSION:
        raise ValueError(f"Unsupported runtime manifest schema in {path}")
    if manifest.get("kind") != "runtime_benchmark":
        raise ValueError(f"Not a runtime benchmark manifest: {path}")
    if manifest.get("manifest_sha256") != manifest_digest(manifest):
        raise ValueError(f"Runtime manifest digest mismatch: {path}")
    tasks = manifest.get("tasks")
    if not isinstance(tasks, list) or len(tasks) != manifest.get("n_tasks"):
        raise ValueError(f"Runtime manifest task count is invalid: {path}")
    if [task.get("index") for task in tasks] != list(range(len(tasks))):
        raise ValueError(f"Runtime manifest indices are not contiguous: {path}")
    return manifest


def _verify_frozen_task(manifest: Mapping[str, Any], task: Mapping[str, Any]) -> None:
    current_commit = git_commit(PROJECT_ROOT)
    if current_commit != manifest["git_commit"]:
        raise ValueError(
            "Benchmark code drift: manifest froze "
            f"{manifest['git_commit']}, current {current_commit}"
        )
    frozen_files = (
        ("checkpoint", "checkpoint_sha256"),
        ("source_results", "source_results_sha256"),
        ("training_ledger", "training_ledger_sha256"),
    )
    for path_key, hash_key in frozen_files:
        path = resolve_path_ref(task[path_key], PROJECT_ROOT)
        if not path.is_file():
            raise FileNotFoundError(f"Frozen runtime source is missing: {path}")
        if _file_sha256(path) != task[hash_key]:
            raise ValueError(f"Frozen runtime source changed after planning: {path}")


def validate_runtime_result(
    manifest: Mapping[str, Any], task: Mapping[str, Any]
) -> tuple[dict[str, Any] | None, list[str]]:
    path = resolve_path_ref(task["output_path"], PROJECT_ROOT)
    if not path.is_file():
        return None, [f"missing runtime benchmark: {path}"]
    try:
        report = _read_json(path)
    except (OSError, ValueError) as exc:
        return None, [str(exc)]
    problems: list[str] = []
    expected = {
        "schema_version": RUNTIME_BENCHMARK_SCHEMA_VERSION,
        "pde": task["pde"],
        "resolution": task["resolution"],
        "n_samples": task["n_samples"],
    }
    for key, value in expected.items():
        if report.get(key) != value:
            problems.append(f"{path}: {key}={report.get(key)!r}, expected {value!r}")
    provenance = report.get("checkpoint")
    if not isinstance(provenance, dict) or not provenance.get("verified"):
        problems.append(f"{path}: checkpoint provenance is not verified")
    elif provenance.get("sha256") != task["checkpoint_sha256"]:
        problems.append(f"{path}: checkpoint SHA-256 does not match runtime manifest")
    else:
        if provenance.get("source_results_sha256") != task["source_results_sha256"]:
            problems.append(f"{path}: source results SHA-256 does not match runtime manifest")
        if provenance.get("source_logical_run_id") != task["source_logical_run_id"]:
            problems.append(f"{path}: source logical run does not match runtime manifest")
        if provenance.get("source_planned_config_sha256") != task["source_config_sha256"]:
            problems.append(f"{path}: source config hash does not match runtime manifest")
    data = report.get("data")
    if not isinstance(data, dict) or data.get("signature") != task["data_signature"]:
        problems.append(f"{path}: schema-v2 data signature does not match runtime manifest")
    for device in task["devices"]:
        for batch_size in task["batch_sizes"]:
            value = report.get("speedup", {}).get(device, {}).get(f"batch_{batch_size}")
            if not isinstance(value, (int, float)) or value <= 0:
                problems.append(f"{path}: missing positive {device}/batch_{batch_size} speedup")
    honesty = report.get("honesty")
    if not isinstance(honesty, dict) or honesty.get("statement") != HONESTY_STATEMENT:
        problems.append(f"{path}: honesty statement is missing or changed")
    break_even = report.get("break_even")
    if (
        not isinstance(break_even, dict)
        or break_even.get("train_gpu_hours") != task["train_gpu_hours"]
    ):
        problems.append(f"{path}: break-even training GPU-hours do not match ledger")
    runtime_binding = report.get("runtime_manifest")
    if (
        not isinstance(runtime_binding, dict)
        or runtime_binding.get("manifest_sha256") != manifest["manifest_sha256"]
        or runtime_binding.get("task_index") != task["index"]
    ):
        problems.append(f"{path}: runtime manifest binding is missing or mismatched")
    return report, problems


def run_task(manifest_path: Path, index: int) -> Path:
    manifest = load_runtime_manifest(manifest_path)
    if index < 0 or index >= len(manifest["tasks"]):
        raise IndexError(f"Runtime task index {index} is outside the manifest")
    task = manifest["tasks"][index]
    existing, problems = validate_runtime_result(manifest, task)
    if existing is not None and not problems:
        path = resolve_path_ref(task["output_path"], PROJECT_ROOT)
        print(f"Runtime benchmark already valid; skipping {path}")
        return path

    _verify_frozen_task(manifest, task)
    report, run_output_path = run_benchmark(
        pde=task["pde"],
        resolution=task["resolution"],
        checkpoint=resolve_path_ref(task["run_dir"], PROJECT_ROOT),
        n_samples=task["n_samples"],
        devices=task["devices"],
        batch_sizes=task["batch_sizes"],
        n_warmup=5,
        n_model_runs=task["n_model_runs"],
        train_gpu_hours=task["train_gpu_hours"],
        break_even_device="cuda",
        expected_checkpoint_sha256=task["checkpoint_sha256"],
        expected_logical_run_id=task["source_logical_run_id"],
        expected_config_sha256=task["source_config_sha256"],
    )
    report["runtime_manifest"] = {
        "path": _path_ref(manifest_path),
        "manifest_sha256": manifest["manifest_sha256"],
        "task_index": index,
    }
    _atomic_write_json(run_output_path, report)
    output_path = resolve_path_ref(task["output_path"], PROJECT_ROOT)
    _atomic_write_json(output_path, report)
    _, problems = validate_runtime_result(manifest, task)
    if problems:
        raise ValueError("Runtime output validation failed:\n" + "\n".join(problems))
    print(f"Published {output_path}")
    return output_path


def _gpu_stats_path(report: Mapping[str, Any], slurm_logs: Path) -> Path | None:
    run_meta = report.get("run_meta", {})
    job = run_meta.get("slurm_job_id")
    task = run_meta.get("slurm_array_task_id")
    if job in (None, ""):
        return None
    suffix = "0" if task in (None, "") else str(task)
    path = slurm_logs / f"gpu-{job}_{suffix}.csv"
    return path if path.is_file() else None


def _runtime_ledger(
    manifest: Mapping[str, Any], reports: Sequence[dict[str, Any]], slurm_logs: Path
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for task, report in zip(manifest["tasks"], reports):
        run_meta = report.get("run_meta", {})
        wall_seconds = float(run_meta["wall_seconds"])
        stats_path = _gpu_stats_path(report, slurm_logs)
        stats = parse_gpu_stats(stats_path) if stats_path is not None else dict(GPU_STATS_KEYS)
        row = {
            "run_id": report["benchmark_id"],
            "slurm_job_id": run_meta.get("slurm_job_id"),
            "slurm_array_task_id": run_meta.get("slurm_array_task_id"),
            "partition": run_meta.get("partition"),
            "node": run_meta.get("node"),
            "gpu_name": report.get("environment", {}).get("gpu_name"),
            "n_gpus": 1,
            "gpu_accounting_status": "verified_gpu",
            "wall_seconds": wall_seconds,
            "gpu_hours": wall_seconds / 3600.0,
            "gpu_stats_path": str(stats_path) if stats_path is not None else None,
            "results_path": task["output_path"],
        }
        row.update(stats)
        rows.append(row)
    return {
        "experiment": manifest["name"],
        "kind": "runtime_benchmark",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "manifest_sha256": manifest["manifest_sha256"],
        "runs": rows,
        "totals": _totals(rows),
    }


def _headline_summary(reports: Sequence[dict[str, Any]]) -> dict[str, Any]:
    def select(pde: str, resolution: int) -> dict[str, Any]:
        matching = [
            report
            for report in reports
            if report["pde"] == pde and report["resolution"] == resolution
        ]
        if len(matching) != 1:
            raise ValueError(f"Expected one headline result for {pde} res{resolution}")
        report = matching[0]
        return {
            "benchmark_id": report["benchmark_id"],
            "speedup_cuda_batch1": report["speedup"]["cuda"]["batch_1"],
            "speedup_cuda_batch32": report["speedup"]["cuda"]["batch_32"],
            "solver_seconds_per_sample": report["solver"]["per_sample_wall_seconds"]["mean"],
            "model_cuda_batch1_seconds_per_sample": report["model"]["devices"]["cuda"]["batch_1"][
                "per_sample_wall_seconds"
            ]["mean"],
            "relative_l2": report["accuracy_context"]["relative_l2"],
            "train_gpu_hours": report["break_even"]["train_gpu_hours"],
            "break_even_samples": report["break_even"]["break_even_samples"],
            "break_even_samples_ceil": report["break_even"]["break_even_samples_ceil"],
        }

    return {
        "darcy_2d_res512": select("darcy_2d", 512),
        "navier_stokes_2d_res64": select("navier_stokes_2d", 64),
        "honesty_statement": HONESTY_STATEMENT,
    }


def _update_compute_budget(
    path: Path,
    ledger: Mapping[str, Any],
    *,
    experiment: str,
) -> None:
    lines = path.read_text(encoding="utf-8").splitlines()
    matching = [
        index
        for index, line in enumerate(lines)
        if re.match(r"^\| T3 `runtime_speedup_v[1-9][0-9]*`", line)
    ]
    if len(matching) != 1:
        raise ValueError(f"Expected one T3 runtime budget row in {path}")
    totals = ledger["totals"]
    gpu_hours = float(totals["total_gpu_hours"])
    mean_minutes = float(totals["total_wall_seconds"]) / max(totals["n_runs"], 1) / 60.0
    variance_note = (
        "；高于 <0.2 GPU·h 先验，原因是 GPU 分配全程覆盖高分辨率 CPU 直解、"
        "NS2D 积分和 CPU batch-32 前向"
        if gpu_hours >= 0.2
        else ""
    )
    lines[matching[0]] = (
        f"| T3 `{experiment}` 求解器/模型运行时 | 6 | <0.200 | "
        f"{gpu_hours:.3f} | 已完成，6/6；{mean_minutes:.3f} min/点；"
        "单卡 GPU 作业同时测 CPU 求解器、CPU/CUDA 前向；训练成本由各来源 ledger 绑定；"
        "the recorded account, partition, and service class"
        f"{variance_note} |"
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def collect_results(
    manifest_path: Path,
    *,
    slurm_logs: Path,
    update_compute_budget: Path | None,
) -> dict[str, Any]:
    manifest = load_runtime_manifest(manifest_path)
    reports: list[dict[str, Any]] = []
    problems: list[str] = []
    for task in manifest["tasks"]:
        report, task_problems = validate_runtime_result(manifest, task)
        if report is not None:
            reports.append(report)
        problems.extend(task_problems)
    if problems or len(reports) != len(manifest["tasks"]):
        raise ValueError("Runtime campaign is incomplete or invalid:\n" + "\n".join(problems))

    output_dir = manifest_path.resolve().parent
    aggregate = {
        "schema_version": RUNTIME_CAMPAIGN_SCHEMA_VERSION,
        "kind": "runtime_benchmark_aggregate",
        "manifest_sha256": manifest["manifest_sha256"],
        "n_results": len(reports),
        "headlines": _headline_summary(reports),
        "results": reports,
    }
    _atomic_write_json(output_dir / "aggregated_results.json", aggregate)
    _atomic_write_json(output_dir / "headline_summary.json", aggregate["headlines"])

    rows = collect_speedup_rows(
        [resolve_path_ref(task["output_path"], PROJECT_ROOT) for task in manifest["tasks"]],
        device="cuda",
        batch_size=1,
    )
    plot_summary = plot_runtime_speedup(
        rows,
        output_dir / "speedup_vs_resolution",
        device="cuda",
        batch_size=1,
    )
    _atomic_write_json(
        output_dir / "runtime_speedup_summary.json",
        {"device": "cuda", "batch_size": 1, "rows": plot_summary},
    )

    ledger = _runtime_ledger(manifest, reports, slurm_logs)
    write_ledger(ledger, output_dir)
    if update_compute_budget is not None:
        _update_compute_budget(
            update_compute_budget,
            ledger,
            experiment=str(manifest["name"]),
        )
    print(f"Collected {len(reports)} runtime benchmarks in {output_dir}")
    return aggregate


def _plan_command(args: argparse.Namespace) -> int:
    source_manifests = {
        "baseline": Path(args.baseline_manifest),
        "resolution": Path(args.resolution_manifest),
        "highres": Path(args.highres_manifest),
        "ns2d": Path(args.ns2d_manifest),
    }
    output_dir = Path(args.output_dir)
    reference_manifest = (
        load_runtime_manifest(args.reference_manifest) if args.reference_manifest else None
    )
    manifest = build_runtime_manifest(
        source_manifests=source_manifests,
        output_dir=output_dir,
        n_samples=args.n_samples,
        n_model_runs=args.n_model_runs,
        expected_highres_checkpoint_sha256=args.expected_highres_checkpoint_sha256,
        reference_manifest=reference_manifest,
    )
    path, created = write_runtime_manifest(manifest, Path(args.manifest))
    action = "Created" if created else "Reused"
    print(f"{action} {path} with {manifest['n_tasks']} tasks")
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Runtime speedup campaign controller")
    commands = parser.add_subparsers(dest="command", required=True)

    plan = commands.add_parser("plan", help="freeze six checkpoint/ledger-bound benchmarks")
    plan.add_argument(
        "--baseline-manifest",
        default="results/benchmark_baseline_v2/campaign_manifest.json",
    )
    plan.add_argument(
        "--resolution-manifest",
        default="results/benchmark_resolution_v1/campaign_manifest.json",
    )
    plan.add_argument(
        "--highres-manifest",
        default="results/benchmark_darcy_highres_v1/campaign_manifest.json",
    )
    plan.add_argument(
        "--ns2d-manifest",
        default="results/benchmark_ns2d_v1/campaign_manifest.json",
    )
    plan.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    plan.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    plan.add_argument("--n-samples", type=int, default=32)
    plan.add_argument("--n-model-runs", type=int, default=32)
    plan.add_argument(
        "--expected-highres-checkpoint-sha256",
        default=EXPECTED_HIGHRES_CHECKPOINT_SHA256,
        help="fail closed unless the tuned res512 checkpoint matches this SHA-256",
    )
    plan.add_argument(
        "--reference-manifest",
        default="results/runtime_speedup_v1/runtime_benchmark_manifest.json",
        help="freeze all five non-res512 bindings to the established runtime v1 manifest",
    )

    worker = commands.add_parser("run-task", help="run one frozen runtime task")
    worker.add_argument("--manifest", required=True, type=Path)
    worker.add_argument("--index", required=True, type=int)

    collect = commands.add_parser("collect", help="validate, aggregate, plot, and account")
    collect.add_argument("--manifest", default=str(DEFAULT_MANIFEST), type=Path)
    collect.add_argument("--slurm-logs", default="slurm_logs", type=Path)
    collect.add_argument("--update-compute-budget", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "plan":
        return _plan_command(args)
    if args.command == "run-task":
        run_task(args.manifest, args.index)
        return 0
    if args.command == "collect":
        collect_results(
            args.manifest,
            slurm_logs=args.slurm_logs,
            update_compute_budget=args.update_compute_budget,
        )
        return 0
    raise AssertionError(f"Unhandled command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
