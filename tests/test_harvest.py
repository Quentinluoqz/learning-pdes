"""Tests for compute usage harvesting."""

from __future__ import annotations

import csv
import json

import pytest

from scripts.harvest_usage import build_compute_ledger, main, parse_gpu_stats
from src.campaign import manifest_digest


def _write_json(path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f)


def test_parse_gpu_stats_handles_nvidia_smi_units(tmp_path):
    stats_path = tmp_path / "gpu-123_4.csv"
    stats_path.write_text(
        "\n".join(
            [
                "2026/07/10 10:00:00.000, 50 %, 1000 MiB, 200.0 W",
                "2026/07/10 10:00:30.000, 100 %, 3000 MiB, 250.0 W",
            ]
        )
    )

    stats = parse_gpu_stats(stats_path)

    assert stats["gpu_stats_samples"] == 2
    assert stats["avg_gpu_utilization"] == pytest.approx(75.0)
    assert stats["peak_gpu_utilization"] == pytest.approx(100.0)
    assert stats["avg_memory_mib"] == pytest.approx(2000.0)
    assert stats["peak_memory_mib"] == pytest.approx(3000.0)


def test_harvest_associates_results_with_gpu_csv_and_writes_outputs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    exp = "fixture_exp"

    _write_json(
        tmp_path / "results" / exp / "run_a" / "results.json",
        {
            "run_id": "run_a",
            "relative_l2": 0.1,
            "run_meta": {
                "slurm_job_id": "123",
                "slurm_array_task_id": "4",
                "partition": "gpu-benchmark",
                "node": "gpu-node-1",
                "gpu_name": "NVIDIA GeForce RTX 5090",
                "wall_seconds": 7200.0,
            },
        },
    )
    slurm_logs = tmp_path / "slurm_logs"
    slurm_logs.mkdir()
    (slurm_logs / "gpu-123_4.csv").write_text(
        "\n".join(
            [
                "2026/07/10 10:00:00.000, 25 %, 1024 MiB, 150.0 W",
                "2026/07/10 10:00:30.000, 75 %, 2048 MiB, 200.0 W",
            ]
        )
    )

    main(["--exp", exp, "--slurm-logs", str(slurm_logs)])

    ledger_path = tmp_path / "results" / exp / "compute_ledger.json"
    csv_path = tmp_path / "results" / exp / "compute_ledger.csv"
    ledger = json.loads(ledger_path.read_text())

    assert csv_path.exists()
    assert ledger["totals"]["n_runs"] == 1
    assert ledger["totals"]["total_gpu_hours"] == pytest.approx(2.0)
    row = ledger["runs"][0]
    assert row["run_id"] == "run_a"
    assert row["slurm_job_id"] == "123"
    assert row["gpu_hours"] == pytest.approx(2.0)
    assert row["avg_gpu_utilization"] == pytest.approx(50.0)
    assert row["peak_gpu_utilization"] == pytest.approx(75.0)
    assert row["avg_memory_mib"] == pytest.approx(1536.0)

    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows[-1]["run_id"] == "TOTAL"
    assert float(rows[-1]["gpu_hours"]) == pytest.approx(2.0)


def test_harvest_keeps_local_runs_without_slurm_or_gpu_csv(tmp_path):
    exp = "local_exp"
    _write_json(
        tmp_path / "results" / exp / "local_run" / "results.json",
        {
            "run_id": "local_run",
            "relative_l2": 0.2,
            "run_meta": {
                "slurm_job_id": None,
                "slurm_array_task_id": None,
                "partition": None,
                "node": None,
                "gpu_name": None,
                "wall_seconds": 1800.0,
            },
        },
    )

    ledger = build_compute_ledger(
        exp,
        results_root=tmp_path / "results",
        slurm_logs=tmp_path / "slurm_logs",
    )

    row = ledger["runs"][0]
    assert row["gpu_hours"] is None
    assert row["n_gpus"] is None
    assert row["gpu_accounting_status"] == "no_gpu_evidence"
    assert row["slurm_job_id"] is None
    assert row["gpu_stats_path"] is None
    assert row["avg_gpu_utilization"] is None
    assert ledger["totals"]["runs_with_gpu_stats"] == 0


def test_harvest_uses_ddp_world_size_and_legacy_sidecar_name(tmp_path):
    exp = "ddp_exp"
    _write_json(
        tmp_path / "results" / exp / "run_g4" / "results.json",
        {
            "logical_run_id": "run_g4",
            "run_meta": {
                "slurm_job_id": "987",
                "world_size": 4,
                "gpu_name": "NVIDIA RTX 5090",
                "wall_seconds": 7200.0,
            },
        },
    )
    logs = tmp_path / "slurm_logs"
    logs.mkdir()
    # Old DDP wrappers did not include the `_0` suffix; keep the ledger
    # backward-compatible while new wrappers use gpu-<job>_0.csv.
    (logs / "gpu-987.csv").write_text("2026/07/11 10:00:00.000, 80 %, 2048 MiB, 200 W\n")

    ledger = build_compute_ledger(exp, results_root=tmp_path / "results", slurm_logs=logs)

    row = ledger["runs"][0]
    assert row["n_gpus"] == 4
    assert row["gpu_hours"] == pytest.approx(8.0)
    assert row["avg_gpu_utilization"] == pytest.approx(80.0)
    assert ledger["totals"]["total_gpu_hours"] == pytest.approx(8.0)


def test_harvest_can_be_restricted_to_resolution_evaluation_manifest(tmp_path):
    task = {
        "index": 0,
        "evaluation_id": "source__eval128",
        "source_logical_run_id": "source",
        "source_config_sha256": "config-hash",
        "checkpoint_sha256": "checkpoint-hash",
        "pde": "darcy_2d",
        "model_name": "fno",
        "protocol": "native",
        "train_resolution": 64,
        "eval_resolution": 128,
        "evaluation_data_schema_version": 2,
        "evaluation_data_signature": {"schema_version": 2, "resolution": 128},
        "output_path": "eval/output.json",
    }
    manifest = {
        "schema_version": 1,
        "kind": "resolution_evaluation",
        "evaluation_name": "eval_fixture",
        "tasks": [task],
        "batches": [{"id": "e000", "indices": [0]}],
    }
    manifest["manifest_sha256"] = manifest_digest(manifest)
    manifest_path = tmp_path / "evaluation_manifest.json"
    _write_json(manifest_path, manifest)
    _write_json(
        tmp_path / "eval/output.json",
        {
            "evaluation_id": "source__eval128",
            "pde": "darcy_2d",
            "model_name": "fno",
            "protocol": "native",
            "train_resolution": 64,
            "eval_resolution": 128,
            "evaluation_data_schema_version": 2,
            "evaluation_data_signature": {"schema_version": 2, "resolution": 128},
            "checkpoint_provenance": {
                "verified": True,
                "source_logical_run_id": "source",
                "source_planned_config_sha256": "config-hash",
                "checkpoint_sha256": "checkpoint-hash",
            },
            "run_meta": {
                "slurm_job_id": "44",
                "slurm_array_task_id": "0",
                "wall_seconds": 3600,
                "gpu_name": "RTX 5090",
                "world_size": 1,
            },
        },
    )

    ledger = build_compute_ledger(
        "ignored",
        evaluation_manifest=manifest_path,
        project_root=tmp_path,
        slurm_logs=tmp_path / "slurm_logs",
    )

    assert ledger["kind"] == "resolution_evaluation"
    assert ledger["experiment"] == "eval_fixture"
    assert ledger["runs"][0]["run_id"] == "source__eval128"
    assert ledger["totals"]["total_gpu_hours"] == pytest.approx(1.0)
