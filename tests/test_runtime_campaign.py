from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

import scripts.benchmark_solver_vs_model as benchmark_module
from scripts.benchmark_solver_vs_model import _load_run_config
from scripts.plot_runtime_speedup import plot_runtime_speedup
from scripts.runtime_benchmarks import _validate_reference_bindings, build_runtime_manifest
from src.campaign import build_manifest, write_or_validate_manifest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _source_campaign(
    tmp_path: Path,
    name: str,
    *,
    pde: str,
    resolutions: list[int],
    pdes: list[str] | None = None,
) -> Path:
    root = tmp_path / name
    config_path = root / "config.yaml"
    root.mkdir(parents=True)
    sweep_lines = [f"  data.resolution: {resolutions}", "  seed: [0]"]
    if pdes is not None:
        sweep_lines.insert(0, f"  data.pde: {pdes}")
    config_path.write_text(
        "\n".join(
            [
                f"name: {name}",
                "device: cuda",
                f"results_dir: {root / 'runs'}",
                f"data_dir: {root / 'data'}",
                "data:",
                f"  pde: {pde}",
                "  resolution: 64",
                "  n_train: 4",
                "  n_test: 32",
                "  seed: 19",
                "  t_in: 10",
                "  t_out: 20",
                "  record_dt: 1.0",
                "model:",
                "  name: fno",
                "  width: 4",
                "  modes: 4",
                "  n_layers: 1",
                "training:",
                "  epochs: 1",
                "sweep:",
                *sweep_lines,
                "",
            ]
        ),
        encoding="utf-8",
    )
    manifest = build_manifest(
        config_path,
        name,
        project_root=PROJECT_ROOT,
        git_revision="a" * 40,
    )
    manifest_path = root / "campaign_manifest.json"
    write_or_validate_manifest(manifest, manifest_path)

    ledger_rows = []
    for task in manifest["tasks"]:
        run_dir = Path(task["logical_output_dir"])
        run_dir.mkdir(parents=True)
        results_path = run_dir / "results.json"
        results_path.write_text(
            json.dumps(
                {
                    "run_id": task["logical_run_id"],
                    "logical_run_id": task["logical_run_id"],
                    "planned_config_sha256": task["resolved_config_sha256"],
                    "pde": task["pde"],
                    "model_name": task["model_name"],
                    "relative_l2": 0.1,
                    "data_schema_version": task["data_schema_version"],
                    "data_signature": task["data_signature"],
                    "run_meta": {"git_commit": "aaaaaaa"},
                }
            ),
            encoding="utf-8",
        )
        checkpoint = run_dir / "checkpoints" / "best.pt"
        checkpoint.parent.mkdir()
        checkpoint.write_bytes(f"checkpoint-{task['index']}".encode())
        ledger_rows.append({"run_id": task["logical_run_id"], "gpu_hours": 0.25})

    (root / "compute_ledger.json").write_text(
        json.dumps(
            {
                "experiment": name,
                "manifest_sha256": manifest["manifest_sha256"],
                "runs": ledger_rows,
            }
        ),
        encoding="utf-8",
    )
    return manifest_path


def test_runtime_plan_freezes_six_checkpoint_and_ledger_bound_tasks(tmp_path: Path) -> None:
    baseline = _source_campaign(
        tmp_path,
        "baseline",
        pde="burgers_1d",
        resolutions=[64],
        pdes=["burgers_1d", "darcy_2d"],
    )
    resolution = _source_campaign(
        tmp_path,
        "resolution",
        pde="darcy_2d",
        resolutions=[128, 256],
    )
    highres = _source_campaign(
        tmp_path,
        "highres",
        pde="darcy_2d",
        resolutions=[512],
    )
    ns2d = _source_campaign(
        tmp_path,
        "ns2d",
        pde="navier_stokes_2d",
        resolutions=[64],
    )

    manifest = build_runtime_manifest(
        source_manifests={
            "baseline": baseline,
            "resolution": resolution,
            "highres": highres,
            "ns2d": ns2d,
        },
        output_dir=tmp_path / "runtime_speedup_v1",
        n_samples=32,
        n_model_runs=7,
    )

    assert manifest["kind"] == "runtime_benchmark"
    assert manifest["n_tasks"] == 6
    assert [task["index"] for task in manifest["tasks"]] == list(range(6))
    assert [task["resolution"] for task in manifest["tasks"] if task["pde"] == "darcy_2d"] == [
        64,
        128,
        256,
        512,
    ]
    assert all(task["devices"] == ["cpu", "cuda"] for task in manifest["tasks"])
    assert all(task["batch_sizes"] == [1, 32] for task in manifest["tasks"])
    assert all(task["train_gpu_hours"] == 0.25 for task in manifest["tasks"])
    assert all(len(task["checkpoint_sha256"]) == 64 for task in manifest["tasks"])
    assert all(len(task["source_results_sha256"]) == 64 for task in manifest["tasks"])
    assert all(task["n_model_runs"] == 7 for task in manifest["tasks"])
    highres_task = next(task for task in manifest["tasks"] if task["resolution"] == 512)
    assert highres_task["source_manifest_path"].endswith("highres/campaign_manifest.json")

    with pytest.raises(ValueError, match="Tuned res512 checkpoint SHA-256 mismatch"):
        build_runtime_manifest(
            source_manifests={
                "baseline": baseline,
                "resolution": resolution,
                "highres": highres,
                "ns2d": ns2d,
            },
            output_dir=tmp_path / "runtime_speedup_v4",
            expected_highres_checkpoint_sha256="0" * 64,
        )


def test_runtime_v4_keeps_all_five_non_res512_bindings() -> None:
    fields = {
        "source_logical_run_id": "run",
        "checkpoint_sha256": "a" * 64,
        "source_config_sha256": "b" * 64,
        "data_signature": {"resolution": 64},
        "train_gpu_hours": 0.25,
    }
    reference = {
        "tasks": [
            {"pde": "darcy_2d", "resolution": 64, **fields},
            {"pde": "darcy_2d", "resolution": 512, **fields},
        ]
    }
    candidate = [
        {"pde": "darcy_2d", "resolution": 64, **fields},
        {
            "pde": "darcy_2d",
            "resolution": 512,
            **{**fields, "checkpoint_sha256": "c" * 64},
        },
    ]

    _validate_reference_bindings(candidate, reference)
    candidate[0]["checkpoint_sha256"] = "d" * 64
    with pytest.raises(ValueError, match="Non-res512 runtime binding drift"):
        _validate_reference_bindings(candidate, reference)


def test_runtime_speedup_plot_handles_singleton_pdes(tmp_path: Path) -> None:
    rows = [
        {"pde": "darcy_2d", "resolution": 64, "speedup": 10.0, "source": "a"},
        {"pde": "darcy_2d", "resolution": 128, "speedup": 30.0, "source": "b"},
        {"pde": "burgers_1d", "resolution": 64, "speedup": 4.0, "source": "c"},
        {
            "pde": "navier_stokes_2d",
            "resolution": 64,
            "speedup": 100.0,
            "source": "d",
        },
    ]
    output = tmp_path / "speedup_vs_resolution"
    summary = plot_runtime_speedup(rows, output, device="cuda", batch_size=1)

    assert output.with_suffix(".png").is_file()
    assert output.with_suffix(".pdf").is_file()
    assert len(summary) == 4


def test_benchmark_reconstructs_config_from_source_campaign(tmp_path: Path) -> None:
    manifest_path = _source_campaign(
        tmp_path,
        "source_without_root_snapshot",
        pde="darcy_2d",
        resolutions=[64],
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    task = manifest["tasks"][0]
    run_dir = Path(task["logical_output_dir"])
    results = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))

    cfg, provenance = _load_run_config(run_dir, results)

    assert cfg.data.pde == "darcy_2d"
    assert cfg.data.resolution == 64
    assert provenance["source_manifest_sha256"] == manifest["manifest_sha256"]


def test_benchmark_recovers_frozen_config_from_source_git_commit(
    tmp_path: Path, monkeypatch
) -> None:
    config = PROJECT_ROOT / "configs/experiments/exp_a_baseline.yaml"
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    manifest = build_manifest(
        config,
        "archived_source",
        project_root=PROJECT_ROOT,
        git_revision=revision,
    )
    task = manifest["tasks"][0]
    root = tmp_path / "archived_source"
    root.mkdir()
    (root / "campaign_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    run_dir = root / "run"
    run_dir.mkdir()
    results = {
        "logical_run_id": task["logical_run_id"],
        "planned_config_sha256": task["resolved_config_sha256"],
        "resolved_config_sha256": task["resolved_config_sha256"],
        "execution_overrides": {},
    }

    original_hash = benchmark_module._file_sha256
    live_config = config.resolve()

    def simulate_live_config_drift(path: Path) -> str:
        if Path(path).resolve() == live_config:
            return "0" * 64
        return original_hash(path)

    monkeypatch.setattr(benchmark_module, "_file_sha256", simulate_live_config_drift)
    cfg, provenance = _load_run_config(run_dir, results)

    assert cfg.data.pde == task["pde"]
    assert provenance["config_source"].startswith(f"git:{revision}:configs/")
    assert provenance["source_manifest_sha256"] == manifest["manifest_sha256"]


def test_benchmark_records_parser_drift_without_weakening_frozen_bindings(
    tmp_path: Path, monkeypatch
) -> None:
    manifest_path = _source_campaign(
        tmp_path,
        "parser_drift",
        pde="darcy_2d",
        resolutions=[64],
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    task = manifest["tasks"][0]
    run_dir = Path(task["logical_output_dir"])
    results = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))

    monkeypatch.setattr(
        benchmark_module,
        "resolved_config_sha256",
        lambda _cfg: "f" * 64,
    )
    cfg, provenance = _load_run_config(run_dir, results)

    assert cfg.data.pde == "darcy_2d"
    assert provenance["frozen_resolved_config_sha256"] == task["resolved_config_sha256"]
    assert provenance["reconstructed_resolved_config_sha256"] == "f" * 64
    assert provenance["resolved_config_status"] == "parser_drift"
