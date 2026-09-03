"""Planning coverage for explicit checkpoint-bound resolution evaluation."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

import pytest

from scripts import resolution_evals
from scripts.plot_resolution_scaling import collect_eval_rows
from scripts.resolution_evals import verify_evaluation_data
from src.campaign import (
    CampaignStateStore,
    build_manifest,
    git_commit,
    manifest_digest,
    write_or_validate_manifest,
)
from src.config import load_config
from src.data.paths import dataset_signature
from src.resolution_eval import (
    build_resolution_evaluation_manifest,
    validate_resolution_evaluation_result,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _source_manifest(tmp_path: Path, config_name: str, name: str) -> Path:
    manifest = build_manifest(
        PROJECT_ROOT / "configs/experiments" / config_name,
        name,
        project_root=PROJECT_ROOT,
        git_revision=git_commit(PROJECT_ROOT),
    )
    path = tmp_path / f"{name}_training_manifest.json"
    write_or_validate_manifest(manifest, path)
    return path


def test_zero_shot_manifest_binds_6_res64_checkpoints_to_18_eval_tasks(tmp_path):
    source = _source_manifest(tmp_path, "exp_i_resolution_scaling.yaml", "source_i")

    manifest = build_resolution_evaluation_manifest(
        source,
        "zero_shot_fixture",
        project_root=PROJECT_ROOT,
        mode="zero_shot",
        source_resolution=64,
        eval_resolutions=[128, 256, 512],
        model_names={"fno", "unet"},
        require_checkpoint_files=False,
    )

    assert len(manifest["tasks"]) == 18
    assert [len(batch["indices"]) for batch in manifest["batches"]] == [18]
    assert {task["eval_resolution"] for task in manifest["tasks"]} == {128, 256, 512}
    assert {task["source_logical_run_id"] for task in manifest["tasks"]}
    assert all(task["checkpoint"].endswith("/checkpoints/best.pt") for task in manifest["tasks"])
    assert all(task["protocol"] in {"native", "interp"} for task in manifest["tasks"])


def test_resolution_ladder_manifest_batches_36_tasks_without_exceeding_30(tmp_path):
    source = _source_manifest(tmp_path, "exp_c_resolution.yaml", "source_c")

    manifest = build_resolution_evaluation_manifest(
        source,
        "ladder_fixture",
        project_root=PROJECT_ROOT,
        mode="ladder",
        require_checkpoint_files=False,
    )

    assert len(manifest["tasks"]) == 36
    assert [len(batch["indices"]) for batch in manifest["batches"]] == [30, 6]
    assert all(
        task["eval_resolution"] == task["train_resolution"] * 2 for task in manifest["tasks"]
    )


def test_resolution_planning_requires_selected_checkpoints_by_default(tmp_path):
    source = _source_manifest(
        tmp_path, "exp_i_resolution_scaling.yaml", "missing_checkpoint_fixture"
    )

    with pytest.raises(FileNotFoundError, match="requires every selected training checkpoint"):
        build_resolution_evaluation_manifest(
            source,
            "must_fail_without_checkpoints",
            project_root=PROJECT_ROOT,
            mode="zero_shot",
            source_resolution=64,
            eval_resolutions=[128],
            model_names={"fno", "unet"},
        )


def test_resolution_plan_freezes_existing_checkpoint_sha256(tmp_path, monkeypatch):
    config_path = tmp_path / "source.yaml"
    config_path.write_text(
        "\n".join(
            [
                "name: source",
                "device: cpu",
                f"data_dir: {tmp_path / 'data'}",
                f"results_dir: {tmp_path / 'results'}",
                "data:",
                "  pde: burgers_1d",
                "  resolution: 16",
                "  n_train: 4",
                "  n_test: 2",
                "model:",
                "  name: fno",
                "training:",
                "  epochs: 1",
                "",
            ]
        ),
        encoding="utf-8",
    )
    source_manifest = build_manifest(
        config_path, "source", project_root=tmp_path, git_revision="fixture-commit"
    )
    source_path = tmp_path / "training_manifest.json"
    write_or_validate_manifest(source_manifest, source_path)
    checkpoint = (
        tmp_path / source_manifest["tasks"][0]["logical_output_dir"] / "checkpoints" / "best.pt"
    )
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"frozen checkpoint bytes")
    monkeypatch.setattr(
        "src.resolution_eval.assert_git_source_compatible",
        lambda _commit, _root: "fixture-commit",
    )

    manifest = build_resolution_evaluation_manifest(
        source_path,
        "frozen_hash_fixture",
        project_root=tmp_path,
        mode="ladder",
    )

    assert (
        manifest["tasks"][0]["checkpoint_sha256"]
        == hashlib.sha256(b"frozen checkpoint bytes").hexdigest()
    )


def test_evaluation_result_rejects_checkpoint_hash_mismatch(tmp_path):
    output = tmp_path / "eval" / "eval_res_128.json"
    output.parent.mkdir(parents=True)
    task = {
        "evaluation_id": "source__eval128",
        "source_logical_run_id": "source",
        "source_config_sha256": "config-hash",
        "checkpoint_sha256": "expected-checkpoint-hash",
        "pde": "darcy_2d",
        "model_name": "fno",
        "protocol": "native",
        "train_resolution": 64,
        "eval_resolution": 128,
        "evaluation_data_schema_version": 2,
        "evaluation_data_signature": {"schema_version": 2, "resolution": 128},
        "output_path": str(output),
    }
    result = {
        "evaluation_id": task["evaluation_id"],
        "pde": task["pde"],
        "model_name": task["model_name"],
        "protocol": task["protocol"],
        "train_resolution": task["train_resolution"],
        "eval_resolution": task["eval_resolution"],
        "evaluation_data_schema_version": task["evaluation_data_schema_version"],
        "evaluation_data_signature": task["evaluation_data_signature"],
        "checkpoint_provenance": {
            "verified": True,
            "source_logical_run_id": task["source_logical_run_id"],
            "source_planned_config_sha256": task["source_config_sha256"],
            "checkpoint_sha256": "a-different-checkpoint",
        },
    }
    output.write_text(json.dumps(result), encoding="utf-8")

    _, problems = validate_resolution_evaluation_result({}, task, project_root=tmp_path)
    assert any("checkpoint SHA-256" in problem for problem in problems)

    result["checkpoint_provenance"]["checkpoint_sha256"] = task["checkpoint_sha256"]
    output.write_text(json.dumps(result), encoding="utf-8")
    _, problems = validate_resolution_evaluation_result({}, task, project_root=tmp_path)
    assert not problems


def test_verify_evaluation_data_loads_each_unique_target_signature(tmp_path, monkeypatch):
    config_path = tmp_path / "tiny_eval.yaml"
    config_path.write_text(
        "\n".join(
            [
                "name: eval_fixture",
                "device: cpu",
                f"data_dir: {tmp_path / 'data'}",
                f"results_dir: {tmp_path / 'results'}",
                "data:",
                "  pde: burgers_1d",
                "  resolution: 16",
                "  n_train: 4",
                "  n_test: 2",
                "model:",
                "  name: fno",
                "training:",
                "  epochs: 1",
                "",
            ]
        ),
        encoding="utf-8",
    )
    cfg = load_config(config_path, overrides={"name": "eval_fixture"})
    target = dataclasses.replace(cfg.data, resolution=32, subsample_factor=1, target_resolution=0)
    seen: list[tuple[int, str]] = []

    def _fake_build_dataset(data_cfg, *, split):
        seen.append((data_cfg.resolution, split))
        return object()

    monkeypatch.setattr("scripts.resolution_evals.build_dataset", _fake_build_dataset)
    task = {
        "index": 0,
        "planned_overrides": {"name": "eval_fixture"},
        "eval_resolution": 32,
        "evaluation_data_signature": dataset_signature(target),
    }
    manifest = {"config": {"path": str(config_path)}, "tasks": [task, {**task, "index": 1}]}

    assert verify_evaluation_data(manifest, project_root=tmp_path) == 1
    assert seen == [(32, "test")]


def test_plot_collects_nested_manifest_evaluation_outputs(tmp_path):
    exp_dir = tmp_path / "exp_i"
    source = exp_dir / "run_64" / "results.json"
    source.parent.mkdir(parents=True)
    source.write_text("{}", encoding="utf-8")
    path = exp_dir / "run_64" / "evaluations" / "zero_shot" / "eval_res_128.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {
                "pde": "darcy_2d",
                "model_name": "fno",
                "model_impl": "fno2d",
                "protocol": "native",
                "train_resolution": 64,
                "eval_resolution": 128,
                "relative_l2": 0.125,
                "checkpoint_provenance": {"source_results_path": str(source)},
            }
        ),
        encoding="utf-8",
    )

    rows = collect_eval_rows(exp_dir, 64)
    assert len(rows) == 1
    assert rows[0]["eval_resolution"] == 128
    assert rows[0]["model_family"] == "fno"


def test_resolution_failure_record_is_required_and_enables_dry_retry(tmp_path, monkeypatch):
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
        "output_path": "evaluations/eval_res_128.json",
    }
    manifest = {
        "schema_version": 1,
        "kind": "resolution_evaluation",
        "evaluation_name": "eval_fixture",
        "slurm": {"partition": "gpu", "qos": "normal"},
        "tasks": [task],
        "batches": [{"id": "e000", "indices": [0]}],
    }
    manifest["manifest_sha256"] = manifest_digest(manifest)
    path = tmp_path / "evaluation_manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(resolution_evals, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(resolution_evals, "_sacct", lambda _job: "999_0|FAILED|1:0\n")
    (tmp_path / "slurm_logs").mkdir()
    (tmp_path / "slurm_logs" / "lpde-res-eval-999_0.err").write_text(
        "traceback\n", encoding="utf-8"
    )

    assert (
        resolution_evals.main(
            [
                "record-failure",
                "--manifest",
                str(path),
                "--index",
                "0",
                "--job-id",
                "999",
                "--classification",
                "FIXTURE",
            ]
        )
        == 0
    )
    state = CampaignStateStore(path.with_name("evaluation_state.json"), manifest).read()
    assert state["failure_records"]["0"][0]["raw_sacct"] == "999_0|FAILED|1:0"
    assert "Resolution-evaluation failure" in (tmp_path / "artifacts/run_events.md").read_text()

    assert (
        resolution_evals.main(["retry", "--manifest", str(path), "--index", "0", "--dry-run"]) == 0
    )
