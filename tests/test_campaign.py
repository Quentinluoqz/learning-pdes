"""Tests for immutable, batched campaign orchestration."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.campaign import (
    _array_spec,
    _parse_index_spec,
    _sanitised_env,
    _submit,
    _validate_slurm_time,
    parse_sacct_output,
)
from src.campaign import (
    BatchGateError,
    CampaignValidationError,
    ManifestDriftError,
    assert_all_batches_accounted,
    assert_batch_may_submit,
    assert_git_source_compatible,
    assert_slurm_queue_capacity,
    build_manifest,
    initial_state,
    validate_campaign_results,
    validate_compute_ledger,
    write_or_validate_manifest,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _tiny_config(tmp_path: Path) -> Path:
    config = tmp_path / "tiny_campaign.yaml"
    config.write_text(
        "\n".join(
            [
                "name: source_name",
                "device: cpu",
                f"results_dir: {tmp_path / 'results'}",
                f"data_dir: {tmp_path / 'data'}",
                "data:",
                "  pde: burgers_1d",
                "  resolution: 16",
                "  n_train: 4",
                "  n_test: 2",
                "model:",
                "  name: fno",
                "training:",
                "  epochs: 1",
                "sweep:",
                "  model.name: [fno, deeponet]",
                "  seed: [0, 1]",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return config


def _write_valid_result(manifest: dict, task: dict, root: Path) -> None:
    output = root / task["logical_output_dir"]
    output.mkdir(parents=True, exist_ok=True)
    (output / "results.json").write_text(
        json.dumps(
            {
                "run_id": task["logical_run_id"],
                "logical_run_id": task["logical_run_id"],
                "planned_config_sha256": task["resolved_config_sha256"],
                "pde": task["pde"],
                "model_name": task["model_name"],
                "data_schema_version": task["data_schema_version"],
                "data_signature": task["data_signature"],
                "relative_l2": 0.1,
                "run_meta": {"git_commit": manifest["git_commit"][:7]},
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def test_exp_b_is_frozen_into_three_30_task_batches():
    manifest = build_manifest(
        PROJECT_ROOT / "configs/experiments/exp_b_data_efficiency.yaml",
        "campaign_fixture",
        project_root=PROJECT_ROOT,
        git_revision="a" * 40,
    )

    assert len(manifest["tasks"]) == 90
    assert [len(batch["indices"]) for batch in manifest["batches"]] == [30, 30, 30]
    assert manifest["slurm"]["account"] == "default"
    assert manifest["slurm"]["partition"] == "gpu"
    assert manifest["slurm"]["qos"] == "normal"


def test_manifest_records_explicit_slurm_target(tmp_path: Path) -> None:
    config = _tiny_config(tmp_path)
    manifest = build_manifest(
        config,
        "benchmark_campaign",
        project_root=tmp_path,
        git_revision="feedface",
        slurm_account="benchmark",
        slurm_partition="gpu-benchmark",
        slurm_qos="standard",
    )

    assert manifest["slurm"] == {
        "account": "benchmark",
        "partition": "gpu-benchmark",
        "qos": "standard",
        "max_array_concurrency": 30,
        "batch_size": 30,
    }


@pytest.mark.parametrize(
    ("config_name", "experiment_name", "expected_tasks", "expected_batches"),
    [
        ("exp_b_data_efficiency.yaml", "benchmark_data_efficiency_v1", 90, [30, 30, 30]),
        ("exp_e_noise.yaml", "benchmark_noise_v1", 72, [30, 30, 12]),
        ("exp_h_ns2d_baseline.yaml", "benchmark_ns2d_v1", 9, [9]),
        ("exp_i_resolution_scaling.yaml", "benchmark_resolution_v1", 24, [24]),
        ("exp_c_resolution.yaml", "benchmark_resgen_v1", 36, [30, 6]),
        ("exp_g_perf_ablation.yaml", "benchmark_perf_v1", 4, [4]),
    ],
)
def test_main_campaign_grid_and_batch_contract(
    config_name, experiment_name, expected_tasks, expected_batches
):
    manifest = build_manifest(
        PROJECT_ROOT / "configs/experiments" / config_name,
        experiment_name,
        project_root=PROJECT_ROOT,
        git_revision="a" * 40,
    )

    assert len(manifest["tasks"]) == expected_tasks
    assert [len(batch["indices"]) for batch in manifest["batches"]] == expected_batches
    assert all(len(batch["indices"]) <= 30 for batch in manifest["batches"])


def test_resolution_512_fno_seed0_pilot_is_index_18():
    manifest = build_manifest(
        PROJECT_ROOT / "configs/experiments/exp_i_resolution_scaling.yaml",
        "benchmark_resolution_v1",
        project_root=PROJECT_ROOT,
        git_revision="a" * 40,
    )
    task = manifest["tasks"][18]

    assert task["planned_overrides"]["data.resolution"] == "512"
    assert task["planned_overrides"]["model.name"] == "fno"
    assert task["planned_overrides"]["seed"] == "0"


def test_manifest_cannot_be_mutated_after_creation(tmp_path):
    config = _tiny_config(tmp_path)
    manifest = build_manifest(config, "frozen", project_root=tmp_path, git_revision="a" * 40)
    path = tmp_path / "results" / "frozen" / "campaign_manifest.json"

    persisted, created = write_or_validate_manifest(manifest, path)
    same, created_again = write_or_validate_manifest(manifest, path)

    assert created is True
    assert created_again is False
    assert same["manifest_sha256"] == persisted["manifest_sha256"]

    changed = build_manifest(
        config,
        "frozen",
        project_root=tmp_path,
        extra_overrides={"model.width": "99"},
        git_revision="a" * 40,
    )
    with pytest.raises(ManifestDriftError):
        write_or_validate_manifest(changed, path)


def test_next_batch_is_blocked_until_previous_is_accounted():
    manifest = build_manifest(
        PROJECT_ROOT / "configs/experiments/exp_b_data_efficiency.yaml",
        "campaign_fixture",
        project_root=PROJECT_ROOT,
        git_revision="a" * 40,
    )
    state = initial_state(manifest)

    with pytest.raises(BatchGateError, match="not accounted"):
        assert_batch_may_submit(manifest, state, "b001")

    state["batches"]["b000"]["accounted_at"] = "2026-07-11T00:00:00+00:00"
    assert assert_batch_may_submit(manifest, state, "b001")["id"] == "b001"


def test_finalization_requires_every_batch_to_be_accounted():
    manifest = build_manifest(
        PROJECT_ROOT / "configs/experiments/exp_b_data_efficiency.yaml",
        "campaign_fixture",
        project_root=PROJECT_ROOT,
        git_revision="a" * 40,
    )
    state = initial_state(manifest)

    with pytest.raises(BatchGateError, match="Finalization requires"):
        assert_all_batches_accounted(manifest, state)

    for batch in manifest["batches"]:
        state["batches"][batch["id"]]["accounted_at"] = "2026-07-11T00:00:00+00:00"
    assert_all_batches_accounted(manifest, state)


def test_batch_ledger_requires_manifest_gpu_hours_and_utilization(tmp_path):
    path = tmp_path / "compute_ledger.json"
    row = {
        "run_id": "run-0",
        "n_gpus": 1,
        "gpu_accounting_status": "verified_gpu",
        "gpu_hours": 0.25,
        "gpu_stats_samples": 3,
        "avg_gpu_utilization": 40.0,
    }
    path.write_text(
        json.dumps({"manifest_sha256": "manifest", "runs": [row]}),
        encoding="utf-8",
    )

    validate_compute_ledger(path, manifest_sha256="manifest", required_run_ids={"run-0"})

    path.write_text(
        json.dumps({"manifest_sha256": "stale", "runs": [row]}),
        encoding="utf-8",
    )
    with pytest.raises(CampaignValidationError, match="different manifest"):
        validate_compute_ledger(path, manifest_sha256="manifest", required_run_ids={"run-0"})

    row["gpu_stats_samples"] = 0
    path.write_text(
        json.dumps({"manifest_sha256": "manifest", "runs": [row]}),
        encoding="utf-8",
    )
    with pytest.raises(CampaignValidationError, match="utilization samples"):
        validate_compute_ledger(path, manifest_sha256="manifest", required_run_ids={"run-0"})


def test_global_slurm_queue_limit_counts_expanded_array_tasks(monkeypatch, tmp_path):
    import src.campaign as campaign

    seen: list[list[str]] = []

    def _fake_run(command, **_kwargs):
        seen.append(command)
        return SimpleNamespace(returncode=0, stdout="1_0\n1_1\n", stderr="")

    monkeypatch.setattr(campaign.subprocess, "run", _fake_run)
    assert assert_slurm_queue_capacity(28, user="fixture", project_root=tmp_path) == 2
    with pytest.raises(BatchGateError, match="global queue limit"):
        assert_slurm_queue_capacity(29, user="fixture", project_root=tmp_path)
    assert "--array" in seen[0]


def test_evidence_only_descendant_commit_preserves_source_provenance(monkeypatch, tmp_path):
    import src.campaign as campaign

    monkeypatch.setattr(campaign, "git_commit", lambda _root: "head")
    monkeypatch.setattr(
        campaign.subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(returncode=0, stdout="", stderr=""),
    )
    monkeypatch.setattr(
        campaign,
        "_git",
        lambda _root, *args: (
            "artifacts/run_events.md\nartifacts/progress/day_01.md\nresults/exp/compute_ledger.json"
            if args[:2] == ("diff", "--name-only")
            else ""
        ),
    )
    assert assert_git_source_compatible("planned", tmp_path) == "head"

    monkeypatch.setattr(
        campaign,
        "_git",
        lambda _root, *args: "scripts/train.py" if args[:2] == ("diff", "--name-only") else "",
    )
    with pytest.raises(ManifestDriftError, match="Executable/config"):
        assert_git_source_compatible("planned", tmp_path)


def test_sacct_parser_preserves_array_task_identity_and_terminal_states():
    rows = parse_sacct_output(
        "20513_16|COMPLETED|0:0\n20513_17|FAILED|1:0\n20513.batch|COMPLETED|0:0\n"
    )

    assert rows[16]["job_id"] == "20513_16"
    assert rows[16]["state"] == "COMPLETED"
    assert rows[17]["job_id"] == "20513_17"
    assert rows[17]["state"] == "FAILED"
    assert _array_spec([0, 1, 2, 5, 7, 8]) == "0-2,5,7-8"
    assert _parse_index_spec("0-2,5,7-8") == [0, 1, 2, 5, 7, 8]


@pytest.mark.parametrize("spec", ["", "3-1", "a", "1,,2", "-1"])
def test_invalid_campaign_index_specs_are_rejected(spec):
    with pytest.raises(ValueError):
        _parse_index_spec(spec)


def test_slurm_time_override_is_bounded_by_qos():
    assert _validate_slurm_time("12:00:00") == "12:00:00"
    assert _validate_slurm_time("3-00:00:00") == "3-00:00:00"
    for invalid in ("", "3-24:00:00", "72:00", "73:00:00"):
        with pytest.raises(ValueError):
            _validate_slurm_time(invalid)


def test_campaign_submission_binds_account_partition_and_qos():
    job_id, command = _submit(
        PROJECT_ROOT / "results/test/campaign_manifest.json",
        {"slurm": {"account": "default", "partition": "gpu", "qos": "normal"}},
        [0],
        batch_id="b000",
        kind="batch",
        dry=True,
    )

    assert job_id is None
    assert command[:8] == [
        "sbatch",
        "--parsable",
        "--account",
        "default",
        "--partition",
        "gpu",
        "--qos",
        "normal",
    ]


def test_campaign_validation_rejects_missing_and_extra_outputs(tmp_path):
    config = _tiny_config(tmp_path)
    manifest = build_manifest(config, "validated", project_root=tmp_path, git_revision="a" * 40)

    _write_valid_result(manifest, manifest["tasks"][0], tmp_path)
    results, problems = validate_campaign_results(manifest, project_root=tmp_path)
    assert len(results) == 1
    assert any("missing results.json" in problem for problem in problems)

    for task in manifest["tasks"][1:]:
        _write_valid_result(manifest, task, tmp_path)
    extra = tmp_path / "results" / "validated" / "unplanned" / "results.json"
    extra.parent.mkdir(parents=True)
    extra.write_text("{}", encoding="utf-8")

    results, problems = validate_campaign_results(manifest, project_root=tmp_path)
    assert len(results) == 4
    assert any("unplanned result output" in problem for problem in problems)


def test_submission_environment_removes_inherited_sbatch_policy(monkeypatch):
    monkeypatch.setenv("SBATCH_QOS", "wrong-qos")
    monkeypatch.setenv("SBATCH_PARTITION", "wrong-partition")
    monkeypatch.setenv("KEEP_ME", "yes")

    env = _sanitised_env({"CAMPAIGN_MANIFEST": "/tmp/manifest.json"})

    assert "SBATCH_QOS" not in env
    assert "SBATCH_PARTITION" not in env
    assert env["KEEP_ME"] == "yes"
    assert env["CAMPAIGN_MANIFEST"] == "/tmp/manifest.json"


def test_worker_may_carry_failure_evidence_but_not_dirty_source(monkeypatch, tmp_path):
    import src.campaign as campaign

    monkeypatch.setattr(
        campaign,
        "_git",
        lambda *_args: " M artifacts/run_events.md\n M artifacts/compute_budget.md\n",
    )
    campaign.assert_clean_tracked_worktree(
        tmp_path,
        allowed_dirty_paths={"artifacts/run_events.md", "artifacts/compute_budget.md"},
    )

    # _git strips the leading whitespace of the first porcelain record.  The
    # worker must still recognise an allowed unstaged evidence file.
    monkeypatch.setattr(
        campaign,
        "_git",
        lambda *_args: "M artifacts/run_events.md",
    )
    campaign.assert_clean_tracked_worktree(
        tmp_path,
        allowed_dirty_paths={"artifacts/run_events.md"},
    )

    monkeypatch.setattr(campaign, "_git", lambda *_args: " M scripts/train.py\n")
    with pytest.raises(Exception, match="uncommitted"):
        campaign.assert_clean_tracked_worktree(
            tmp_path,
            allowed_dirty_paths={"artifacts/run_events.md"},
        )

    monkeypatch.setattr(campaign, "_git", lambda *_args: "?? scripts/local_patch.py\n")
    with pytest.raises(Exception, match="uncommitted"):
        campaign.assert_clean_tracked_worktree(tmp_path)


def test_atomic_write_json_survives_transient_home_outage(tmp_path, monkeypatch):
    """A shared-Home blip must not kill a long-lived controller.

    Regression test for the T6 controller doom loop: `_atomic_write_json`
    raised on the first `mkdir` failure, so a few seconds of shared-Home
    unavailability crashed a campaign that had been running for hours.
    """
    import src.campaign as campaign_module

    target = tmp_path / "nested" / "controller_state.json"
    real_mkdir = Path.mkdir
    calls = {"n": 0}

    def flaky_mkdir(self, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise FileNotFoundError(2, "No such file or directory", str(self))
        return real_mkdir(self, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", flaky_mkdir)
    monkeypatch.setattr(campaign_module.time, "sleep", lambda _seconds: None)

    campaign_module._atomic_write_json(target, {"status": "running"})

    assert json.loads(target.read_text())["status"] == "running"
    assert calls["n"] == 3, "should have retried past the two simulated outages"


def test_atomic_write_json_still_raises_on_permanent_failure(tmp_path, monkeypatch):
    """Retrying must not mask a genuinely broken destination."""
    import src.campaign as campaign_module

    def always_fails(self, *args, **kwargs):
        raise PermissionError(13, "Permission denied", str(self))

    monkeypatch.setattr(Path, "mkdir", always_fails)
    monkeypatch.setattr(campaign_module.time, "sleep", lambda _seconds: None)

    with pytest.raises(OSError, match="Could not atomically write"):
        campaign_module._atomic_write_json(tmp_path / "x" / "state.json", {"a": 1}, attempts=3)
