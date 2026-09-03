from __future__ import annotations

import subprocess

import pytest

from agent.slurm import CliSlurm, SlurmCommandError


def test_cli_slurm_resource_overrides_are_explicit_sbatch_options(tmp_path) -> None:
    adapter = CliSlurm(
        log_path=tmp_path / "agent.log",
        partition="GPU",
        qos="approved_qos",
    )
    observed = {}

    def fake_run(command, *, env=None):
        observed["command"] = command
        observed["env"] = env
        return subprocess.CompletedProcess(command, 0, stdout="12345\n", stderr="")

    adapter._run = fake_run  # type: ignore[method-assign]
    job_id = adapter.submit(tmp_path / "one.sbatch", {"CONFIG": "base.yaml"})

    assert job_id == 12345
    assert observed["command"] == [
        "sbatch",
        "--parsable",
        "--partition=GPU",
        "--qos=approved_qos",
        str(tmp_path / "one.sbatch"),
    ]
    assert observed["env"] == {"CONFIG": "base.yaml"}


def test_cli_slurm_retries_transient_getcwd_failure_before_job_exists(tmp_path) -> None:
    delays = []
    adapter = CliSlurm(
        log_path=tmp_path / "agent.log",
        submit_retries=2,
        submit_retry_delay=3,
        sleep=delays.append,
    )
    attempts = 0

    def fake_run(command, *, env=None):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise SlurmCommandError(command, stderr="sbatch: error: getcwd failed")
        return subprocess.CompletedProcess(command, 0, stdout="12345\n", stderr="")

    adapter._run = fake_run  # type: ignore[method-assign]

    assert adapter.submit(tmp_path / "one.sbatch", {}) == 12345
    assert attempts == 2
    assert delays == [3]


def test_cli_slurm_does_not_retry_non_transient_submission_error(tmp_path) -> None:
    adapter = CliSlurm(
        log_path=tmp_path / "agent.log",
        submit_retries=3,
        sleep=lambda _delay: pytest.fail("non-transient failure must not sleep"),
    )

    def fake_run(command, *, env=None):
        raise SlurmCommandError(command, stderr="sbatch: error: invalid account")

    adapter._run = fake_run  # type: ignore[method-assign]
    with pytest.raises(SlurmCommandError, match="invalid account"):
        adapter.submit(tmp_path / "one.sbatch", {})


def test_cli_slurm_retries_transient_sacct_database_failure(tmp_path) -> None:
    delays = []
    adapter = CliSlurm(
        log_path=tmp_path / "agent.log",
        control_retries=2,
        control_retry_delay=4,
        sleep=delays.append,
    )
    sacct_attempts = 0

    def fake_run(command, *, env=None):
        nonlocal sacct_attempts
        if command[0] == "squeue":
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")
        sacct_attempts += 1
        if sacct_attempts == 1:
            raise SlurmCommandError(
                command,
                stderr=(
                    "sacct: error: _open_persist_conn: failed to open persistent "
                    "connection to host:localhost:6819: Connection refused\n"
                    "sacct: error: Problem talking to the database: Connection refused"
                ),
            )
        return subprocess.CompletedProcess(command, 0, stdout="22526 COMPLETED\n", stderr="")

    adapter._run = fake_run  # type: ignore[method-assign]

    assert adapter.poll([22526]) == {22526: "COMPLETED"}
    assert sacct_attempts == 2
    assert delays == [4]


def test_cli_slurm_does_not_retry_non_transient_sacct_error(tmp_path) -> None:
    adapter = CliSlurm(
        log_path=tmp_path / "agent.log",
        control_retries=3,
        sleep=lambda _delay: pytest.fail("non-transient failure must not sleep"),
    )

    def fake_run(command, *, env=None):
        if command[0] == "squeue":
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")
        raise SlurmCommandError(command, stderr="sacct: error: invalid user")

    adapter._run = fake_run  # type: ignore[method-assign]
    with pytest.raises(SlurmCommandError, match="invalid user"):
        adapter.poll([22526])


def test_cli_slurm_reenters_explicit_working_directory(tmp_path, monkeypatch) -> None:
    observed = {}

    def fake_subprocess_run(command, **kwargs):
        observed["command"] = command
        observed.update(kwargs)
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_subprocess_run)
    adapter = CliSlurm(
        log_path=tmp_path / "agent.log",
        working_directory=tmp_path,
    )

    adapter._run(["squeue", "-h"])

    assert observed["cwd"] == tmp_path
