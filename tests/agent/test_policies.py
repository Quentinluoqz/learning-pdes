from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent.cli import main
from agent.ledger import Ledger, RunState
from agent.policies import FailureClass, classify, decide
from agent.scheduler import Scheduler
from agent.slurm import FakeSlurm
from src.config import load_config
from src.experiment import run_dir

# A compute-capability mismatch must outrank the generic traceback fallback.
SM_120_ERROR = """\
Traceback (most recent call last):
  File "train.py", line 1, in <module>
RuntimeError: CUDA error: no kernel image is available for execution on the device
Example GPU with CUDA capability sm_120 is not compatible with the
current PyTorch installation.
"""


@pytest.mark.parametrize(
    ("failure_class", "err_tail", "slurm_state"),
    [
        (FailureClass.OOM, "torch.OutOfMemoryError: CUDA out of memory.", "FAILED"),
        (FailureClass.TIMEOUT, "slurmstepd: DUE TO TIME LIMIT", "CANCELLED"),
        (FailureClass.PREEMPTED, "", "PREEMPTED"),
        (FailureClass.NODE_FAIL, "", "NODE_FAIL"),
        (FailureClass.ENV_ERROR, SM_120_ERROR, "FAILED"),
        (
            FailureClass.CODE_ERROR,
            "Traceback (most recent call last):\nValueError: bad tensor shape",
            "FAILED",
        ),
        (FailureClass.UNKNOWN, "native process exited without diagnostics", "FAILED"),
    ],
)
def test_classify_each_failure_class(
    failure_class: FailureClass,
    err_tail: str,
    slurm_state: str,
) -> None:
    assert classify(err_tail, slurm_state) is failure_class


@pytest.mark.parametrize(
    ("err_tail", "expected"),
    [
        (
            "Traceback (most recent call last):\n"
            "ModuleNotFoundError: No module named 'sympy.assumptions.assume'",
            FailureClass.ENV_ERROR,
        ),
        (
            "RuntimeError: Input type (torch.cuda.FloatTensor) and weight type "
            "(torch.FloatTensor) should be the same",
            FailureClass.CODE_ERROR,
        ),
        (
            "Traceback (most recent call last):\n"
            "ModuleNotFoundError: No module named "
            "'torch._higher_order_ops.triton_kernel_wrap'",
            FailureClass.ENV_ERROR,
        ),
    ],
)
def test_classify_environment_and_device_examples(
    err_tail: str,
    expected: FailureClass,
) -> None:
    assert classify(err_tail, "FAILED") is expected


def test_decide_has_bounded_retry_limits_and_infrastructure_is_free() -> None:
    oom = decide(FailureClass.OOM, 0, {"training.batch_size": 8})
    assert oom.kind == "resubmit"
    assert oom.new_overrides["training.batch_size"] == 4
    assert decide(FailureClass.OOM, 2, {"training.batch_size": 2}).kind == "abandon"

    timeout = decide(FailureClass.TIMEOUT, 2, {"seed": "0"})
    assert timeout.kind == "resubmit"
    assert timeout.time_multiplier == 1.5
    assert decide(FailureClass.TIMEOUT, 3, {}).kind == "abandon"

    for failure_class in (FailureClass.PREEMPTED, FailureClass.NODE_FAIL):
        action = decide(failure_class, 99, {"seed": "0"})
        assert action.kind == "resubmit"
        assert action.new_overrides == {"seed": "0"}

    assert decide(FailureClass.UNKNOWN, 0, {}).kind == "resubmit"
    assert decide(FailureClass.UNKNOWN, 1, {}).kind == "abandon"


def _write_config(tmp_path: Path, *, seeds: tuple[int, ...] = (0,)) -> Path:
    path = tmp_path / "configs" / "experiments" / "policy.yaml"
    path.parent.mkdir(parents=True)
    seed_values = ", ".join(str(seed) for seed in seeds)
    path.write_text(
        "\n".join(
            [
                "name: overwritten",
                f"results_dir: {tmp_path / 'results'}",
                "device: cpu",
                "data:",
                "  pde: burgers_1d",
                "  resolution: 16",
                "  n_train: 4",
                "  n_test: 2",
                "model:",
                "  name: fno1d",
                "training:",
                "  epochs: 1",
                "  batch_size: 4",
                "sweep:",
                f"  seed: [{seed_values}]",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return path


def _write_result_for_job(ledger: Ledger, job_id: int) -> None:
    row = next(row for row in ledger.all_runs() if row["slurm_job_id"] == job_id)
    config = load_config(row["config_path"], overrides=json.loads(row["overrides"]))
    path = run_dir(config) / "results.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('{"status": "completed after policy retry"}\n', encoding="utf-8")


def test_oom_is_resubmitted_with_half_batch_then_completes(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "agent_state.sqlite")
    scheduler = Scheduler(ledger, project_root=tmp_path, sleep=lambda _: None, emit=lambda _: None)
    assert scheduler.plan(_write_config(tmp_path), "policy-test") == 1

    def lifecycle(job_id: int, _poll_number: int, _current: str) -> str:
        if job_id == 1:
            log_dir = tmp_path / "slurm_logs"
            log_dir.mkdir(exist_ok=True)
            (log_dir / "lpde-train-1.err").write_text(
                "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 4 GiB\n",
                encoding="utf-8",
            )
            return "FAILED"
        _write_result_for_job(ledger, job_id)
        return "COMPLETED"

    adapter = FakeSlurm(lifecycle)
    summary = scheduler.run(adapter, max_parallel=1, poll_interval=0)

    row = ledger.all_runs()[0]
    assert summary[RunState.COMPLETED.value] == 1
    assert row["state"] == RunState.COMPLETED.value
    assert row["failure_class"] == FailureClass.OOM.value
    assert row["attempts"] == 1
    assert len(adapter.submissions) == 2
    assert "training.batch_size=2" in adapter.submissions[1].env["EXTRA_OVERRIDES"]
    assert "failure_policy=" in row["notes"]
    assert "halve training.batch_size" in row["notes"]


def test_env_error_cancels_all_in_flight_and_exits_nonzero(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "agent_state.sqlite")
    emitted: list[str] = []
    scheduler = Scheduler(
        ledger,
        project_root=tmp_path,
        sleep=lambda _: None,
        emit=emitted.append,
    )
    assert scheduler.plan(_write_config(tmp_path, seeds=(0, 1, 2)), "policy-test") == 3

    def lifecycle(job_id: int, _poll_number: int, _current: str) -> str:
        if job_id == 1:
            log_dir = tmp_path / "slurm_logs"
            log_dir.mkdir(exist_ok=True)
            (log_dir / "lpde-train-1.err").write_text(SM_120_ERROR, encoding="utf-8")
            return "FAILED"
        return "RUNNING"

    adapter = FakeSlurm(lifecycle)
    with pytest.raises(SystemExit) as exc_info:
        scheduler.run(adapter, max_parallel=3, poll_interval=0)

    assert exc_info.value.code != 0
    assert adapter.cancelled == [2, 3]
    rows = ledger.all_runs()
    failed = next(row for row in rows if row["slurm_job_id"] == 1)
    assert failed["state"] == RunState.FAILED.value
    assert failed["failure_class"] == FailureClass.ENV_ERROR.value
    assert all(
        row["state"] == RunState.ABANDONED.value for row in rows if row["slurm_job_id"] in {2, 3}
    )
    assert any("\033[31mENV_ERROR circuit breaker" in message for message in emitted)


def test_code_error_is_abandoned_with_traceback_summary(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "agent_state.sqlite")
    scheduler = Scheduler(ledger, project_root=tmp_path, sleep=lambda _: None, emit=lambda _: None)
    scheduler.plan(_write_config(tmp_path), "policy-test")

    def lifecycle(job_id: int, _poll_number: int, _current: str) -> str:
        log_dir = tmp_path / "slurm_logs"
        log_dir.mkdir(exist_ok=True)
        (log_dir / f"lpde-train-{job_id}.err").write_text(
            "Traceback (most recent call last):\nValueError: bad tensor shape\n",
            encoding="utf-8",
        )
        return "FAILED"

    scheduler.run(FakeSlurm(lifecycle), max_parallel=1, poll_interval=0)

    row = ledger.all_runs()[0]
    assert row["state"] == RunState.ABANDONED.value
    assert row["failure_class"] == FailureClass.CODE_ERROR.value
    assert '"err_tail_summary": "Traceback (most recent call last):\\nValueError' in row["notes"]
    assert "not safe to retry automatically" in row["notes"]


def test_timeout_resubmit_scales_generated_sbatch_time(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "agent_state.sqlite")
    scheduler = Scheduler(ledger, project_root=tmp_path, emit=lambda _: None)
    scheduler.plan(_write_config(tmp_path), "policy-test")
    adapter = FakeSlurm(["TIMEOUT"])

    scheduler.step(adapter, max_parallel=1)
    scheduler.step(adapter, max_parallel=1)

    assert len(adapter.submissions) == 2
    script = adapter.submissions[1].script_text or ""
    assert "#SBATCH --time=06:00:00" in script
    assert adapter.submissions[1].env["TIME_MULTIPLIER"] == "1.5"


def test_explain_cli_reports_without_changing_ledger(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ledger_path = tmp_path / "agent_state.sqlite"
    ledger = Ledger(ledger_path)
    scheduler = Scheduler(ledger, project_root=tmp_path, emit=lambda _: None)
    scheduler.plan(_write_config(tmp_path), "policy-test")
    run_id_value = ledger.all_runs()[0]["run_id"]
    ledger.transition(
        run_id_value,
        RunState.QUEUED,
        slurm_job_id=123,
        attempts=0,
        notes="Submitted as Slurm job 123",
    )
    ledger.transition(
        run_id_value,
        RunState.FAILED,
        notes="Submitted as Slurm job 123\nSlurm reported FAILED",
    )
    log_dir = tmp_path / "slurm_logs"
    log_dir.mkdir()
    (log_dir / "lpde-train-123.err").write_text(
        "Traceback (most recent call last):\nValueError: bad tensor shape\n",
        encoding="utf-8",
    )
    before = ledger.get(run_id_value)
    ledger.close()

    monkeypatch.chdir(tmp_path)
    assert main(["explain", run_id_value, "--ledger", str(ledger_path)]) == 0
    output = capsys.readouterr().out
    assert "Failure class: CODE_ERROR" in output
    assert "Proposed action: abandon" in output
    assert "ValueError: bad tensor shape" in output

    after_ledger = Ledger(ledger_path)
    assert after_ledger.get(run_id_value) == before
