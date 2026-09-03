"""Small, injectable adapters for Slurm.

The scheduler deliberately knows nothing about ``subprocess``.  It talks to
the :class:`SlurmAdapter` protocol instead, which lets tests exercise the
orchestration state machine using :class:`FakeSlurm` without a Slurm install.
"""

from __future__ import annotations

import inspect
import logging
import os
import re
import shlex
import subprocess
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


class SlurmAdapter(Protocol):
    """The narrow Slurm surface used by the experiment scheduler."""

    def submit(self, script: Path, env: dict) -> int:
        """Submit ``script`` with ``env`` and return its Slurm job id."""

    def poll(self, job_ids: list[int]) -> dict[int, str]:
        """Return known job ids mapped to their native Slurm state strings."""

    def cancel(self, job_id: int) -> None:
        """Cancel one Slurm job."""


class SlurmCommandError(RuntimeError):
    """A Slurm CLI command could not be run successfully.

    The command and stderr are retained as attributes as well as included in
    the message.  That makes failures actionable in the CLI while keeping
    tests independent of a particular subprocess exception implementation.
    """

    def __init__(
        self,
        command: Iterable[str],
        *,
        stderr: str = "",
        returncode: int | None = None,
        timeout: float | None = None,
        cause: BaseException | None = None,
    ) -> None:
        self.command = tuple(str(part) for part in command)
        self.stderr = stderr
        self.returncode = returncode
        self.timeout = timeout
        self.cause = cause

        description = f"Slurm command failed: {shlex.join(self.command)}"
        if timeout is not None:
            description += f" (timed out after {timeout:g}s)"
        elif returncode is not None:
            description += f" (exit {returncode})"
        if stderr:
            description += f"\nstderr: {stderr.strip()}"
        elif cause is not None:
            description += f"\nerror: {cause}"
        else:
            description += "\nstderr:"
        super().__init__(description)


def _as_text(value: object | None) -> str:
    """Convert subprocess output, including mocked byte output, to text."""

    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode(errors="replace")
    return str(value)


def _add_file_handler(logger: logging.Logger, log_path: Path) -> None:
    """Attach exactly one handler for ``log_path`` to ``logger``."""

    resolved = str(log_path.expanduser().resolve())
    for handler in logger.handlers:
        if isinstance(handler, logging.FileHandler) and handler.baseFilename == resolved:
            return

    log_path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(resolved, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logger.addHandler(handler)


class CliSlurm:
    """Slurm adapter backed by ``sbatch``, ``squeue``, ``sacct``, and ``scancel``.

    ``squeue`` only reports active jobs, so :meth:`poll` queries it first and
    falls back to ``sacct`` for IDs that have left the queue.  The adapter does
    not translate Slurm states into ledger states; it only trims accounting
    annotations such as ``"CANCELLED by 12345"`` to ``"CANCELLED"``.
    """

    def __init__(
        self,
        *,
        timeout: float = 30.0,
        log_path: Path | str = "agent.log",
        partition: str | None = None,
        qos: str | None = None,
        submit_retries: int = 3,
        submit_retry_delay: float = 10.0,
        control_retries: int = 6,
        control_retry_delay: float = 10.0,
        working_directory: Path | str | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        if submit_retries < 0:
            raise ValueError("submit_retries cannot be negative")
        if submit_retry_delay < 0:
            raise ValueError("submit_retry_delay cannot be negative")
        if control_retries < 0:
            raise ValueError("control_retries cannot be negative")
        if control_retry_delay < 0:
            raise ValueError("control_retry_delay cannot be negative")
        self.timeout = timeout
        self.log_path = Path(log_path)
        self.partition = str(partition) if partition else None
        self.qos = str(qos) if qos else None
        self.submit_retries = submit_retries
        self.submit_retry_delay = submit_retry_delay
        self.control_retries = control_retries
        self.control_retry_delay = control_retry_delay
        self.working_directory = (
            Path(working_directory).expanduser() if working_directory is not None else None
        )
        self._sleep = sleep
        self._logger = logging.getLogger("agent.slurm")
        self._logger.setLevel(logging.INFO)
        self._logger.propagate = False
        _add_file_handler(self._logger, self.log_path)

    def _run(self, command: list[str], *, env: dict | None = None) -> subprocess.CompletedProcess:
        """Run a Slurm command and consistently surface its diagnostics."""

        self._logger.info("subprocess command: %s", shlex.join(command))
        child_env: dict[str, str] | None = None
        if env is not None:
            # Explicit template directives/options own scheduling policy.
            # Do not inherit stale login-shell SBATCH_* values into sbatch.
            child_env = {
                key: value for key, value in os.environ.items() if not key.startswith("SBATCH_")
            }
            child_env.update({str(key): str(value) for key, value in env.items()})

        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=self.timeout,
                env=child_env,
                cwd=self.working_directory,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            stderr = _as_text(exc.stderr)
            self._logger.error("subprocess timed out: %s; stderr=%s", shlex.join(command), stderr)
            raise SlurmCommandError(
                command,
                stderr=stderr,
                timeout=self.timeout,
                cause=exc,
            ) from exc
        except OSError as exc:
            self._logger.error("could not start subprocess: %s; error=%s", shlex.join(command), exc)
            raise SlurmCommandError(command, stderr=str(exc), cause=exc) from exc

        stderr = _as_text(completed.stderr)
        if completed.returncode != 0:
            self._logger.error(
                "subprocess exited %s: %s; stderr=%s",
                completed.returncode,
                shlex.join(command),
                stderr,
            )
            raise SlurmCommandError(command, stderr=stderr, returncode=completed.returncode)
        return completed

    def _run_control(self, command: list[str]) -> subprocess.CompletedProcess:
        """Run an idempotent Slurm query with transient control-plane retries."""

        for retry in range(self.control_retries + 1):
            try:
                return self._run(command)
            except SlurmCommandError as exc:
                transient = _is_transient_control_error(exc.stderr)
                if not transient or retry >= self.control_retries:
                    raise
                delay = self.control_retry_delay * (retry + 1)
                self._logger.warning(
                    "transient %s failure; retry %s/%s in %ss: %s",
                    command[0],
                    retry + 1,
                    self.control_retries,
                    delay,
                    exc.stderr.strip(),
                )
                self._sleep(delay)
        raise AssertionError("unreachable control-command retry state")

    def submit(self, script: Path, env: dict) -> int:
        """Submit a single batch script, returning the numeric job id."""

        command = ["sbatch", "--parsable"]
        if self.partition is not None:
            command.append(f"--partition={self.partition}")
        if self.qos is not None:
            command.append(f"--qos={self.qos}")
        command.append(str(script))
        for retry in range(self.submit_retries + 1):
            try:
                completed = self._run(command, env=env)
                break
            except SlurmCommandError as exc:
                transient = _is_transient_submission_error(exc.stderr)
                if not transient or retry >= self.submit_retries:
                    raise
                delay = self.submit_retry_delay * (retry + 1)
                self._logger.warning(
                    "transient sbatch failure; retry %s/%s in %ss: %s",
                    retry + 1,
                    self.submit_retries,
                    delay,
                    exc.stderr.strip(),
                )
                self._sleep(delay)
        else:  # pragma: no cover - the loop always returns or raises
            raise AssertionError("unreachable submit retry state")
        output = _as_text(completed.stdout).strip()
        # ``--parsable`` emits ``jobid`` or ``jobid;cluster`` for federated
        # clusters.  Reject any surprising output instead of silently pairing
        # a ledger row with the wrong job.
        token = output.splitlines()[0].strip() if output else ""
        match = re.fullmatch(r"(\d+)(?:;[^\s;]+)?", token)
        if match is None:
            raise SlurmCommandError(
                command,
                stderr=f"unexpected sbatch --parsable output: {output!r}",
            )
        return int(match.group(1))

    def poll(self, job_ids: list[int]) -> dict[int, str]:
        """Poll active jobs first, then accounting records for missing IDs."""

        ids = list(dict.fromkeys(int(job_id) for job_id in job_ids))
        if not ids:
            return {}

        requested = set(ids)
        joined = ",".join(str(job_id) for job_id in ids)
        states: dict[int, str] = {}

        squeue = self._run_control(["squeue", "-h", "-j", joined, "-o", "%i %T"])
        for line in _as_text(squeue.stdout).splitlines():
            parsed = _parse_state_line(line)
            if parsed is None:
                continue
            job_id, state = parsed
            if job_id in requested:
                states[job_id] = state

        missing = [job_id for job_id in ids if job_id not in states]
        if not missing:
            return states

        sacct_joined = ",".join(str(job_id) for job_id in missing)
        sacct = self._run_control(["sacct", "-n", "-X", "-j", sacct_joined, "-o", "JobID,State"])
        for line in _as_text(sacct.stdout).splitlines():
            parsed = _parse_state_line(line)
            if parsed is None:
                continue
            job_id, state = parsed
            if job_id in requested and job_id not in states:
                states[job_id] = _normalise_accounting_state(state)
        return states

    def cancel(self, job_id: int) -> None:
        """Cancel a job, propagating CLI failures with their stderr."""

        self._run(["scancel", str(int(job_id))])


def _parse_job_id(value: str) -> int | None:
    """Return the allocation id in Slurm's JobID/JobIDRaw-style fields."""

    # ``squeue`` may emit an array task (``123_4``), and sacct can emit a step
    # (``123.batch``).  We only care about the allocation id the ledger owns.
    match = re.match(r"^(\d+)(?:_[^\s.]+)?(?:\.[^\s]+)?$", value.strip())
    return int(match.group(1)) if match is not None else None


def _parse_state_line(line: str) -> tuple[int, str] | None:
    """Parse either the whitespace or pipe-separated output from Slurm."""

    stripped = line.strip()
    if not stripped:
        return None
    if "|" in stripped:
        raw_job_id, raw_state = stripped.split("|", 1)
    else:
        pieces = stripped.split(maxsplit=1)
        if len(pieces) != 2:
            return None
        raw_job_id, raw_state = pieces
    job_id = _parse_job_id(raw_job_id)
    state = raw_state.strip()
    if job_id is None or not state:
        return None
    return job_id, state


def _normalise_accounting_state(state: str) -> str:
    """Strip sacct's explanatory suffixes while retaining the Slurm state."""

    # sacct commonly writes ``CANCELLED by 12345``.  The flag suffix ``+`` is
    # also presentation metadata, not a distinct scheduler state.
    first = state.strip().split(maxsplit=1)[0]
    return first.rstrip("+")


def _is_transient_submission_error(stderr: str) -> bool:
    """Recognise infrastructure hiccups that are safe to retry before a job exists."""
    message = stderr.lower()
    return any(
        pattern in message
        for pattern in (
            "getcwd failed",
            "resource temporarily unavailable",
            "socket timed out",
            "unable to contact slurm controller",
            "communication connection failure",
            "slurm_persist_conn_open",
        )
    )


def _is_transient_control_error(stderr: str) -> bool:
    """Recognise temporary Slurm controller/accounting connectivity failures."""

    message = stderr.lower()
    return any(
        pattern in message
        for pattern in (
            "_open_persist_conn",
            "connection refused",
            "failed to open persistent connection",
            "problem talking to the database",
            "sending persistinit",
            "socket timed out",
            "unable to contact slurm controller",
            "communication connection failure",
            "slurm_persist_conn_open",
            "resource temporarily unavailable",
        )
    )


StatusCallback = Callable[..., str | None]
StatusScript = Iterable[str] | StatusCallback


@dataclass(frozen=True)
class FakeSubmission:
    """A recorded fake submission, including a snapshot of its environment."""

    job_id: int
    script: Path
    script_text: str | None
    env: dict[str, str]


class FakeSlurm:
    """In-memory programmable Slurm replacement for scheduler tests.

    Pass a global lifecycle such as ``["PENDING", "RUNNING", "COMPLETED"]``
    to make every submitted job progress one state on each poll.  A callback
    may instead return a state (or ``None`` to hide a job from a poll):

    ``FakeSlurm(lambda job_id, poll_number, current: "COMPLETED")``

    ``set_script(job_id, ...)`` overrides the global lifecycle for one job,
    while ``set_state(job_id, ...)`` pins a state until another script is set.
    All batch submissions are saved in :attr:`submissions` for assertions.
    """

    def __init__(
        self,
        lifecycle: StatusScript | None = None,
        *,
        status_script: StatusScript | None = None,
        start_job_id: int = 1,
        initial_state: str = "PENDING",
    ) -> None:
        if lifecycle is not None and status_script is not None:
            raise ValueError("provide either lifecycle or status_script, not both")
        script = status_script if status_script is not None else lifecycle
        self._global_script: StatusScript | None = _freeze_script(script)
        self._per_job_scripts: dict[int, StatusScript] = {}
        self._pinned_jobs: set[int] = set()
        self._poll_counts: dict[int, int] = {}
        self._cancelled: set[int] = set()
        self._next_job_id = int(start_job_id)
        self.initial_state = str(initial_state)
        self.jobs: dict[int, str] = {}
        self.submissions: list[FakeSubmission] = []
        # ``submitted`` is a friendly alias used by some small test fixtures.
        self.submitted = self.submissions
        self.cancelled: list[int] = []

    def submit(self, script: Path, env: dict) -> int:
        job_id = self._next_job_id
        self._next_job_id += 1
        path = Path(script)
        try:
            script_text = path.read_text(encoding="utf-8")
        except OSError:
            script_text = None
        env_snapshot = {str(key): str(value) for key, value in env.items()}
        self.jobs[job_id] = self.initial_state
        self._poll_counts[job_id] = 0
        self.submissions.append(FakeSubmission(job_id, path, script_text, env_snapshot))
        return job_id

    def poll(self, job_ids: list[int]) -> dict[int, str]:
        result: dict[int, str] = {}
        for job_id in dict.fromkeys(int(job_id) for job_id in job_ids):
            if job_id not in self.jobs:
                continue
            if job_id in self._cancelled:
                result[job_id] = "CANCELLED"
                continue

            state = self._next_state(job_id)
            if state is None:
                continue
            state = str(state)
            self.jobs[job_id] = state
            result[job_id] = state
        return result

    def cancel(self, job_id: int) -> None:
        job_id = int(job_id)
        if job_id not in self.jobs:
            raise KeyError(f"unknown fake Slurm job {job_id}")
        self._cancelled.add(job_id)
        self.jobs[job_id] = "CANCELLED"
        self.cancelled.append(job_id)

    def set_state(self, job_id: int, state: str) -> None:
        """Pin a submitted job to ``state`` for subsequent polls."""

        job_id = self._require_job(job_id)
        self.jobs[job_id] = str(state)
        self._pinned_jobs.add(job_id)
        self._per_job_scripts.pop(job_id, None)

    def set_script(self, job_id: int, script: StatusScript) -> None:
        """Give one submitted job its own lifecycle iterable or callback."""

        job_id = self._require_job(job_id)
        self._per_job_scripts[job_id] = _freeze_script(script)
        self._pinned_jobs.discard(job_id)
        self._poll_counts[job_id] = 0

    # Descriptive aliases make tiny tests read naturally.
    set_lifecycle = set_script
    set_status_script = set_script

    def _require_job(self, job_id: int) -> int:
        job_id = int(job_id)
        if job_id not in self.jobs:
            raise KeyError(f"unknown fake Slurm job {job_id}")
        return job_id

    def _next_state(self, job_id: int) -> str | None:
        if job_id in self._pinned_jobs:
            return self.jobs[job_id]

        script = self._per_job_scripts.get(job_id, self._global_script)
        if script is None:
            return self.jobs[job_id]

        poll_number = self._poll_counts[job_id]
        self._poll_counts[job_id] = poll_number + 1
        if callable(script):
            return _call_status_callback(script, job_id, poll_number, self.jobs[job_id])

        # Iterable scripts are frozen when configured, so this does not
        # accidentally consume a caller's generator on the first poll.
        states = script
        if not states:
            return self.jobs[job_id]
        return states[min(poll_number, len(states) - 1)]


def _freeze_script(script: StatusScript | None) -> StatusScript | None:
    """Materialize lifecycle iterables once so their polling is repeatable."""

    if script is None or callable(script):
        return script
    if isinstance(script, str):
        return (script,)
    return tuple(str(state) for state in script)


def _call_status_callback(
    callback: StatusCallback,
    job_id: int,
    poll_number: int,
    current_state: str,
) -> str | None:
    """Invoke ergonomic one-, two-, or three-argument fake callbacks."""

    try:
        signature = inspect.signature(callback)
    except (TypeError, ValueError):
        return callback(job_id, poll_number, current_state)

    positional = [
        parameter
        for parameter in signature.parameters.values()
        if parameter.kind in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD)
    ]
    accepts_varargs = any(
        parameter.kind is parameter.VAR_POSITIONAL for parameter in signature.parameters.values()
    )
    if accepts_varargs or len(positional) >= 3:
        return callback(job_id, poll_number, current_state)
    if len(positional) == 2:
        return callback(job_id, poll_number)
    if len(positional) == 1:
        return callback(job_id)
    return callback()


__all__ = [
    "CliSlurm",
    "FakeSlurm",
    "FakeSubmission",
    "SlurmAdapter",
    "SlurmCommandError",
]
