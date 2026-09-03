"""Rule-based experiment scheduling backed by :mod:`agent.ledger`.

The scheduler deliberately contains no model or training imports.  It turns a
resolved experiment sweep into ledger rows, submits one Slurm job per row, and
uses the presence of ``results.json`` as the completion witness.
"""

from __future__ import annotations

import json
import logging
import math
import re
import tempfile
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

from src.config import load_config
from src.experiment import expand_experiment_sweep, run_dir, run_id

from .ledger import Ledger, RunState
from .policies import Action, FailureClass, classify, decide
from .slurm import SlurmAdapter

_LOGGER = logging.getLogger("agent.scheduler")

# Private orchestration metadata stored alongside overrides.  It is stripped
# before config resolution and before public ``--override`` arguments are
# emitted, then translated to the dedicated training CLI flag.
INIT_FROM_OVERRIDE = "_agent.init_from"
TIME_MULTIPLIER_OVERRIDE = "_agent.time_multiplier"
POLICY_VERSION = "P12-v1"

_QUEUED_SLURM_STATES = {
    "PENDING",
    "CONFIGURING",
    "REQUEUED",
    "RESIZING",
    "SUSPENDED",
}
_RUNNING_SLURM_STATES = {"RUNNING", "COMPLETING", "STAGE_OUT"}
_FAILED_SLURM_STATES = {
    "BOOT_FAIL",
    "CANCELLED",
    "DEADLINE",
    "FAILED",
    "NODE_FAIL",
    "OUT_OF_MEMORY",
    "PREEMPTED",
    "REVOKED",
    "SPECIAL_EXIT",
    "STOPPED",
    "TIMEOUT",
}


@dataclass(frozen=True)
class PlanContext:
    """Inputs needed to invoke the existing aggregation command later."""

    config_path: str
    experiment_name: str
    extra_overrides: dict[str, str]


def _configure_file_logging(log_path: Path) -> None:
    """Attach one file handler without disturbing an application's logging setup."""
    resolved = str(log_path.resolve())
    for handler in _LOGGER.handlers:
        if isinstance(handler, logging.FileHandler) and handler.baseFilename == resolved:
            return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(log_path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    _LOGGER.addHandler(handler)
    _LOGGER.setLevel(logging.INFO)
    _LOGGER.propagate = False


def _normalise_slurm_state(value: str) -> str:
    """Return the Slurm state token while retaining raw state text for notes."""
    parts = value.strip().split(maxsplit=1)
    return parts[0].rstrip("+").upper() if parts else ""


def _as_override_strings(overrides: dict[str, Any] | None) -> dict[str, str]:
    """Coerce programmatic overrides to the format accepted by ``load_config``."""
    if not overrides:
        return {}
    return {str(key): str(value) for key, value in overrides.items()}


def _public_overrides(overrides: dict[str, Any]) -> dict[str, str]:
    """Return config overrides with private scheduler metadata removed."""
    return {
        str(key): str(value)
        for key, value in overrides.items()
        if not str(key).startswith("_agent.")
    }


def _append_note(existing: Any, entry: str) -> str:
    """Append one audit entry while preserving all earlier ledger notes."""
    previous = str(existing).rstrip() if existing else ""
    return f"{previous}\n{entry}" if previous else entry


def _slurm_time_seconds(value: str) -> int:
    """Parse the day/hour/minute forms accepted by a Slurm ``--time`` field."""
    raw = value.strip()
    days = 0
    if "-" in raw:
        day_text, raw = raw.split("-", 1)
        days = int(day_text)
    pieces = [int(piece) for piece in raw.split(":")]
    if len(pieces) == 3:
        hours, minutes, seconds = pieces
    elif len(pieces) == 2:
        hours, minutes, seconds = 0, pieces[0], pieces[1]
    elif len(pieces) == 1:
        hours, minutes, seconds = 0, pieces[0], 0
    else:
        raise ValueError(f"Unsupported Slurm time value: {value!r}")
    return days * 86_400 + hours * 3_600 + minutes * 60 + seconds


def _format_slurm_time(seconds: int) -> str:
    """Format a positive duration without losing day-sized allocations."""
    if seconds < 1:
        raise ValueError("Slurm time must be positive")
    days, remainder = divmod(seconds, 86_400)
    hours, remainder = divmod(remainder, 3_600)
    minutes, seconds = divmod(remainder, 60)
    clock = f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    return f"{days}-{clock}" if days else clock


def _stderr_summary(err_tail: str, *, max_lines: int = 12) -> str:
    """Keep the actionable end of a traceback for the append-only audit note."""
    lines = [line.rstrip() for line in err_tail.splitlines() if line.strip()]
    return "\n".join(lines[-max_lines:])


class Scheduler:
    """Persist and advance the deterministic Slurm experiment state machine."""

    def __init__(
        self,
        ledger: Ledger | None,
        *,
        project_root: str | Path | None = None,
        template_path: str | Path | None = None,
        submission_partition: str | None = None,
        sleep: Callable[[float], None] = time.sleep,
        emit: Callable[[str], None] = print,
    ) -> None:
        self.ledger = ledger
        self.project_root = Path(project_root or Path.cwd()).resolve()
        self.template_path = Path(
            template_path or Path(__file__).resolve().parent / "templates" / "run_one.sbatch"
        ).resolve()
        self.submission_partition = submission_partition
        self._sleep = sleep
        self._emit = emit
        self._context: PlanContext | None = None
        self.last_plan: list[dict[str, Any]] = []
        _configure_file_logging(self.project_root / "agent.log")

    @property
    def context(self) -> PlanContext | None:
        """The latest plan context, retained for aggregation and CLI runs."""
        return self._context

    def set_context(
        self,
        config_path: str | Path,
        experiment_name: str,
        extra_overrides: dict[str, Any] | None = None,
    ) -> None:
        """Set aggregation context when ``run`` is invoked in a later process."""
        extras = _as_override_strings(extra_overrides)
        extras.pop("name", None)
        self._context = PlanContext(
            config_path=str(Path(config_path).resolve()),
            experiment_name=experiment_name,
            extra_overrides=extras,
        )

    def _require_ledger(self) -> Ledger:
        if self.ledger is None:
            raise RuntimeError("A ledger is required for this scheduling operation.")
        return self.ledger

    def _partition(self) -> str | None:
        """Read the partition from the one-job template for the ledger record."""
        if self.submission_partition is not None:
            return self.submission_partition
        try:
            text = self.template_path.read_text(encoding="utf-8")
        except OSError:
            return None
        match = re.search(r"^#SBATCH\s+-p\s+(.+?)\s*$", text, flags=re.MULTILINE)
        return match.group(1) if match else None

    def _err_path(self, row: dict[str, Any]) -> Path | None:
        """Derive the concrete stderr path from the template's sbatch pattern."""
        job_id = row.get("slurm_job_id")
        if job_id is None:
            return None
        template = self.template_path.read_text(encoding="utf-8")
        job_match = re.search(
            r"^#SBATCH\s+(?:-J\s+|--job-name(?:=|\s+))(.+?)\s*$",
            template,
            flags=re.MULTILINE,
        )
        error_match = re.search(
            r"^#SBATCH\s+(?:-e\s+|--error(?:=|\s+))(.+?)\s*$",
            template,
            flags=re.MULTILINE,
        )
        job_name = job_match.group(1).strip() if job_match else "slurm"
        pattern = error_match.group(1).strip() if error_match else "slurm-%j.err"
        concrete = (
            pattern.replace("%x", job_name)
            .replace("%j", str(int(job_id)))
            .replace("%J", str(int(job_id)))
            .replace("%A", str(int(job_id)))
            .replace("%a", str(row.get("grid_index", 0)))
        )
        path = Path(concrete).expanduser()
        return path if path.is_absolute() else self.project_root / path

    def _read_err_tail(self, row: dict[str, Any], *, lines: int = 50) -> tuple[Path | None, str]:
        """Read at most the final ``lines`` of this row's Slurm stderr file."""
        path = self._err_path(row)
        if path is None or not path.is_file():
            return path, ""
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            tail = deque(handle, maxlen=lines)
        return path, "".join(tail)

    @staticmethod
    def _stored_slurm_state(row: dict[str, Any]) -> str:
        """Recover the last raw Slurm state retained in append-only notes."""
        notes = str(row.get("notes") or "")
        matches = re.findall(
            r'(?:Slurm reported\s+|"slurm_state":\s*")([A-Z_]+)',
            notes,
        )
        if matches:
            return matches[-1]
        return str(row.get("failure_class") or row.get("state") or "")

    def plan(
        self,
        config_path: str | Path,
        experiment_name: str,
        extra_overrides: dict[str, Any] | None = None,
        *,
        dry: bool = False,
    ) -> int:
        """Expand a sweep into idempotent ledger rows and return its point count.

        Explicit overrides remove their corresponding sweep axes in exactly the
        same way as ``scripts/run_experiment.py``.  The seed axis is not
        special-cased or dropped, so every configured seed is planned.
        """
        self.set_context(config_path, experiment_name, extra_overrides)
        assert self._context is not None
        base_cfg = load_config(self._context.config_path)
        expanded, _ = expand_experiment_sweep(base_cfg, self._context.extra_overrides)
        grid_points = [point for _, point in expanded]

        partition = self._partition()
        rows: list[dict[str, Any]] = []
        seen_run_ids: set[str] = set()
        for point in grid_points:
            overrides = {
                **point,
                **self._context.extra_overrides,
                "name": self._context.experiment_name,
            }
            resolved = load_config(self._context.config_path, overrides=overrides)
            logical_run_id = run_id(resolved)
            if logical_run_id in seen_run_ids:
                continue
            seen_run_ids.add(logical_run_id)
            result_path = self._result_path_for_config(resolved)
            rows.append(
                {
                    "run_id": logical_run_id,
                    "exp_name": self._context.experiment_name,
                    "config_path": self._context.config_path,
                    "grid_index": len(rows),
                    "overrides": overrides,
                    "state": RunState.COMPLETED.value
                    if result_path.is_file()
                    else RunState.PLANNED.value,
                    "partition": partition,
                    "notes": "results.json existed when the run was planned"
                    if result_path.is_file()
                    else None,
                }
            )

        self.last_plan = rows
        if not dry:
            self._require_ledger().plan_runs(rows)
        return len(rows)

    def _result_path_for_config(self, config: Any) -> Path:
        """Resolve the canonical result witness without reimplementing run paths."""
        path = run_dir(config) / "results.json"
        return path if path.is_absolute() else self.project_root / path

    def _result_path(self, row: dict[str, Any]) -> Path:
        overrides = json.loads(row["overrides"])
        config = load_config(row["config_path"], overrides=_public_overrides(overrides))
        return self._result_path_for_config(config)

    def _valid_completion_witness(self, row: dict[str, Any]) -> bool:
        """Validate durable outputs before relying on unavailable accounting.

        A parsed canonical ``results.json`` is already the scheduler's normal
        completion witness.  Adaptive-search rows additionally require their
        logical run identity, positive wall time, and resumable ``last.pt`` so
        a partial shared-filesystem write cannot be promoted to success.
        """

        result_path = self._result_path(row)
        try:
            result = json.loads(result_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        if not isinstance(result, dict):
            return False
        if row.get("study") is None:
            return True

        if result.get("run_id") != row["run_id"]:
            return False
        run_meta = result.get("run_meta")
        if not isinstance(run_meta, dict):
            return False
        try:
            wall_seconds = float(run_meta["wall_seconds"])
        except (KeyError, TypeError, ValueError):
            return False
        if not math.isfinite(wall_seconds) or wall_seconds <= 0:
            return False
        checkpoint = result_path.parent / "checkpoints" / "last.pt"
        try:
            return checkpoint.is_file() and checkpoint.stat().st_size > 0
        except OSError:
            return False

    def _policy_overrides(
        self,
        row: dict[str, Any],
        failure_class: FailureClass,
    ) -> dict[str, str]:
        """Supply policy inputs without leaking resolved defaults into every retry."""
        overrides = _as_override_strings(json.loads(row["overrides"]))
        if failure_class is FailureClass.OOM and "training.batch_size" not in overrides:
            config = load_config(
                row["config_path"],
                overrides=_public_overrides(overrides),
            )
            overrides["training.batch_size"] = str(config.training.batch_size)
        return overrides

    def plan_rows(self, rows: Iterable[dict[str, Any]], *, dry: bool = False) -> int:
        """Persist already-resolved rows, used by adaptive search strategies."""
        materialised = [dict(row) for row in rows]
        self.last_plan = materialised
        if not dry:
            self._require_ledger().plan_runs(materialised)
        return len(materialised)

    def _mark_polled_run(self, row: dict[str, Any], raw_state: str) -> bool:
        """Apply a single Slurm observation; return whether the ledger changed."""
        ledger = self._require_ledger()
        slurm_state = _normalise_slurm_state(raw_state)
        current = row["state"]
        run_id_value = row["run_id"]

        if slurm_state in _QUEUED_SLURM_STATES:
            if current != RunState.QUEUED.value:
                ledger.transition(run_id_value, RunState.QUEUED.value)
                return True
            return False
        if slurm_state in _RUNNING_SLURM_STATES:
            if current != RunState.RUNNING.value:
                ledger.transition(run_id_value, RunState.RUNNING.value)
                return True
            return False
        if slurm_state == "COMPLETED":
            if self._result_path(row).is_file():
                if current != RunState.COMPLETED.value:
                    ledger.transition(run_id_value, RunState.COMPLETED.value)
                    return True
                return False
            ledger.transition(
                run_id_value,
                RunState.FAILED.value,
                failure_class=None,
                notes=_append_note(
                    row.get("notes"),
                    "Slurm reported COMPLETED but canonical results.json was absent",
                ),
            )
            return True
        if slurm_state in _FAILED_SLURM_STATES:
            ledger.transition(
                run_id_value,
                RunState.FAILED.value,
                failure_class=None,
                notes=_append_note(
                    row.get("notes"),
                    f"Slurm reported {raw_state.strip()}",
                ),
            )
            return True

        _LOGGER.info("Ignoring unrecognised Slurm state for %s: %s", run_id_value, raw_state)
        return False

    def _one_job_script(self, row: dict[str, Any]) -> Path:
        """Materialise an immutable one-point copy of the no-array template."""
        template = self.template_path.read_text(encoding="utf-8")
        overrides = json.loads(row["overrides"])
        time_multiplier = float(overrides.get(TIME_MULTIPLIER_OVERRIDE, 1.0))
        if time_multiplier <= 0:
            raise ValueError("time_multiplier must be positive")
        if time_multiplier != 1.0:
            time_match = re.search(
                r"^(#SBATCH\s+--time(?:=|\s+))(.+?)\s*$",
                template,
                flags=re.MULTILINE,
            )
            if time_match is None:
                raise ValueError("run_one.sbatch must define #SBATCH --time")
            scaled_seconds = math.ceil(_slurm_time_seconds(time_match.group(2)) * time_multiplier)
            template = (
                template[: time_match.start(2)]
                + _format_slurm_time(scaled_seconds)
                + template[time_match.end(2) :]
            )
        header = (
            f"# Generated by agent.scheduler for run_id={row['run_id']} "
            f"grid_index={row['grid_index']}\n"
        )
        first_line, separator, remainder = template.partition("\n")
        if not first_line.startswith("#!"):
            raise ValueError("run_one.sbatch must start with an interpreter shebang")
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            suffix=".sbatch",
            prefix="learning-pdes-run-",
            delete=False,
        ) as handle:
            # Slurm requires the interpreter shebang to be the first bytes of
            # every submitted script.  Keep the generated provenance comment
            # immediately after it rather than prepending it.
            handle.write(first_line + separator)
            handle.write(header)
            handle.write(remainder)
            return Path(handle.name)

    @staticmethod
    def _extra_override_values(overrides: dict[str, str]) -> str:
        """Encode extra ``key=value`` records for the generated Bash array."""
        values: list[str] = []
        for key, value in overrides.items():
            if key == "name" or key.startswith("_agent."):
                continue
            values.append(f"{key}={value}")
        return "\n".join(values)

    def _submission_env(self, row: dict[str, Any]) -> dict[str, str]:
        overrides = json.loads(row["overrides"])
        env = {
            "CONFIG": str(row["config_path"]),
            "EXPERIMENT_NAME": str(row["exp_name"]),
            "ARRAY_INDEX": str(row["grid_index"]),
            "EXTRA_OVERRIDES": self._extra_override_values(overrides),
            "TIME_MULTIPLIER": str(overrides.get(TIME_MULTIPLIER_OVERRIDE, 1.0)),
        }
        init_from = overrides.get(INIT_FROM_OVERRIDE)
        if init_from:
            env["INIT_FROM"] = str(init_from)
        return env

    def _policy_note(
        self,
        row: dict[str, Any],
        *,
        raw_state: str,
        failure_class: FailureClass,
        action: Action,
        err_path: Path | None,
        err_tail: str,
        attempts_after: int,
        cumulative_time_multiplier: float,
    ) -> str:
        """Build a machine-readable, append-only policy decision record."""
        record = {
            "action": action.kind,
            "attempts_after": attempts_after,
            "attempts_before": int(row["attempts"]),
            "err_path": str(err_path) if err_path is not None else None,
            "err_tail_summary": _stderr_summary(err_tail),
            "failure_class": failure_class.value,
            "new_overrides": action.new_overrides,
            "policy_version": POLICY_VERSION,
            "reason": action.reason,
            "slurm_state": _normalise_slurm_state(raw_state),
            "time_multiplier": cumulative_time_multiplier,
        }
        return _append_note(
            row.get("notes"),
            "failure_policy=" + json.dumps(record, sort_keys=True, ensure_ascii=False),
        )

    def _halt_all(
        self,
        adapter: SlurmAdapter,
        *,
        failed_run_id: str,
        reason: str,
    ) -> None:
        """Persist a circuit breaker, cancel in-flight jobs, then exit nonzero."""
        ledger = self._require_ledger()
        cancelled = 0
        cancellation_errors: list[str] = []
        for row in (dict(item) for item in ledger.running()):
            job_id = row.get("slurm_job_id")
            if job_id is None:
                continue
            audit = (
                f"Circuit breaker from ENV_ERROR run {failed_run_id}: {reason} (Slurm job {job_id})"
            )
            try:
                adapter.cancel(int(job_id))
            except Exception as exc:  # keep cancelling the remaining jobs
                cancellation_errors.append(f"{job_id}: {exc}")
                ledger.transition(
                    row["run_id"],
                    row["state"],
                    notes=_append_note(row.get("notes"), f"Cancellation failed: {audit}; {exc}"),
                )
            else:
                ledger.transition(
                    row["run_id"],
                    RunState.ABANDONED.value,
                    notes=_append_note(row.get("notes"), audit),
                )
                cancelled += 1

        detail = f"cancelled {cancelled} in-flight job(s)"
        if cancellation_errors:
            detail += "; cancellation errors: " + "; ".join(cancellation_errors)
        message = (
            f"\033[31mENV_ERROR circuit breaker: {reason} ({detail}). "
            "Run preflight before restarting the scheduler.\033[0m"
        )
        _LOGGER.critical(message)
        self._emit(message)
        raise SystemExit(1)

    def _handle_failed_run(
        self,
        adapter: SlurmAdapter,
        row: dict[str, Any],
        raw_state: str,
    ) -> int:
        """Classify one freshly failed row, persist, and execute its policy."""
        ledger = self._require_ledger()
        fresh = ledger.get(row["run_id"])
        if fresh is None:
            return 0
        err_path, err_tail = self._read_err_tail(fresh)
        failure_class = classify(err_tail, raw_state)
        action = decide(
            failure_class,
            int(fresh["attempts"]),
            self._policy_overrides(fresh, failure_class),
        )

        stored_overrides = _as_override_strings(json.loads(fresh["overrides"]))
        current_time_multiplier = float(stored_overrides.get(TIME_MULTIPLIER_OVERRIDE, 1.0))
        cumulative_time_multiplier = current_time_multiplier * action.time_multiplier
        new_overrides = _as_override_strings(action.new_overrides)
        if cumulative_time_multiplier != 1.0 or TIME_MULTIPLIER_OVERRIDE in stored_overrides:
            new_overrides[TIME_MULTIPLIER_OVERRIDE] = format(cumulative_time_multiplier, ".12g")

        counts_attempt = failure_class not in {
            FailureClass.PREEMPTED,
            FailureClass.NODE_FAIL,
        }
        attempts_after = int(fresh["attempts"])
        if action.kind == "resubmit" and counts_attempt:
            attempts_after += 1

        # The note is written before any external cancellation or resubmission,
        # so an interrupted scheduler still explains exactly what it decided.
        action_for_audit = Action(
            action.kind,
            new_overrides,
            action.time_multiplier,
            action.reason,
        )
        notes = self._policy_note(
            fresh,
            raw_state=raw_state,
            failure_class=failure_class,
            action=action_for_audit,
            err_path=err_path,
            err_tail=err_tail,
            attempts_after=attempts_after,
            cumulative_time_multiplier=cumulative_time_multiplier,
        )
        ledger.transition(
            fresh["run_id"],
            RunState.FAILED.value,
            failure_class=failure_class.value,
            notes=notes,
        )

        if action.kind == "resubmit":
            ledger.transition(
                fresh["run_id"],
                RunState.RETRYING.value,
                overrides=new_overrides,
                attempts=attempts_after,
                notes=notes,
            )
            return 1
        if action.kind == "abandon":
            ledger.transition(
                fresh["run_id"],
                RunState.ABANDONED.value,
                notes=notes,
            )
            return 1

        self._halt_all(
            adapter,
            failed_run_id=fresh["run_id"],
            reason=action.reason,
        )
        raise AssertionError("_halt_all always exits")

    def explain(self, run_id_value: str) -> dict[str, Any]:
        """Return a dry failure explanation for one ledger row."""
        ledger = self._require_ledger()
        row = ledger.get(run_id_value)
        if row is None:
            raise KeyError(f"Run {run_id_value!r} is not in the ledger")
        err_path, err_tail = self._read_err_tail(row)
        slurm_state = self._stored_slurm_state(row)
        failure_class = classify(err_tail, slurm_state)
        action = decide(
            failure_class,
            int(row["attempts"]),
            self._policy_overrides(row, failure_class),
        )
        return {
            "action": action,
            "err_path": err_path,
            "err_tail": err_tail,
            "failure_class": failure_class,
            "row": row,
            "slurm_state": slurm_state,
        }

    def step(self, adapter: SlurmAdapter, max_parallel: int) -> dict[str, int]:
        """Advance one deterministic scheduling tick and return a state summary."""
        if max_parallel < 1:
            raise ValueError("max_parallel must be at least 1")
        ledger = self._require_ledger()
        changed = 0
        submitted = 0

        in_flight = [dict(row) for row in ledger.running()]
        unresolved: list[dict[str, Any]] = []
        for row in in_flight:
            if self._valid_completion_witness(row):
                ledger.transition(
                    row["run_id"],
                    RunState.COMPLETED.value,
                    notes=_append_note(
                        row.get("notes"),
                        "Validated canonical completion witness before Slurm accounting poll",
                    ),
                )
                changed += 1
            else:
                unresolved.append(row)

        job_ids = [int(row["slurm_job_id"]) for row in unresolved if row["slurm_job_id"]]
        if job_ids:
            observed = adapter.poll(job_ids)
            newly_failed: list[tuple[dict[str, Any], str]] = []
            for row in unresolved:
                job_id = row["slurm_job_id"]
                if job_id is None:
                    continue
                raw_state = observed.get(int(job_id))
                if raw_state is not None:
                    changed += int(self._mark_polled_run(row, raw_state))
                    updated = ledger.get(row["run_id"])
                    if updated is not None and updated["state"] == RunState.FAILED.value:
                        newly_failed.append((updated, raw_state))
            # Persist every state in this poll before a possible ENV_ERROR
            # circuit breaker exits.  Completed jobs are then no longer
            # mistaken for in-flight cancellation targets.
            for failed_row, raw_state in newly_failed:
                changed += self._handle_failed_run(adapter, failed_row, raw_state)

        # Re-read after polling: transitioned terminal jobs free capacity now.
        in_flight_after_poll = [dict(row) for row in ledger.running()]
        capacity = max(0, max_parallel - len(in_flight_after_poll))
        submittable = ledger.all_runs(states=(RunState.PLANNED, RunState.RETRYING))
        for row in (dict(item) for item in submittable):
            if submitted >= capacity:
                break
            # A result may appear between planning and submission.  It is still
            # authoritative, so avoid duplicating work.  Do not consume a slot:
            # the next planned point may now use it in this same tick.
            if self._result_path(row).is_file():
                ledger.transition(
                    row["run_id"],
                    RunState.COMPLETED.value,
                    notes="results.json existed before submission",
                )
                changed += 1
                continue

            script = self._one_job_script(row)
            try:
                job_id = adapter.submit(script, self._submission_env(row))
            finally:
                # sbatch reads the script synchronously.  FakeSlurm also
                # snapshots it in submit(), so no durable generated scripts
                # are required in the repository.
                script.unlink(missing_ok=True)
            transition_fields: dict[str, Any] = {
                "slurm_job_id": int(job_id),
                # P12 attempts count automatic policy resubmissions; the
                # initial P11 submission is deliberately attempt zero.
                "attempts": int(row["attempts"]),
                "notes": _append_note(
                    row.get("notes"),
                    f"Submitted as Slurm job {job_id}",
                ),
            }
            if row["state"] == RunState.PLANNED.value:
                transition_fields["failure_class"] = None
            ledger.transition(
                row["run_id"],
                RunState.QUEUED.value,
                **transition_fields,
            )
            submitted += 1

        summary = dict(ledger.summary())
        summary.update({"submitted": submitted, "changed": changed})
        return summary

    def _context_runs(self) -> list[dict[str, Any]]:
        ledger = self._require_ledger()
        if self._context is None:
            return []
        return [
            dict(row)
            for row in ledger.all_runs(
                exp_name=self._context.experiment_name,
                config_path=self._context.config_path,
            )
        ]

    def _all_context_runs_completed(self) -> bool:
        rows = self._context_runs()
        return bool(rows) and all(row["state"] == RunState.COMPLETED.value for row in rows)

    @staticmethod
    def _summary_line(summary: dict[str, int]) -> str:
        states = [state.value for state in RunState]
        counts = " ".join(f"{state}={summary.get(state, 0)}" for state in states)
        return f"agent: {counts} submitted={summary.get('submitted', 0)}"

    def run(
        self,
        adapter: SlurmAdapter,
        max_parallel: int,
        poll_interval: float,
    ) -> dict[str, int]:
        """Keep stepping until there are no submittable or in-flight ledger rows.

        ``KeyboardInterrupt`` is deliberately not treated as a failure: every
        state transition has already been committed, so a later ``run`` simply
        continues from the ledger.
        """
        if poll_interval < 0:
            raise ValueError("poll_interval cannot be negative")
        ledger = self._require_ledger()
        try:
            while True:
                summary = self.step(adapter, max_parallel)
                self._emit(self._summary_line(summary))
                if (
                    not ledger.all_runs(states=(RunState.PLANNED, RunState.RETRYING))
                    and not ledger.running()
                ):
                    break
                self._sleep(poll_interval)
        except KeyboardInterrupt:
            _LOGGER.info("Scheduler interrupted; ledger state was retained.")
            self._emit("Interrupted safely; restart `python -m agent run` to continue.")
            return dict(ledger.summary())

        summary = dict(ledger.summary())
        if self._all_context_runs_completed():
            self._emit(
                "All planned runs completed. Submit the repository's CPU aggregation job and "
                "harvest a ledger explicitly; the agent never aggregates on a login node."
            )
        return summary

    def cancel(
        self,
        adapter: SlurmAdapter,
        *,
        exp_name: str | None = None,
        config_path: str | Path | None = None,
        dry: bool = False,
    ) -> int:
        """Cancel in-flight jobs and mark their ledger rows ``ABANDONED``."""
        ledger = self._require_ledger()
        canonical_config = str(Path(config_path).resolve()) if config_path else None
        rows: Iterable[dict[str, Any]] = (dict(row) for row in ledger.running())
        selected = [
            row
            for row in rows
            if (exp_name is None or row["exp_name"] == exp_name)
            and (canonical_config is None or row["config_path"] == canonical_config)
        ]
        for row in selected:
            job_id = row["slurm_job_id"]
            if job_id is None:
                continue
            if not dry:
                adapter.cancel(int(job_id))
                ledger.transition(
                    row["run_id"],
                    RunState.ABANDONED.value,
                    notes=f"Cancelled by operator (Slurm job {job_id})",
                )
        return len(selected)


# Keep the longer name available for callers that prefer an explicit type in
# their integration code; the CLI and tests use the concise ``Scheduler``.
ExperimentScheduler = Scheduler


__all__ = [
    "ExperimentScheduler",
    "INIT_FROM_OVERRIDE",
    "PlanContext",
    "Scheduler",
    "TIME_MULTIPLIER_OVERRIDE",
]
