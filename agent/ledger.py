"""Persistent, rule-based experiment run ledger.

The ledger is deliberately small: SQLite is the source of truth for a run's
state, while Slurm is an external system whose observations are reconciled by
the scheduler.  Keeping this module free of scheduler and training imports
makes it usable in offline tests as well as on the cluster.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any


class LedgerError(RuntimeError):
    """Base class for ledger errors."""


class InvalidTransitionError(LedgerError, ValueError):
    """Raised when a requested run-state transition is not allowed."""


class UnknownRunError(LedgerError, KeyError):
    """Raised when an operation refers to a run that is not in the ledger."""


class RunState(str, Enum):
    """States stored in the ``runs`` table."""

    PLANNED = "PLANNED"
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    RETRYING = "RETRYING"
    ABANDONED = "ABANDONED"


TERMINAL_STATES = frozenset(
    {
        RunState.COMPLETED,
        RunState.FAILED,
        RunState.ABANDONED,
    }
)

# Reconciliation may discover a valid results.json after Slurm reported a
# failure or after a user cancelled a job, hence every non-completed state can
# transition to COMPLETED.  RETRYING is kept for the later retry policy layer.
ALLOWED_TRANSITIONS: dict[RunState, frozenset[RunState]] = {
    RunState.PLANNED: frozenset({RunState.QUEUED, RunState.COMPLETED, RunState.ABANDONED}),
    RunState.QUEUED: frozenset(
        {
            RunState.RUNNING,
            RunState.COMPLETED,
            RunState.FAILED,
            RunState.ABANDONED,
        }
    ),
    RunState.RUNNING: frozenset(
        {
            RunState.QUEUED,
            RunState.COMPLETED,
            RunState.FAILED,
            RunState.ABANDONED,
        }
    ),
    RunState.COMPLETED: frozenset(),
    RunState.FAILED: frozenset({RunState.RETRYING, RunState.COMPLETED, RunState.ABANDONED}),
    RunState.RETRYING: frozenset(
        {
            RunState.QUEUED,
            RunState.FAILED,
            RunState.COMPLETED,
            RunState.ABANDONED,
        }
    ),
    RunState.ABANDONED: frozenset({RunState.COMPLETED}),
}


_RUN_COLUMNS = (
    "run_id",
    "exp_name",
    "config_path",
    "grid_index",
    "study",
    "trial_id",
    "rung",
    "overrides",
    "slurm_job_id",
    "state",
    "attempts",
    "failure_class",
    "partition",
    "submitted_at",
    "finished_at",
    "notes",
    "created_at",
    "updated_at",
)
_INPUT_COLUMNS = frozenset(_RUN_COLUMNS) - {"created_at", "updated_at"}
_TRANSITION_FIELDS = _INPUT_COLUMNS - {"run_id", "state"}
_PLAN_METADATA_FIELDS = frozenset(
    {
        "exp_name",
        "config_path",
        "grid_index",
        "study",
        "trial_id",
        "rung",
        "overrides",
        "partition",
        "notes",
    }
)


class Ledger:
    """SQLite-backed run ledger.

    ``plan_runs`` only changes planning metadata for an existing active run;
    it never resets an in-flight job to ``PLANNED``.  An incoming
    ``state=COMPLETED`` is a special reconciliation signal: it marks an
    existing non-completed row complete, typically because its canonical
    ``results.json`` already exists.

    Query methods return plain dictionaries.  The ``overrides`` value remains
    JSON text, matching the database schema and making it directly suitable
    for submission environments.
    """

    def __init__(self, db_path: str | Path = "agent_state.sqlite") -> None:
        self.db_path = str(db_path)
        self.path = Path(self.db_path)
        if self.db_path != ":memory:" and not self.db_path.startswith("file:"):
            self.path.parent.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            self.db_path,
            timeout=30,
            check_same_thread=False,
            uri=self.db_path.startswith("file:"),
        )
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.execute("PRAGMA busy_timeout = 30000")
        self._initialise()

    def close(self) -> None:
        """Close the underlying SQLite connection."""

        with self._lock:
            self._conn.close()

    def __enter__(self) -> "Ledger":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _initialise(self) -> None:
        states = ", ".join(repr(state.value) for state in RunState)
        with self._lock, self._conn:
            self._conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    exp_name TEXT,
                    config_path TEXT,
                    grid_index INTEGER,
                    study TEXT,
                    trial_id INTEGER,
                    rung INTEGER,
                    overrides TEXT NOT NULL DEFAULT '{{}}',
                    slurm_job_id INTEGER,
                    state TEXT NOT NULL CHECK (state IN ({states})),
                    attempts INTEGER NOT NULL DEFAULT 0,
                    failure_class TEXT,
                    partition TEXT,
                    submitted_at TEXT,
                    finished_at TEXT,
                    notes TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_runs_state_grid ON runs(state, grid_index, run_id)"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_runs_experiment ON runs(exp_name, config_path)"
            )

            # Upgrade older ledgers in place.  The nullable ASHA identity
            # columns preserve every P11 row while making rung/trial queries
            # explicit instead of encoding them in notes or run IDs.
            columns = {
                row["name"] for row in self._conn.execute("PRAGMA table_info(runs)").fetchall()
            }
            now = self._now()
            for column, sql_type in (
                ("study", "TEXT"),
                ("trial_id", "INTEGER"),
                ("rung", "INTEGER"),
            ):
                if column not in columns:
                    self._conn.execute(f"ALTER TABLE runs ADD COLUMN {column} {sql_type}")
            for column in ("created_at", "updated_at"):
                if column not in columns:
                    self._conn.execute(f"ALTER TABLE runs ADD COLUMN {column} TEXT")
                    self._conn.execute(
                        f"UPDATE runs SET {column} = ? WHERE {column} IS NULL", (now,)
                    )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_runs_study_rung_trial "
                "ON runs(study, rung, trial_id)"
            )

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat(timespec="seconds")

    @staticmethod
    def _state(value: RunState | str) -> RunState:
        try:
            return value if isinstance(value, RunState) else RunState(str(value).upper())
        except ValueError as exc:
            valid = ", ".join(state.value for state in RunState)
            raise LedgerError(f"Unknown run state {value!r}; expected one of: {valid}") from exc

    @staticmethod
    def _normalise_optional_text(value: Any) -> str | None:
        if value is None:
            return None
        return str(value)

    @staticmethod
    def _normalise_optional_int(name: str, value: Any) -> int | None:
        if value is None:
            return None
        if isinstance(value, bool):
            raise ValueError(f"{name} must be an integer, not a boolean")
        try:
            return int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be an integer or None, got {value!r}") from exc

    @staticmethod
    def _normalise_overrides(value: Any) -> str:
        if value is None:
            return "{}"
        if isinstance(value, str):
            try:
                json.loads(value)
            except json.JSONDecodeError as exc:
                raise ValueError("overrides must be valid JSON") from exc
            return value
        try:
            return json.dumps(value, sort_keys=True, separators=(",", ":"))
        except (TypeError, ValueError) as exc:
            raise ValueError("overrides must be JSON serialisable") from exc

    @classmethod
    def _normalise_input(cls, raw: Mapping[str, Any]) -> tuple[dict[str, Any], set[str]]:
        if not isinstance(raw, Mapping):
            raise TypeError("Each planned run must be a mapping")

        supplied = set(raw)
        unknown = supplied - _INPUT_COLUMNS
        if unknown:
            names = ", ".join(sorted(unknown))
            raise ValueError(f"Unknown run ledger field(s): {names}")
        if "run_id" not in raw or raw["run_id"] is None or not str(raw["run_id"]):
            raise ValueError("Each planned run requires a non-empty run_id")

        row: dict[str, Any] = {
            "run_id": str(raw["run_id"]),
            "exp_name": None,
            "config_path": None,
            "grid_index": None,
            "study": None,
            "trial_id": None,
            "rung": None,
            "overrides": "{}",
            "slurm_job_id": None,
            "state": RunState.PLANNED,
            "attempts": 0,
            "failure_class": None,
            "partition": None,
            "submitted_at": None,
            "finished_at": None,
            "notes": None,
        }
        for name in (
            "exp_name",
            "config_path",
            "study",
            "failure_class",
            "partition",
            "submitted_at",
            "finished_at",
            "notes",
        ):
            if name in raw:
                row[name] = cls._normalise_optional_text(raw[name])
        for name in ("grid_index", "trial_id", "rung", "slurm_job_id", "attempts"):
            if name in raw:
                row[name] = cls._normalise_optional_int(name, raw[name])
        if row["attempts"] is None:
            row["attempts"] = 0
        if row["attempts"] < 0:
            raise ValueError("attempts must be non-negative")
        if "overrides" in raw:
            row["overrides"] = cls._normalise_overrides(raw["overrides"])
        if "state" in raw:
            row["state"] = cls._state(raw["state"])
        return row, supplied

    @contextmanager
    def _transaction(self) -> Iterator[None]:
        """Serialise read-modify-write operations across ledger threads."""

        with self._lock:
            try:
                self._conn.execute("BEGIN IMMEDIATE")
                yield
            except BaseException:
                self._conn.rollback()
                raise
            else:
                self._conn.commit()

    def _fetch_one(self, run_id: str) -> sqlite3.Row | None:
        return self._conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()

    @staticmethod
    def _dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
        return None if row is None else dict(row)

    @staticmethod
    def _validate_transition(current: RunState, target: RunState) -> None:
        if current == target:
            return
        if target not in ALLOWED_TRANSITIONS[current]:
            raise InvalidTransitionError(
                f"Illegal state transition: {current.value} -> {target.value}"
            )

    @staticmethod
    def _update_row(conn: sqlite3.Connection, run_id: str, fields: Mapping[str, Any]) -> None:
        assignments = ", ".join(f"{column} = ?" for column in fields)
        values = [fields[column] for column in fields]
        conn.execute(f"UPDATE runs SET {assignments} WHERE run_id = ?", (*values, run_id))

    def plan_runs(self, rows: Iterable[Mapping[str, Any]] | Mapping[str, Any]) -> int:
        """Insert or reconcile planned runs, returning the number of input rows.

        Existing ``COMPLETED`` rows are immutable to planning.  For active
        rows, normal re-planning updates only planning metadata and preserves
        Slurm state, job id, and attempts.  Supplying ``state=COMPLETED`` is
        the intentional exception used to reconcile an already-present result
        during resume planning.
        """

        row_iterable: Iterable[Mapping[str, Any]]
        if isinstance(rows, Mapping):
            row_iterable = (rows,)
        else:
            row_iterable = rows

        count = 0
        with self._transaction():
            for raw in row_iterable:
                row, supplied = self._normalise_input(raw)
                count += 1
                now = self._now()
                existing = self._fetch_one(row["run_id"])
                if existing is None:
                    state = row["state"]
                    if state in {RunState.QUEUED, RunState.RUNNING} and row["submitted_at"] is None:
                        row["submitted_at"] = now
                    if state in TERMINAL_STATES and row["finished_at"] is None:
                        row["finished_at"] = now
                    row["state"] = state.value
                    row["created_at"] = now
                    row["updated_at"] = now
                    placeholders = ", ".join("?" for _ in _RUN_COLUMNS)
                    self._conn.execute(
                        f"INSERT INTO runs ({', '.join(_RUN_COLUMNS)}) VALUES ({placeholders})",
                        tuple(row[column] for column in _RUN_COLUMNS),
                    )
                    continue

                current = self._state(existing["state"])
                if current is RunState.COMPLETED:
                    continue

                updates = {
                    field: row[field] for field in _PLAN_METADATA_FIELDS if field in supplied
                }
                if row["state"] is RunState.COMPLETED:
                    self._validate_transition(current, RunState.COMPLETED)
                    updates["state"] = RunState.COMPLETED.value
                    updates["finished_at"] = row["finished_at"] or now
                updates["updated_at"] = now
                self._update_row(self._conn, row["run_id"], updates)
        return count

    def transition(
        self,
        run_id: str,
        new_state: RunState | str,
        **fields: Any,
    ) -> dict[str, Any]:
        """Atomically move a run to ``new_state`` and update permitted fields.

        Transitions to the same state are allowed as idempotent updates.  A
        submission transition from ``PLANNED`` or ``RETRYING`` to ``QUEUED``
        records ``submitted_at`` and increases ``attempts`` unless callers
        explicitly provide those values.  A Slurm requeue from ``RUNNING`` to
        ``QUEUED`` preserves the original submission attempt.  A first
        transition into a terminal state records ``finished_at``.
        """

        if not run_id:
            raise ValueError("run_id must be non-empty")
        target = self._state(new_state)
        unknown = set(fields) - _TRANSITION_FIELDS
        if unknown:
            names = ", ".join(sorted(unknown))
            raise ValueError(f"Unknown transition field(s): {names}")

        updates: dict[str, Any] = {}
        for name, value in fields.items():
            if name in {"grid_index", "trial_id", "rung", "slurm_job_id", "attempts"}:
                value = self._normalise_optional_int(name, value)
            elif name == "overrides":
                value = self._normalise_overrides(value)
            else:
                value = self._normalise_optional_text(value)
            updates[name] = value
        if updates.get("attempts") is not None and updates["attempts"] < 0:
            raise ValueError("attempts must be non-negative")

        with self._transaction():
            existing = self._fetch_one(str(run_id))
            if existing is None:
                raise UnknownRunError(f"Run {run_id!r} is not in the ledger")
            current = self._state(existing["state"])
            self._validate_transition(current, target)

            now = self._now()
            if current != target:
                updates["state"] = target.value
            if target is RunState.QUEUED and current in {RunState.PLANNED, RunState.RETRYING}:
                updates.setdefault("submitted_at", now)
                updates.setdefault("attempts", int(existing["attempts"]) + 1)
            if target in TERMINAL_STATES and current != target:
                updates.setdefault("finished_at", now)
            elif target not in TERMINAL_STATES and current in TERMINAL_STATES:
                updates.setdefault("finished_at", None)
            updates["updated_at"] = now
            self._update_row(self._conn, str(run_id), updates)
            return self._dict(self._fetch_one(str(run_id))) or {}

    def get(self, run_id: str) -> dict[str, Any] | None:
        """Return one run, or ``None`` when it is absent."""

        with self._lock:
            return self._dict(self._fetch_one(str(run_id)))

    def all_runs(
        self,
        *,
        state: RunState | str | None = None,
        states: Iterable[RunState | str] | None = None,
        exp_name: str | None = None,
        config_path: str | Path | None = None,
        study: str | None = None,
        trial_id: int | None = None,
        rung: int | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """List runs with optional state and plan-identity filters."""

        if state is not None and states is not None:
            raise ValueError("Pass either state or states, not both")
        if state is not None:
            state_values = [self._state(state).value]
        elif states is not None:
            state_values = [self._state(item).value for item in states]
        else:
            state_values = []

        clauses: list[str] = []
        params: list[Any] = []
        if state_values:
            placeholders = ", ".join("?" for _ in state_values)
            clauses.append(f"state IN ({placeholders})")
            params.extend(state_values)
        if exp_name is not None:
            clauses.append("exp_name = ?")
            params.append(str(exp_name))
        if config_path is not None:
            clauses.append("config_path = ?")
            params.append(str(config_path))
        if study is not None:
            clauses.append("study = ?")
            params.append(str(study))
        if trial_id is not None:
            clauses.append("trial_id = ?")
            params.append(self._normalise_optional_int("trial_id", trial_id))
        if rung is not None:
            clauses.append("rung = ?")
            params.append(self._normalise_optional_int("rung", rung))

        query = "SELECT * FROM runs"
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY grid_index ASC, run_id ASC"
        if limit is not None:
            if limit < 0:
                raise ValueError("limit must be non-negative")
            query += " LIMIT ?"
            params.append(limit)
        with self._lock:
            return [dict(row) for row in self._conn.execute(query, params).fetchall()]

    # ``list_runs`` is intentionally an alias for callers that prefer a more
    # conventional query name.
    list_runs = all_runs

    def pending(self) -> list[dict[str, Any]]:
        """Return runs waiting to be submitted (``PLANNED`` only)."""

        return self.all_runs(state=RunState.PLANNED)

    def planned(self) -> list[dict[str, Any]]:
        """Alias for :meth:`pending`."""

        return self.pending()

    def running(self) -> list[dict[str, Any]]:
        """Return all in-flight runs (both ``QUEUED`` and ``RUNNING``)."""

        return self.all_runs(states=(RunState.QUEUED, RunState.RUNNING))

    def in_flight(self) -> list[dict[str, Any]]:
        """Alias for :meth:`running`."""

        return self.running()

    def recent_failures(self, limit: int = 5) -> list[dict[str, Any]]:
        """Return the most recently updated failed runs."""

        if limit < 0:
            raise ValueError("limit must be non-negative")
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM runs
                WHERE state = ?
                ORDER BY COALESCE(finished_at, updated_at) DESC, run_id ASC
                LIMIT ?
                """,
                (RunState.FAILED.value, limit),
            ).fetchall()
            return [dict(row) for row in rows]

    def summary(self, *, include_zero: bool = True) -> dict[str, int]:
        """Return state counts, optionally including states with no runs."""

        with self._lock:
            counts = {
                row["state"]: int(row["count"])
                for row in self._conn.execute(
                    "SELECT state, COUNT(*) AS count FROM runs GROUP BY state"
                ).fetchall()
            }
        if include_zero:
            return {state.value: counts.get(state.value, 0) for state in RunState}
        return counts


# A descriptive alias is useful to external callers without making the
# scheduler depend on a different implementation name.
RunLedger = Ledger


__all__ = [
    "ALLOWED_TRANSITIONS",
    "InvalidTransitionError",
    "Ledger",
    "LedgerError",
    "RunLedger",
    "RunState",
    "TERMINAL_STATES",
    "UnknownRunError",
]
