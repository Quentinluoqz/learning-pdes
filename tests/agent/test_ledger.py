from __future__ import annotations

import sqlite3

import pytest

from agent.ledger import InvalidTransitionError, Ledger, RunState


def _planned_rows() -> list[dict[str, object]]:
    return [
        {
            "run_id": "first-run",
            "exp_name": "tiny",
            "config_path": "/tmp/tiny.yaml",
            "grid_index": 0,
            "overrides": {"seed": "0"},
        },
        {
            "run_id": "second-run",
            "exp_name": "tiny",
            "config_path": "/tmp/tiny.yaml",
            "grid_index": 1,
            "overrides": {"seed": "1"},
        },
    ]


def test_plan_is_idempotent_and_does_not_reset_completed_runs(tmp_path) -> None:
    ledger = Ledger(tmp_path / "agent_state.sqlite")
    rows = _planned_rows()

    assert ledger.plan_runs(rows) == 2
    assert ledger.plan_runs(rows) == 2
    assert len(ledger.all_runs()) == 2
    assert ledger.summary()[RunState.PLANNED.value] == 2

    ledger.transition("first-run", RunState.COMPLETED)
    ledger.plan_runs(rows)

    first_run = ledger.get("first-run")
    assert first_run is not None
    assert first_run["state"] == RunState.COMPLETED.value
    assert first_run["finished_at"] is not None


def test_illegal_state_transition_raises(tmp_path) -> None:
    ledger = Ledger(tmp_path / "agent_state.sqlite")
    ledger.plan_runs(_planned_rows()[:1])
    ledger.transition("first-run", RunState.COMPLETED)

    with pytest.raises(InvalidTransitionError, match="COMPLETED -> PLANNED"):
        ledger.transition("first-run", RunState.PLANNED)


def test_existing_ledger_is_migrated_for_asha_without_data_loss(tmp_path) -> None:
    path = tmp_path / "old.sqlite"
    connection = sqlite3.connect(path)
    connection.execute(
        """
        CREATE TABLE runs (
            run_id TEXT PRIMARY KEY,
            exp_name TEXT,
            config_path TEXT,
            grid_index INTEGER,
            overrides TEXT NOT NULL DEFAULT '{}',
            slurm_job_id INTEGER,
            state TEXT NOT NULL,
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
    connection.execute(
        """
        INSERT INTO runs (
            run_id, overrides, state, attempts, created_at, updated_at
        ) VALUES ('preserved', '{}', 'COMPLETED', 1, 'old', 'old')
        """
    )
    connection.commit()
    connection.close()

    ledger = Ledger(path)
    columns = {row[1] for row in ledger._conn.execute("PRAGMA table_info(runs)").fetchall()}
    assert {"study", "trial_id", "rung"}.issubset(columns)
    row = ledger.get("preserved")
    assert row is not None
    assert row["state"] == RunState.COMPLETED.value
    assert row["attempts"] == 1
    assert row["study"] is None
