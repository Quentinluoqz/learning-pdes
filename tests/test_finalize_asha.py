from __future__ import annotations

import json
import sqlite3

import pytest

from scripts.finalize_asha import (
    AshaValidationError,
    update_compute_budget,
    update_failure_summary,
    validate_report,
)


def _report(tmp_path, *, actual_gpu_hours: float = 0.3):
    parent_dir = tmp_path / "rung0"
    child_dir = tmp_path / "rung1"
    parent_checkpoint = parent_dir / "checkpoints" / "last.pt"
    other_checkpoint = tmp_path / "other" / "checkpoints" / "last.pt"
    child_checkpoint = child_dir / "checkpoints" / "last.pt"
    for checkpoint in (parent_checkpoint, other_checkpoint, child_checkpoint):
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        checkpoint.write_bytes(b"checkpoint")
    figure_dir = tmp_path / "figures"
    figure_dir.mkdir()
    (figure_dir / "asha_progress.png").write_bytes(b"png")

    report = {
        "schema_version": 1,
        "study": "asha_fno_darcy",
        "dry_run": False,
        "metric": {"name": "relative_l2", "mode": "min"},
        "rung_schedule": {"epochs": [1, 4], "eta": 2},
        "n_initial": 2,
        "budget_gpu_hours": 1.0,
        "stopped_early": False,
        "stop_reason": None,
        "last_completed_rung": 1,
        "actual_gpu_hours": actual_gpu_hours,
        "equivalent_full_length_trainings": 1.5,
        "full_grid_equivalent_full_length_trainings": 2,
        "slurm": {"partition": "gpu", "qos": "normal"},
        "cost": {
            "actual_gpu_hours": actual_gpu_hours,
            "actual_gpu_hours_is_lower_bound": False,
        },
        "best": {
            "trial_id": 0,
            "rung": 1,
            "checkpoint": str(child_checkpoint),
        },
        "rungs": [
            {
                "rung": 0,
                "epochs": 1,
                "n_trials": 2,
                "n_completed": 2,
                "n_failed": 0,
                "n_abandoned": 0,
                "trials": [
                    {
                        "trial_id": 0,
                        "epochs": 1,
                        "state": "COMPLETED",
                        "gpu_hours": 0.1,
                        "checkpoint": str(parent_checkpoint),
                        "init_from": None,
                        "promotion_eligible": True,
                        "selected_for_promotion": True,
                        "promoted": True,
                    },
                    {
                        "trial_id": 1,
                        "epochs": 1,
                        "state": "COMPLETED",
                        "gpu_hours": 0.1,
                        "checkpoint": str(other_checkpoint),
                        "init_from": None,
                        "promotion_eligible": True,
                        "selected_for_promotion": False,
                        "promoted": False,
                    },
                ],
            },
            {
                "rung": 1,
                "epochs": 4,
                "n_trials": 1,
                "n_completed": 1,
                "n_failed": 0,
                "n_abandoned": 0,
                "trials": [
                    {
                        "trial_id": 0,
                        "epochs": 4,
                        "state": "COMPLETED",
                        "gpu_hours": actual_gpu_hours - 0.2,
                        "checkpoint": str(child_checkpoint),
                        "init_from": str(parent_checkpoint),
                        "init_from_exists": True,
                        "promotion_eligible": True,
                        "selected_for_promotion": False,
                        "promoted": False,
                    }
                ],
            },
        ],
    }
    report_path = tmp_path / "asha_report.json"
    report_path.write_text(json.dumps(report), encoding="utf-8")
    return report_path, figure_dir, report


def test_finalize_validates_chain_and_updates_budget_idempotently(tmp_path) -> None:
    report_path, figure_dir, report = _report(tmp_path)
    assert validate_report(report_path, figure_dir=figure_dir)["best"]["trial_id"] == 0

    budget = tmp_path / "compute_budget.md"
    budget.write_text(
        "| 工作项 | 任务数 | 参考比例先验 GPU·h | 已实测 | 状态与备注 |\n"
        "|---|---:|---:|---:|---|\n"
        "| existing | 1 | 1 | 1 | done |\n",
        encoding="utf-8",
    )
    update_compute_budget(budget, report)
    update_compute_budget(budget, report)
    text = budget.read_text(encoding="utf-8")
    assert text.count("T2 ASHA `asha_fno_darcy`") == 1
    assert "Σepochs/4 = 1.500" in text
    assert "对比 2×全长全网格" in text


def test_finalize_rejects_budget_overshoot(tmp_path) -> None:
    report_path, figure_dir, _report_data = _report(tmp_path, actual_gpu_hours=1.1)
    with pytest.raises(AshaValidationError, match="exceeds budget"):
        validate_report(report_path, figure_dir=figure_dir)


def test_failure_summary_records_each_class_once(tmp_path) -> None:
    ledger = tmp_path / "asha.sqlite"
    with sqlite3.connect(ledger) as connection:
        connection.execute("CREATE TABLE runs (study TEXT, failure_class TEXT, run_id TEXT)")
        connection.executemany(
            "INSERT INTO runs VALUES (?, ?, ?)",
            [
                ("asha_fno_darcy", "OOM", "run-a"),
                ("asha_fno_darcy", "OOM", "run-b"),
                ("asha_fno_darcy", "TIMEOUT", "run-c"),
            ],
        )
    notes = tmp_path / "failure_notes.md"
    notes.write_text("# Failures\n", encoding="utf-8")

    update_failure_summary(notes, ledger, "asha_fno_darcy")
    update_failure_summary(notes, ledger, "asha_fno_darcy")
    text = notes.read_text(encoding="utf-8")
    assert text.count("asha-failure-summary:asha_fno_darcy:start") == 1
    assert "`OOM`: 2 个 logical trial" in text
    assert "`TIMEOUT`: 1 个 logical trial" in text
