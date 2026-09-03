"""Validate a platform ASHA report and update its compact compute ledger row."""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any


class AshaValidationError(ValueError):
    """The platform ASHA artifacts do not satisfy the T2 acceptance contract."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AshaValidationError(message)


def _load_report(path: Path) -> dict[str, Any]:
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AshaValidationError(f"Could not read ASHA report {path}: {exc}") from exc
    _require(isinstance(report, dict), "ASHA report root must be an object")
    return report


def validate_report(
    report_path: str | Path,
    *,
    figure_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Fail closed unless the report, promotion chain, cost, and figure are valid."""
    path = Path(report_path).resolve()
    report = _load_report(path)
    _require(report.get("dry_run") is False, "Refusing to finalize a dry-run report")

    rungs = report.get("rungs")
    _require(isinstance(rungs, list) and rungs, "Report must contain at least one rung table")
    n_initial = int(report.get("n_initial", 0))
    _require(n_initial > 0, "Report n_initial must be positive")
    schedule = report.get("rung_schedule", {})
    schedule_epochs = schedule.get("epochs") if isinstance(schedule, dict) else None
    _require(
        isinstance(schedule_epochs, list) and schedule_epochs,
        "Report rung_schedule.epochs must be non-empty",
    )
    full_epochs = int(schedule_epochs[-1])

    scheduled_epoch_sum = 0
    known_gpu_hours = 0.0
    previous_by_trial: dict[int, dict[str, Any]] | None = None
    previous_selected: set[int] | None = None
    for expected_rung, rung in enumerate(rungs):
        _require(
            expected_rung < len(schedule_epochs),
            "Report contains more rung tables than the configured schedule",
        )
        _require(isinstance(rung, dict), f"rung {expected_rung} must be an object")
        _require(int(rung.get("rung", -1)) == expected_rung, "Rung indices must be contiguous")
        _require(
            int(rung.get("epochs", -1)) == int(schedule_epochs[expected_rung]),
            f"rung {expected_rung} epochs do not match the configured schedule",
        )
        trials = rung.get("trials")
        _require(isinstance(trials, list), f"rung {expected_rung} trials must be a list")
        _require(
            int(rung.get("n_trials", -1)) == len(trials),
            f"rung {expected_rung} n_trials does not match its trial table",
        )
        _require(
            all(isinstance(trial, dict) for trial in trials),
            f"rung {expected_rung} has a non-object trial",
        )
        state_counts = Counter(str(trial.get("state")) for trial in trials)
        for field, state in (
            ("n_completed", "COMPLETED"),
            ("n_failed", "FAILED"),
            ("n_abandoned", "ABANDONED"),
        ):
            _require(
                int(rung.get(field, -1)) == state_counts[state],
                f"rung {expected_rung} {field} does not match its trial table",
            )
        current_by_trial: dict[int, dict[str, Any]] = {}
        for trial in trials:
            trial_id = int(trial["trial_id"])
            _require(trial_id not in current_by_trial, f"duplicate trial {trial_id} in rung")
            current_by_trial[trial_id] = trial
            scheduled_epoch_sum += int(trial["epochs"])
            gpu_hours = trial.get("gpu_hours")
            if gpu_hours is not None:
                known_gpu_hours += float(gpu_hours)
            if trial.get("state") == "ABANDONED":
                _require(
                    not trial.get("selected_for_promotion"),
                    f"ABANDONED trial {trial_id} was selected for promotion",
                )
            if trial.get("selected_for_promotion"):
                _require(
                    bool(trial.get("promotion_eligible")),
                    f"ineligible trial {trial_id} was selected for promotion",
                )
                _require(
                    Path(str(trial.get("checkpoint"))).is_file(),
                    f"selected trial {trial_id} checkpoint is absent",
                )

            if expected_rung == 0:
                _require(trial.get("init_from") is None, "rung 0 must not use --init-from")
                continue
            _require(previous_by_trial is not None, "missing previous rung")
            _require(trial_id in previous_by_trial, f"trial {trial_id} has no parent rung trial")
            parent = previous_by_trial[trial_id]
            init_from = trial.get("init_from")
            _require(init_from == parent.get("checkpoint"), f"trial {trial_id} init_from mismatch")
            _require(bool(trial.get("init_from_exists")), f"trial {trial_id} init_from is missing")
            _require(Path(str(init_from)).is_file(), f"trial {trial_id} init_from file is absent")

        if previous_selected is not None:
            _require(
                set(current_by_trial) == previous_selected,
                f"rung {expected_rung} trials do not match the prior promotion selection",
            )
            assert previous_by_trial is not None
            _require(
                all(previous_by_trial[trial_id].get("promoted") for trial_id in current_by_trial),
                f"rung {expected_rung} parent promotion flags are incomplete",
            )
        previous_by_trial = current_by_trial
        previous_selected = {
            trial_id
            for trial_id, trial in current_by_trial.items()
            if trial.get("selected_for_promotion")
        }

    actual_gpu_hours = float(report.get("actual_gpu_hours", math.nan))
    budget_gpu_hours = float(report.get("budget_gpu_hours", math.nan))
    _require(math.isfinite(actual_gpu_hours) and actual_gpu_hours > 0, "GPU·h must be positive")
    _require(math.isfinite(budget_gpu_hours) and budget_gpu_hours > 0, "Budget must be positive")
    _require(
        actual_gpu_hours <= budget_gpu_hours + 1e-9,
        f"Actual {actual_gpu_hours:.6f} GPU·h exceeds budget {budget_gpu_hours:.6f}",
    )
    _require(
        math.isclose(actual_gpu_hours, known_gpu_hours, rel_tol=1e-9, abs_tol=1e-9),
        "Report actual_gpu_hours does not equal the per-trial sum",
    )
    cost = report.get("cost")
    _require(isinstance(cost, dict), "Report cost section is missing")
    _require(
        math.isclose(float(cost.get("actual_gpu_hours", math.nan)), actual_gpu_hours),
        "cost.actual_gpu_hours does not match the report total",
    )
    _require(
        not cost.get("actual_gpu_hours_is_lower_bound"),
        "Some completed trials are missing wall_seconds; GPU·h is only a lower bound",
    )
    equivalent = scheduled_epoch_sum / full_epochs
    _require(
        math.isclose(
            float(report.get("equivalent_full_length_trainings", math.nan)),
            equivalent,
            rel_tol=1e-12,
        ),
        "Equivalent full-length training count is inconsistent with the rung tables",
    )
    _require(
        int(report.get("full_grid_equivalent_full_length_trainings", -1)) == n_initial,
        "Full-grid comparison must equal n_initial full-length trainings",
    )
    _require(isinstance(report.get("best"), dict), "Report must identify a best trial")
    _require(
        Path(str(report["best"]["checkpoint"])).is_file(),
        "Best-trial checkpoint is missing",
    )
    _require(
        int(report.get("last_completed_rung", -1)) == len(rungs) - 1,
        "last_completed_rung does not match the final rung table",
    )
    if report.get("stopped_early"):
        _require(bool(report.get("stop_reason")), "An early stop must include stop_reason")

    figures = Path(figure_dir).resolve() if figure_dir else path.parent / "figures"
    _require((figures / "asha_progress.png").is_file(), "best-so-far PNG is missing")
    return report


def update_compute_budget(
    path: str | Path,
    report: dict[str, Any],
    *,
    partition: str | None = None,
    qos: str | None = None,
) -> None:
    """Insert or replace the single idempotent ASHA row in compute_budget.md."""
    budget_path = Path(path)
    text = budget_path.read_text(encoding="utf-8")
    study = str(report["study"])
    prefix = f"| T2 ASHA `{study}` |"
    slurm = report.get("slurm") if isinstance(report.get("slurm"), dict) else {}
    actual_partition = partition or slurm.get("partition") or "unspecified partition"
    actual_qos = qos or slurm.get("qos") or "unspecified QOS"
    actual = float(report["actual_gpu_hours"])
    budget = float(report["budget_gpu_hours"])
    equivalent = float(report["equivalent_full_length_trainings"])
    n_initial = int(report["n_initial"])
    full_epochs = int(report["rung_schedule"]["epochs"][-1])
    last_rung = int(report["last_completed_rung"])
    status = "提前停止" if report.get("stopped_early") else "已完成"
    note = (
        f"{status}至 rung {last_rung}；实际 {actual:.6f}/{budget:g} GPU·h；"
        f"Σepochs/{full_epochs} = {equivalent:.3f} 个等效全长训练，"
        f"对比 {n_initial}×全长全网格"
        f"（{equivalent / n_initial:.1%}）；{actual_partition} + `{actual_qos}`"
    )
    row = f"{prefix} {n_initial} sampled | ≤{budget:g} budget | {actual:.3f} | {note} |"
    lines = text.splitlines()
    matches = [index for index, line in enumerate(lines) if line.startswith(prefix)]
    if len(matches) > 1:
        raise AshaValidationError(f"compute budget has duplicate rows for {study}")
    if matches:
        lines[matches[0]] = row
    else:
        separator = next(
            (
                index
                for index, line in enumerate(lines)
                if line.startswith("|---") and index > 0 and "工作项" in lines[index - 1]
            ),
            None,
        )
        if separator is None:
            raise AshaValidationError("Could not find the compute budget table header")
        lines.insert(separator + 1, row)
    budget_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def update_failure_summary(path: str | Path, ledger_path: str | Path, study: str) -> None:
    """Record each distinct P12 failure class once, never one entry per trial."""
    ledger = Path(ledger_path)
    if not ledger.is_file():
        return
    with sqlite3.connect(ledger) as connection:
        rows = connection.execute(
            "SELECT failure_class, run_id FROM runs "
            "WHERE study = ? AND failure_class IS NOT NULL ORDER BY failure_class, run_id",
            (study,),
        ).fetchall()
    if not rows:
        return
    counts = Counter(str(row[0]) for row in rows)
    examples: dict[str, list[str]] = {}
    for failure_class, run_id in rows:
        examples.setdefault(str(failure_class), []).append(str(run_id))

    notes_path = Path(path)
    text = notes_path.read_text(encoding="utf-8")
    start = f"<!-- asha-failure-summary:{study}:start -->"
    end = f"<!-- asha-failure-summary:{study}:end -->"
    body = [start, f"## T2 ASHA `{study}` failure classes", ""]
    for failure_class in sorted(counts):
        sample = ", ".join(examples[failure_class][:3])
        body.append(
            f"- `{failure_class}`: {counts[failure_class]} 个 logical trial；示例 run: {sample}。"
        )
    body.extend(["", "同因只按类别记一次；逐次决策与 stderr 摘要保留在 ASHA SQLite 台账。", end])
    replacement = "\n".join(body)
    if start in text:
        before, remainder = text.split(start, 1)
        if end not in remainder:
            raise AshaValidationError("failure_notes ASHA summary marker is incomplete")
        _, after = remainder.split(end, 1)
        text = before.rstrip() + "\n\n" + replacement + after
    else:
        text = text.rstrip() + "\n\n" + replacement + "\n"
    notes_path.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--figure-dir", type=Path)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--compute-budget", type=Path, default=Path("artifacts/compute_budget.md"))
    parser.add_argument("--failure-notes", type=Path, default=Path("artifacts/run_events.md"))
    parser.add_argument("--partition")
    parser.add_argument("--qos")
    args = parser.parse_args()

    report = validate_report(args.report, figure_dir=args.figure_dir)
    update_compute_budget(
        args.compute_budget,
        report,
        partition=args.partition,
        qos=args.qos,
    )
    update_failure_summary(args.failure_notes, args.ledger, str(report["study"]))
    print(
        f"ASHA acceptance passed: {report['actual_gpu_hours']:.6f} GPU·h; "
        f"{report['equivalent_full_length_trainings']:.3f} full-length equivalents "
        f"vs {report['n_initial']} for the full grid."
    )


if __name__ == "__main__":
    main()
