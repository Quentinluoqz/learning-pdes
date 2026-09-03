"""Command-line interface for the deterministic experiment orchestration agent."""

from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Sequence

from src.config import load_config
from src.experiment import parse_overrides

from .asha import AshaSearch, LocalTrainingAdapter, load_search_spec
from .ledger import Ledger, RunState
from .scheduler import Scheduler
from .slurm import CliSlurm


def _add_shared_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", help="Experiment YAML path")
    parser.add_argument("--name", help="Experiment name (results subdirectory)")
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Extra key=value override; repeat for multiple values",
    )
    parser.add_argument(
        "--ledger",
        "--db",
        dest="ledger_path",
        default="agent_state.sqlite",
        help="SQLite ledger path (default: agent_state.sqlite)",
    )
    parser.add_argument("--dry", action="store_true", help="Show the action without changing state")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m agent",
        description="Rule-based Slurm orchestration for config-driven experiments",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    plan_parser = subparsers.add_parser("plan", help="Expand a sweep into the ledger")
    _add_shared_arguments(plan_parser)

    run_parser = subparsers.add_parser("run", help="Poll and submit until the plan drains")
    _add_shared_arguments(run_parser)
    run_parser.add_argument("--max-parallel", type=int, default=8)
    run_parser.add_argument("--poll-interval", type=float, default=30.0)

    status_parser = subparsers.add_parser("status", help="Show ledger state counts")
    _add_shared_arguments(status_parser)

    cancel_parser = subparsers.add_parser("cancel", help="Cancel matching in-flight jobs")
    _add_shared_arguments(cancel_parser)

    explain_parser = subparsers.add_parser(
        "explain",
        help="Classify one run and show its proposed action without executing it",
    )
    explain_parser.add_argument("run_id", help="Ledger run_id to explain")
    explain_parser.add_argument(
        "--ledger",
        "--db",
        dest="ledger_path",
        default="agent_state.sqlite",
        help="SQLite ledger path (default: agent_state.sqlite)",
    )

    asha_parser = subparsers.add_parser(
        "asha",
        help="Run deterministic rung-based successive halving",
    )
    asha_parser.add_argument("--search", required=True, help="ASHA search YAML path")
    asha_parser.add_argument(
        "--ledger",
        "--db",
        dest="ledger_path",
        help="SQLite ledger path (default: results/<study>/asha_state.sqlite)",
    )
    asha_parser.add_argument("--max-parallel", type=int, default=8)
    asha_parser.add_argument("--poll-interval", type=float, default=30.0)
    asha_parser.add_argument(
        "--partition",
        help="Override the Slurm partition in the one-job template",
    )
    asha_parser.add_argument(
        "--qos",
        help="Override the Slurm QOS in the one-job template",
    )
    asha_parser.add_argument("--dry", action="store_true", help="Print rung-zero plan only")
    asha_parser.add_argument(
        "--local",
        action="store_true",
        help="Run synchronously on this machine (intended for the bounded CPU mini check)",
    )

    return parser


def _require_plan_context(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if not args.config:
        parser.error("--config is required for this command")
    if not args.name:
        parser.error("--name is required for this command")


def _overrides(parser: argparse.ArgumentParser, items: list[str]) -> dict[str, str]:
    try:
        return parse_overrides(items)
    except ValueError as exc:
        parser.error(f"Invalid --override: {exc}")
        raise AssertionError("argparse.error does not return") from exc


def _print_status(ledger: Ledger) -> None:
    summary = ledger.summary()
    print("STATE       COUNT")
    for state in RunState:
        print(f"{state.value:<11} {summary.get(state.value, 0)}")

    automatic_retries = sum(int(row["attempts"]) for row in ledger.all_runs())
    print(f"\nAutomatic self-heal resubmissions: {automatic_retries}")

    by_rung: dict[tuple[str, int], Counter[str]] = defaultdict(Counter)
    for row in ledger.all_runs():
        if row.get("study") is None or row.get("rung") is None:
            continue
        by_rung[(str(row["study"]), int(row["rung"]))][str(row["state"])] += 1
    if by_rung:
        print("\nASHA rung progress")
        print("STUDY             RUNG  DONE/TOTAL  ACTIVE  FAILED  ABANDONED")
        for (study, rung), counts in sorted(by_rung.items()):
            total = sum(counts.values())
            done = counts[RunState.COMPLETED.value]
            active = counts[RunState.QUEUED.value] + counts[RunState.RUNNING.value]
            print(
                f"{study:<17} {rung:>4}  {done:>4}/{total:<5}  {active:>6}  "
                f"{counts[RunState.FAILED.value]:>6}  "
                f"{counts[RunState.ABANDONED.value]:>9}"
            )

    failures = ledger.recent_failures(limit=5)
    if not failures:
        return
    print("\nRecent failures (up to 5)")
    print("RUN_ID  ATTEMPTS  NOTES")
    for row in failures:
        notes = row["notes"] or "-"
        print(f"{row['run_id']}  {row['attempts']}  {notes}")


def _print_explanation(report: dict[str, object]) -> None:
    row = report["row"]
    action = report["action"]
    assert isinstance(row, dict)
    print(f"Run: {row['run_id']}")
    print(f"Slurm job: {row['slurm_job_id'] or '-'}")
    print(f"Slurm state evidence: {report['slurm_state'] or '-'}")
    print(f"stderr tail (last 50 lines): {report['err_path'] or '-'}")
    err_tail = str(report["err_tail"])
    print(err_tail.rstrip() if err_tail else "<stderr file missing or empty>")
    print(f"Failure class: {report['failure_class'].value}")
    print(f"Proposed action: {action.kind}")
    print(f"New overrides: {action.new_overrides}")
    print(f"Time multiplier: {action.time_multiplier:g}")
    print(f"Reason: {action.reason}")


def _print_dry_plan(scheduler: Scheduler) -> None:
    for row in scheduler.last_plan:
        print(f"[{row['grid_index']}] {row['run_id']} {row['overrides']}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    project_root = Path.cwd()

    if args.command == "asha":
        spec = load_search_spec(args.search, project_root=project_root)
        if args.dry:
            search = AshaSearch(spec, None, None)
            report = search.dry_plan()
            for trial in report["rungs"][0]["trials"]:
                print(f"trial={trial['trial_id']} overrides={trial['overrides']}")
            print(
                f"Dry run: sampled {spec.n_initial} deterministic configurations; "
                "ledger and results are unchanged."
            )
            design = report["cost"]["configured_design"]
            counts = design["trial_counts_by_rung"]
            plan = " -> ".join(
                f"rung {index}: {count} trial(s) @ {epochs} epochs"
                for index, (count, epochs) in enumerate(zip(counts, spec.epochs))
            )
            print(f"Promotion plan: {plan}; promoted trials use previous-rung --init-from.")
            print(
                f"Budget guard: {spec.budget_gpu_hours:g} GPU·h, checked before each rung; "
                f"configured design = {design['equivalent_full_length_trainings']:.3f} "
                f"full-length equivalents vs {spec.n_initial} for the full grid."
            )
            return 0

        base = load_config(spec.base_config, overrides={"name": spec.study})
        result_root = Path(base.results_dir)
        if not result_root.is_absolute():
            result_root = project_root / result_root
        study_dir = result_root / spec.study
        ledger_path = (
            Path(args.ledger_path) if args.ledger_path else study_dir / "asha_state.sqlite"
        )
        ledger = Ledger(ledger_path)
        adapter = (
            LocalTrainingAdapter(project_root, study_dir / "local_jobs")
            if args.local
            else CliSlurm(
                log_path=project_root / "agent.log",
                partition=args.partition,
                qos=args.qos,
                working_directory=project_root,
            )
        )
        report = AshaSearch(
            spec,
            ledger,
            adapter,
            max_parallel=args.max_parallel,
            poll_interval=args.poll_interval,
        ).run()
        print(f"ASHA report: {study_dir / 'asha_report.json'}")
        print(
            "Cost: "
            f"{report['equivalent_full_length_trainings']:.3f} equivalent full trainings "
            f"vs {report['full_grid_equivalent_full_length_trainings']} for the full grid"
        )
        return 0

    if args.command == "explain":
        ledger = Ledger(args.ledger_path)
        scheduler = Scheduler(ledger, project_root=project_root)
        try:
            report = scheduler.explain(args.run_id)
        except KeyError as exc:
            parser.error(str(exc))
        _print_explanation(report)
        return 0

    overrides = _overrides(parser, args.override)

    if args.command == "plan":
        _require_plan_context(parser, args)
        ledger = None if args.dry else Ledger(args.ledger_path)
        scheduler = Scheduler(ledger, project_root=project_root)
        count = scheduler.plan(args.config, args.name, overrides, dry=args.dry)
        if args.dry:
            _print_dry_plan(scheduler)
            print(f"Planned {count} points (dry run; ledger unchanged).")
        else:
            print(f"Planned {count} points in {args.ledger_path}.")
        return 0

    ledger = Ledger(args.ledger_path)
    if args.command == "status":
        _print_status(ledger)
        return 0

    if args.command == "run":
        _require_plan_context(parser, args)
        scheduler = Scheduler(ledger, project_root=project_root)
        scheduler.set_context(args.config, args.name, overrides)
        if args.dry:
            _print_status(ledger)
            print("Dry run: no Slurm command was issued.")
            return 0
        scheduler.run(
            CliSlurm(log_path=project_root / "agent.log"),
            max_parallel=args.max_parallel,
            poll_interval=args.poll_interval,
        )
        return 0

    if args.command == "cancel":
        scheduler = Scheduler(ledger, project_root=project_root)
        adapter = CliSlurm(log_path=project_root / "agent.log")
        count = scheduler.cancel(
            adapter,
            exp_name=args.name,
            config_path=args.config,
            dry=args.dry,
        )
        qualifier = "would be cancelled" if args.dry else "cancelled"
        print(f"{count} job(s) {qualifier}.")
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":  # pragma: no cover - exercised through __main__
    sys.exit(main())
