"""Plan, submit, and validate immutable resolution-evaluation arrays."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.campaign import (
    MAX_ARRAY_CONCURRENCY,
    BatchGateError,
    CampaignError,
    CampaignStateStore,
    active_submissions,
    assert_batch_may_submit,
    assert_slurm_queue_capacity,
    batch_for_id,
    load_manifest,
    resolve_path_ref,
    task_for_index,
    utc_now,
    validate_compute_ledger,
    write_or_validate_manifest,
)
from src.config import load_config
from src.data.paths import dataset_signature
from src.registry import build_dataset
from src.resolution_eval import (
    build_resolution_evaluation_manifest,
    evaluation_manifest_path,
    load_resolution_evaluation_manifest,
    validate_resolution_evaluation_result,
    validate_resolution_evaluation_results,
)

_ACTIVE = {"PENDING", "CONFIGURING", "REQUEUED", "RESIZING", "RUNNING", "COMPLETING", "STAGE_OUT"}
_TERMINAL = {
    "COMPLETED",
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
_FAILURE_STATES = _TERMINAL - {"COMPLETED"}


def _array_spec(indices: list[int]) -> str:
    values = sorted(set(indices))
    if not values:
        raise ValueError("empty array")
    groups: list[tuple[int, int]] = []
    first = previous = values[0]
    for value in values[1:]:
        if value == previous + 1:
            previous = value
        else:
            groups.append((first, previous))
            first = previous = value
    groups.append((first, previous))
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in groups)


def _parse_sacct(raw: str) -> dict[int, dict[str, str]]:
    rows: dict[int, dict[str, str]] = {}
    for line in raw.splitlines():
        fields = [field.strip() for field in line.split("|")]
        if len(fields) < 2:
            continue
        match = re.match(r"^(\d+)_(\d+)(?:\.[^.]+)?$", fields[0])
        if match is None:
            continue
        rows[int(match.group(2))] = {
            "job_id": fields[0],
            "state": fields[1].split(maxsplit=1)[0].rstrip("+").upper(),
            "exit_code": fields[2] if len(fields) > 2 else "",
        }
    return rows


def _refresh(store: CampaignStateStore) -> dict[str, Any]:
    snapshot = store.read()
    observations: dict[str, tuple[str, dict[int, dict[str, str]]]] = {}
    for submission in snapshot["submissions"]:
        command = [
            "sacct",
            "-X",
            "-n",
            "-j",
            str(submission["job_id"]),
            "--format=JobID,State,ExitCode",
            "-P",
        ]
        completed = subprocess.run(
            command, cwd=PROJECT_ROOT, capture_output=True, text=True, check=False
        )
        if completed.returncode:
            raise CampaignError(f"{' '.join(command)} failed: {completed.stderr.strip()}")
        observations[submission["submission_id"]] = (
            completed.stdout,
            _parse_sacct(completed.stdout),
        )

    def _apply(state: dict[str, Any]) -> None:
        for submission in state["submissions"]:
            raw, rows = observations[submission["submission_id"]]
            statuses = {
                str(index): rows.get(
                    index,
                    {
                        "job_id": f"{submission['job_id']}_{index}",
                        "state": "UNKNOWN",
                        "exit_code": "",
                    },
                )
                for index in submission["indices"]
            }
            states = [entry["state"] for entry in statuses.values()]
            submission["task_states"] = statuses
            submission["last_sacct_raw"] = raw
            submission["last_sacct_at"] = utc_now()
            if any(state in _ACTIVE or state == "UNKNOWN" for state in states):
                submission["state"] = "ACTIVE"
            elif all(state == "COMPLETED" for state in states):
                submission["state"] = "COMPLETED"
            elif all(state in _TERMINAL for state in states):
                submission["state"] = "FAILED"
            else:
                submission["state"] = "ACTIVE"

    return store.update(_apply)


def _sacct(job_id: str | int) -> str:
    command = [
        "sacct",
        "-X",
        "-n",
        "-j",
        str(job_id),
        "--format=JobID,State,ExitCode",
        "-P",
    ]
    completed = subprocess.run(
        command, cwd=PROJECT_ROOT, capture_output=True, text=True, check=False
    )
    if completed.returncode:
        raise CampaignError(f"{' '.join(command)} failed: {completed.stderr.strip()}")
    return completed.stdout


def _tail(path: Path, lines: int) -> str:
    if lines < 1:
        raise ValueError("--tail-lines must be at least 1")
    try:
        return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])
    except FileNotFoundError:
        return f"[missing stderr log: {path}]"


def _append_failure_note(path: Path, record: Mapping[str, Any]) -> None:
    """Append the raw scheduler evidence needed by the future P12 classifier."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(
            "\n## Resolution-evaluation failure: task {task_index}, Slurm {job_id}\n\n"
            "- Recorded: {recorded_at}\n"
            "- Classification: {classification}\n\n"
            "sacct 原文：\n```text\n{raw_sacct}\n```\n\n"
            "stderr 尾部：\n```text\n{stderr_tail}\n```\n".format(**record)
        )


def _store(path: Path):
    manifest = load_resolution_evaluation_manifest(path)
    return manifest, CampaignStateStore(path.with_name("evaluation_state.json"), manifest)


def _submit(path: Path, manifest: Mapping[str, Any], indices: list[int], dry: bool) -> str | None:
    indices = sorted(set(indices))
    if len(indices) > MAX_ARRAY_CONCURRENCY:
        raise CampaignError("Resolution-eval batch exceeds 30 tasks.")
    command = [
        "sbatch",
        "--parsable",
        "--partition",
        str(manifest["slurm"]["partition"]),
        "--qos",
        str(manifest["slurm"]["qos"]),
        f"--array={_array_spec(indices)}%{MAX_ARRAY_CONCURRENCY}",
        "--export=ALL",
        str(PROJECT_ROOT / "scripts/slurm/resolution_eval_array.sbatch"),
    ]
    print(" ".join(command))
    if dry:
        return None
    assert_slurm_queue_capacity(len(indices), project_root=PROJECT_ROOT)
    env = {key: value for key, value in os.environ.items() if not key.startswith("SBATCH_")}
    env["RESOLUTION_EVAL_MANIFEST"] = str(path)
    completed = subprocess.run(
        command, cwd=PROJECT_ROOT, env=env, capture_output=True, text=True, check=False
    )
    if completed.returncode:
        raise CampaignError(f"sbatch failed: {completed.stderr.strip()}")
    match = re.fullmatch(r"(\d+)(?:;[^\s;]+)?", completed.stdout.strip().splitlines()[0])
    if match is None:
        raise CampaignError(f"Unexpected sbatch output: {completed.stdout!r}")
    return match.group(1)


def _record_submission(
    store: CampaignStateStore,
    *,
    batch_id: str,
    indices: list[int],
    job_id: str,
    kind: str,
) -> None:
    def _record(state: dict[str, Any]) -> None:
        serial = sum(1 for item in state["submissions"] if item["batch_id"] == batch_id) + 1
        state["submissions"].append(
            {
                "submission_id": f"{batch_id}.{kind}.{serial:03d}",
                "batch_id": batch_id,
                "kind": kind,
                "indices": indices,
                "job_id": job_id,
                "submitted_at": utc_now(),
                "state": "SUBMITTED",
                "task_states": {},
            }
        )

    store.update(_record)


def verify_evaluation_data(manifest: Mapping[str, Any], *, project_root: str | Path) -> int:
    """Load each unique manifest-bound target test payload before GPU submission.

    This validates the generated target-resolution dataset via the registry,
    rather than treating a file's presence as enough proof of a valid test
    split.  It is intentionally CPU-only and safe to run on a login node.
    """
    root = Path(project_root).resolve()
    config_path = resolve_path_ref(manifest["config"]["path"], root)
    seen: set[str] = set()
    for task in manifest["tasks"]:
        signature = task["evaluation_data_signature"]
        key = json.dumps(signature, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        cfg = load_config(config_path, overrides=task["planned_overrides"])
        if cfg.data.pde in {"darcy_official", "burgers_official"}:
            eval_data = dataclasses.replace(
                cfg.data,
                subsample_factor=1,
                target_resolution=int(task["eval_resolution"]),
            )
        else:
            eval_data = dataclasses.replace(
                cfg.data,
                resolution=int(task["eval_resolution"]),
                subsample_factor=1,
                target_resolution=0,
            )
        if dataset_signature(eval_data) != signature:
            raise CampaignError(
                "Evaluation data signature drift for task "
                f"{task['index']}; re-plan after restoring the frozen configuration."
            )
        build_dataset(eval_data, split="test")
    return len(seen)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Immutable resolution evaluation control")
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan")
    plan.add_argument("--training-manifest", required=True)
    plan.add_argument("--name", required=True)
    plan.add_argument("--mode", choices=["zero_shot", "ladder"], required=True)
    plan.add_argument("--source-resolution", type=int)
    plan.add_argument("--eval-resolution", type=int, action="append", default=[])
    plan.add_argument("--model", action="append", default=["fno", "unet"])

    status = commands.add_parser("status")
    status.add_argument("--manifest", required=True)
    validate = commands.add_parser("validate")
    validate.add_argument("--manifest", required=True)
    validate.add_argument(
        "--require-accounted",
        action="store_true",
        help="Reject final validation until every evaluation batch has an accounted ledger.",
    )
    verify_data = commands.add_parser("verify-data")
    verify_data.add_argument("--manifest", required=True)
    submit = commands.add_parser("submit")
    submit.add_argument("--manifest", required=True)
    submit.add_argument("--batch", required=True)
    submit.add_argument("--dry-run", action="store_true")
    account = commands.add_parser("account-batch")
    account.add_argument("--manifest", required=True)
    account.add_argument("--batch", required=True)
    account.add_argument("--ledger", help="Defaults to compute_ledger.json beside the manifest")
    failure = commands.add_parser("record-failure")
    failure.add_argument("--manifest", required=True)
    failure.add_argument("--index", required=True, type=int)
    failure.add_argument("--job-id", required=True)
    failure.add_argument("--stderr-path")
    failure.add_argument("--tail-lines", type=int, default=50)
    failure.add_argument("--classification", default="UNCLASSIFIED")
    failure.add_argument("--failure-notes", default="artifacts/run_events.md")
    retry = commands.add_parser("retry")
    retry.add_argument("--manifest", required=True)
    retry.add_argument("--index", required=True, type=int)
    retry.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "plan":
            manifest = build_resolution_evaluation_manifest(
                args.training_manifest,
                args.name,
                project_root=PROJECT_ROOT,
                mode=args.mode,
                source_resolution=args.source_resolution,
                eval_resolutions=args.eval_resolution,
                model_names=set(args.model),
            )
            source_manifest = load_manifest(args.training_manifest)
            path = evaluation_manifest_path(source_manifest, args.name, PROJECT_ROOT)
            persisted, created = write_or_validate_manifest(manifest, path)
            CampaignStateStore(path.with_name("evaluation_state.json"), persisted).update(
                lambda _state: None
            )
            print(
                f"{'Created' if created else 'Validated'} {path}\n"
                + ", ".join(
                    f"{batch['id']}:{len(batch['indices'])}" for batch in persisted["batches"]
                )
            )
            return 0

        path = Path(args.manifest).resolve()
        manifest, store = _store(path)
        if args.command == "status":
            state = _refresh(store)
            for submission in state["submissions"]:
                print(
                    f"{submission['submission_id']} job={submission['job_id']} "
                    f"state={submission['state']} indices={_array_spec(submission['indices'])}"
                )
                for index, status in sorted(
                    submission.get("task_states", {}).items(), key=lambda item: int(item[0])
                ):
                    print(
                        f"  {status['job_id']} state={status['state']} exit={status['exit_code']}"
                    )
            return 0
        if args.command == "verify-data":
            count = verify_evaluation_data(manifest, project_root=PROJECT_ROOT)
            print(f"Validated {count} canonical evaluation test-data signatures.")
            return 0
        if args.command == "submit":
            batch = assert_batch_may_submit(manifest, store.read(), args.batch)
            job_id = _submit(path, manifest, list(batch["indices"]), args.dry_run)
            if args.dry_run:
                return 0
            assert job_id is not None
            _record_submission(
                store,
                batch_id=batch["id"],
                indices=list(batch["indices"]),
                job_id=job_id,
                kind="evaluation",
            )
            print(f"Submitted {batch['id']} as {job_id}")
            return 0
        if args.command == "validate":
            results, problems = validate_resolution_evaluation_results(
                manifest, project_root=PROJECT_ROOT
            )
            if problems:
                print("\n".join(problems), file=sys.stderr)
                return 1
            if args.require_accounted:
                state = store.read()
                unaccounted = [
                    batch["id"]
                    for batch in manifest["batches"]
                    if not state.get("batches", {}).get(batch["id"], {}).get("accounted_at")
                ]
                if unaccounted:
                    raise BatchGateError(
                        "Strict final evaluation validation requires accounted batches: "
                        + ", ".join(unaccounted)
                    )
            print(f"PASS: {len(results)}/{len(manifest['tasks'])} evaluation artifacts are valid.")
            return 0
        if args.command == "record-failure":
            try:
                task_for_index(manifest, args.index)
            except IndexError as exc:
                raise CampaignError(str(exc)) from exc
            raw_sacct = _sacct(args.job_id)
            base_job = str(args.job_id).split("_", 1)[0]
            stderr_path = (
                Path(args.stderr_path)
                if args.stderr_path
                else PROJECT_ROOT / "slurm_logs" / f"lpde-res-eval-{base_job}_{args.index}.err"
            )
            record = {
                "task_index": args.index,
                "job_id": str(args.job_id),
                "recorded_at": utc_now(),
                "classification": args.classification,
                "raw_sacct": raw_sacct.rstrip() or "[no sacct rows returned]",
                "stderr_tail": _tail(stderr_path, args.tail_lines),
                "stderr_path": str(stderr_path),
            }

            def _record_failure(state: dict[str, Any]) -> None:
                state.setdefault("failure_records", {}).setdefault(str(args.index), []).append(
                    record
                )

            store.update(_record_failure)
            _append_failure_note(PROJECT_ROOT / args.failure_notes, record)
            print(f"Recorded raw failure evidence for evaluation task {args.index}.")
            return 0
        if args.command == "retry":
            try:
                task = task_for_index(manifest, args.index)
            except IndexError as exc:
                raise CampaignError(str(exc)) from exc
            state = store.read()
            if active_submissions(state):
                raise BatchGateError(
                    "Refresh/wait for active submissions before retrying an evaluation task."
                )
            if not state.get("failure_records", {}).get(str(args.index)):
                raise BatchGateError(
                    "Record raw sacct and stderr evidence before retrying this task."
                )
            _, result_problems = validate_resolution_evaluation_result(
                manifest, task, project_root=PROJECT_ROOT
            )
            if not result_problems:
                raise BatchGateError(
                    "This evaluation task already has a valid result; retry is refused."
                )
            owning_batch = next(
                batch["id"] for batch in manifest["batches"] if args.index in batch["indices"]
            )
            job_id = _submit(path, manifest, [args.index], args.dry_run)
            if args.dry_run:
                return 0
            assert job_id is not None
            _record_submission(
                store,
                batch_id=owning_batch,
                indices=[args.index],
                job_id=job_id,
                kind="retry",
            )
            print(f"Submitted retry for evaluation task {args.index} as {job_id}")
            return 0
        if args.command == "account-batch":
            state = _refresh(store)
            batch = batch_for_id(manifest, args.batch)
            if active_submissions(state):
                raise BatchGateError("A resolution-evaluation submission is still active.")
            for submission in state["submissions"]:
                if not (set(submission["indices"]) & set(batch["indices"])):
                    continue
                for index, status in submission.get("task_states", {}).items():
                    if status.get("state") in _FAILURE_STATES and not state.get(
                        "failure_records", {}
                    ).get(str(index)):
                        raise BatchGateError(
                            f"Evaluation task {index} has {status['state']} "
                            "without raw failure evidence. "
                            "Run record-failure before it can be accounted."
                        )
            problems: list[str] = []
            for index in batch["indices"]:
                _, task_problems = validate_resolution_evaluation_result(
                    manifest, manifest["tasks"][index], project_root=PROJECT_ROOT
                )
                problems.extend(task_problems)
            if problems:
                raise CampaignError("\n".join(problems))
            ledger_path = Path(args.ledger) if args.ledger else path.parent / "compute_ledger.json"
            expected_ids = {manifest["tasks"][index]["evaluation_id"] for index in batch["indices"]}
            validate_compute_ledger(
                ledger_path,
                manifest_sha256=manifest["manifest_sha256"],
                required_run_ids=expected_ids,
                expected_kind="resolution_evaluation",
            )

            def _account(mutable: dict[str, Any]) -> None:
                mutable["batches"][batch["id"]]["accounted_at"] = utc_now()
                mutable["batches"][batch["id"]]["ledger_path"] = str(ledger_path)

            store.update(_account)
            print(f"Accounted {batch['id']}")
            return 0
    except (CampaignError, BatchGateError, FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    raise AssertionError(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
