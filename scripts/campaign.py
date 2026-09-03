"""CLI for strict, manifest-driven experiment campaigns.

The command intentionally does *not* schedule the next batch automatically.
An operator must record failures, retry them, run CPU aggregation/usage
harvesting, and account for a batch before its successor can be submitted.
That makes a partial grid impossible to mistake for a completed experiment.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.campaign import (
    MAX_ARRAY_CONCURRENCY,
    PLATFORM_ACCOUNT,
    PLATFORM_PARTITION,
    PLATFORM_QOS,
    BatchGateError,
    CampaignError,
    CampaignStateStore,
    CampaignValidationError,
    _atomic_write_json,
    assert_all_batches_accounted,
    assert_batch_may_submit,
    assert_clean_tracked_worktree,
    assert_slurm_queue_capacity,
    batch_for_id,
    build_manifest,
    campaign_paths,
    load_manifest,
    resolve_path_ref,
    task_for_index,
    utc_now,
    validate_campaign_results,
    validate_compute_ledger,
    validate_task_result,
    write_or_validate_manifest,
)
from src.config import load_config
from src.evaluation.stats import group_metrics
from src.registry import build_dataset

_ACTIVE_STATES = {
    "PENDING",
    "CONFIGURING",
    "REQUEUED",
    "RESIZING",
    "RUNNING",
    "COMPLETING",
    "STAGE_OUT",
}
_FAILURE_STATES = {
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
_TERMINAL_STATES = _FAILURE_STATES | {"COMPLETED"}


def _manifest_and_store(path: str | Path):
    manifest_path = Path(path).resolve()
    manifest = load_manifest(manifest_path)
    return (
        manifest_path,
        manifest,
        CampaignStateStore(manifest_path.with_name("campaign_state.json"), manifest),
    )


def _parse_override(items: Iterable[str]) -> dict[str, str]:
    overrides: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise CampaignError(f"Override must be key=value, got {item!r}")
        key, value = item.split("=", 1)
        if not key.strip():
            raise CampaignError(f"Override key is empty: {item!r}")
        overrides[key.strip()] = value.strip()
    return overrides


def _array_spec(indices: list[int]) -> str:
    """Compress sorted indices into a portable Slurm array specification."""
    if not indices:
        raise ValueError("Cannot submit an empty Slurm array")
    values = sorted(set(indices))
    groups: list[tuple[int, int]] = []
    start = previous = values[0]
    for value in values[1:]:
        if value == previous + 1:
            previous = value
            continue
        groups.append((start, previous))
        start = previous = value
    groups.append((start, previous))
    return ",".join(str(first) if first == last else f"{first}-{last}" for first, last in groups)


def _parse_index_spec(spec: str) -> list[int]:
    """Parse a portable non-negative array subset such as ``0-3,8,10-12``."""
    values: set[int] = set()
    for token in spec.split(","):
        token = token.strip()
        if not token:
            raise ValueError(f"Invalid empty index token in {spec!r}")
        if "-" in token:
            parts = token.split("-")
            if len(parts) != 2 or not all(part.isdigit() for part in parts):
                raise ValueError(f"Invalid index range {token!r}")
            first, last = map(int, parts)
            if first > last:
                raise ValueError(f"Descending index range is not allowed: {token!r}")
            values.update(range(first, last + 1))
        elif token.isdigit():
            values.add(int(token))
        else:
            raise ValueError(f"Invalid task index {token!r}")
    if not values:
        raise ValueError("Index selection must not be empty")
    return sorted(values)


def _validate_slurm_time(value: str | None) -> str | None:
    """Validate a Slurm time override within the approved 72-hour QOS."""
    if value is None:
        return None
    match = re.fullmatch(r"(?:(\d+)-)?(\d+):([0-5]\d):([0-5]\d)", value)
    if match is None:
        raise ValueError("--time must be HH:MM:SS or D-HH:MM:SS")
    days = int(match.group(1) or 0)
    hours = int(match.group(2))
    if days and hours >= 24:
        raise ValueError("With D-HH:MM:SS, HH must be below 24")
    total = ((days * 24 + hours) * 60 + int(match.group(3))) * 60 + int(match.group(4))
    if total <= 0 or total > 72 * 3600:
        raise ValueError("--time must be positive and no longer than 72 hours")
    return value


def parse_sacct_output(raw: str) -> dict[int, dict[str, str]]:
    """Parse portable ``sacct -P`` output while retaining array task IDs.

    Some Slurm installations do not expose ``ArrayJobID``. The canonical identity is
    therefore the task suffix in ``JobID`` (for example ``20513_16``), which
    this parser deliberately never collapses to the allocation id.
    """
    parsed: dict[int, dict[str, str]] = {}
    for line in raw.splitlines():
        fields = [field.strip() for field in line.split("|")]
        if len(fields) < 2 or fields[0] in {"", "JobID"}:
            continue
        match = re.match(r"^(\d+)(?:_(\d+))?(?:\.[^.]+)?$", fields[0])
        if match is None or match.group(2) is None:
            continue
        index = int(match.group(2))
        state = fields[1].split(maxsplit=1)[0].rstrip("+").upper()
        parsed[index] = {
            "job_id": fields[0],
            "state": state,
            "exit_code": fields[2] if len(fields) > 2 else "",
        }
    return parsed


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
    result = subprocess.run(command, cwd=PROJECT_ROOT, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise CampaignError(f"{' '.join(command)} failed:\n{result.stderr.strip()}")
    return result.stdout


def _submission_state(task_states: Mapping[str, Mapping[str, str]], indices: list[int]) -> str:
    states = [task_states.get(str(index), {}).get("state", "UNKNOWN") for index in indices]
    if any(state in _ACTIVE_STATES or state == "UNKNOWN" for state in states):
        return "ACTIVE"
    if all(state == "COMPLETED" for state in states):
        return "COMPLETED"
    if all(state in _TERMINAL_STATES for state in states):
        return "FAILED"
    return "ACTIVE"


def refresh_status(manifest: Mapping[str, Any], store: CampaignStateStore) -> dict[str, Any]:
    """Refresh every recorded array/retry job and persist raw sacct evidence."""
    snapshot = store.read()
    observations: dict[str, tuple[str, dict[int, dict[str, str]]]] = {}
    for submission in snapshot["submissions"]:
        job_id = submission.get("job_id")
        if not job_id:
            continue
        raw = _sacct(job_id)
        observations[submission["submission_id"]] = (raw, parse_sacct_output(raw))

    def _apply(state: dict[str, Any]) -> None:
        for submission in state["submissions"]:
            observation = observations.get(submission["submission_id"])
            if observation is None:
                continue
            raw, rows = observation
            task_states = {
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
            submission["last_sacct_at"] = utc_now()
            submission["last_sacct_raw"] = raw
            submission["task_states"] = task_states
            submission["state"] = _submission_state(task_states, submission["indices"])

    return store.update(_apply)


def _sanitised_env(updates: Mapping[str, str]) -> dict[str, str]:
    """Remove inherited sbatch policy knobs before executing an explicit submission."""
    env = {key: value for key, value in os.environ.items() if not key.startswith("SBATCH_")}
    env.update({str(key): str(value) for key, value in updates.items()})
    return env


def _submit(
    manifest_path: Path,
    manifest: Mapping[str, Any],
    indices: list[int],
    *,
    batch_id: str,
    kind: str,
    execution_overrides: Mapping[str, str] | None = None,
    slurm_time: str | None = None,
    dry: bool = False,
) -> tuple[str | None, list[str]]:
    if len(indices) > MAX_ARRAY_CONCURRENCY:
        raise CampaignError(
            f"Refusing an array of {len(indices)} tasks (limit {MAX_ARRAY_CONCURRENCY})."
        )
    script = PROJECT_ROOT / "scripts" / "slurm" / "train_campaign_array.sbatch"
    if not script.is_file():
        raise FileNotFoundError(f"Missing campaign Slurm template: {script}")
    array_spec = _array_spec(indices)
    command = [
        "sbatch",
        "--parsable",
        "--account",
        str(manifest["slurm"]["account"]),
        "--partition",
        str(manifest["slurm"]["partition"]),
        "--qos",
        str(manifest["slurm"]["qos"]),
    ]
    if slurm_time is not None:
        command.extend(["--time", slurm_time])
    command.extend(
        [
            f"--array={array_spec}%{MAX_ARRAY_CONCURRENCY}",
            "--export=ALL",
            str(script),
        ]
    )
    env = _sanitised_env(
        {
            "CAMPAIGN_MANIFEST": str(manifest_path),
            "CAMPAIGN_BATCH": batch_id,
            "CAMPAIGN_KIND": kind,
            "CAMPAIGN_EXECUTION_OVERRIDES_JSON": json.dumps(
                dict(execution_overrides or {}), sort_keys=True
            ),
        }
    )
    if dry:
        return None, command
    assert_slurm_queue_capacity(len(indices), project_root=PROJECT_ROOT)
    result = subprocess.run(
        command, cwd=PROJECT_ROOT, env=env, capture_output=True, text=True, check=False
    )
    if result.returncode != 0:
        raise CampaignError(f"{' '.join(command)} failed:\n{result.stderr.strip()}")
    token = result.stdout.strip().splitlines()[0] if result.stdout.strip() else ""
    match = re.fullmatch(r"(\d+)(?:;[^\s;]+)?", token)
    if match is None:
        raise CampaignError(f"Unexpected sbatch --parsable output: {result.stdout!r}")
    return match.group(1), command


def _record_submission(
    store: CampaignStateStore,
    *,
    batch_id: str,
    indices: list[int],
    job_id: str,
    kind: str,
    execution_overrides: Mapping[str, str],
    slurm_time: str | None = None,
) -> None:
    def _append(state: dict[str, Any]) -> None:
        serial = sum(1 for item in state["submissions"] if item["batch_id"] == batch_id) + 1
        state["submissions"].append(
            {
                "submission_id": f"{batch_id}.{kind}.{serial:03d}",
                "batch_id": batch_id,
                "kind": kind,
                "indices": indices,
                "job_id": job_id,
                "submitted_at": utc_now(),
                "execution_overrides": dict(execution_overrides),
                "slurm_time_limit": slurm_time,
                "state": "SUBMITTED",
                "task_states": {},
            }
        )

    store.update(_append)


def _append_failure_note(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(
            "\n## Campaign failure: task {task_index}, Slurm {job_id}\n\n"
            "- Recorded: {recorded_at}\n"
            "- Classification: {classification}\n\n"
            "sacct 原文：\n```text\n{raw_sacct}\n```\n\n"
            "stderr 尾部：\n```text\n{stderr_tail}\n```\n".format(**record)
        )


def _tail(path: Path, n: int) -> str:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except FileNotFoundError:
        return f"[missing stderr log: {path}]"
    return "\n".join(lines[-n:])


def _result_root(manifest: Mapping[str, Any]) -> Path:
    return resolve_path_ref(
        str(Path(manifest["tasks"][0]["logical_output_dir"]).parent), PROJECT_ROOT
    )


def _write_summary(
    results: list[dict[str, Any]], manifest: Mapping[str, Any], output: Path
) -> None:
    axes = list(manifest["config"]["sweep_axes"])
    group_by = [axis for axis in axes if axis != "seed"]
    summary = {
        "manifest_sha256": manifest["manifest_sha256"],
        "group_by": group_by,
        "n_results": len(results),
        "metrics": {
            metric: group_metrics(results, group_by, metric)
            for metric in ("relative_l2", "mse", "mae")
            if any(result.get(metric) is not None for result in results)
        },
    }
    _atomic_write_json(output / "summary_stats.json", summary)


def _annotate_results(
    results: list[dict[str, Any]], manifest: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """Attach immutable planned overrides used by grouped-statistics helpers."""
    overrides_by_run = {
        task["logical_run_id"]: task["planned_overrides"] for task in manifest["tasks"]
    }
    annotated: list[dict[str, Any]] = []
    for result in results:
        copy = dict(result)
        copy["_overrides"] = overrides_by_run[result["logical_run_id"]]
        annotated.append(copy)
    return annotated


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Strict manifest-driven Slurm campaign control")
    commands = parser.add_subparsers(dest="command", required=True)

    plan = commands.add_parser("plan", help="freeze a sweep into an immutable manifest")
    plan.add_argument("--config", required=True)
    plan.add_argument("--name", required=True)
    plan.add_argument("--batch-size", type=int, default=MAX_ARRAY_CONCURRENCY)
    plan.add_argument("--account", default=PLATFORM_ACCOUNT)
    plan.add_argument("--partition", default=PLATFORM_PARTITION)
    plan.add_argument("--qos", default=PLATFORM_QOS)
    plan.add_argument("--override", action="append", default=[])

    for name, help_text in (
        ("status", "refresh sacct status for submitted arrays"),
        ("list-tasks", "print frozen task indices and resolved overrides"),
        ("validate", "validate exact manifest results and reject extras"),
        ("verify-data", "load/validate every planned canonical dataset"),
    ):
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("--manifest", required=True)
        if name == "validate":
            sub.add_argument(
                "--require-accounted",
                action="store_true",
                help="also require every manifest batch to have passed CPU accounting",
            )

    submit = commands.add_parser("submit", help="submit one gated batch (at most 30 tasks)")
    submit.add_argument("--manifest", required=True)
    submit.add_argument("--batch", required=True)
    submit.add_argument(
        "--indices",
        help="optional subset within the batch, e.g. 0 or 0-17,19-23 for a pilot",
    )
    submit.add_argument("--time", help="optional Slurm time override, maximum 72 hours")
    submit.add_argument("--dry-run", action="store_true")

    failure = commands.add_parser(
        "record-failure", help="store raw sacct/stderr evidence before retry"
    )
    failure.add_argument("--manifest", required=True)
    failure.add_argument("--index", required=True, type=int)
    failure.add_argument("--job-id", required=True)
    failure.add_argument("--stderr-path")
    failure.add_argument("--tail-lines", type=int, default=50)
    failure.add_argument("--classification", default="UNCLASSIFIED")
    failure.add_argument("--failure-notes", default="artifacts/run_events.md")

    retry = commands.add_parser(
        "retry", help="retry one evidenced failed task using its logical output"
    )
    retry.add_argument("--manifest", required=True)
    retry.add_argument("--index", required=True, type=int)
    retry.add_argument("--execution-override", action="append", default=[])
    retry.add_argument("--time", help="optional Slurm time override, maximum 72 hours")
    retry.add_argument("--dry-run", action="store_true")

    aggregate = commands.add_parser(
        "aggregate", help="write batch progress or strict final aggregates"
    )
    aggregate.add_argument("--manifest", required=True)
    aggregate.add_argument("--batch")
    aggregate.add_argument("--final", action="store_true")

    account = commands.add_parser(
        "account-batch", help="open the next-batch gate after CPU artifacts exist"
    )
    account.add_argument("--manifest", required=True)
    account.add_argument("--batch", required=True)
    account.add_argument("--ledger", help="defaults to results/<exp>/compute_ledger.json")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "plan":
            assert_clean_tracked_worktree(PROJECT_ROOT)
            overrides = _parse_override(args.override)
            manifest = build_manifest(
                args.config,
                args.name,
                project_root=PROJECT_ROOT,
                extra_overrides=overrides,
                batch_size=args.batch_size,
                slurm_account=args.account,
                slurm_partition=args.partition,
                slurm_qos=args.qos,
            )
            paths = campaign_paths(args.config, args.name, project_root=PROJECT_ROOT)
            persisted, created = write_or_validate_manifest(manifest, paths["manifest"])
            CampaignStateStore(paths["state"], persisted).update(lambda _state: None)
            print(
                f"{'Created' if created else 'Validated'} {paths['manifest']}\n"
                f"manifest_sha256={persisted['manifest_sha256']}\n"
                f"tasks={len(persisted['tasks'])}; batches="
                + ", ".join(
                    f"{batch['id']}:{len(batch['indices'])}" for batch in persisted["batches"]
                )
            )
            return 0

        manifest_path, manifest, store = _manifest_and_store(args.manifest)
        if args.command == "status":
            state = refresh_status(manifest, store)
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

        if args.command == "list-tasks":
            for task in manifest["tasks"]:
                print(
                    f"{task['index']:>4}  {task['logical_run_id']}  "
                    + json.dumps(task["planned_overrides"], sort_keys=True)
                )
            return 0

        if args.command == "verify-data":
            seen: set[tuple[str, str]] = set()
            for task in manifest["tasks"]:
                key = (json.dumps(task["data_signature"], sort_keys=True), task["pde"])
                if key in seen:
                    continue
                seen.add(key)
                config = load_config(
                    resolve_path_ref(manifest["config"]["path"], PROJECT_ROOT),
                    overrides=task["planned_overrides"],
                )
                build_dataset(config.data, split="train")
                build_dataset(config.data, split="test")
            print(f"Validated {len(seen)} canonical dataset signatures.")
            return 0

        if args.command == "submit":
            state = store.read()
            batch = assert_batch_may_submit(manifest, state, args.batch)
            indices = list(batch["indices"])
            if args.indices:
                indices = _parse_index_spec(args.indices)
                outside = sorted(set(indices) - set(batch["indices"]))
                if outside:
                    raise BatchGateError(f"Selected indices are outside {batch['id']}: {outside}")
            slurm_time = _validate_slurm_time(args.time)
            job_id, command = _submit(
                manifest_path,
                manifest,
                indices,
                batch_id=batch["id"],
                kind="batch",
                slurm_time=slurm_time,
                dry=args.dry_run,
            )
            print(" ".join(command))
            if args.dry_run:
                return 0
            assert job_id is not None
            _record_submission(
                store,
                batch_id=batch["id"],
                indices=indices,
                job_id=job_id,
                kind="batch",
                execution_overrides={},
                slurm_time=slurm_time,
            )
            print(f"Submitted {batch['id']} as Slurm job {job_id}.")
            return 0

        if args.command == "record-failure":
            task_for_index(manifest, args.index)
            raw_sacct = _sacct(args.job_id)
            base_job = str(args.job_id).split("_", 1)[0]
            stderr_path = (
                Path(args.stderr_path)
                if args.stderr_path
                else PROJECT_ROOT / "slurm_logs" / f"lpde-campaign-{base_job}_{args.index}.err"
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

            def _record(state: dict[str, Any]) -> None:
                state.setdefault("failure_records", {}).setdefault(str(args.index), []).append(
                    record
                )

            store.update(_record)
            _append_failure_note(PROJECT_ROOT / args.failure_notes, record)
            print(f"Recorded raw failure evidence for task {args.index}.")
            return 0

        if args.command == "retry":
            task = task_for_index(manifest, args.index)
            state = store.read()
            if any(
                item.get("state") not in {"COMPLETED", "FAILED"} for item in state["submissions"]
            ):
                raise BatchGateError("Refresh/wait for active submissions before retrying a task.")
            if not state.get("failure_records", {}).get(str(args.index)):
                raise BatchGateError(
                    "Record raw sacct and stderr evidence before retrying this task."
                )
            _, result_problems = validate_task_result(manifest, task, project_root=PROJECT_ROOT)
            if not result_problems:
                raise BatchGateError(
                    "This logical task already has a valid result; retry is refused."
                )
            execution_overrides = _parse_override(args.execution_override)
            slurm_time = _validate_slurm_time(args.time)
            unsafe = sorted(set(execution_overrides) - {"training.batch_size", "training.resume"})
            if unsafe:
                raise CampaignError(
                    "Retries only permit training.batch_size/training.resume; refused: "
                    + ", ".join(unsafe)
                )
            owning_batch = next(
                batch["id"] for batch in manifest["batches"] if args.index in batch["indices"]
            )
            job_id, command = _submit(
                manifest_path,
                manifest,
                [args.index],
                batch_id=owning_batch,
                kind="retry",
                execution_overrides=execution_overrides,
                slurm_time=slurm_time,
                dry=args.dry_run,
            )
            print(" ".join(command))
            if args.dry_run:
                return 0
            assert job_id is not None
            _record_submission(
                store,
                batch_id=owning_batch,
                indices=[args.index],
                job_id=job_id,
                kind="retry",
                execution_overrides=execution_overrides,
                slurm_time=slurm_time,
            )
            print(f"Submitted retry for task {args.index} as Slurm job {job_id}.")
            return 0

        if args.command == "validate":
            results, problems = validate_campaign_results(manifest, project_root=PROJECT_ROOT)
            if problems:
                print("\n".join(problems), file=sys.stderr)
                return 1
            if args.require_accounted:
                assert_all_batches_accounted(manifest, store.read())
            print(
                f"PASS: {len(results)}/{len(manifest['tasks'])} exact manifest results are valid."
            )
            return 0

        if args.command == "aggregate":
            if bool(args.batch) == bool(args.final):
                parser.error("Choose exactly one of --batch Bxxx or --final")
            output = _result_root(manifest)
            if args.batch:
                batch = batch_for_id(manifest, args.batch)
                results: list[dict[str, Any]] = []
                problems: list[str] = []
                for index in batch["indices"]:
                    result, task_problems = validate_task_result(
                        manifest, task_for_index(manifest, index), project_root=PROJECT_ROOT
                    )
                    if result is not None:
                        results.append(result)
                    problems.extend(task_problems)
                progress = {
                    "manifest_sha256": manifest["manifest_sha256"],
                    "batch_id": batch["id"],
                    "indices": batch["indices"],
                    "generated_at": utc_now(),
                    "complete": not problems and len(results) == len(batch["indices"]),
                    "n_results": len(results),
                    "logical_run_ids": [result.get("logical_run_id") for result in results],
                    "problems": problems,
                }
                progress_path = output / f"{batch['id']}_progress.json"
                _atomic_write_json(progress_path, progress)
                if problems:
                    print("\n".join(problems), file=sys.stderr)
                    return 1
                print(f"Wrote complete batch progress: {progress_path}")
                return 0
            results, problems = validate_campaign_results(manifest, project_root=PROJECT_ROOT)
            if problems:
                print("\n".join(problems), file=sys.stderr)
                return 1
            annotated = _annotate_results(results, manifest)
            _atomic_write_json(output / "aggregated_results.json", annotated)
            _write_summary(annotated, manifest, output)
            print(f"Wrote strict aggregate for {len(annotated)} manifest tasks to {output}")
            return 0

        if args.command == "account-batch":
            state = refresh_status(manifest, store)
            batch = batch_for_id(manifest, args.batch)
            active = [
                submission
                for submission in state["submissions"]
                if set(submission["indices"]) & set(batch["indices"])
                and submission.get("state") == "ACTIVE"
            ]
            if active:
                raise BatchGateError(
                    "Cannot account for a batch while one of its submissions is active."
                )
            for submission in state["submissions"]:
                if not (set(submission["indices"]) & set(batch["indices"])):
                    continue
                for index, status in submission.get("task_states", {}).items():
                    if status.get("state") in _FAILURE_STATES and not state.get(
                        "failure_records", {}
                    ).get(index):
                        raise BatchGateError(
                            f"Task {index} has {status['state']} without raw failure evidence. "
                            "Run record-failure before it can be accounted."
                        )
            results: list[dict[str, Any]] = []
            problems: list[str] = []
            for index in batch["indices"]:
                result, task_problems = validate_task_result(
                    manifest, task_for_index(manifest, index), project_root=PROJECT_ROOT
                )
                if result is not None:
                    results.append(result)
                problems.extend(task_problems)
            if problems:
                raise CampaignValidationError("\n".join(problems))
            output = _result_root(manifest)
            progress_path = output / f"{batch['id']}_progress.json"
            try:
                progress = json.loads(progress_path.read_text(encoding="utf-8"))
            except (FileNotFoundError, json.JSONDecodeError) as exc:
                raise BatchGateError(
                    f"Run CPU aggregate for {batch['id']} first; "
                    f"missing/invalid {progress_path}: {exc}"
                ) from exc
            if (
                progress.get("manifest_sha256") != manifest["manifest_sha256"]
                or progress.get("batch_id") != batch["id"]
                or not progress.get("complete")
            ):
                raise BatchGateError(
                    f"Batch progress does not prove a complete {batch['id']} aggregation."
                )
            ledger_path = Path(args.ledger) if args.ledger else output / "compute_ledger.json"
            required_ids = {
                task_for_index(manifest, index)["logical_run_id"] for index in batch["indices"]
            }
            validate_compute_ledger(
                ledger_path,
                manifest_sha256=manifest["manifest_sha256"],
                required_run_ids=required_ids,
            )

            def _account(mutable: dict[str, Any]) -> None:
                mutable["batches"].setdefault(batch["id"], {})["accounted_at"] = utc_now()
                mutable["batches"][batch["id"]]["progress_path"] = str(progress_path)
                mutable["batches"][batch["id"]]["ledger_path"] = str(ledger_path)

            store.update(_account)
            print(f"Accounted {batch['id']}; the next batch gate is now open.")
            return 0

        raise AssertionError(f"Unhandled command {args.command}")
    except (
        CampaignError,
        CampaignValidationError,
        BatchGateError,
        FileNotFoundError,
        ValueError,
    ) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
