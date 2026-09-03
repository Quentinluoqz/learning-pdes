"""Execute one immutable campaign task inside a Slurm array allocation.

This is intentionally separate from ``run_experiment.py``.  A campaign task
is addressed by its manifest index, not by a dynamically re-expanded sweep;
therefore retries cannot select a different point when an execution override
such as a smaller batch size is applied.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.campaign import (
    CampaignStateStore,
    _atomic_write_json,
    load_manifest,
    resolve_path_ref,
    task_for_index,
    validate_task_result,
    verify_workspace_for_task,
)
from src.config import load_config
from src.experiment import resolved_config_sha256
from src.registry import build_dataset

_RETRY_SAFE_OVERRIDES = {"training.batch_size", "training.resume"}


def _parse_json_object(raw: str, source: str) -> dict[str, str]:
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{source} is not valid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{source} must be a JSON object")
    return {str(key): str(item) for key, item in value.items()}


def _execution_overrides(args: argparse.Namespace) -> dict[str, str]:
    value: dict[str, str] = {}
    if args.execution_overrides_json:
        value.update(
            _parse_json_object(args.execution_overrides_json, "--execution-overrides-json")
        )
    env_raw = os.environ.get("CAMPAIGN_EXECUTION_OVERRIDES_JSON")
    if env_raw:
        value.update(_parse_json_object(env_raw, "CAMPAIGN_EXECUTION_OVERRIDES_JSON"))
    for item in args.execution_override:
        if "=" not in item:
            raise ValueError(f"--execution-override must be key=value, got {item!r}")
        key, raw_value = item.split("=", 1)
        value[key.strip()] = raw_value.strip()
    unsafe = sorted(set(value) - _RETRY_SAFE_OVERRIDES)
    if unsafe:
        allowed = ", ".join(sorted(_RETRY_SAFE_OVERRIDES))
        raise ValueError(
            "Campaign retries only permit runtime-safe overrides "
            f"({allowed}); refused: {', '.join(unsafe)}"
        )
    return dict(sorted(value.items()))


def _attempt_id(index: int) -> str:
    job = os.environ.get("SLURM_JOB_ID", "local")
    task = os.environ.get("SLURM_ARRAY_TASK_ID", str(index))
    restart = os.environ.get("SLURM_RESTART_COUNT", "0")
    # Time is deliberately included: a wrapper restart that does not update
    # SLURM_RESTART_COUNT must still never overwrite historical provenance.
    return f"{job}_{task}_r{restart}_{time.time_ns()}"


def _validate_canonical_data(cfg: Any) -> None:
    """Load both splits before model setup, exercising schema/signature checks."""
    build_dataset(cfg.data, split="train")
    build_dataset(cfg.data, split="test")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run one frozen campaign task")
    parser.add_argument("--manifest", required=True, help="Path to campaign_manifest.json")
    parser.add_argument("--index", required=True, type=int, help="Immutable task index")
    parser.add_argument(
        "--execution-override",
        action="append",
        default=[],
        help="Retry-only runtime override (currently training.batch_size or training.resume)",
    )
    parser.add_argument("--execution-overrides-json", help="JSON retry override object")
    args = parser.parse_args(argv)

    try:
        execution_overrides = _execution_overrides(args)
    except ValueError as exc:
        parser.error(str(exc))

    manifest_path = Path(args.manifest).resolve()
    manifest = load_manifest(manifest_path)
    task = task_for_index(manifest, args.index)
    state_store = CampaignStateStore(manifest_path.with_name("campaign_state.json"), manifest)
    planned_cfg = verify_workspace_for_task(manifest, task, project_root=PROJECT_ROOT)
    _validate_canonical_data(planned_cfg)

    output_dir = resolve_path_ref(task["logical_output_dir"], PROJECT_ROOT)
    attempt_id = _attempt_id(args.index)
    attempt_dir = output_dir / "attempts"
    attempt_path = attempt_dir / f"{attempt_id}.json"
    effective_overrides = {**task["planned_overrides"], **execution_overrides}
    effective_cfg = load_config(
        resolve_path_ref(manifest["config"]["path"], PROJECT_ROOT),
        overrides=effective_overrides,
    )

    attempt: dict[str, Any] = {
        "attempt_id": attempt_id,
        "task_index": args.index,
        "logical_run_id": task["logical_run_id"],
        "manifest_sha256": manifest["manifest_sha256"],
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "slurm_restart_count": os.environ.get("SLURM_RESTART_COUNT", "0"),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "planned_overrides": task["planned_overrides"],
        "execution_overrides": execution_overrides,
        "planned_config_sha256": task["resolved_config_sha256"],
        "execution_config_sha256": resolved_config_sha256(effective_cfg),
        "status": "started",
    }
    _atomic_write_json(attempt_path, attempt)

    def _register_started(state: dict[str, Any]) -> None:
        state.setdefault("attempts", {}).setdefault(str(args.index), []).append(
            {
                "attempt_id": attempt_id,
                "path": str(attempt_path),
                "started_at": attempt["started_at"],
                "slurm_job_id": attempt["slurm_job_id"],
                "execution_overrides": execution_overrides,
                "status": "started",
            }
        )

    state_store.update(_register_started)

    existing, existing_problems = validate_task_result(manifest, task, project_root=PROJECT_ROOT)
    if existing is not None and not existing_problems:
        attempt.update(
            {
                "status": "skipped_complete",
                "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
        )
        _atomic_write_json(attempt_path, attempt)

        def _register_skip(state: dict[str, Any]) -> None:
            for record in reversed(
                state.setdefault("attempts", {}).setdefault(str(args.index), [])
            ):
                if record.get("attempt_id") == attempt_id:
                    record.update(
                        {"status": "skipped_complete", "finished_at": attempt["finished_at"]}
                    )
                    break

        state_store.update(_register_skip)
        return 0

    command = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "train.py"),
        "--config",
        str(resolve_path_ref(manifest["config"]["path"], PROJECT_ROOT)),
        "--output-dir",
        str(output_dir),
        "--logical-run-id",
        task["logical_run_id"],
        "--planned-overrides-json",
        json.dumps(task["planned_overrides"], sort_keys=True),
        "--execution-overrides-json",
        json.dumps(execution_overrides, sort_keys=True),
        "--planned-config-sha256",
        task["resolved_config_sha256"],
        "--config-snapshot-path",
        str(attempt_dir / f"{attempt_id}.config_snapshot.yaml"),
    ]
    for key, value in effective_overrides.items():
        command.extend(["--override", f"{key}={value}"])

    child_env = dict(os.environ)
    child_env["LPDE_SOURCE_GIT_COMMIT"] = str(manifest["git_commit"])
    completed = subprocess.run(command, cwd=PROJECT_ROOT, env=child_env, check=False)
    attempt["exit_code"] = completed.returncode
    attempt["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    if completed.returncode == 0:
        _, problems = validate_task_result(manifest, task, project_root=PROJECT_ROOT)
        if problems:
            attempt["status"] = "invalid_result"
            attempt["validation_problems"] = problems
            _atomic_write_json(attempt_path, attempt)
            print("\n".join(problems), file=sys.stderr)
            return 1
        attempt["status"] = "completed"
    else:
        attempt["status"] = "failed"
    _atomic_write_json(attempt_path, attempt)

    def _register_finished(state: dict[str, Any]) -> None:
        records = state.setdefault("attempts", {}).setdefault(str(args.index), [])
        for record in reversed(records):
            if record.get("attempt_id") == attempt_id:
                record.update(
                    {
                        "status": attempt["status"],
                        "finished_at": attempt["finished_at"],
                        "exit_code": completed.returncode,
                    }
                )
                break

    state_store.update(_register_finished)
    return completed.returncode if completed.returncode else 0


if __name__ == "__main__":
    raise SystemExit(main())
