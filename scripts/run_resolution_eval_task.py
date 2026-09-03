"""Run one checkpoint-bound resolution evaluation selected by its manifest index."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.campaign import resolve_path_ref
from src.resolution_eval import (
    load_resolution_evaluation_manifest,
    validate_resolution_evaluation_result,
    verify_resolution_task_workspace,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run one immutable resolution-evaluation task")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--index", required=True, type=int)
    args = parser.parse_args(argv)

    manifest = load_resolution_evaluation_manifest(Path(args.manifest).resolve())
    if args.index < 0 or args.index >= len(manifest["tasks"]):
        parser.error(f"index must be in 0..{len(manifest['tasks']) - 1}")
    task = manifest["tasks"][args.index]
    verify_resolution_task_workspace(manifest, task, project_root=PROJECT_ROOT)
    existing, problems = validate_resolution_evaluation_result(
        manifest, task, project_root=PROJECT_ROOT
    )
    if existing is not None and not problems:
        print(f"Evaluation already complete, skipping: {task['output_path']}")
        return 0

    config_path = resolve_path_ref(task["config_path"], PROJECT_ROOT)
    checkpoint = resolve_path_ref(task["checkpoint"], PROJECT_ROOT)
    output_path = resolve_path_ref(task["output_path"], PROJECT_ROOT)
    command = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "evaluate.py"),
        "--config",
        str(config_path),
        "--checkpoint",
        str(checkpoint),
        "--eval-resolution",
        str(task["eval_resolution"]),
        "--expected-logical-run-id",
        task["source_logical_run_id"],
        "--expected-config-sha256",
        task["source_config_sha256"],
        "--expected-checkpoint-sha256",
        task["checkpoint_sha256"],
        "--require-checkpoint-provenance",
        "--output-dir",
        str(output_path.parent),
        "--output-name",
        output_path.name,
        "--evaluation-id",
        task["evaluation_id"],
    ]
    for key, value in task["planned_overrides"].items():
        command.extend(["--override", f"{key}={value}"])
    completed = subprocess.run(command, cwd=PROJECT_ROOT, check=False)
    if completed.returncode:
        return completed.returncode
    _, problems = validate_resolution_evaluation_result(manifest, task, project_root=PROJECT_ROOT)
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
