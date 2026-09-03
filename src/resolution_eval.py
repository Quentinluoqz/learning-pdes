"""Immutable manifests for checkpoint-bound resolution evaluations."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any, Mapping

from src.campaign import (
    CAMPAIGN_SCHEMA_VERSION,
    MAX_ARRAY_CONCURRENCY,
    CampaignValidationError,
    ManifestDriftError,
    _file_sha256,
    _path_ref,
    assert_git_source_compatible,
    load_manifest,
    manifest_digest,
    resolve_path_ref,
    task_for_index,
    validate_task_result,
    verify_workspace_for_task,
)
from src.config import load_config
from src.data.paths import DATASET_SCHEMA_VERSION, dataset_signature


def evaluation_manifest_path(
    source_manifest: Mapping[str, Any], name: str, project_root: str | Path
) -> Path:
    """Return the scoped manifest path without mixing it into train outputs."""
    root = Path(project_root).resolve()
    source_root = resolve_path_ref(
        str(Path(source_manifest["tasks"][0]["logical_output_dir"]).parent), root
    )
    return source_root / "resolution_evaluations" / name / "evaluation_manifest.json"


def _resolution_task_config(
    source_manifest: Mapping[str, Any], task: Mapping[str, Any], root: Path
):
    config_path = resolve_path_ref(source_manifest["config"]["path"], root)
    return load_config(config_path, overrides=task["planned_overrides"])


def _eval_protocol(model_name: str) -> str:
    return "native" if model_name.startswith(("fno", "ffno", "transolver")) else "interp"


def build_resolution_evaluation_manifest(
    source_manifest_path: str | Path,
    name: str,
    *,
    project_root: str | Path,
    mode: str,
    source_resolution: int | None = None,
    eval_resolutions: list[int] | None = None,
    model_names: set[str] | None = None,
    require_checkpoint_files: bool = True,
) -> dict[str, Any]:
    """Freeze checkpoint-to-evaluation mappings for zero-shot or ladder runs.

    ``zero_shot`` expands selected source checkpoints over explicit target
    resolutions.  ``ladder`` maps every source task at resolution ``r`` to a
    clean test set at ``2r``.  Planning is refused if the source manifest's
    code commit is not the current checked-out commit: model construction must
    remain compatible with the checkpoint.  Real plans also freeze a SHA-256
    of every checkpoint, so a later replacement of ``best.pt`` cannot silently
    change what an evaluation measures.  ``require_checkpoint_files=False``
    exists solely for manifest-shape unit fixtures; the CLI always uses the
    fail-closed default.
    """
    if mode not in {"zero_shot", "ladder"}:
        raise ValueError("mode must be 'zero_shot' or 'ladder'")
    root = Path(project_root).resolve()
    source_path = Path(source_manifest_path).resolve()
    source = load_manifest(source_path)
    assert_git_source_compatible(str(source["git_commit"]), root)
    config_path = resolve_path_ref(source["config"]["path"], root)
    if _file_sha256(config_path) != source["config"]["sha256"]:
        raise ManifestDriftError(
            "Source experiment config changed after its training manifest was frozen."
        )
    if mode == "zero_shot":
        if source_resolution is None or not eval_resolutions:
            raise ValueError(
                "zero_shot requires --source-resolution and one or more eval resolutions"
            )
        if any(resolution <= source_resolution for resolution in eval_resolutions):
            raise ValueError(
                "zero-shot eval resolutions must be strictly above the training resolution"
            )
    selected_models = model_names or {"fno", "unet"}

    tasks: list[dict[str, Any]] = []
    for source_task in source["tasks"]:
        cfg = _resolution_task_config(source, source_task, root)
        train_resolution = int(cfg.data.target_resolution or cfg.data.resolution)
        if mode == "zero_shot":
            if train_resolution != source_resolution or cfg.model.name not in selected_models:
                continue
            targets = list(eval_resolutions or [])
        else:
            targets = [train_resolution * 2]
        source_output = resolve_path_ref(source_task["logical_output_dir"], root)
        checkpoint_path = source_output / "checkpoints" / "best.pt"
        if checkpoint_path.is_file():
            checkpoint_sha256: str | None = _file_sha256(checkpoint_path)
        elif require_checkpoint_files:
            raise FileNotFoundError(
                "Resolution evaluation planning requires every selected training "
                f"checkpoint to exist; missing: {checkpoint_path}"
            )
        else:
            checkpoint_sha256 = None
        for eval_resolution in targets:
            if cfg.data.pde in {"darcy_official", "burgers_official"}:
                eval_data = dataclasses.replace(
                    cfg.data,
                    subsample_factor=1,
                    target_resolution=int(eval_resolution),
                )
            else:
                eval_data = dataclasses.replace(
                    cfg.data,
                    resolution=int(eval_resolution),
                    subsample_factor=1,
                    target_resolution=0,
                )
            task_index = len(tasks)
            evaluation_id = f"{source_task['logical_run_id']}__eval{eval_resolution}"
            tasks.append(
                {
                    "index": task_index,
                    "evaluation_id": evaluation_id,
                    "source_task_index": source_task["index"],
                    "source_logical_run_id": source_task["logical_run_id"],
                    "source_config_sha256": source_task["resolved_config_sha256"],
                    "source_output_dir": source_task["logical_output_dir"],
                    "checkpoint": _path_ref(checkpoint_path, root),
                    "checkpoint_sha256": checkpoint_sha256,
                    "config_path": source["config"]["path"],
                    "planned_overrides": source_task["planned_overrides"],
                    "pde": cfg.data.pde,
                    "model_name": cfg.model.name,
                    "train_resolution": train_resolution,
                    "eval_resolution": int(eval_resolution),
                    "protocol": _eval_protocol(cfg.model.name),
                    "evaluation_data_schema_version": DATASET_SCHEMA_VERSION,
                    "evaluation_data_signature": dataset_signature(eval_data),
                    "output_path": _path_ref(
                        source_output / "evaluations" / name / f"eval_res_{eval_resolution}.json",
                        root,
                    ),
                }
            )
    if not tasks:
        raise ValueError("The requested resolution-evaluation selection produced zero tasks.")
    batches = [
        {
            "id": f"e{number:03d}",
            "indices": list(range(start, min(start + MAX_ARRAY_CONCURRENCY, len(tasks)))),
        }
        for number, start in enumerate(range(0, len(tasks), MAX_ARRAY_CONCURRENCY))
    ]
    manifest: dict[str, Any] = {
        "schema_version": CAMPAIGN_SCHEMA_VERSION,
        "kind": "resolution_evaluation",
        "evaluation_name": name,
        "mode": mode,
        # Preserve the executable source identity even if HEAD has advanced
        # only through committed platform evidence.
        "git_commit": source["git_commit"],
        "source_manifest": {
            "path": _path_ref(source_path, root),
            "sha256": source["manifest_sha256"],
            "git_commit": source["git_commit"],
        },
        "config": {"path": source["config"]["path"], "sha256": source["config"]["sha256"]},
        "slurm": {
            "partition": source["slurm"]["partition"],
            "qos": source["slurm"]["qos"],
            "max_array_concurrency": MAX_ARRAY_CONCURRENCY,
            "batch_size": MAX_ARRAY_CONCURRENCY,
        },
        "tasks": tasks,
        "batches": batches,
    }
    manifest["manifest_sha256"] = manifest_digest(manifest)
    return manifest


def load_resolution_evaluation_manifest(path: str | Path) -> dict[str, Any]:
    """Load an evaluation manifest using the shared immutable schema checks."""
    manifest = load_manifest(path)
    if manifest.get("kind") != "resolution_evaluation":
        raise CampaignValidationError(f"Not a resolution-evaluation manifest: {path}")
    return manifest


def verify_resolution_task_workspace(
    manifest: Mapping[str, Any], task: Mapping[str, Any], *, project_root: str | Path
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate source manifest, source result, checkpoint, config, and Git drift."""
    root = Path(project_root).resolve()
    assert_git_source_compatible(str(manifest["git_commit"]), root)
    source_path = resolve_path_ref(manifest["source_manifest"]["path"], root)
    source = load_manifest(source_path)
    if source["manifest_sha256"] != manifest["source_manifest"]["sha256"]:
        raise ManifestDriftError("The source training manifest changed after evaluation planning.")
    if source["git_commit"] != manifest["source_manifest"]["git_commit"]:
        raise ManifestDriftError(
            "The source training manifest Git commit changed after evaluation planning."
        )
    source_task = task_for_index(source, int(task["source_task_index"]))
    if source_task["logical_run_id"] != task["source_logical_run_id"]:
        raise ManifestDriftError(
            "Evaluation task no longer points to the expected source logical run."
        )
    if source_task["resolved_config_sha256"] != task["source_config_sha256"]:
        raise ManifestDriftError(
            "Evaluation task no longer points to the expected source config hash."
        )
    verify_workspace_for_task(source, source_task, project_root=root)
    _, problems = validate_task_result(source, source_task, project_root=root)
    if problems:
        raise CampaignValidationError(
            "Source training result is not valid:\n" + "\n".join(problems)
        )
    checkpoint = resolve_path_ref(task["checkpoint"], root)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Manifest-bound checkpoint is missing: {checkpoint}")
    expected_checkpoint_sha256 = task.get("checkpoint_sha256")
    if not isinstance(expected_checkpoint_sha256, str) or not expected_checkpoint_sha256:
        raise ManifestDriftError(
            "Resolution-evaluation manifest does not freeze a checkpoint SHA-256. "
            "Re-plan it after the source training checkpoints are complete."
        )
    actual_checkpoint_sha256 = _file_sha256(checkpoint)
    if actual_checkpoint_sha256 != expected_checkpoint_sha256:
        raise ManifestDriftError(
            "Manifest-bound checkpoint content changed after evaluation planning: "
            f"expected {expected_checkpoint_sha256}, got {actual_checkpoint_sha256}."
        )
    return source, source_task


def validate_resolution_evaluation_result(
    manifest: Mapping[str, Any], task: Mapping[str, Any], *, project_root: str | Path
) -> tuple[dict[str, Any] | None, list[str]]:
    """Validate the output identity and evaluation protocol for one task."""
    path = resolve_path_ref(task["output_path"], project_root)
    if not path.is_file():
        return None, [f"missing evaluation result: {path}"]
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return None, [f"invalid evaluation JSON {path}: {exc}"]
    problems: list[str] = []
    for key in ("pde", "model_name", "protocol"):
        if result.get(key) != task[key]:
            problems.append(f"{path}: {key}={result.get(key)!r}, expected {task[key]!r}")
    if result.get("evaluation_id") != task["evaluation_id"]:
        problems.append(f"{path}: evaluation ID does not match manifest")
    if result.get("train_resolution") != task["train_resolution"]:
        problems.append(f"{path}: training resolution does not match source checkpoint")
    if result.get("eval_resolution") != task["eval_resolution"]:
        problems.append(f"{path}: evaluation resolution does not match manifest")
    if result.get("evaluation_data_schema_version") != task["evaluation_data_schema_version"]:
        problems.append(f"{path}: evaluation data schema does not match manifest")
    if result.get("evaluation_data_signature") != task["evaluation_data_signature"]:
        problems.append(f"{path}: evaluation data signature does not match manifest")
    provenance = result.get("checkpoint_provenance")
    if not isinstance(provenance, dict) or not provenance.get("verified"):
        problems.append(f"{path}: checkpoint provenance was not verified")
    else:
        if provenance.get("source_logical_run_id") != task["source_logical_run_id"]:
            problems.append(f"{path}: checkpoint source run ID does not match manifest")
        if provenance.get("source_planned_config_sha256") != task["source_config_sha256"]:
            problems.append(f"{path}: checkpoint source config hash does not match manifest")
        if provenance.get("checkpoint_sha256") != task.get("checkpoint_sha256"):
            problems.append(f"{path}: checkpoint SHA-256 does not match manifest")
    return result, problems


def validate_resolution_evaluation_results(
    manifest: Mapping[str, Any], *, project_root: str | Path
) -> tuple[list[dict[str, Any]], list[str]]:
    """Validate every planned evaluation output; never glob unrelated files."""
    results: list[dict[str, Any]] = []
    problems: list[str] = []
    for task in manifest["tasks"]:
        result, task_problems = validate_resolution_evaluation_result(
            manifest, task, project_root=project_root
        )
        if result is not None:
            results.append(result)
        problems.extend(task_problems)
    return results, problems
