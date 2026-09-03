"""Immutable, manifest-driven orchestration primitives for Slurm campaigns.

The generic sweep runner is intentionally convenient for local experiments.
Shared-cluster campaigns need stricter guarantees: a planned point must retain one
logical identity across retries, a later batch must not start until the prior
batch has been accounted for, and aggregation must never silently accept a
partial grid.  This module keeps that policy independent from Slurm command
syntax so it can be unit-tested without a cluster.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping

from src.config import load_config
from src.data.paths import DATASET_SCHEMA_VERSION, dataset_signature
from src.experiment import expand_experiment_sweep, resolved_config_sha256, run_dir, run_id

CAMPAIGN_SCHEMA_VERSION = 1
PLATFORM_ACCOUNT = "default"
PLATFORM_PARTITION = "gpu"
PLATFORM_QOS = "normal"
MAX_ARRAY_CONCURRENCY = 30
MAX_USER_QUEUE_TASKS = 30
_COMMITTED_EVIDENCE_PATHS = {
    "artifacts/run_events.md",
    "artifacts/compute_budget.md",
}
_COMMITTED_EVIDENCE_PREFIXES = ("artifacts/progress/", "results/")


class CampaignError(RuntimeError):
    """Base error for an invalid campaign operation."""


class ManifestDriftError(CampaignError):
    """The current workspace no longer agrees with the frozen manifest."""


class CampaignValidationError(CampaignError):
    """A result, state file, or campaign artifact failed validation."""


class BatchGateError(CampaignError):
    """A batch cannot advance because its required predecessor is unfinished."""


def assert_slurm_queue_capacity(
    additional_tasks: int,
    *,
    user: str | None = None,
    project_root: str | Path | None = None,
    limit: int = MAX_USER_QUEUE_TASKS,
) -> int:
    """Fail closed if a submission would put more than ``limit`` tasks in queue.

    ``squeue --array`` expands array elements so a pending 30-point array is
    counted as 30 rather than one compressed display row.  All of the user's
    jobs count, not only learning-pdes jobs, which prevents separate campaign
    manifests from collectively flooding the queue.
    """
    if additional_tasks < 1:
        raise ValueError("additional_tasks must be positive")
    username = user or os.environ.get("USER")
    if not username:
        raise CampaignError("USER is not set; cannot enforce the Slurm queue limit.")
    command = [
        "squeue",
        "--array",
        "--noheader",
        "--user",
        username,
        "--format=%i",
    ]
    completed = subprocess.run(
        command,
        cwd=Path(project_root).resolve() if project_root is not None else None,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode:
        raise CampaignError(
            f"{' '.join(command)} failed while enforcing queue capacity:\n"
            + completed.stderr.strip()
        )
    active = sum(1 for line in completed.stdout.splitlines() if line.strip())
    if active + additional_tasks > limit:
        raise BatchGateError(
            f"Submission would exceed the global queue limit: "
            f"{active} active + {additional_tasks} new > {limit}."
        )
    return active


def utc_now() -> str:
    """Return a stable, timezone-aware timestamp for audit records."""
    return datetime.now(timezone.utc).isoformat()


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")


def _sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


WRITE_RETRY_ATTEMPTS = 8
WRITE_RETRY_BASE_SECONDS = 2.0
WRITE_RETRY_MAX_SLEEP = 30.0


def _atomic_write_json(
    path: Path,
    value: Mapping[str, Any],
    *,
    attempts: int = WRITE_RETRY_ATTEMPTS,
    base_sleep: float = WRITE_RETRY_BASE_SECONDS,
) -> None:
    """Atomically publish JSON so interrupted jobs never leave a half-state.

    Shared filesystems can disappear for tens of seconds at a time, which
    previously killed long-lived controllers mid-campaign: a single ``mkdir``
    during an outage raised ``FileNotFoundError``/``PermissionError`` and took
    the whole process down.  Short GPU jobs mostly slipped between outages, so
    the failure mode only bit processes that live for tens of minutes.

    Transient OS errors are therefore retried with exponential backoff (~2
    minutes total by default).  A genuinely permanent failure still raises, so
    real misconfiguration is not silently swallowed.
    """
    last_error: OSError | None = None
    for attempt in range(attempts):
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
            ) as handle:
                json.dump(value, handle, indent=2, sort_keys=True)
                handle.write("\n")
                tmp_path = Path(handle.name)
            try:
                os.replace(tmp_path, path)
            finally:
                tmp_path.unlink(missing_ok=True)
            return
        except OSError as exc:
            last_error = exc
            if attempt == attempts - 1:
                break
            time.sleep(min(base_sleep * (2**attempt), WRITE_RETRY_MAX_SLEEP))
    raise OSError(
        f"Could not atomically write {path} after {attempts} attempts; last error: {last_error}"
    ) from last_error


def _git(project_root: Path, *args: str) -> str:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=project_root,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise CampaignError(f"Could not query Git in {project_root}: {exc}") from exc
    return result.stdout.strip()


def git_commit(project_root: str | Path) -> str:
    """Return the exact commit that workers must execute."""
    return _git(Path(project_root).resolve(), "rev-parse", "HEAD")


def _is_committed_evidence_path(path: str) -> bool:
    return path in _COMMITTED_EVIDENCE_PATHS or path.startswith(_COMMITTED_EVIDENCE_PREFIXES)


def assert_git_source_compatible(planned_commit: str, project_root: str | Path) -> str:
    """Accept an exact source commit or an evidence-only descendant commit.

    End-of-day operational evidence must be committed while a multi-day
    campaign is still running.  Advancing HEAD for those non-executable files
    is safe, but any source/config change between the manifest commit and HEAD
    remains a hard provenance failure.
    """
    root = Path(project_root).resolve()
    current = git_commit(root)
    if current == planned_commit:
        return current
    ancestry = subprocess.run(
        ["git", "merge-base", "--is-ancestor", planned_commit, current],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    if ancestry.returncode != 0:
        raise ManifestDriftError(
            f"Current Git commit {current} is not a descendant of manifest commit {planned_commit}."
        )
    changed = _git(root, "diff", "--name-only", f"{planned_commit}..{current}").splitlines()
    disallowed = [path for path in changed if path and not _is_committed_evidence_path(path)]
    if disallowed:
        raise ManifestDriftError(
            "Executable/config files changed after campaign planning:\n" + "\n".join(disallowed)
        )
    return current


def assert_clean_tracked_worktree(
    project_root: str | Path,
    *,
    allowed_dirty_paths: set[str] | None = None,
) -> None:
    """Reject plans made from uncommitted or untracked source changes.

    Generated data, Slurm logs, and results are normally ignored and are not a
    provenance concern.  Other tracked *or untracked* files are different:
    Python can import an untracked module/sitecustomize file, so their content
    cannot be reconstructed from the manifest's Git commit.
    """
    root = Path(project_root).resolve()
    status = _git(root, "status", "--porcelain", "--untracked-files=all")
    allowed = allowed_dirty_paths or set()
    disallowed: list[str] = []
    for line in status.splitlines():
        # Porcelain v1 starts with two status columns and a space. Renames are
        # intentionally rejected even if one endpoint is allowed: source
        # provenance should never depend on ambiguous rename parsing.
        # ``_git`` strips its whole stdout, so an unstaged first record such as
        # ``" M artifacts/run_events.md"`` arrives as
        # ``"M artifacts/run_events.md"``.  Accept that one-column-short form
        # without weakening the ordinary staged/untracked parsing below.
        if len(line) >= 3 and line[2] == " ":
            path = line[3:]
        elif len(line) >= 2 and line[1] == " ":
            path = line[2:]
        else:
            path = line
        if " -> " in path or path not in allowed:
            disallowed.append(line)
    if disallowed:
        raise CampaignError(
            "Refusing to freeze a campaign from tracked uncommitted changes. "
            "Commit/stash them first so the manifest Git commit is reproducible:\n"
            + "\n".join(disallowed)
        )


def _path_ref(path: Path, project_root: Path) -> str:
    """Store paths relative to the workspace where possible."""
    try:
        return str(path.resolve().relative_to(project_root.resolve()))
    except ValueError:
        return str(path.resolve())


def resolve_path_ref(reference: str, project_root: str | Path) -> Path:
    """Resolve a manifest path reference against a workspace root."""
    path = Path(reference)
    return path if path.is_absolute() else Path(project_root).resolve() / path


def manifest_digest(manifest: Mapping[str, Any]) -> str:
    """Compute the immutable digest, excluding generated timestamp/digest fields."""
    payload = {
        key: value
        for key, value in manifest.items()
        if key not in {"created_at", "manifest_sha256"}
    }
    return _sha256(payload)


def _result_root(config_path: Path, experiment_name: str) -> Path:
    cfg = load_config(config_path, overrides={"name": experiment_name})
    return run_dir(cfg).parent


def campaign_paths(
    config_path: str | Path,
    experiment_name: str,
    *,
    project_root: str | Path,
) -> dict[str, Path]:
    """Return canonical manifest/state locations for a campaign."""
    root = Path(project_root).resolve()
    result_root = _result_root(Path(config_path).resolve(), experiment_name)
    if not result_root.is_absolute():
        result_root = root / result_root
    return {
        "result_root": result_root,
        "manifest": result_root / "campaign_manifest.json",
        "state": result_root / "campaign_state.json",
        "lock": result_root / ".campaign_state.lock",
    }


def _normalise_overrides(overrides: Mapping[str, Any] | None) -> dict[str, str]:
    normalised = {str(key): str(value) for key, value in (overrides or {}).items()}
    if "name" in normalised:
        raise CampaignError("Use --name rather than an override named 'name'.")
    return normalised


def build_manifest(
    config_path: str | Path,
    experiment_name: str,
    *,
    project_root: str | Path,
    extra_overrides: Mapping[str, Any] | None = None,
    batch_size: int = MAX_ARRAY_CONCURRENCY,
    git_revision: str | None = None,
    slurm_account: str = PLATFORM_ACCOUNT,
    slurm_partition: str = PLATFORM_PARTITION,
    slurm_qos: str = PLATFORM_QOS,
) -> dict[str, Any]:
    """Expand a sweep into an immutable plan without writing it to disk."""
    if not 1 <= batch_size <= MAX_ARRAY_CONCURRENCY:
        raise ValueError(f"batch_size must be in 1..{MAX_ARRAY_CONCURRENCY}, got {batch_size}")
    slurm_values = {
        "account": str(slurm_account).strip(),
        "partition": str(slurm_partition).strip(),
        "qos": str(slurm_qos).strip(),
    }
    if not all(slurm_values.values()):
        raise ValueError("Slurm account, partition, and QOS must all be non-empty")
    root = Path(project_root).resolve()
    config = Path(config_path).resolve()
    if not config.is_file():
        raise FileNotFoundError(f"Campaign config not found: {config}")
    extras = _normalise_overrides(extra_overrides)
    base_cfg = load_config(config)
    expanded, sweep_axes = expand_experiment_sweep(base_cfg, extras)
    revision = git_revision or git_commit(root)

    tasks: list[dict[str, Any]] = []
    task_by_run: dict[str, dict[str, Any]] = {}
    for block_name, point in expanded:
        planned_overrides = {**point, **extras, "name": experiment_name}
        cfg = load_config(config, overrides=planned_overrides)
        output_dir = run_dir(cfg)
        if not output_dir.is_absolute():
            output_dir = root / output_dir
        logical_run_id = run_id(cfg)
        if logical_run_id in task_by_run:
            task_by_run[logical_run_id].setdefault("sweep_blocks", []).append(block_name)
            continue
        task = {
            "index": len(tasks),
            "logical_run_id": logical_run_id,
            "logical_output_dir": _path_ref(output_dir, root),
            "planned_overrides": dict(sorted(planned_overrides.items())),
            "resolved_config_sha256": resolved_config_sha256(cfg),
            "data_signature": dataset_signature(cfg.data),
            "data_schema_version": DATASET_SCHEMA_VERSION,
            "pde": cfg.data.pde,
            "model_name": cfg.model.name,
            "sweep_blocks": [block_name],
        }
        tasks.append(task)
        task_by_run[logical_run_id] = task

    batches = [
        {
            "id": f"b{batch_number:03d}",
            "indices": list(range(start, min(start + batch_size, len(tasks)))),
        }
        for batch_number, start in enumerate(range(0, len(tasks), batch_size))
    ]
    manifest: dict[str, Any] = {
        "schema_version": CAMPAIGN_SCHEMA_VERSION,
        "experiment_name": experiment_name,
        "git_commit": revision,
        "config": {
            "path": _path_ref(config, root),
            "sha256": _file_sha256(config),
            "extra_overrides": dict(sorted(extras.items())),
            "sweep_axes": sweep_axes,
            "sweep_blocks": [str(block.get("name", "")) for block in base_cfg.sweep_blocks],
        },
        "slurm": {
            **slurm_values,
            "max_array_concurrency": MAX_ARRAY_CONCURRENCY,
            "batch_size": batch_size,
        },
        "tasks": tasks,
        "batches": batches,
    }
    manifest["manifest_sha256"] = manifest_digest(manifest)
    return manifest


def _validate_manifest_shape(manifest: Mapping[str, Any]) -> None:
    if manifest.get("schema_version") != CAMPAIGN_SCHEMA_VERSION:
        raise CampaignValidationError(
            f"Unsupported campaign schema: {manifest.get('schema_version')!r}"
        )
    expected = manifest.get("manifest_sha256")
    if not isinstance(expected, str) or expected != manifest_digest(manifest):
        raise CampaignValidationError("Campaign manifest digest does not match its contents.")
    tasks = manifest.get("tasks")
    batches = manifest.get("batches")
    if not isinstance(tasks, list) or not isinstance(batches, list) or not tasks:
        raise CampaignValidationError("Campaign manifest must contain non-empty tasks and batches.")
    indices = [task.get("index") for task in tasks if isinstance(task, Mapping)]
    if indices != list(range(len(tasks))):
        raise CampaignValidationError("Campaign task indices must be contiguous from zero.")
    flattened = [index for batch in batches for index in batch.get("indices", [])]
    if flattened != list(range(len(tasks))):
        raise CampaignValidationError(
            "Campaign batches must cover every task exactly once in order."
        )
    if any(len(batch.get("indices", [])) > MAX_ARRAY_CONCURRENCY for batch in batches):
        raise CampaignValidationError(
            "Campaign contains a batch above the array concurrency limit."
        )


def write_or_validate_manifest(
    manifest: Mapping[str, Any],
    path: str | Path,
) -> tuple[dict[str, Any], bool]:
    """Create a manifest once, or reject any attempt to mutate its plan.

    Returns ``(manifest, created)``.  Existing manifests are never rewritten,
    including their creation timestamp.
    """
    _validate_manifest_shape(manifest)
    destination = Path(path)
    if destination.exists():
        existing = load_manifest(destination)
        if existing["manifest_sha256"] != manifest["manifest_sha256"]:
            raise ManifestDriftError(
                "A different immutable plan already exists at "
                f"{destination}. Use a new experiment name rather than mutating it."
            )
        return existing, False
    persisted = dict(manifest)
    persisted["created_at"] = utc_now()
    _atomic_write_json(destination, persisted)
    return persisted, True


def load_manifest(path: str | Path) -> dict[str, Any]:
    """Load and verify a frozen campaign manifest."""
    source = Path(path)
    try:
        with open(source, encoding="utf-8") as handle:
            manifest = json.load(handle)
    except FileNotFoundError:
        raise
    except json.JSONDecodeError as exc:
        raise CampaignValidationError(f"Invalid JSON manifest {source}: {exc}") from exc
    if not isinstance(manifest, dict):
        raise CampaignValidationError(f"Campaign manifest {source} is not a JSON object.")
    _validate_manifest_shape(manifest)
    return manifest


def task_for_index(manifest: Mapping[str, Any], index: int) -> dict[str, Any]:
    """Return one task or raise a clear bounds error."""
    tasks = manifest["tasks"]
    if index < 0 or index >= len(tasks):
        raise IndexError(f"Task index {index} is outside 0..{len(tasks) - 1}")
    return dict(tasks[index])


def batch_for_id(manifest: Mapping[str, Any], batch_id: str) -> dict[str, Any]:
    for batch in manifest["batches"]:
        if batch["id"] == batch_id:
            return dict(batch)
    raise KeyError(f"Unknown campaign batch {batch_id!r}")


def initial_state(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Return the mutable state skeleton bound to a particular manifest."""
    return {
        "schema_version": CAMPAIGN_SCHEMA_VERSION,
        "manifest_sha256": manifest["manifest_sha256"],
        "created_at": utc_now(),
        "updated_at": utc_now(),
        "submissions": [],
        "attempts": {},
        "failure_records": {},
        "batches": {batch["id"]: {"accounted_at": None} for batch in manifest["batches"]},
    }


def _validate_state(state: Mapping[str, Any], manifest: Mapping[str, Any]) -> None:
    if state.get("schema_version") != CAMPAIGN_SCHEMA_VERSION:
        raise CampaignValidationError("Campaign state schema does not match this tool version.")
    if state.get("manifest_sha256") != manifest.get("manifest_sha256"):
        raise CampaignValidationError("Campaign state is bound to a different manifest.")
    if not isinstance(state.get("submissions"), list):
        raise CampaignValidationError("Campaign state submissions must be a list.")
    if not isinstance(state.get("batches"), dict):
        raise CampaignValidationError("Campaign state batches must be an object.")


class CampaignStateStore:
    """Locked, atomic mutable state associated with one immutable manifest."""

    def __init__(self, state_path: str | Path, manifest: Mapping[str, Any]) -> None:
        self.state_path = Path(state_path)
        self.lock_path = self.state_path.with_name(".campaign_state.lock")
        self.manifest = dict(manifest)
        _validate_manifest_shape(self.manifest)

    def _read_or_create(self) -> dict[str, Any]:
        if not self.state_path.exists():
            return initial_state(self.manifest)
        try:
            with open(self.state_path, encoding="utf-8") as handle:
                state = json.load(handle)
        except json.JSONDecodeError as exc:
            raise CampaignValidationError(
                f"Invalid campaign state {self.state_path}: {exc}"
            ) from exc
        if not isinstance(state, dict):
            raise CampaignValidationError("Campaign state must be a JSON object.")
        _validate_state(state, self.manifest)
        return state

    @contextlib.contextmanager
    def locked(self) -> Iterator[dict[str, Any]]:
        """Yield editable state under an advisory lock and atomically save it."""
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.lock_path, "a+", encoding="utf-8") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                state = self._read_or_create()
                yield state
                state["updated_at"] = utc_now()
                _validate_state(state, self.manifest)
                _atomic_write_json(self.state_path, state)
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

    def read(self) -> dict[str, Any]:
        """Read a consistent snapshot without mutating its timestamp."""
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.lock_path, "a+", encoding="utf-8") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_SH)
            try:
                return self._read_or_create()
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

    def update(self, mutate: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
        """Apply a small atomic mutation and return a copy of the new state."""
        with self.locked() as state:
            mutate(state)
            return json.loads(json.dumps(state))


def verify_workspace_for_task(
    manifest: Mapping[str, Any],
    task: Mapping[str, Any],
    *,
    project_root: str | Path,
) -> Any:
    """Reject code/config drift before a worker consumes a GPU allocation."""
    root = Path(project_root).resolve()
    assert_clean_tracked_worktree(
        root,
        # Evidence and budget updates are deliberately produced during a live
        # campaign. They do not change executable/config provenance; every
        # source/config path remains fail-closed.
        allowed_dirty_paths={"artifacts/run_events.md", "artifacts/compute_budget.md"},
    )
    assert_git_source_compatible(str(manifest["git_commit"]), root)
    config_path = resolve_path_ref(manifest["config"]["path"], root)
    if _file_sha256(config_path) != manifest["config"]["sha256"]:
        raise ManifestDriftError("Campaign config file changed after planning.")
    cfg = load_config(config_path, overrides=task["planned_overrides"])
    if resolved_config_sha256(cfg) != task["resolved_config_sha256"]:
        raise ManifestDriftError("Resolved task config changed after planning.")
    if run_id(cfg) != task["logical_run_id"]:
        raise ManifestDriftError("Task logical run ID no longer matches the frozen config.")
    output_dir = run_dir(cfg)
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    expected_dir = resolve_path_ref(task["logical_output_dir"], root)
    if output_dir.resolve() != expected_dir.resolve():
        raise ManifestDriftError("Task output directory no longer matches the frozen manifest.")
    if dataset_signature(cfg.data) != task["data_signature"]:
        raise ManifestDriftError("Task data signature no longer matches the frozen manifest.")
    return cfg


def validate_task_result(
    manifest: Mapping[str, Any],
    task: Mapping[str, Any],
    *,
    project_root: str | Path,
) -> tuple[dict[str, Any] | None, list[str]]:
    """Validate one logical output and return ``(result, problems)``."""
    root = Path(project_root).resolve()
    path = resolve_path_ref(task["logical_output_dir"], root) / "results.json"
    if not path.is_file():
        return None, [f"missing results.json: {path}"]
    try:
        with open(path, encoding="utf-8") as handle:
            result = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        return None, [f"invalid results JSON {path}: {exc}"]
    if not isinstance(result, dict):
        return None, [f"results JSON is not an object: {path}"]
    problems: list[str] = []
    expected = {
        "run_id": task["logical_run_id"],
        "logical_run_id": task["logical_run_id"],
        "planned_config_sha256": task["resolved_config_sha256"],
        "pde": task["pde"],
        "model_name": task["model_name"],
    }
    for key, value in expected.items():
        if result.get(key) != value:
            problems.append(f"{path}: {key}={result.get(key)!r}, expected {value!r}")
    if result.get("data_schema_version") != task["data_schema_version"]:
        problems.append(
            f"{path}: data_schema_version={result.get('data_schema_version')!r}, "
            f"expected {task['data_schema_version']!r}"
        )
    if result.get("data_signature") != task["data_signature"]:
        problems.append(f"{path}: data_signature does not match the manifest")
    run_meta = result.get("run_meta")
    source_commit = run_meta.get("source_git_commit") if isinstance(run_meta, dict) else None
    source_commit = source_commit or (
        run_meta.get("git_commit") if isinstance(run_meta, dict) else None
    )
    if source_commit is None:
        problems.append(f"{path}: missing run_meta.source_git_commit")
    elif not str(manifest["git_commit"]).startswith(str(source_commit)):
        problems.append(
            f"{path}: run_meta.source_git_commit={source_commit!r} does not match manifest"
        )
    return result, problems


def validate_campaign_results(
    manifest: Mapping[str, Any],
    *,
    project_root: str | Path,
    allow_missing: bool = False,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Validate exact manifest outputs and reject unplanned result directories."""
    root = Path(project_root).resolve()
    result_root = resolve_path_ref(
        str(Path(manifest["tasks"][0]["logical_output_dir"]).parent), root
    )
    expected_dirs = {
        resolve_path_ref(task["logical_output_dir"], root).resolve() for task in manifest["tasks"]
    }
    results: list[dict[str, Any]] = []
    problems: list[str] = []
    for task in manifest["tasks"]:
        result, task_problems = validate_task_result(manifest, task, project_root=root)
        if result is not None:
            results.append(result)
        if task_problems and (not allow_missing or result is not None):
            problems.extend(task_problems)

    if result_root.exists():
        for candidate in result_root.glob("*/results.json"):
            if candidate.parent.resolve() not in expected_dirs:
                problems.append(f"unplanned result output: {candidate}")
    return results, problems


def validate_compute_ledger(
    path: str | Path,
    *,
    manifest_sha256: str,
    required_run_ids: set[str],
    expected_kind: str | None = None,
) -> dict[str, Any]:
    """Validate that a manifest-bound ledger is usable for a batch gate.

    Coverage by run ID alone is not sufficient: an older ledger can contain
    the same logical IDs, and a CPU fallback can still have wall time while
    contributing no valid GPU accounting.  Platform campaign accounting
    therefore requires the exact manifest digest, unique rows, positive GPU
    hours, and at least one utilization sample for every required run.
    """
    ledger_path = Path(path)
    try:
        payload = json.loads(ledger_path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        raise CampaignValidationError(
            f"Required compute ledger is unreadable: {ledger_path}: {exc}"
        ) from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("runs"), list):
        raise CampaignValidationError(f"Compute ledger has no runs list: {ledger_path}")
    if payload.get("manifest_sha256") != manifest_sha256:
        raise CampaignValidationError(
            f"Compute ledger {ledger_path} is bound to a different manifest."
        )
    if expected_kind is not None and payload.get("kind") != expected_kind:
        raise CampaignValidationError(
            f"Compute ledger {ledger_path} has kind={payload.get('kind')!r}, "
            f"expected {expected_kind!r}."
        )

    rows_by_id: dict[str, dict[str, Any]] = {}
    duplicates: set[str] = set()
    for row in payload["runs"]:
        if not isinstance(row, dict) or not row.get("run_id"):
            continue
        run_id = str(row["run_id"])
        if run_id in rows_by_id:
            duplicates.add(run_id)
        rows_by_id[run_id] = row
    if duplicates:
        raise CampaignValidationError(
            f"Compute ledger {ledger_path} contains duplicate run IDs: "
            + ", ".join(sorted(duplicates))
        )

    missing = required_run_ids - rows_by_id.keys()
    if missing:
        raise CampaignValidationError(
            f"Compute ledger {ledger_path} is missing required runs: " + ", ".join(sorted(missing))
        )
    invalid_gpu: list[str] = []
    missing_stats: list[str] = []
    for run_id in sorted(required_run_ids):
        row = rows_by_id[run_id]
        try:
            n_gpus = float(row.get("n_gpus"))
            gpu_hours = float(row.get("gpu_hours"))
        except (TypeError, ValueError):
            n_gpus = gpu_hours = 0.0
        if row.get("gpu_accounting_status") != "verified_gpu" or n_gpus <= 0 or gpu_hours <= 0:
            invalid_gpu.append(run_id)
        try:
            samples = int(row.get("gpu_stats_samples"))
        except (TypeError, ValueError):
            samples = 0
        if samples <= 0 or row.get("avg_gpu_utilization") is None:
            missing_stats.append(run_id)
    if invalid_gpu:
        raise CampaignValidationError(
            "Compute ledger lacks verified positive GPU accounting for: " + ", ".join(invalid_gpu)
        )
    if missing_stats:
        raise CampaignValidationError(
            "Compute ledger lacks GPU utilization samples for: " + ", ".join(missing_stats)
        )
    return payload


def active_submissions(state: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return submissions not explicitly marked terminal by a status refresh."""
    terminal = {
        "COMPLETED",
        "FAILED",
        "CANCELLED",
        "TIMEOUT",
        "OUT_OF_MEMORY",
        "NODE_FAIL",
        "PREEMPTED",
        "BOOT_FAIL",
        "DEADLINE",
        "REVOKED",
        "SPECIAL_EXIT",
        "STOPPED",
    }
    return [
        dict(submission)
        for submission in state.get("submissions", [])
        if submission.get("state", "SUBMITTED") not in terminal
    ]


def assert_batch_may_submit(
    manifest: Mapping[str, Any], state: Mapping[str, Any], batch_id: str
) -> dict[str, Any]:
    """Enforce the terminal/evidence/accounting gate before a new batch."""
    batch = batch_for_id(manifest, batch_id)
    if active_submissions(state):
        raise BatchGateError(
            "A previous submission is still active; refresh status before submitting."
        )
    batch_ids = [entry["id"] for entry in manifest["batches"]]
    position = batch_ids.index(batch_id)
    for previous in batch_ids[:position]:
        if not state["batches"].get(previous, {}).get("accounted_at"):
            raise BatchGateError(
                f"Batch {previous} is not accounted. Aggregate/harvest it and mark it accounted "
                "before starting the next batch."
            )
    if state["batches"].get(batch_id, {}).get("accounted_at"):
        raise BatchGateError(f"Batch {batch_id} is already accounted and must not be re-submitted.")
    return batch


def assert_all_batches_accounted(manifest: Mapping[str, Any], state: Mapping[str, Any]) -> None:
    """Require explicit CPU accounting before publishing final campaign artifacts.

    A valid ``results.json`` alone does not prove that the operator harvested
    usage, preserved failure evidence, or completed the sequential batch gate.
    The strict finalizer therefore uses this separate state check instead of
    treating a complete result grid as sufficient evidence.
    """
    missing = [
        batch["id"]
        for batch in manifest["batches"]
        if not state.get("batches", {}).get(batch["id"], {}).get("accounted_at")
    ]
    if missing:
        raise BatchGateError(
            "Finalization requires every batch to be accounted first; missing: "
            + ", ".join(missing)
        )
