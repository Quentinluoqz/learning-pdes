"""Deterministic rung-based successive-halving hyperparameter search.

This is intentionally a small in-repository implementation rather than an
Optuna/Ray wrapper.  Every rung is a normal scheduler batch, every promotion
gets a new canonical run directory, and the previous rung's ``last.pt`` is
passed through ``--init-from``.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import yaml

from src.config import load_config
from src.experiment import run_dir, run_id

from .ledger import TERMINAL_STATES, Ledger, RunState
from .scheduler import INIT_FROM_OVERRIDE, Scheduler
from .slurm import SlurmAdapter


@dataclass(frozen=True)
class SearchSpec:
    """Validated ASHA search configuration."""

    path: Path
    project_root: Path
    study: str
    base_config: Path
    fixed: dict[str, Any]
    space: dict[str, dict[str, Any]]
    epochs: tuple[int, ...]
    eta: int
    n_initial: int
    metric_name: str
    metric_mode: str
    budget_gpu_hours: float
    seed: int


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    return {str(key): item for key, item in value.items()}


def load_search_spec(
    path: str | Path,
    *,
    project_root: str | Path | None = None,
) -> SearchSpec:
    """Load and validate one ASHA YAML file."""
    search_path = Path(path).expanduser().resolve()
    raw = yaml.safe_load(search_path.read_text(encoding="utf-8")) or {}
    raw = _mapping(raw, "search config")
    root = Path(project_root or Path.cwd()).expanduser().resolve()

    study = str(raw.get("study", "")).strip()
    if not study:
        raise ValueError("study must be a non-empty string")
    raw_base = Path(str(raw.get("base_config", ""))).expanduser()
    if not str(raw_base):
        raise ValueError("base_config is required")
    base_config = raw_base if raw_base.is_absolute() else root / raw_base
    if not base_config.is_file():
        raise FileNotFoundError(f"ASHA base_config does not exist: {base_config}")
    base_config = base_config.resolve()

    fixed = _mapping(raw.get("fixed", {}), "fixed")
    space = _mapping(raw.get("space", {}), "space")
    if not space:
        raise ValueError("space must define at least one hyperparameter")
    validated_space: dict[str, dict[str, Any]] = {}
    for name, untyped_rule in space.items():
        rule = _mapping(untyped_rule, f"space.{name}")
        kind = str(rule.get("type", "")).lower()
        if kind == "choice":
            values = rule.get("values")
            if not isinstance(values, list) or not values:
                raise ValueError(f"space.{name}.values must be a non-empty list")
            validated_space[name] = {"type": kind, "values": list(values)}
        elif kind == "loguniform":
            low = float(rule.get("low"))
            high = float(rule.get("high"))
            if not 0 < low < high:
                raise ValueError(f"space.{name} requires 0 < low < high")
            validated_space[name] = {"type": kind, "low": low, "high": high}
        else:
            raise ValueError(f"space.{name}.type must be 'choice' or 'loguniform', got {kind!r}")

    rungs = _mapping(raw.get("rungs", {}), "rungs")
    raw_epochs = rungs.get("epochs")
    if not isinstance(raw_epochs, list) or not raw_epochs:
        raise ValueError("rungs.epochs must be a non-empty list")
    epochs = tuple(int(value) for value in raw_epochs)
    if epochs[0] <= 0 or any(left >= right for left, right in zip(epochs, epochs[1:])):
        raise ValueError("rungs.epochs must be positive and strictly increasing")
    eta = int(rungs.get("eta", 0))
    if eta < 2:
        raise ValueError("rungs.eta must be at least 2")
    n_initial = int(raw.get("n_initial", 0))
    if n_initial < 1:
        raise ValueError("n_initial must be positive")

    metric = _mapping(raw.get("metric", {}), "metric")
    metric_name = str(metric.get("name", "")).strip()
    metric_mode = str(metric.get("mode", "")).lower()
    if not metric_name:
        raise ValueError("metric.name must be non-empty")
    if metric_mode not in {"min", "max"}:
        raise ValueError("metric.mode must be 'min' or 'max'")
    budget = float(raw.get("budget_gpu_hours", math.inf))
    if budget <= 0:
        raise ValueError("budget_gpu_hours must be positive")

    seed = int(raw.get("seed", fixed.get("seed", 0)))
    return SearchSpec(
        path=search_path,
        project_root=root,
        study=study,
        base_config=base_config,
        fixed=fixed,
        space=validated_space,
        epochs=epochs,
        eta=eta,
        n_initial=n_initial,
        metric_name=metric_name,
        metric_mode=metric_mode,
        budget_gpu_hours=budget,
        seed=seed,
    )


def _python_scalar(value: Any) -> Any:
    return value.item() if isinstance(value, np.generic) else value


def _draw_sample(
    rng: np.random.Generator,
    space: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    sample: dict[str, Any] = {}
    for name, rule in space.items():
        if rule["type"] == "choice":
            sample[name] = _python_scalar(rng.choice(rule["values"]))
        else:
            low = math.log(float(rule["low"]))
            high = math.log(float(rule["high"]))
            sample[name] = float(math.exp(rng.uniform(low, high)))
    return sample


def sample_space(
    space: Mapping[str, Mapping[str, Any]],
    n_initial: int,
    *,
    seed: int,
) -> list[dict[str, Any]]:
    """Draw a deterministic list of distinct choice/loguniform samples."""
    rng = np.random.default_rng(seed)
    samples: list[dict[str, Any]] = []
    seen: set[str] = set()
    attempts = 0
    max_attempts = max(10_000, n_initial * 100)
    while len(samples) < n_initial and attempts < max_attempts:
        attempts += 1
        sample = _draw_sample(rng, space)
        fingerprint = json.dumps(sample, sort_keys=True, separators=(",", ":"))
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        samples.append(sample)
    if len(samples) != n_initial:
        raise ValueError(
            f"Could not draw {n_initial} distinct configurations from the search space"
        )
    return samples


def _override_text(value: Any) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, float):
        return format(value, ".17g")
    return str(value)


def _metric_from_result(result: Mapping[str, Any], name: str) -> float | None:
    value = result.get(name)
    if value is None and isinstance(result.get("metrics"), Mapping):
        value = result["metrics"].get(name)
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _result_cost(result: Mapping[str, Any]) -> tuple[float | None, float | None]:
    meta = result.get("run_meta") if isinstance(result.get("run_meta"), Mapping) else {}
    raw_wall = meta.get(
        "wall_seconds",
        result.get("wall_seconds", result.get("total_time_sec")),
    )
    try:
        wall_seconds = float(raw_wall)
    except (TypeError, ValueError):
        return None, None
    try:
        gpu_count = max(1, int(meta.get("world_size", 1)))
    except (TypeError, ValueError):
        gpu_count = 1
    return wall_seconds, wall_seconds * gpu_count / 3600.0


def _ledger_cost(row: Mapping[str, Any] | None) -> tuple[float | None, float | None]:
    """Fall back to ledger timestamps when a terminal run has no results payload."""
    if row is None or not row.get("submitted_at") or not row.get("finished_at"):
        return None, None
    try:
        submitted = datetime.fromisoformat(str(row["submitted_at"]))
        finished = datetime.fromisoformat(str(row["finished_at"]))
    except ValueError:
        return None, None
    wall_seconds = max(0.0, (finished - submitted).total_seconds())
    return wall_seconds, wall_seconds / 3600.0


class LocalTrainingAdapter:
    """Synchronous local adapter used by the bounded CPU acceptance run."""

    def __init__(self, project_root: str | Path, log_dir: str | Path) -> None:
        self.project_root = Path(project_root).resolve()
        self.log_dir = Path(log_dir).resolve()
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._next_job_id = 1
        self._states: dict[int, str] = {}

    def submit(self, _script: Path, env: dict) -> int:
        job_id = self._next_job_id
        self._next_job_id += 1
        command = [
            sys.executable,
            "scripts/train.py",
            "--config",
            str(env["CONFIG"]),
            "--skip-if-complete",
            "--override",
            f"name={env['EXPERIMENT_NAME']}",
        ]
        for override in str(env.get("EXTRA_OVERRIDES", "")).splitlines():
            if override:
                command.extend(("--override", override))
        if env.get("INIT_FROM"):
            command.extend(("--init-from", str(env["INIT_FROM"])))
        completed = subprocess.run(
            command,
            cwd=self.project_root,
            env=os.environ.copy(),
            text=True,
            capture_output=True,
            check=False,
        )
        log_path = self.log_dir / f"job_{job_id}.log"
        log_path.write_text(completed.stdout + completed.stderr, encoding="utf-8")
        self._states[job_id] = "COMPLETED" if completed.returncode == 0 else "FAILED"
        return job_id

    def poll(self, job_ids: list[int]) -> dict[int, str]:
        return {job_id: self._states[job_id] for job_id in job_ids if job_id in self._states}

    def cancel(self, job_id: int) -> None:
        if job_id not in self._states:
            raise KeyError(f"unknown local job {job_id}")
        self._states[job_id] = "CANCELLED"


class AshaSearch:
    """Run deterministic successive halving through the P11 scheduler."""

    def __init__(
        self,
        spec: SearchSpec,
        ledger: Ledger | None,
        adapter: SlurmAdapter | None,
        *,
        scheduler: Scheduler | None = None,
        max_parallel: int = 8,
        poll_interval: float = 30.0,
        emit: Callable[[str], None] = print,
    ) -> None:
        if max_parallel < 1:
            raise ValueError("max_parallel must be at least 1")
        self.spec = spec
        self.ledger = ledger
        self.adapter = adapter
        self.max_parallel = max_parallel
        self.poll_interval = poll_interval
        self.emit = emit
        self.slurm_partition = getattr(adapter, "partition", None)
        self.slurm_qos = getattr(adapter, "qos", None)
        self.scheduler = scheduler or Scheduler(
            ledger,
            project_root=spec.project_root,
            submission_partition=self.slurm_partition,
            emit=emit,
        )
        base = load_config(spec.base_config, overrides={"name": spec.study})
        result_root = Path(base.results_dir)
        if not result_root.is_absolute():
            result_root = spec.project_root / result_root
        self.study_dir = result_root / spec.study
        self.report_path = self.study_dir / "asha_report.json"

    def _public_overrides(self, params: Mapping[str, Any], epochs: int) -> dict[str, str]:
        merged = {
            **self.spec.fixed,
            **params,
            "training.epochs": epochs,
            # Every rung is a continuation of one final-horizon schedule.
            # Without this invariant, loading the 25-epoch cosine state into
            # a 100/400-epoch promotion retains T_max=25 and cycles the LR.
            "training.scheduler_horizon": self.spec.epochs[-1],
            "name": self.spec.study,
        }
        return {key: _override_text(value) for key, value in merged.items()}

    def _make_trial(
        self,
        trial_id: int,
        params: dict[str, Any],
        rung_index: int,
        parent_checkpoint: str | None,
    ) -> dict[str, Any]:
        epochs = self.spec.epochs[rung_index]
        public_overrides = self._public_overrides(params, epochs)
        if parent_checkpoint is not None and not Path(parent_checkpoint).is_file():
            raise FileNotFoundError(
                f"Cannot promote trial {trial_id} to rung {rung_index}; "
                f"parent checkpoint is missing: {parent_checkpoint}"
            )
        config = load_config(self.spec.base_config, overrides=public_overrides)
        path = run_dir(config)
        if not path.is_absolute():
            path = self.spec.project_root / path
        path = path.resolve()
        scheduler_overrides = dict(public_overrides)
        if parent_checkpoint is not None:
            scheduler_overrides[INIT_FROM_OVERRIDE] = str(Path(parent_checkpoint).resolve())
        return {
            "trial_id": trial_id,
            "rung": rung_index,
            "epochs": epochs,
            "params": dict(params),
            "overrides": public_overrides,
            "scheduler_overrides": scheduler_overrides,
            "run_id": run_id(config),
            "run_dir": path,
            "result_path": path / "results.json",
            "checkpoint": path / "checkpoints" / "last.pt",
            "init_from": parent_checkpoint,
        }

    def _plan_rung(self, trials: list[dict[str, Any]]) -> None:
        rows = []
        for trial in trials:
            result_exists = trial["result_path"].is_file()
            rows.append(
                {
                    "run_id": trial["run_id"],
                    "exp_name": self.spec.study,
                    "config_path": str(self.spec.base_config),
                    "grid_index": trial["rung"] * self.spec.n_initial + trial["trial_id"],
                    "study": self.spec.study,
                    "trial_id": trial["trial_id"],
                    "rung": trial["rung"],
                    "overrides": trial["scheduler_overrides"],
                    "state": (
                        RunState.COMPLETED.value if result_exists else RunState.PLANNED.value
                    ),
                    "notes": (
                        "results.json existed when the ASHA rung was planned"
                        if result_exists
                        else f"ASHA rung {trial['rung']} at {trial['epochs']} epochs"
                    ),
                }
            )
        self.scheduler.plan_rows(rows)

    def _trial_report(self, trial: dict[str, Any]) -> dict[str, Any]:
        row = self.ledger.get(trial["run_id"]) if self.ledger is not None else None
        state = row["state"] if row is not None else "UNKNOWN"
        result: dict[str, Any] = {}
        if trial["result_path"].is_file():
            try:
                loaded = json.loads(trial["result_path"].read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    result = loaded
            except (OSError, json.JSONDecodeError):
                pass
        metric = _metric_from_result(result, self.spec.metric_name)
        wall_seconds, gpu_hours = _result_cost(result)
        cost_source = "results.run_meta.wall_seconds" if wall_seconds is not None else None
        if wall_seconds is None:
            wall_seconds, gpu_hours = _ledger_cost(row)
            if wall_seconds is not None:
                cost_source = "ledger submitted_at..finished_at (1 GPU assumed)"
        checkpoint_exists = trial["checkpoint"].is_file()
        exclusion_reason = None
        if state != RunState.COMPLETED.value:
            exclusion_reason = f"state={state}"
        elif metric is None:
            exclusion_reason = f"missing finite metric {self.spec.metric_name}"
        elif not checkpoint_exists:
            exclusion_reason = "missing checkpoints/last.pt"
        return {
            "trial_id": trial["trial_id"],
            "rung": trial["rung"],
            "epochs": trial["epochs"],
            "state": state,
            "metric": metric,
            "metric_name": self.spec.metric_name,
            "params": trial["params"],
            "config": {**self.spec.fixed, **trial["params"]},
            "overrides": trial["overrides"],
            "run_id": trial["run_id"],
            "run_dir": str(trial["run_dir"]),
            "result_path": str(trial["result_path"]),
            "checkpoint": str(trial["checkpoint"]),
            "checkpoint_exists": checkpoint_exists,
            "init_from": trial["init_from"],
            "init_from_exists": (
                None if trial["init_from"] is None else Path(trial["init_from"]).is_file()
            ),
            "wall_seconds": wall_seconds,
            "gpu_hours": gpu_hours,
            "cost_source": cost_source,
            "promotion_eligible": exclusion_reason is None,
            "promotion_exclusion_reason": exclusion_reason,
            "selected_for_promotion": False,
            "promoted": False,
        }

    def _select_promotions(self, rung: dict[str, Any]) -> list[dict[str, Any]]:
        eligible = [trial for trial in rung["trials"] if trial["promotion_eligible"]]
        if self.spec.metric_mode == "min":
            eligible.sort(key=lambda trial: (trial["metric"], trial["trial_id"]))
        else:
            eligible.sort(key=lambda trial: (-trial["metric"], trial["trial_id"]))
        target = max(1, len(rung["trials"]) // self.spec.eta)
        selected = eligible[:target]
        for trial in selected:
            trial["selected_for_promotion"] = True
        return selected

    @staticmethod
    def _known_gpu_hours(rungs: list[dict[str, Any]]) -> float:
        return float(sum(trial["gpu_hours"] or 0.0 for rung in rungs for trial in rung["trials"]))

    def _best_trial(self, rungs: list[dict[str, Any]]) -> dict[str, Any] | None:
        for rung in reversed(rungs):
            candidates = [
                trial
                for trial in rung["trials"]
                if trial["state"] == RunState.COMPLETED.value and trial["metric"] is not None
            ]
            if candidates:
                key = (
                    (lambda trial: (trial["metric"], trial["trial_id"]))
                    if self.spec.metric_mode == "min"
                    else (lambda trial: (-trial["metric"], trial["trial_id"]))
                )
                return min(candidates, key=key)
        return None

    def _report(
        self,
        rungs: list[dict[str, Any]],
        *,
        stopped_early: bool,
        stop_reason: str | None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        full_epochs = self.spec.epochs[-1]
        scheduled_epochs = sum(trial["epochs"] for rung in rungs for trial in rung["trials"])
        incremental_epochs = sum(
            trial["epochs"] - (self.spec.epochs[trial["rung"] - 1] if trial["rung"] else 0)
            for rung in rungs
            for trial in rung["trials"]
        )
        equivalent = scheduled_epochs / full_epochs
        incremental_equivalent = incremental_epochs / full_epochs
        full_grid_epochs = self.spec.n_initial * full_epochs
        design_counts: list[int] = []
        design_count = self.spec.n_initial
        for _epochs in self.spec.epochs:
            design_counts.append(design_count)
            design_count = max(1, design_count // self.spec.eta)
        design_epoch_sum = sum(
            count * epochs for count, epochs in zip(design_counts, self.spec.epochs)
        )
        design_incremental_epoch_sum = sum(
            count * (epochs - (self.spec.epochs[index - 1] if index else 0))
            for index, (count, epochs) in enumerate(zip(design_counts, self.spec.epochs))
        )
        best = self._best_trial(rungs)
        missing_cost = sum(
            1
            for rung in rungs
            for trial in rung["trials"]
            if trial["state"] == RunState.COMPLETED.value and trial["gpu_hours"] is None
        )
        last_rung = rungs[-1] if rungs else None
        return {
            "schema_version": 1,
            "study": self.spec.study,
            "search_config": str(self.spec.path),
            "base_config": str(self.spec.base_config),
            "seed": self.spec.seed,
            "sampler": "numpy.random.default_rng",
            "failure_policy": (
                "ASHA does not retry failed trials; FAILED/ABANDONED rows remain under the "
                "P12 policy layer and are excluded from promotion."
            ),
            "slurm": {
                "partition": self.slurm_partition,
                "qos": self.slurm_qos,
            },
            "metric": {"name": self.spec.metric_name, "mode": self.spec.metric_mode},
            "rung_schedule": {"epochs": list(self.spec.epochs), "eta": self.spec.eta},
            "n_initial": self.spec.n_initial,
            "budget_gpu_hours": self.spec.budget_gpu_hours,
            "dry_run": dry_run,
            "stopped_early": stopped_early,
            "stop_reason": stop_reason,
            "last_completed_rung": None if last_rung is None else last_rung["rung"],
            "last_completed_epochs": None if last_rung is None else last_rung["epochs"],
            "rungs": rungs,
            "best": (
                None
                if best is None
                else {
                    "trial_id": best["trial_id"],
                    "rung": best["rung"],
                    "epochs": best["epochs"],
                    "metric": best["metric"],
                    "config": best["config"],
                    "overrides": best["overrides"],
                    "run_id": best["run_id"],
                    "run_dir": best["run_dir"],
                    "checkpoint": best["checkpoint"],
                }
            ),
            "actual_gpu_hours": self._known_gpu_hours(rungs),
            "equivalent_full_length_trainings": equivalent,
            "full_grid_equivalent_full_length_trainings": self.spec.n_initial,
            "cost": {
                "actual_gpu_hours": self._known_gpu_hours(rungs),
                "actual_gpu_hours_is_lower_bound": missing_cost > 0,
                "completed_trials_missing_wall_seconds": missing_cost,
                "scheduled_epoch_sum": scheduled_epochs,
                "equivalent_full_length_trainings": equivalent,
                "warm_start_incremental_epoch_sum": incremental_epochs,
                "warm_start_incremental_full_length_trainings": incremental_equivalent,
                "full_length_epochs": full_epochs,
                "full_grid_epoch_sum": full_grid_epochs,
                "full_grid_equivalent_full_length_trainings": self.spec.n_initial,
                "fraction_of_full_grid": (
                    scheduled_epochs / full_grid_epochs if full_grid_epochs else None
                ),
                "full_grid_cost_ratio": (
                    full_grid_epochs / scheduled_epochs if scheduled_epochs else None
                ),
                "comparison_to_full_grid": {
                    "asha_equivalent_full_length_trainings": equivalent,
                    "full_grid_equivalent_full_length_trainings": self.spec.n_initial,
                    "asha_fraction_of_full_grid": (
                        scheduled_epochs / full_grid_epochs if full_grid_epochs else None
                    ),
                },
                "configured_design": {
                    "trial_counts_by_rung": design_counts,
                    "scheduled_epoch_sum": design_epoch_sum,
                    "equivalent_full_length_trainings": design_epoch_sum / full_epochs,
                    "warm_start_incremental_epoch_sum": design_incremental_epoch_sum,
                    "warm_start_incremental_full_length_trainings": (
                        design_incremental_epoch_sum / full_epochs
                    ),
                    "fraction_of_full_grid": design_epoch_sum / full_grid_epochs,
                },
            },
        }

    def _write_report(self, report: dict[str, Any]) -> None:
        self.study_dir.mkdir(parents=True, exist_ok=True)
        temporary = self.report_path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, self.report_path)

    def dry_plan(self) -> dict[str, Any]:
        """Return the deterministic rung-zero proposal without changing state."""
        samples = sample_space(self.spec.space, self.spec.n_initial, seed=self.spec.seed)
        trials = [self._make_trial(index, sample, 0, None) for index, sample in enumerate(samples)]
        trial_reports = []
        for trial in trials:
            report = self._trial_report(trial)
            report["state"] = "DRY_RUN"
            report["promotion_eligible"] = False
            report["promotion_exclusion_reason"] = "dry run"
            trial_reports.append(report)
        rung = {
            "rung": 0,
            "epochs": self.spec.epochs[0],
            "n_trials": len(trials),
            "n_completed": 0,
            "n_abandoned": 0,
            "n_failed": 0,
            "trials": trial_reports,
        }
        return self._report([rung], stopped_early=False, stop_reason=None, dry_run=True)

    def run(self) -> dict[str, Any]:
        """Execute all affordable rungs and persist a reproducible JSON report."""
        if self.ledger is None or self.adapter is None:
            raise RuntimeError("ASHA execution requires both a ledger and a scheduler adapter")
        samples = sample_space(self.spec.space, self.spec.n_initial, seed=self.spec.seed)
        selected: list[dict[str, Any]] = [
            {"trial_id": index, "params": sample, "checkpoint": None, "parent": None}
            for index, sample in enumerate(samples)
        ]
        rungs: list[dict[str, Any]] = []
        stopped_early = False
        stop_reason: str | None = None

        for rung_index, epochs in enumerate(self.spec.epochs):
            if self._known_gpu_hours(rungs) >= self.spec.budget_gpu_hours:
                stopped_early = True
                stop_reason = (
                    f"GPU-hour budget reached before rung {rung_index}: "
                    f"{self._known_gpu_hours(rungs):.6g} >= {self.spec.budget_gpu_hours:.6g}"
                )
                break
            if not selected:
                stopped_early = rung_index < len(self.spec.epochs)
                stop_reason = f"No promotion-eligible trials remained after rung {rung_index - 1}"
                break

            trials = [
                self._make_trial(
                    item["trial_id"],
                    item["params"],
                    rung_index,
                    item["checkpoint"],
                )
                for item in selected
            ]
            for item in selected:
                if item["parent"] is not None:
                    item["parent"]["promoted"] = True
            self.emit(f"ASHA rung {rung_index}: planning {len(trials)} trial(s) to {epochs} epochs")
            self._plan_rung(trials)
            self.scheduler.run(
                self.adapter,
                max_parallel=self.max_parallel,
                poll_interval=self.poll_interval,
            )

            trial_reports = [self._trial_report(trial) for trial in trials]
            rung_report = {
                "rung": rung_index,
                "epochs": epochs,
                "n_trials": len(trials),
                "n_completed": sum(
                    trial["state"] == RunState.COMPLETED.value for trial in trial_reports
                ),
                "n_abandoned": sum(
                    trial["state"] == RunState.ABANDONED.value for trial in trial_reports
                ),
                "n_failed": sum(trial["state"] == RunState.FAILED.value for trial in trial_reports),
                "trials": trial_reports,
            }
            rungs.append(rung_report)

            unfinished = [
                trial for trial in trial_reports if RunState(trial["state"]) not in TERMINAL_STATES
            ]
            if unfinished:
                stopped_early = True
                stop_reason = f"Scheduler stopped with {len(unfinished)} unfinished rung trials"
                self._write_report(
                    self._report(rungs, stopped_early=stopped_early, stop_reason=stop_reason)
                )
                break

            if rung_index + 1 < len(self.spec.epochs):
                promotions = self._select_promotions(rung_report)
                selected = [
                    {
                        "trial_id": trial["trial_id"],
                        "params": trial["params"],
                        "checkpoint": trial["checkpoint"],
                        "parent": trial,
                    }
                    for trial in promotions
                ]
            else:
                selected = []
            report = self._report(
                rungs,
                stopped_early=stopped_early,
                stop_reason=stop_reason,
            )
            self._write_report(report)

        report = self._report(
            rungs,
            stopped_early=stopped_early,
            stop_reason=stop_reason,
        )
        self._write_report(report)
        return report


# Both spellings are convenient to callers; the implementation remains one class.
ASHA = AshaSearch


__all__ = [
    "ASHA",
    "AshaSearch",
    "LocalTrainingAdapter",
    "SearchSpec",
    "load_search_spec",
    "sample_space",
]
