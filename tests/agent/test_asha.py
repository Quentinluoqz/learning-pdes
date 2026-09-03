"""Deterministic ASHA scheduling tests with the P11 FakeSlurm adapter."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent.asha import AshaSearch, load_search_spec, sample_space
from agent.ledger import Ledger, RunState
from agent.scheduler import Scheduler
from agent.slurm import FakeSlurm
from src.config import load_config
from src.experiment import run_dir


def _write_configs(tmp_path: Path, *, budget: float = 100.0) -> Path:
    base = tmp_path / "configs" / "experiments" / "base.yaml"
    base.parent.mkdir(parents=True)
    base.write_text(
        "\n".join(
            [
                "name: source",
                f"results_dir: {tmp_path / 'results'}",
                "device: cpu",
                "data:",
                "  pde: burgers_1d",
                "  resolution: 8",
                "  n_train: 2",
                "  n_test: 2",
                "model:",
                "  name: fno1d",
                "  width: 4",
                "  modes: 3",
                "  n_layers: 1",
                "training:",
                "  epochs: 4",
                "  batch_size: 2",
                "  scheduler: none",
                "",
            ]
        ),
        encoding="utf-8",
    )
    search = tmp_path / "configs" / "search" / "asha.yaml"
    search.parent.mkdir(parents=True)
    search.write_text(
        "\n".join(
            [
                "study: fake_asha",
                f"base_config: {base}",
                "fixed: {data.pde: burgers_1d, model.name: fno1d, seed: 5}",
                "space:",
                "  model.width: {type: choice, values: [4, 6, 8, 10]}",
                "  training.lr: {type: loguniform, low: 0.0001, high: 0.01}",
                "rungs: {epochs: [1, 2, 4], eta: 2}",
                "n_initial: 8",
                "metric: {name: relative_l2, mode: min}",
                f"budget_gpu_hours: {budget}",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return search


def _result_path(row: dict) -> Path:
    config = load_config(row["config_path"], overrides=json.loads(row["overrides"]))
    return run_dir(config) / "results.json"


def _fake_search(
    tmp_path: Path,
    *,
    budget: float,
    abandon_trial: int | None = None,
) -> tuple[AshaSearch, Ledger, FakeSlurm]:
    spec = load_search_spec(_write_configs(tmp_path, budget=budget), project_root=tmp_path)
    ledger = Ledger(tmp_path / "asha.sqlite")
    scheduler = Scheduler(
        ledger,
        project_root=tmp_path,
        sleep=lambda _: None,
        emit=lambda _: None,
    )

    def lifecycle(job_id: int, _poll_number: int, _current: str) -> str | None:
        row = next(item for item in ledger.all_runs() if item["slurm_job_id"] == job_id)
        if row["rung"] == 0 and row["trial_id"] == abandon_trial:
            ledger.transition(row["run_id"], RunState.ABANDONED, notes="fake P12 decision")
            return None
        result_path = _result_path(row)
        result_path.parent.mkdir(parents=True, exist_ok=True)
        result_path.write_text(
            json.dumps(
                {
                    "relative_l2": float(row["trial_id"]) + 0.01 * float(row["rung"]),
                    "run_meta": {"wall_seconds": 36.0, "world_size": 1},
                }
            ),
            encoding="utf-8",
        )
        checkpoint = result_path.parent / "checkpoints" / "last.pt"
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        checkpoint.write_bytes(b"fake resumable checkpoint")
        return "COMPLETED"

    adapter = FakeSlurm(lifecycle)
    search = AshaSearch(
        spec,
        ledger,
        adapter,
        scheduler=scheduler,
        max_parallel=8,
        poll_interval=0,
        emit=lambda _: None,
    )
    return search, ledger, adapter


def test_sampling_is_deterministic_and_uses_supported_distributions(tmp_path) -> None:
    spec = load_search_spec(_write_configs(tmp_path), project_root=tmp_path)
    first = sample_space(spec.space, spec.n_initial, seed=spec.seed)
    second = sample_space(spec.space, spec.n_initial, seed=spec.seed)
    assert first == second
    assert len({json.dumps(item, sort_keys=True) for item in first}) == 8
    assert all(4 <= sample["model.width"] <= 10 for sample in first)
    assert all(1e-4 <= sample["training.lr"] <= 1e-2 for sample in first)


def test_successive_halving_promotes_8_to_4_to_2_and_excludes_abandoned(tmp_path) -> None:
    search, ledger, adapter = _fake_search(tmp_path, budget=100.0, abandon_trial=7)
    report = search.run()

    assert [rung["n_trials"] for rung in report["rungs"]] == [8, 4, 2]
    assert [len(ledger.all_runs(study="fake_asha", rung=index)) for index in range(3)] == [
        8,
        4,
        2,
    ]
    assert (
        ledger.all_runs(study="fake_asha", rung=0, trial_id=7)[0]["state"]
        == RunState.ABANDONED.value
    )
    assert not ledger.all_runs(study="fake_asha", rung=1, trial_id=7)
    assert {row["trial_id"] for row in ledger.all_runs(study="fake_asha", rung=1)} == {
        0,
        1,
        2,
        3,
    }
    assert {row["trial_id"] for row in ledger.all_runs(study="fake_asha", rung=2)} == {
        0,
        1,
    }

    promoted_submissions = [
        submission for submission in adapter.submissions if int(submission.env["ARRAY_INDEX"]) >= 8
    ]
    assert promoted_submissions
    assert all(Path(submission.env["INIT_FROM"]).is_file() for submission in promoted_submissions)
    assert all(
        "--init-from" in (submission.script_text or "") for submission in promoted_submissions
    )
    assert report["equivalent_full_length_trainings"] == pytest.approx(6.0)
    assert report["full_grid_equivalent_full_length_trainings"] == 8
    assert report["cost"]["warm_start_incremental_full_length_trainings"] == pytest.approx(4.0)
    assert Path(search.report_path).is_file()


def test_budget_guard_stops_before_next_rung(tmp_path) -> None:
    search, ledger, _adapter = _fake_search(tmp_path, budget=0.05)
    report = search.run()

    assert [rung["n_trials"] for rung in report["rungs"]] == [8]
    assert len(ledger.all_runs(study="fake_asha")) == 8
    assert report["actual_gpu_hours"] == pytest.approx(0.08)
    assert report["stopped_early"] is True
    assert report["last_completed_rung"] == 0
    assert "budget reached before rung 1" in report["stop_reason"]
