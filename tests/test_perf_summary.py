"""Validation for the four-cell exp_g performance summary."""

from __future__ import annotations

import pytest

from scripts.summarize_perf_ablation import summarize_perf_results
from src.campaign import CampaignValidationError


def _fixture():
    tasks = []
    results = []
    for index, (amp, compile_requested, throughput) in enumerate(
        [
            (False, False, 100.0),
            (False, True, 120.0),
            (True, False, 140.0),
            (True, True, 160.0),
        ]
    ):
        run_id = f"run-{index}"
        tasks.append(
            {
                "logical_run_id": run_id,
                "planned_overrides": {
                    "training.amp": str(amp).lower(),
                    "training.compile": str(compile_requested).lower(),
                },
            }
        )
        results.append(
            {
                "logical_run_id": run_id,
                "samples_per_sec": throughput,
                "amp_active": amp,
                "compile_active": compile_requested,
            }
        )
    return tasks, results


def test_perf_summary_reports_combined_speedup():
    tasks, results = _fixture()
    summary = summarize_perf_results(results, tasks)

    assert summary["amp_compile_speedup_percent"] == pytest.approx(60.0)
    assert len(summary["cells"]) == 4


def test_perf_summary_rejects_compile_fallback():
    tasks, results = _fixture()
    results[-1]["compile_active"] = False

    with pytest.raises(CampaignValidationError, match="fell back"):
        summarize_perf_results(results, tasks)
