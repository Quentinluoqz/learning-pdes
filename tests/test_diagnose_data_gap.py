"""Evidence-gate tests for the Darcy data-gap diagnosis."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.diagnose_data_gap import _campaign_values, _validate_campaign_binding


def _write_campaign(path: Path, *, missing_seed: int | None = None) -> None:
    rows = []
    for pde in ("darcy_2d", "darcy_official"):
        for seed in (0, 1, 2):
            if pde == "darcy_official" and seed == missing_seed:
                continue
            rows.append(
                {
                    "pde": pde,
                    "model_name": "fno",
                    "planned_overrides": {"seed": str(seed), "data.pde": pde},
                    "data_signature": {
                        "pde": pde,
                        "resolution": 85,
                        "source_resolution": 421 if pde == "darcy_official" else None,
                    },
                    "relative_l2": 0.01 + seed * 0.001,
                }
            )
    path.mkdir(parents=True, exist_ok=True)
    (path / "aggregated_results.json").write_text(json.dumps(rows), encoding="utf-8")


def test_campaign_values_require_exact_three_seed_protocol(tmp_path: Path) -> None:
    results = tmp_path / "results"
    _write_campaign(results)

    values = _campaign_values(
        results,
        "darcy_official",
        expected_resolution=85,
        expected_signature={"source_resolution": 421},
    )

    assert values == pytest.approx([0.01, 0.011, 0.012])


def test_campaign_values_reject_partial_seed_set(tmp_path: Path) -> None:
    results = tmp_path / "results"
    _write_campaign(results, missing_seed=2)

    with pytest.raises(RuntimeError, match="Expected finalized seeds"):
        _campaign_values(
            results,
            "darcy_official",
            expected_resolution=85,
            expected_signature={"source_resolution": 421},
        )


def test_campaign_binding_requires_exact_manifest_hashes(tmp_path: Path) -> None:
    results = tmp_path / "results"
    results.mkdir()
    tasks = [
        {
            "logical_run_id": f"run-{index}",
            "resolved_config_sha256": f"hash-{index}",
        }
        for index in range(9)
    ]
    rows = [
        {
            "logical_run_id": f"run-{index}",
            "planned_config_sha256": f"hash-{index}",
        }
        for index in range(9)
    ]
    (results / "campaign_manifest.json").write_text(json.dumps({"tasks": tasks}), encoding="utf-8")
    (results / "aggregated_results.json").write_text(json.dumps(rows), encoding="utf-8")

    _validate_campaign_binding(results)

    rows[-1]["planned_config_sha256"] = "wrong"
    (results / "aggregated_results.json").write_text(json.dumps(rows), encoding="utf-8")
    with pytest.raises(RuntimeError, match="exact logical-run/config-hash match"):
        _validate_campaign_binding(results)
