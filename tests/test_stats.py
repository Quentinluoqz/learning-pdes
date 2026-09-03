"""Tests for grouped experiment statistics."""

from __future__ import annotations

import numpy as np
import pytest

from src.evaluation.stats import fit_power_law, group_metrics


def _fake_results() -> list[dict]:
    rows = []
    for model_name, values in {
        "fno": [1.0, 2.0, 3.0],
        "unet": [4.0, 5.0, 6.0],
    }.items():
        for seed, value in enumerate(values):
            rows.append(
                {
                    "_overrides": {
                        "model.name": model_name,
                        "seed": str(seed),
                    },
                    "relative_l2": value,
                }
            )
    return rows


def test_group_metrics_groups_and_means_over_seeds():
    grouped = group_metrics(_fake_results(), ["model.name"], "relative_l2")
    by_model = {row["model.name"]: row for row in grouped}

    assert set(by_model) == {"fno", "unet"}
    assert by_model["fno"]["n"] == 3
    assert by_model["fno"]["mean"] == pytest.approx(2.0)
    assert by_model["unet"]["n"] == 3
    assert by_model["unet"]["mean"] == pytest.approx(5.0)
    assert by_model["fno"]["std"] is not None
    assert by_model["fno"]["ci95_low"] is not None
    assert by_model["fno"]["ci95_high"] is not None


def test_group_metrics_single_run_groups_have_null_interval_stats():
    grouped = group_metrics(_fake_results(), ["model.name", "seed"], "relative_l2")

    assert len(grouped) == 6
    for row in grouped:
        assert row["n"] == 1
        assert row["std"] is None
        assert row["ci95_low"] is None
        assert row["ci95_high"] is None


def test_fit_power_law_recovers_known_exponent() -> None:
    x = np.logspace(2, 7, 12)
    expected_exponent = 0.43
    deterministic_noise = np.exp(0.002 * np.sin(np.arange(x.size)))
    y = 2.7 * x ** (-expected_exponent) * deterministic_noise

    fit = fit_power_law(x, y)

    assert fit["exponent"] == pytest.approx(expected_exponent, abs=0.002)
    assert fit["r_squared"] > 0.99
    assert fit["n_points"] == 12
