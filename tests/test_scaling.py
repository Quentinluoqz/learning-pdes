"""Validation rules for strong-scaling reports."""

from __future__ import annotations

import pytest

from scripts.plot_scaling import summarize


def _row(world_size: int, seed: int, throughput: float) -> dict:
    return {
        "path": f"run-g{world_size}-s{seed}",
        "run_id": f"g{world_size}-s{seed}",
        "world_size": world_size,
        "seed": seed,
        "samples_per_sec": throughput,
        "global_batch_size": 32,
        "protocol_sha256": "same-protocol",
        "pde": "darcy_2d",
        "model_name": "fno",
        "gpu_name": "RTX 5090",
        "partition": "gpu",
    }


def test_full_matrix_requires_three_seeds_per_gpu_count_and_uses_paired_efficiency():
    rows = [
        _row(world_size, seed, world_size * (100.0 + seed))
        for world_size in (1, 2, 4)
        for seed in (0, 1, 2)
    ]

    summary, complete = summarize(rows)

    assert complete is True
    assert summary[1]["n"] == 3.0
    assert summary[2]["efficiency_mean"] == pytest.approx(1.0)
    assert summary[4]["efficiency_mean"] == pytest.approx(1.0)
    assert summary[1]["throughput_std"] is not None


def test_incomplete_students_only_data_requires_explicit_partial_mode():
    rows = [_row(1, seed, 100.0 + seed) for seed in (0, 1, 2)]

    with pytest.raises(ValueError, match="complete"):
        summarize(rows)

    summary, complete = summarize(rows, allow_partial=True)
    assert complete is False
    assert set(summary) == {1}
    assert summary[1]["efficiency_mean"] is None


def test_partial_students_report_still_requires_all_three_seeds():
    rows = [_row(1, seed, 100.0 + seed) for seed in (0, 1)]

    with pytest.raises(ValueError, match="all seeds"):
        summarize(rows, allow_partial=True)


def test_partial_mode_accepts_complete_g1_g2_prefix_with_paired_efficiency():
    rows = [_row(1, seed, 100.0 + seed) for seed in (0, 1, 2)]
    rows.extend(_row(2, seed, 200.0 + 2 * seed) for seed in (0, 1, 2))

    summary, complete = summarize(rows, allow_partial=True)

    assert complete is False
    assert set(summary) == {1, 2}
    assert summary[2]["efficiency_mean"] == pytest.approx(1.0)


def test_partial_mode_rejects_missing_seed_within_g1_g2_prefix():
    rows = [_row(1, seed, 100.0 + seed) for seed in (0, 1, 2)]
    rows.extend(_row(2, seed, 200.0 + 2 * seed) for seed in (0, 1))

    with pytest.raises(ValueError, match="all seeds"):
        summarize(rows, allow_partial=True)


def test_partial_mode_rejects_noncontiguous_g1_g4_prefix():
    rows = [_row(1, seed, 100.0 + seed) for seed in (0, 1, 2)]
    rows.extend(_row(4, seed, 400.0 + 4 * seed) for seed in (0, 1, 2))

    with pytest.raises(ValueError, match="contiguous"):
        summarize(rows, allow_partial=True)


def test_mixed_hardware_is_refused_even_with_partial_mode():
    rows = [_row(1, 0, 100.0), _row(1, 1, 101.0)]
    rows[1]["gpu_name"] = "A100"

    with pytest.raises(ValueError, match="gpu_name"):
        summarize(rows, allow_partial=True)


def test_mixed_partition_is_refused_for_otherwise_complete_matrix():
    rows = [
        _row(world_size, seed, world_size * (100.0 + seed))
        for world_size in (1, 2, 4)
        for seed in (0, 1, 2)
    ]
    for row in rows:
        if row["world_size"] == 4:
            row["partition"] = "gpu-benchmark"

    with pytest.raises(ValueError, match="partition"):
        summarize(rows)
