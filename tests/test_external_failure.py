"""Formatting coverage for non-manifest Slurm failure evidence."""

from pathlib import Path

from scripts.record_external_failure import format_record


def test_external_failure_record_keeps_platform_and_raw_evidence():
    text = format_record(
        experiment="benchmark_scaling_v1",
        index="g1_seed0",
        job_id="123",
        classification="OTHER",
        partition="gpu",
        qos="normal",
        raw_sacct="123|FAILED|1:0",
        stderr_path=Path("slurm_logs/lpde-ddp-123.err"),
        stderr_tail="traceback",
    )

    assert "benchmark_scaling_v1 / g1_seed0" in text
    assert "gpu` / `normal" in text
    assert "123|FAILED|1:0" in text
    assert "traceback" in text
