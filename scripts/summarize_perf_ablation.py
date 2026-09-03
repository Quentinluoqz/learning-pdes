#!/usr/bin/env python3
"""Validate exp_g and report the measured AMP + torch.compile speedup."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.campaign import (  # noqa: E402
    CampaignValidationError,
    _atomic_write_json,
    load_manifest,
    resolve_path_ref,
    validate_campaign_results,
)


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no"}:
        return False
    raise CampaignValidationError(f"Expected a boolean protocol value, got {value!r}")


def summarize_perf_results(
    results: list[Mapping[str, Any]], tasks: list[Mapping[str, Any]]
) -> dict[str, Any]:
    """Return an exact four-cell throughput table and combined speedup."""
    overrides_by_run = {str(task["logical_run_id"]): task["planned_overrides"] for task in tasks}
    cells: dict[tuple[bool, bool], dict[str, Any]] = {}
    for result in results:
        run_id = str(result.get("logical_run_id") or result.get("run_id"))
        if run_id not in overrides_by_run:
            raise CampaignValidationError(f"Unplanned exp_g result: {run_id}")
        overrides = overrides_by_run[run_id]
        key = (
            _as_bool(overrides.get("training.amp")),
            _as_bool(overrides.get("training.compile")),
        )
        if key in cells:
            raise CampaignValidationError(f"Duplicate exp_g protocol cell: {key}")
        try:
            throughput = float(result["samples_per_sec"])
        except (KeyError, TypeError, ValueError) as exc:
            raise CampaignValidationError(
                f"Result {run_id} has no numeric samples_per_sec"
            ) from exc
        if throughput <= 0:
            raise CampaignValidationError(f"Result {run_id} has non-positive throughput")
        amp, compile_requested = key
        if amp and result.get("amp_active") is not True:
            raise CampaignValidationError(
                f"Result {run_id} requested AMP but did not prove amp_active=true"
            )
        if compile_requested and result.get("compile_active") is not True:
            raise CampaignValidationError(
                f"Result {run_id} requested torch.compile but it fell back/inactive"
            )
        cells[key] = {
            "run_id": run_id,
            "amp": amp,
            "compile": compile_requested,
            "samples_per_sec": throughput,
        }

    expected = {(False, False), (True, False), (False, True), (True, True)}
    if set(cells) != expected:
        missing = sorted(expected - set(cells))
        raise CampaignValidationError(f"Incomplete exp_g 2x2 protocol; missing={missing}")
    baseline = cells[(False, False)]["samples_per_sec"]
    for cell in cells.values():
        cell["speedup_vs_baseline_percent"] = (cell["samples_per_sec"] / baseline - 1.0) * 100.0
    combined = cells[(True, True)]
    return {
        "metric": "mean training samples_per_sec",
        "baseline_samples_per_sec": baseline,
        "amp_compile_samples_per_sec": combined["samples_per_sec"],
        "amp_compile_speedup_percent": combined["speedup_vs_baseline_percent"],
        "cells": [cells[key] for key in sorted(cells)],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="exp_g campaign_manifest.json")
    parser.add_argument("--output", help="defaults to perf_summary.json beside campaign outputs")
    args = parser.parse_args(argv)

    manifest = load_manifest(args.manifest)
    results, problems = validate_campaign_results(manifest, project_root=PROJECT_ROOT)
    if problems:
        raise CampaignValidationError("\n".join(problems))
    summary = summarize_perf_results(results, manifest["tasks"])
    summary.update(
        {
            "manifest_sha256": manifest["manifest_sha256"],
            "experiment_name": manifest["experiment_name"],
        }
    )
    result_root = resolve_path_ref(
        str(Path(manifest["tasks"][0]["logical_output_dir"]).parent), PROJECT_ROOT
    )
    output = Path(args.output) if args.output else result_root / "perf_summary.json"
    _atomic_write_json(output, summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"Wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
