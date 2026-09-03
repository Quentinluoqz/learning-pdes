"""Orchestrate config-driven experiments with sweep axes.

Usage:
    python scripts/run_experiment.py --config configs/experiments/exp_b_data_efficiency.yaml
    python scripts/run_experiment.py --config configs/experiments/exp_e_noise.yaml --dry-run
    sbatch --array=0-14 ... scripts/run_experiment.py \
        --config configs/experiments/exp_b_data_efficiency.yaml

The script reads the experiment's ``sweep`` field, generates a grid of all
combinations, and launches either every run locally or one indexed run when
``--array-index`` / ``SLURM_ARRAY_TASK_ID`` is set.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.evaluation.stats import group_metrics
from src.experiment import (
    expand_experiment_sweep,
    parse_overrides,
    resolve_array_index,
    run_dir,
    run_id,
)


def _collect_results(
    config_path: str,
    grid_points: list[dict[str, str]],
    *,
    allow_partial: bool = False,
) -> list[dict]:
    """Collect results for an exact grid, rejecting missing points by default."""
    all_results = []
    missing: list[Path] = []
    for overrides in grid_points:
        run_cfg = load_config(config_path, overrides=overrides)
        results_path = run_dir(run_cfg) / "results.json"
        if results_path.exists():
            with open(results_path) as f:
                run_results = json.load(f)
            run_results["_overrides"] = overrides
            all_results.append(run_results)
        else:
            missing.append(results_path)
    if missing and not allow_partial:
        preview = "\n".join(f"  - {path}" for path in missing[:10])
        suffix = "\n  ..." if len(missing) > 10 else ""
        raise RuntimeError(
            f"Refusing partial aggregate: {len(missing)}/{len(grid_points)} "
            "results.json files are missing:\n"
            f"{preview}{suffix}"
        )
    return all_results


def _has_metric(result: dict, metric: str) -> bool:
    if result.get(metric) is not None:
        return True
    nested = result.get("metrics")
    return isinstance(nested, dict) and nested.get(metric) is not None


def _write_summary_stats(
    all_results: list[dict],
    out_dir: Path,
    sweep_axes: list[str],
) -> None:
    group_by = [axis for axis in sweep_axes if axis != "seed"]
    metric_names = ["relative_l2"]
    metric_names.extend(
        metric
        for metric in ["mse", "mae"]
        if any(_has_metric(result, metric) for result in all_results)
    )
    summary = {
        "group_by": group_by,
        "n_results": len(all_results),
        "metrics": {
            metric: group_metrics(all_results, group_by, metric) for metric in metric_names
        },
    }

    summary_path = out_dir / "summary_stats.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Wrote grouped summary statistics to {summary_path}")


def _write_aggregated_results(
    config_path: str,
    grid_points: list[dict[str, str]],
    sweep_axes: list[str] | None = None,
    *,
    allow_partial: bool = False,
) -> None:
    cfg = load_config(config_path, overrides=grid_points[0] if grid_points else {})
    all_results = _collect_results(config_path, grid_points, allow_partial=allow_partial)
    out_dir = run_dir(cfg).parent
    agg_path = out_dir / "aggregated_results.json"
    agg_path.parent.mkdir(parents=True, exist_ok=True)
    with open(agg_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"Aggregated {len(all_results)} runs into {agg_path}")
    if sweep_axes is None:
        sweep_axes = list(load_config(config_path).sweep.keys())
    _write_summary_stats(all_results, out_dir, sweep_axes)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a multi-config experiment")
    parser.add_argument("--config", type=str, required=True, help="Path to experiment YAML")
    parser.add_argument("--dry-run", action="store_true", help="Print grid without running")
    parser.add_argument(
        "--aggregate-only",
        action="store_true",
        help="Strictly collect every planned output without launching training",
    )
    parser.add_argument(
        "--allow-partial-aggregate",
        action="store_true",
        help="Permit a partial aggregate (only for explicit diagnostic use)",
    )
    parser.add_argument(
        "--array-index", type=int, help="Run only this grid index; defaults to SLURM_ARRAY_TASK_ID"
    )
    parser.add_argument(
        "--array-index-base",
        type=int,
        default=0,
        help="Subtract this from the array index before selecting the grid",
    )
    parser.add_argument(
        "--skip-if-complete",
        action="store_true",
        help="Skip grid points whose results.json already exists",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Additional overrides (applied to all grid points)",
    )
    args = parser.parse_args()

    # Parse extra overrides
    extra = parse_overrides(args.override)
    # Load base config to read sweep, and resolved config for display metadata.
    base_cfg = load_config(args.config)
    cfg = load_config(args.config, overrides=extra)
    expanded, sweep_axes = expand_experiment_sweep(base_cfg, extra)
    grid_points = [{**point, **extra} for _, point in expanded]
    unique_points: list[dict[str, str]] = []
    seen_run_ids: set[str] = set()
    for point in grid_points:
        identity = run_id(load_config(args.config, overrides=point))
        if identity not in seen_run_ids:
            seen_run_ids.add(identity)
            unique_points.append(point)
    grid_points = unique_points

    print(f"Experiment: {cfg.name}")
    print(f"  Sweep axes: {sweep_axes}")
    print(f"  Grid points: {len(grid_points)}")
    print()

    if args.dry_run:
        for i, gp in enumerate(grid_points):
            run_cfg = load_config(args.config, overrides=gp)
            print(f"  [{i}/{len(grid_points) - 1}] {run_id(run_cfg)}  {gp}")
        return

    if args.aggregate_only:
        _write_aggregated_results(
            args.config,
            grid_points,
            sweep_axes,
            allow_partial=args.allow_partial_aggregate,
        )
        return

    array_index = resolve_array_index(args.array_index)
    if array_index is not None:
        idx = array_index - args.array_index_base
        if idx < 0 or idx >= len(grid_points):
            raise IndexError(
                f"Array index {array_index} selects grid index {idx}, "
                f"but valid range is 0..{len(grid_points) - 1}."
            )
        selected = [(idx, grid_points[idx])]
    else:
        selected = list(enumerate(grid_points))

    # Run selected grid point(s)
    for i, merged in selected:
        print(f"\n{'=' * 60}")
        print(f"Run {i}/{len(grid_points) - 1}: {merged}")
        print(f"{'=' * 60}")

        # Import here to avoid slow import on --dry-run
        from scripts.train import main as train_main

        sys.argv = [
            "train.py",
            "--config",
            args.config,
        ]
        for k, v in merged.items():
            sys.argv.extend(["--override", f"{k}={v}"])
        if args.skip_if_complete:
            sys.argv.append("--skip-if-complete")

        train_main()

    if array_index is None:
        _write_aggregated_results(args.config, grid_points, sweep_axes)


if __name__ == "__main__":
    main()
