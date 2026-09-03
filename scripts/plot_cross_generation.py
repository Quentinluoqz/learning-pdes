#!/usr/bin/env python3
"""Plot the T5 cross-generation stress matrix and audit ranking reversals.

The command fails closed on a partial training aggregate, missing zero-shot
evaluation, or any plotted cell that does not contain exactly three seeds.
It emits one two-panel figure per stress axis plus Markdown/CSV/JSON versions
of the endpoint-ranking conclusion table.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Iterable, Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.campaign import resolve_path_ref  # noqa: E402

MODELS = ("fno", "ffno", "transolver", "unet")
MODEL_LABELS = {
    "fno": "FNO (2021)",
    "ffno": "F-FNO (2023)",
    "transolver": "Transolver (2024)",
    "unet": "U-Net",
}
COLORS = {
    "fno": "#1f77b4",
    "ffno": "#ff7f0e",
    "transolver": "#d62728",
    "unet": "#2ca02c",
}
MARKERS = {"fno": "o", "ffno": "s", "transolver": "^", "unet": "D"}
PDE_LABELS = {"darcy_official": "Official Darcy", "navier_stokes_2d": "NS2D"}


def _load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Cannot read required artifact {path}: {exc}") from exc


def _finite(value: Any, *, field: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"Missing/non-numeric {field}: {value!r}") from exc
    if not math.isfinite(number):
        raise RuntimeError(f"Non-finite {field}: {number!r}")
    return number


def _task_maps(
    manifest: Mapping[str, Any],
) -> tuple[dict[str, set[str]], dict[str, Mapping[str, Any]]]:
    tasks = manifest.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        raise RuntimeError("campaign_manifest.json contains no tasks")
    blocks: dict[str, set[str]] = {}
    by_run: dict[str, Mapping[str, Any]] = {}
    for task in tasks:
        if not isinstance(task, Mapping):
            raise RuntimeError("campaign manifest task is not an object")
        run_id = str(task.get("logical_run_id") or "")
        blocks[run_id] = {str(item) for item in task.get("sweep_blocks", [])}
        by_run[run_id] = task
    return blocks, by_run


def _training_rows(namespace_dir: Path) -> tuple[list[dict[str, Any]], Mapping[str, Any]]:
    manifest = _load_json(namespace_dir / "campaign_manifest.json")
    aggregate = _load_json(namespace_dir / "aggregated_results.json")
    if not isinstance(manifest, Mapping) or not isinstance(aggregate, list):
        raise RuntimeError("training manifest/aggregate has the wrong JSON type")
    _, tasks = _task_maps(manifest)
    if len(aggregate) != len(tasks):
        raise RuntimeError(
            f"Partial training aggregate: {len(aggregate)}/{len(tasks)} manifest tasks"
        )
    result_ids = {str(row.get("logical_run_id")) for row in aggregate if isinstance(row, Mapping)}
    if result_ids != set(tasks):
        raise RuntimeError("Training aggregate logical IDs do not exactly match the manifest")
    return [dict(row) for row in aggregate], manifest


def _overrides(row: Mapping[str, Any], task: Mapping[str, Any]) -> Mapping[str, Any]:
    raw = row.get("_overrides") or row.get("planned_overrides") or task.get("planned_overrides")
    if not isinstance(raw, Mapping):
        raise RuntimeError(f"Missing planned overrides for {row.get('logical_run_id')}")
    return raw


def collect_axis_rows(
    namespace_dir: Path,
    *,
    evaluation_name: str = "benchmark_cross_gen_zero_shot_v1",
) -> dict[str, list[dict[str, Any]]]:
    """Return normalized per-seed observations for all three pressure axes."""
    training, manifest = _training_rows(namespace_dir)
    blocks, tasks = _task_maps(manifest)
    axes: dict[str, list[dict[str, Any]]] = {"noise": [], "data": [], "resolution": []}
    for row in training:
        run_id = str(row["logical_run_id"])
        task = tasks[run_id]
        override = _overrides(row, task)
        common = {
            "pde": str(row.get("pde") or task.get("pde")),
            "model": str(row.get("model_name") or task.get("model_name")),
            "seed": int(override["seed"]),
            "relative_l2": _finite(row.get("relative_l2"), field="relative_l2"),
            "logical_run_id": run_id,
        }
        if "noise" in blocks[run_id]:
            axes["noise"].append({**common, "x": float(override.get("data.noise_std", 0.0))})
        if "data_efficiency" in blocks[run_id]:
            axes["data"].append({**common, "x": int(override["data.n_train"])})
        if "zero_shot_resolution" in blocks[run_id]:
            axes["resolution"].append({**common, "x": 64})

    evaluation_dir = namespace_dir / "resolution_evaluations" / evaluation_name
    evaluation_manifest = _load_json(evaluation_dir / "evaluation_manifest.json")
    if not isinstance(evaluation_manifest, Mapping):
        raise RuntimeError("resolution evaluation manifest is not an object")
    eval_tasks = evaluation_manifest.get("tasks")
    if not isinstance(eval_tasks, list) or not eval_tasks:
        raise RuntimeError("resolution evaluation manifest contains no tasks")
    seen_evaluations: set[str] = set()
    for task in eval_tasks:
        if not isinstance(task, Mapping):
            raise RuntimeError("resolution evaluation task is not an object")
        output = resolve_path_ref(str(task["output_path"]), PROJECT_ROOT)
        payload = _load_json(output)
        if not isinstance(payload, Mapping):
            raise RuntimeError(f"Evaluation result is not an object: {output}")
        evaluation_id = str(task["evaluation_id"])
        if payload.get("evaluation_id") != evaluation_id:
            raise RuntimeError(f"Evaluation identity mismatch at {output}")
        provenance = payload.get("checkpoint_provenance")
        if not isinstance(provenance, Mapping) or provenance.get("verified") is not True:
            raise RuntimeError(f"Unverified checkpoint provenance at {output}")
        source_id = str(task["source_logical_run_id"])
        source_task = tasks.get(source_id)
        if source_task is None:
            raise RuntimeError(f"Evaluation source is absent from training manifest: {source_id}")
        source_override = source_task.get("planned_overrides")
        if not isinstance(source_override, Mapping):
            raise RuntimeError(f"Evaluation source lacks overrides: {source_id}")
        axes["resolution"].append(
            {
                "pde": str(task["pde"]),
                "model": str(task["model_name"]),
                "seed": int(source_override["seed"]),
                "relative_l2": _finite(payload.get("relative_l2"), field="relative_l2"),
                "logical_run_id": source_id,
                "x": int(task["eval_resolution"]),
            }
        )
        seen_evaluations.add(evaluation_id)
    if len(seen_evaluations) != len(eval_tasks):
        raise RuntimeError("Duplicate evaluation IDs in zero-shot manifest")
    return axes


def summarize_axis(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, float], list[tuple[int, float]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["pde"]), str(row["model"]), float(row["x"]))].append(
            (int(row["seed"]), float(row["relative_l2"]))
        )
    summary: list[dict[str, Any]] = []
    for (pde, model, x), values in sorted(grouped.items()):
        seeds = [seed for seed, _ in values]
        if len(values) != 3 or set(seeds) != {0, 1, 2}:
            raise RuntimeError(
                f"Expected seeds 0/1/2 for {pde}/{model}/x={x:g}, got {sorted(seeds)}"
            )
        metrics = [metric for _, metric in values]
        summary.append(
            {
                "pde": pde,
                "model": model,
                "x": int(x) if x.is_integer() else x,
                "mean": mean(metrics),
                "std": stdev(metrics),
                "n": 3,
            }
        )
    return summary


def plot_axis(summary: Sequence[Mapping[str, Any]], *, axis: str, output: Path) -> Path:
    pdes = [pde for pde in PDE_LABELS if any(row["pde"] == pde for row in summary)]
    if not pdes:
        raise RuntimeError(f"No rows available for the {axis} axis")
    fig, axes = plt.subplots(1, len(pdes), figsize=(6.2 * len(pdes), 4.5), squeeze=False)
    for panel, pde in zip(axes[0], pdes):
        for model in MODELS:
            rows = sorted(
                (row for row in summary if row["pde"] == pde and row["model"] == model),
                key=lambda row: float(row["x"]),
            )
            if not rows:
                continue
            panel.errorbar(
                [row["x"] for row in rows],
                [row["mean"] for row in rows],
                yerr=[row["std"] for row in rows],
                label=MODEL_LABELS[model],
                color=COLORS[model],
                marker=MARKERS[model],
                linewidth=1.8,
                capsize=3,
            )
        panel.set_title(PDE_LABELS[pde])
        panel.set_yscale("log")
        panel.set_ylabel("Relative L2 (mean ± sample std, n=3)")
        panel.grid(True, which="both", alpha=0.25)
        if axis == "noise":
            panel.set_xlabel("Training noise σ (clean test)")
        elif axis == "data":
            panel.set_xlabel("Training samples n")
            panel.set_xscale("log")
        else:
            panel.set_xlabel("Evaluation resolution (trained at 64)")
            panel.set_xticks([64, 128, 256])
        panel.legend(fontsize=8)
        if pde == "navier_stokes_2d" and not any(
            row["pde"] == pde and row["model"] == "transolver" for row in summary
        ):
            panel.text(
                0.02,
                0.02,
                "Transolver–NS2D omitted by predeclared budget rule",
                transform=panel.transAxes,
                fontsize=8,
                color="#555555",
            )
    title = {
        "noise": "Cross-generation robustness under input noise",
        "data": "Cross-generation data efficiency",
        "resolution": "Cross-generation zero-shot resolution transfer",
    }[axis]
    fig.suptitle(title)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output


def ranking_conclusions(
    summaries: Mapping[str, Sequence[Mapping[str, Any]]],
) -> list[dict[str, Any]]:
    endpoints = {
        "noise": (min, max, "σ=0", "σ=0.10"),
        "data": (max, min, "n=1000", "n=50"),
        "resolution": (min, max, "64", "256"),
    }
    rows: list[dict[str, Any]] = []
    for axis, summary in summaries.items():
        for pde in PDE_LABELS:
            available = [row for row in summary if row["pde"] == pde]
            if not available:
                continue
            xs = sorted({float(row["x"]) for row in available})
            low_x = endpoints[axis][0](xs)
            high_x = endpoints[axis][1](xs)
            low = sorted(
                (row for row in available if float(row["x"]) == low_x),
                key=lambda row: float(row["mean"]),
            )
            high = sorted(
                (row for row in available if float(row["x"]) == high_x),
                key=lambda row: float(row["mean"]),
            )
            common = {str(row["model"]) for row in low} & {str(row["model"]) for row in high}
            low_rank = [str(row["model"]) for row in low if row["model"] in common]
            high_rank = [str(row["model"]) for row in high if row["model"] in common]
            if len(common) < 2:
                raise RuntimeError(f"Cannot compare endpoint rankings for {axis}/{pde}")
            if low_rank[0] != high_rank[0]:
                reversal = "是（冠军翻转）"
            elif low_rank != high_rank:
                reversal = "是（次序翻转）"
            else:
                reversal = "否"
            rows.append(
                {
                    "pde": pde,
                    "axis": axis,
                    "low_label": endpoints[axis][2],
                    "low_ranking": " > ".join(MODEL_LABELS[item] for item in low_rank),
                    "high_label": endpoints[axis][3],
                    "high_ranking": " > ".join(MODEL_LABELS[item] for item in high_rank),
                    "ranking_reversal": reversal,
                }
            )
    return rows


def _markdown_table(rows: Sequence[Mapping[str, Any]]) -> str:
    headers = ["PDE", "压力轴", "低压力端排名", "高压力端排名", "排名翻转"]
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    PDE_LABELS[str(row["pde"])],
                    str(row["axis"]),
                    f"{row['low_label']}: {row['low_ranking']}",
                    f"{row['high_label']}: {row['high_ranking']}",
                    str(row["ranking_reversal"]),
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def build_cross_generation_artifacts(
    namespace_dir: Path,
    output_dir: Path,
    *,
    evaluation_name: str = "benchmark_cross_gen_zero_shot_v1",
) -> dict[str, Any]:
    axes = collect_axis_rows(namespace_dir, evaluation_name=evaluation_name)
    summaries = {axis: summarize_axis(rows) for axis, rows in axes.items()}
    figures = {
        axis: plot_axis(
            summary,
            axis=axis,
            output=output_dir / f"cross_generation_{axis}.png",
        )
        for axis, summary in summaries.items()
    }
    conclusions = ranking_conclusions(summaries)
    output_dir.mkdir(parents=True, exist_ok=True)
    markdown = _markdown_table(conclusions)
    (output_dir / "cross_generation_ranking_reversals.md").write_text(
        "# Cross-generation endpoint ranking audit\n\n" + markdown + "\n",
        encoding="utf-8",
    )
    (output_dir / "cross_generation_ranking_reversals.json").write_text(
        json.dumps(conclusions, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    with open(
        output_dir / "cross_generation_ranking_reversals.csv",
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(conclusions[0]))
        writer.writeheader()
        writer.writerows(conclusions)
    return {"figures": figures, "conclusions": conclusions, "markdown": markdown}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--namespace-dir", type=Path, default=Path("results/benchmark_cross_gen_v1")
    )
    parser.add_argument("--out", type=Path, default=Path("results/benchmark_cross_gen_v1/figures"))
    parser.add_argument("--evaluation-name", default="benchmark_cross_gen_zero_shot_v1")
    args = parser.parse_args(argv)
    artifacts = build_cross_generation_artifacts(
        args.namespace_dir.resolve(), args.out.resolve(), evaluation_name=args.evaluation_name
    )
    for path in artifacts["figures"].values():
        print(f"Wrote {path}")
    print(artifacts["markdown"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
