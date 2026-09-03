"""Artifact-level tests for cross-generation plots and alignment tables."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.make_modern_alignment_table import alignment_rows, render_alignment_table
from scripts.plot_cross_generation import build_cross_generation_artifacts


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def test_plot_cross_generation_requires_and_renders_three_seed_cells(tmp_path: Path) -> None:
    namespace = tmp_path / "results/benchmark_cross_gen_v1"
    tasks = []
    results = []
    zero_sources: list[dict] = []
    index = 0
    for model_index, model in enumerate(("fno", "ffno", "transolver", "unet")):
        for seed in (0, 1, 2):
            for noise in (0.0, 0.1):
                run_id = f"noise-{model}-{seed}-{noise}"
                overrides = {
                    "model.name": model,
                    "data.pde": "darcy_official",
                    "data.noise_std": str(noise),
                    "seed": str(seed),
                }
                tasks.append(
                    {
                        "index": index,
                        "logical_run_id": run_id,
                        "planned_overrides": overrides,
                        "pde": "darcy_official",
                        "model_name": model,
                        "sweep_blocks": ["noise"],
                    }
                )
                results.append(
                    {
                        "logical_run_id": run_id,
                        "model_name": model,
                        "pde": "darcy_official",
                        "relative_l2": (
                            0.01 + 0.003 * model_index + noise * (0.1 - model_index * 0.01)
                        ),
                        "_overrides": overrides,
                    }
                )
                index += 1
            for n_train in (50, 1000):
                run_id = f"data-{model}-{seed}-{n_train}"
                overrides = {
                    "model.name": model,
                    "data.pde": "darcy_official",
                    "data.n_train": str(n_train),
                    "seed": str(seed),
                }
                blocks = ["data_efficiency"]
                if n_train == 1000:
                    blocks.append("zero_shot_resolution")
                task = {
                    "index": index,
                    "logical_run_id": run_id,
                    "planned_overrides": overrides,
                    "pde": "darcy_official",
                    "model_name": model,
                    "sweep_blocks": blocks,
                }
                tasks.append(task)
                results.append(
                    {
                        "logical_run_id": run_id,
                        "model_name": model,
                        "pde": "darcy_official",
                        "relative_l2": 0.012 + 0.003 * model_index + 0.2 / n_train,
                        "_overrides": overrides,
                    }
                )
                if n_train == 1000:
                    zero_sources.append(task)
                index += 1
    _write(namespace / "campaign_manifest.json", {"tasks": tasks})
    _write(namespace / "aggregated_results.json", results)

    eval_tasks = []
    for source in zero_sources:
        for resolution in (128, 256):
            evaluation_id = f"{source['logical_run_id']}__eval{resolution}"
            output = (
                namespace
                / source["logical_run_id"]
                / "evaluations/benchmark_cross_gen_zero_shot_v1"
                / f"eval_res_{resolution}.json"
            )
            task = {
                "evaluation_id": evaluation_id,
                "source_logical_run_id": source["logical_run_id"],
                "output_path": str(output),
                "pde": "darcy_official",
                "model_name": source["model_name"],
                "eval_resolution": resolution,
            }
            eval_tasks.append(task)
            _write(
                output,
                {
                    "evaluation_id": evaluation_id,
                    "relative_l2": 0.012
                    + 0.003 * ("fno", "ffno", "transolver", "unet").index(source["model_name"])
                    + resolution / 100_000,
                    "checkpoint_provenance": {"verified": True},
                },
            )
    _write(
        namespace
        / "resolution_evaluations/benchmark_cross_gen_zero_shot_v1/evaluation_manifest.json",
        {"tasks": eval_tasks},
    )

    artifacts = build_cross_generation_artifacts(namespace, tmp_path / "figures")
    assert all(path.is_file() for path in artifacts["figures"].values())
    assert len(artifacts["conclusions"]) == 3
    assert "排名翻转" in artifacts["markdown"]


def test_modern_alignment_table_uses_published_values_and_thresholds(tmp_path: Path) -> None:
    namespace = tmp_path / "benchmark_modern_align_v1"
    tasks = []
    results = []
    fixtures = {
        "ffno": [0.0076, 0.0077, 0.0078],
        "transolver": [0.0056, 0.0057, 0.0058],
    }
    for model, values in fixtures.items():
        for seed, value in enumerate(values):
            run_id = f"{model}-{seed}"
            overrides = {"model.name": model, "seed": str(seed)}
            tasks.append({"logical_run_id": run_id, "planned_overrides": overrides})
            results.append(
                {
                    "logical_run_id": run_id,
                    "model_name": model,
                    "relative_l2": value,
                    "param_count": 1_000_000 if model == "ffno" else 2_800_000,
                    "_overrides": overrides,
                }
            )
    _write(namespace / "campaign_manifest.json", {"tasks": tasks})
    _write(namespace / "aggregated_results.json", results)
    rows = alignment_rows(namespace)
    rendered = render_alignment_table(rows)
    assert len(rows) == 2
    assert all(row["status"].startswith("对齐") for row in rows)
    assert "0.0077" in rendered
    assert "0.0057" in rendered
    assert "不是原 F-FNO 论文结果" in rendered
