#!/usr/bin/env python3
"""Fit and plot empirical FNO scaling laws from a strict T6 campaign.

The analysis accepts only an exact 5-width x 3-data-size x 3-seed matrix whose
aggregate and GPU-hour ledger are both bound to the frozen campaign manifest.
It writes static figures, a machine-readable fit summary, and the technical
Markdown report requested by T6.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.stats import fit_power_law  # noqa: E402

EXPECTED_WIDTH_MODES = {8: 4, 16: 5, 32: 6, 64: 7, 128: 8}
EXPECTED_N_TRAIN = (100, 300, 1000)
EXPECTED_SEEDS = (0, 1, 2)
EXPECTED_RUNS = len(EXPECTED_WIDTH_MODES) * len(EXPECTED_N_TRAIN) * len(EXPECTED_SEEDS)
DEFAULT_BUDGET_GPU_HOURS = 8.0

WIDTH_COLORS = {
    8: "#2F6B9A",
    16: "#C49A2C",
    32: "#D9792B",
    64: "#6D7F35",
    128: "#B45A7A",
}
WIDTH_MARKERS = {8: "o", 16: "s", 32: "^", 64: "D", 128: "P"}
DATA_COLORS = {100: "#2F6B9A", 300: "#D9792B", 1000: "#6D7F35"}

LITERATURE_URL = (
    "https://proceedings.neurips.cc/paper_files/paper/2023/"
    "hash/e15790966a4a9d85d688635c88ee6d8a-Abstract-Conference.html"
)


def _load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read required JSON artifact {path}: {exc}") from exc


def _positive_float(value: Any, *, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be numeric, got {value!r}") from exc
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{label} must be finite and positive, got {value!r}")
    return number


def _override(row: Mapping[str, Any], key: str) -> str:
    overrides = row.get("_overrides")
    if not isinstance(overrides, Mapping) or key not in overrides:
        raise ValueError(f"Aggregated result is missing override {key!r}")
    return str(overrides[key])


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#333333",
            "axes.labelcolor": "#222222",
            "axes.titlecolor": "#222222",
            "axes.grid": True,
            "grid.color": "#D9D9D9",
            "grid.alpha": 0.55,
            "grid.linewidth": 0.7,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "legend.frameon": False,
            "xtick.color": "#333333",
            "ytick.color": "#333333",
        }
    )


def load_campaign_records(
    namespace_dir: Path,
    *,
    metric: str = "relative_l2",
    budget_gpu_hours: float = DEFAULT_BUDGET_GPU_HOURS,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load and validate the exact manifest/aggregate/ledger evidence chain."""
    manifest = _load_json(namespace_dir / "campaign_manifest.json")
    aggregated = _load_json(namespace_dir / "aggregated_results.json")
    ledger = _load_json(namespace_dir / "compute_ledger.json")
    if not isinstance(manifest, Mapping):
        raise ValueError("campaign_manifest.json must contain an object")
    if not isinstance(aggregated, list):
        raise ValueError("aggregated_results.json must contain a list")
    if not isinstance(ledger, Mapping) or not isinstance(ledger.get("runs"), list):
        raise ValueError("compute_ledger.json must contain a runs list")
    if manifest.get("experiment_name") != namespace_dir.name:
        raise ValueError(
            f"Manifest namespace {manifest.get('experiment_name')!r} does not "
            f"match {namespace_dir.name!r}"
        )
    manifest_hash = str(manifest.get("manifest_sha256") or "")
    if not manifest_hash or ledger.get("manifest_sha256") != manifest_hash:
        raise ValueError("Compute ledger is not bound to the campaign manifest hash")

    tasks = manifest.get("tasks")
    if not isinstance(tasks, list) or len(tasks) != EXPECTED_RUNS:
        raise ValueError(f"Campaign manifest must contain exactly {EXPECTED_RUNS} tasks")
    expected_ids = {
        str(task.get("logical_run_id"))
        for task in tasks
        if isinstance(task, Mapping) and task.get("logical_run_id")
    }
    if len(expected_ids) != EXPECTED_RUNS:
        raise ValueError("Campaign manifest logical run IDs are missing or duplicated")

    ledger_by_run: dict[str, dict[str, Any]] = {}
    for raw in ledger["runs"]:
        if not isinstance(raw, Mapping):
            raise ValueError("Compute ledger contains a non-object run row")
        run_id = str(raw.get("run_id") or "")
        if not run_id or run_id in ledger_by_run:
            raise ValueError(f"Compute ledger has a missing/duplicate run_id: {run_id!r}")
        if raw.get("gpu_accounting_status") != "verified_gpu":
            raise ValueError(f"Run {run_id} lacks verified GPU accounting")
        ledger_by_run[run_id] = dict(raw)
    if set(ledger_by_run) != expected_ids:
        raise ValueError("Compute ledger run IDs do not exactly match the campaign manifest")

    aggregate_by_run: dict[str, Mapping[str, Any]] = {}
    for raw in aggregated:
        if not isinstance(raw, Mapping):
            raise ValueError("Aggregate contains a non-object result row")
        run_id = str(raw.get("logical_run_id") or raw.get("run_id") or "")
        if not run_id or run_id in aggregate_by_run:
            raise ValueError(f"Aggregate has a missing/duplicate logical run ID: {run_id!r}")
        aggregate_by_run[run_id] = raw
    if set(aggregate_by_run) != expected_ids:
        raise ValueError("Aggregate run IDs do not exactly match the campaign manifest")

    records: list[dict[str, Any]] = []
    seen_cells: set[tuple[int, int, int]] = set()
    for run_id in sorted(expected_ids):
        row = aggregate_by_run[run_id]
        width = int(_override(row, "model.width"))
        modes = int(_override(row, "model.modes"))
        n_train = int(_override(row, "data.n_train"))
        seed = int(_override(row, "seed"))
        if EXPECTED_WIDTH_MODES.get(width) != modes:
            raise ValueError(f"Unexpected width/modes tier: width={width}, modes={modes}")
        if n_train not in EXPECTED_N_TRAIN or seed not in EXPECTED_SEEDS:
            raise ValueError(f"Unexpected data/seed cell: n_train={n_train}, seed={seed}")
        cell = (width, n_train, seed)
        if cell in seen_cells:
            raise ValueError(f"Duplicate scaling-law cell {cell}")
        seen_cells.add(cell)
        records.append(
            {
                "run_id": run_id,
                "width": width,
                "modes": modes,
                "n_train": n_train,
                "seed": seed,
                "param_count": int(_positive_float(row.get("param_count"), label="param_count")),
                "error": _positive_float(row.get(metric), label=metric),
                "gpu_hours": _positive_float(
                    ledger_by_run[run_id].get("gpu_hours"), label="gpu_hours"
                ),
            }
        )
    if len(seen_cells) != EXPECTED_RUNS:
        raise ValueError(f"Expected {EXPECTED_RUNS} unique cells, found {len(seen_cells)}")

    total_gpu_hours = float(sum(row["gpu_hours"] for row in records))
    ledger_total = _positive_float(
        (ledger.get("totals") or {}).get("total_gpu_hours"), label="ledger total_gpu_hours"
    )
    if not math.isclose(total_gpu_hours, ledger_total, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError(
            f"Ledger total {ledger_total} does not equal summed run cost {total_gpu_hours}"
        )
    if total_gpu_hours > budget_gpu_hours:
        raise ValueError(
            f"Actual campaign cost {total_gpu_hours:.6f} GPU hours exceeds the "
            f"{budget_gpu_hours:.3f} GPU-hour budget"
        )
    metadata = {
        "namespace": namespace_dir.name,
        "manifest_sha256": manifest_hash,
        "metric": metric,
        "n_runs": len(records),
        "total_gpu_hours": total_gpu_hours,
        "budget_gpu_hours": budget_gpu_hours,
        "within_budget": True,
    }
    return records, metadata


def aggregate_cells(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate seed replicates into the 15 width/data cells."""
    grouped: dict[tuple[int, int], list[Mapping[str, Any]]] = defaultdict(list)
    for row in records:
        grouped[(int(row["width"]), int(row["n_train"]))].append(row)

    cells: list[dict[str, Any]] = []
    for (width, n_train), rows in sorted(grouped.items()):
        if len(rows) != len(EXPECTED_SEEDS) or {int(row["seed"]) for row in rows} != set(
            EXPECTED_SEEDS
        ):
            raise ValueError(f"Cell width={width}, n_train={n_train} is not an exact n=3 seed set")
        modes = {int(row["modes"]) for row in rows}
        params = {int(row["param_count"]) for row in rows}
        if modes != {EXPECTED_WIDTH_MODES[width]} or len(params) != 1:
            raise ValueError(
                f"Cell width={width}, n_train={n_train} changes model capacity across seeds"
            )
        errors = np.asarray([float(row["error"]) for row in rows], dtype=float)
        gpu_hours = np.asarray([float(row["gpu_hours"]) for row in rows], dtype=float)
        cells.append(
            {
                "width": width,
                "modes": next(iter(modes)),
                "n_train": n_train,
                "param_count": next(iter(params)),
                "n": int(errors.size),
                "error_mean": float(np.mean(errors)),
                "error_std": float(np.std(errors, ddof=1)),
                "gpu_hours_mean": float(np.mean(gpu_hours)),
                "gpu_hours_std": float(np.std(gpu_hours, ddof=1)),
                "gpu_hours_sum": float(np.sum(gpu_hours)),
            }
        )
    if len(cells) != len(EXPECTED_WIDTH_MODES) * len(EXPECTED_N_TRAIN):
        raise ValueError(f"Expected 15 aggregated cells, found {len(cells)}")
    return cells


def fit_scaling_matrix(cells: Sequence[Mapping[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Fit alpha by data size and beta by width using seed-mean errors."""
    alpha_fits: list[dict[str, Any]] = []
    for n_train in EXPECTED_N_TRAIN:
        rows = sorted(
            (row for row in cells if int(row["n_train"]) == n_train),
            key=lambda row: int(row["param_count"]),
        )
        fit = fit_power_law(
            [float(row["param_count"]) for row in rows],
            [float(row["error_mean"]) for row in rows],
        )
        alpha_fits.append({"n_train": n_train, "alpha": fit["exponent"], **fit})

    beta_fits: list[dict[str, Any]] = []
    for width, modes in EXPECTED_WIDTH_MODES.items():
        rows = sorted(
            (row for row in cells if int(row["width"]) == width),
            key=lambda row: int(row["n_train"]),
        )
        fit = fit_power_law(
            [float(row["n_train"]) for row in rows],
            [float(row["error_mean"]) for row in rows],
        )
        beta_fits.append({"width": width, "modes": modes, "beta": fit["exponent"], **fit})
    return {"alpha_fits": alpha_fits, "beta_fits": beta_fits}


def pareto_front(cells: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Return cells not dominated in three-seed GPU-hours and mean error."""
    ordered = sorted(
        (dict(row) for row in cells),
        key=lambda row: (float(row["gpu_hours_sum"]), float(row["error_mean"])),
    )
    frontier: list[dict[str, Any]] = []
    best_error = math.inf
    for row in ordered:
        error = float(row["error_mean"])
        if error < best_error:
            frontier.append(row)
            best_error = error
    return frontier


def _save_figure(fig: plt.Figure, output_dir: Path, stem: str) -> list[Path]:
    paths = []
    for suffix in (".png", ".pdf"):
        path = output_dir / f"{stem}{suffix}"
        fig.savefig(path, dpi=220 if suffix == ".png" else None, bbox_inches="tight")
        paths.append(path)
    plt.close(fig)
    return paths


def plot_parameter_scaling(
    cells: Sequence[Mapping[str, Any]],
    alpha_fits: Sequence[Mapping[str, Any]],
    output_dir: Path,
) -> list[Path]:
    """Plot error versus parameters for the three data-size slices."""
    _configure_style()
    fit_by_n = {int(row["n_train"]): row for row in alpha_fits}
    fig, ax = plt.subplots(figsize=(7.4, 5.2), constrained_layout=True)
    for n_train in EXPECTED_N_TRAIN:
        rows = sorted(
            (row for row in cells if int(row["n_train"]) == n_train),
            key=lambda row: int(row["param_count"]),
        )
        x = np.asarray([float(row["param_count"]) for row in rows])
        y = np.asarray([float(row["error_mean"]) for row in rows])
        yerr = np.asarray([float(row["error_std"]) for row in rows])
        fit = fit_by_n[n_train]
        color = DATA_COLORS[n_train]
        ax.errorbar(
            x,
            y,
            yerr=yerr,
            color=color,
            marker="o",
            markersize=5.5,
            linewidth=1.8,
            capsize=3,
            label=(
                f"n_train={n_train}: alpha={float(fit['alpha']):.3f}, "
                f"R²={float(fit['r_squared']):.3f}"
            ),
        )
        x_fit = np.geomspace(x.min(), x.max(), 200)
        y_fit = float(fit["coefficient"]) * x_fit ** (-float(fit["alpha"]))
        ax.plot(x_fit, y_fit, color=color, linestyle="--", linewidth=1.15, alpha=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Trainable parameters")
    ax.set_ylabel("Held-out relative L2 error")
    ax.set_title("Official Darcy error versus FNO parameter count")
    ax.legend(loc="best", fontsize=8.7)
    ax.grid(True, which="both")
    return _save_figure(fig, output_dir, "error_vs_parameters")


def plot_data_scaling(
    cells: Sequence[Mapping[str, Any]],
    beta_fits: Sequence[Mapping[str, Any]],
    output_dir: Path,
) -> list[Path]:
    """Plot error versus training examples for the five model tiers."""
    _configure_style()
    fit_by_width = {int(row["width"]): row for row in beta_fits}
    fig, ax = plt.subplots(figsize=(7.4, 5.35), constrained_layout=True)
    for width, modes in EXPECTED_WIDTH_MODES.items():
        rows = sorted(
            (row for row in cells if int(row["width"]) == width),
            key=lambda row: int(row["n_train"]),
        )
        x = np.asarray([float(row["n_train"]) for row in rows])
        y = np.asarray([float(row["error_mean"]) for row in rows])
        yerr = np.asarray([float(row["error_std"]) for row in rows])
        fit = fit_by_width[width]
        color = WIDTH_COLORS[width]
        marker = WIDTH_MARKERS[width]
        ax.errorbar(
            x,
            y,
            yerr=yerr,
            color=color,
            marker=marker,
            markersize=5.5,
            linewidth=1.7,
            capsize=3,
            label=(
                f"w={width}, m={modes}: beta={float(fit['beta']):.3f}, "
                f"R²={float(fit['r_squared']):.3f}"
            ),
        )
        x_fit = np.geomspace(x.min(), x.max(), 200)
        y_fit = float(fit["coefficient"]) * x_fit ** (-float(fit["beta"]))
        ax.plot(x_fit, y_fit, color=color, linestyle="--", linewidth=1.0, alpha=0.72)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Training examples")
    ax.set_ylabel("Held-out relative L2 error")
    ax.set_title("Official Darcy error versus training-set size")
    ax.legend(loc="best", fontsize=7.9)
    ax.grid(True, which="both")
    return _save_figure(fig, output_dir, "error_vs_training_data")


def plot_compute_pareto(
    cells: Sequence[Mapping[str, Any]],
    frontier: Sequence[Mapping[str, Any]],
    best: Mapping[str, Any],
    metadata: Mapping[str, Any],
    output_dir: Path,
) -> list[Path]:
    """Plot the ledger-backed error/compute frontier and budget-best tier."""
    _configure_style()
    fig, ax = plt.subplots(figsize=(7.6, 5.35), constrained_layout=True)
    for width, modes in EXPECTED_WIDTH_MODES.items():
        rows = sorted(
            (row for row in cells if int(row["width"]) == width),
            key=lambda row: float(row["gpu_hours_sum"]),
        )
        ax.errorbar(
            [float(row["gpu_hours_sum"]) for row in rows],
            [float(row["error_mean"]) for row in rows],
            yerr=[float(row["error_std"]) for row in rows],
            color=WIDTH_COLORS[width],
            marker=WIDTH_MARKERS[width],
            linestyle="none",
            markersize=6,
            capsize=3,
            label=f"width={width}, modes={modes}",
        )
    front = sorted(frontier, key=lambda row: float(row["gpu_hours_sum"]))
    ax.plot(
        [float(row["gpu_hours_sum"]) for row in front],
        [float(row["error_mean"]) for row in front],
        color="#333333",
        linewidth=1.5,
        linestyle="-",
        label="Pareto frontier",
        zorder=2,
    )
    best_x = float(best["gpu_hours_sum"])
    best_y = float(best["error_mean"])
    ax.scatter(
        [best_x],
        [best_y],
        marker="*",
        s=210,
        facecolor="#FFFFFF",
        edgecolor="#111111",
        linewidth=1.4,
        zorder=5,
    )
    ax.annotate(
        (
            f"budget-best: width={int(best['width'])}, n_train={int(best['n_train'])}\n"
            f"campaign={float(metadata['total_gpu_hours']):.3f}/"
            f"{float(metadata['budget_gpu_hours']):.1f} GPU·h"
        ),
        xy=(best_x, best_y),
        xytext=(12, 18),
        textcoords="offset points",
        fontsize=8.5,
        arrowprops={"arrowstyle": "->", "color": "#333333", "linewidth": 0.9},
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Training compute for three seeds (GPU·h)")
    ax.set_ylabel("Held-out relative L2 error (mean ± sample std, n=3)")
    ax.set_title("Official Darcy error versus ledger-recorded training compute")
    ax.legend(loc="best", fontsize=7.7, ncol=2)
    ax.grid(True, which="both")
    return _save_figure(fig, output_dir, "error_vs_compute_pareto")


def _format_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def render_document(summary: Mapping[str, Any]) -> str:
    """Render the required technical Markdown report from validated results."""
    metadata = summary["campaign"]
    fits = summary["fits"]
    best = summary["budget_best"]
    alpha_rows = [
        [
            str(int(row["n_train"])),
            f"{float(row['alpha']):.4f}",
            f"{float(row['r_squared']):.4f}",
            str(int(row["n_points"])),
        ]
        for row in fits["alpha_fits"]
    ]
    beta_rows = [
        [
            str(int(row["width"])),
            str(int(row["modes"])),
            f"{float(row['beta']):.4f}",
            f"{float(row['r_squared']):.4f}",
            str(int(row["n_points"])),
        ]
        for row in fits["beta_fits"]
    ]
    alpha_values = [float(row["alpha"]) for row in fits["alpha_fits"]]
    beta_values = [float(row["beta"]) for row in fits["beta_fits"]]
    positive_alpha = sum(value > 0 for value in alpha_values)
    positive_beta = sum(value > 0 for value in beta_values)
    best_cell = next(
        row
        for row in summary["cells"]
        if int(row["width"]) == int(best["width"]) and int(row["n_train"]) == int(best["n_train"])
    )
    return f"""# FNO 在官方 Darcy 上的经验缩放律

## 技术摘要

- 45/45 个 manifest 绑定训练完成；每个 width × n_train 单元均为
  seed={{0,1,2}}，误差棒是 sample std（n=3）。
- 模型规模拟合得到 α 范围
  **{min(alpha_values):.4f}–{max(alpha_values):.4f}**；数据规模拟合得到 β 范围
  **{min(beta_values):.4f}–{max(beta_values):.4f}**。所有 R² 均在 log(error) 空间计算。
- 本 campaign 的最终成功账本合计
  **{float(metadata["total_gpu_hours"]):.6f} GPU·h**，不超过
  **{float(metadata["budget_gpu_hours"]):.1f} GPU·h** 护栏。
- 本预算内实测最低平均误差的选择是 **width={int(best["width"])},
  modes={int(best["modes"])}, n_train={int(best["n_train"])}**：relative L2 =
  **{float(best_cell["error_mean"]):.6g} ± {float(best_cell["error_std"]):.3g}**。

## 参数与数据缩放的拟合结果

参数量拟合使用 `error = C × params^(-α)`，每个点先对三个 seed 求均值；
图中的竖向误差棒保留同一单元的 seed 离散度。

{_format_table(["n_train", "α", "log-space R²", "模型档位数"], alpha_rows)}

![误差与参数量](../results/benchmark_scaling_laws_v1/figures/error_vs_parameters.png)

数据量拟合使用 `error = C × n_train^(-β)`；每个 width 只有三个训练集档位，
因此 β 的 R² 只能视作小样本描述量，不能当作外推保证。

{_format_table(["width", "modes", "β", "log-space R²", "数据档位数"], beta_rows)}

![误差与训练数据量](../results/benchmark_scaling_laws_v1/figures/error_vs_training_data.png)

## 账本把精度曲线换算为训练算力

每个散点的横轴是该 width × n_train 单元三个 seed 的最终成功 GPU·h 之和，
纵轴是三 seed 的平均 relative L2；黑线连接不被更低成本且更低误差点支配的
经验帕累托前沿。星号标出总 campaign 仍满足 8 GPU·h 护栏时的最低误差 width 选择。

![误差与训练算力帕累托前沿](../results/benchmark_scaling_laws_v1/figures/error_vs_compute_pareto.png)

## 范围、数据与指标定义

- 数据：Li et al. ICLR 2021 官方分段常数 Darcy，原始 421×421 网格按 stride 5
  下采样到 85×85；训练样本取 smooth1 的前 n_train 个，测试样本取 smooth2 的前 100 个。
- 模型：四层 FNO，width/modes 固定为 8/4、16/5、32/6、64/7、128/8；
  参数量由每个结果 artifact 中的 trainable `param_count` 给出。
- 训练：所有单元固定 500 个精确 epoch、Adam、StepLR(100, 0.5)、batch 20；
  只改变模型档位、训练样本数和训练 seed。
- 指标：100 个 test 样本的 mean sample relative L2；历史 checkpoint 在同一
  test split 上选择，因此曲线是探索性而非独立确认性证据；图表先按单元聚合三个
  seed，再做未加权 log-log OLS。

## 方法、稳健性与局限

拟合在自然对数空间执行；α/β 是回归斜率的相反数，R² 也在同一空间计算。
分析脚本要求 manifest、aggregate 与 compute ledger 的 run ID 完全一致、每单元
恰有三个 seed、所有 GPU·h 为正且账本总额可重算；任一条件不满足就拒绝出图。

主要局限是每条 β 只有三个数据量档位，训练 epoch 没有随模型或数据规模做
compute-optimal 调整，且 width 与 modes 联动，所以 α 描述的是预声明的“模型档位”
而非仅 width 的边际效应。帕累托前沿是本 15 个单元上的经验前沿，不应外推到
8 GPU·h 以外。

## 与文献的定性对照

- **一致：**本实验的正斜率方向覆盖 {positive_alpha}/3 条 α 和
  {positive_beta}/5 条 β；这些切片表明增加模型或数据规模能够降低 PDE surrogate
  误差，与 [Subramanian et al., NeurIPS 2023]({LITERATURE_URL}) 系统考察规模扩大
  带来性能收益的定性方向一致。
- **不一致/不可直接复现：**该文的核心结论来自预训练后微调，且报告更大模型从
  微调中获益更多；本实验是单任务从头训练、固定 epoch 的 FNO，α/β 与 R² 跨切片
  并不等价于那一 transfer-scaling 结论。

## 建议的下一步

只在新增预算获批后扩展 n_train 或训练算力档位；优先增加数据档位而不是仅增加
seed，以便检验三点 β 是否稳定，并用等算力或 IsoFLOP 设计区分参数规模与优化不足。

## 进一步问题

当前结果尚不能回答更长训练是否会改变最优 width、参数与数据的联合可分离幂律
是否成立，以及 F-FNO 是否在相同 GPU·h 下改变帕累托前沿。
"""


def build_artifacts(
    namespace_dir: Path,
    *,
    output_dir: Path,
    document_path: Path,
    metric: str = "relative_l2",
    budget_gpu_hours: float = DEFAULT_BUDGET_GPU_HOURS,
) -> dict[str, Any]:
    """Validate the campaign, fit laws, render plots, and write the report."""
    records, metadata = load_campaign_records(
        namespace_dir, metric=metric, budget_gpu_hours=budget_gpu_hours
    )
    cells = aggregate_cells(records)
    fits = fit_scaling_matrix(cells)
    frontier = pareto_front(cells)
    budget_best = min(cells, key=lambda row: float(row["error_mean"]))

    output_dir.mkdir(parents=True, exist_ok=True)
    figure_paths = {
        "parameters": [
            str(path) for path in plot_parameter_scaling(cells, fits["alpha_fits"], output_dir)
        ],
        "data": [str(path) for path in plot_data_scaling(cells, fits["beta_fits"], output_dir)],
        "compute_pareto": [
            str(path)
            for path in plot_compute_pareto(cells, frontier, budget_best, metadata, output_dir)
        ],
    }
    summary = {
        "schema_version": 1,
        "kind": "empirical_scaling_laws",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "campaign": metadata,
        "cells": cells,
        "fits": fits,
        "pareto_front": frontier,
        "budget_best": dict(budget_best),
        "figures": figure_paths,
        "chart_map": [
            {
                "section": "parameter scaling",
                "question": "How does error change with trainable parameters at fixed n_train?",
                "family": "relationship with uncertainty",
                "artifact": "error_vs_parameters",
                "palette": "hard three-root cap; line/marker plus direct legend labels",
            },
            {
                "section": "data scaling",
                "question": "How does error change with n_train at fixed width/modes?",
                "family": "relationship with uncertainty",
                "artifact": "error_vs_training_data",
                "palette": "five declared width colors plus distinct markers",
            },
            {
                "section": "compute frontier",
                "question": "Which cells minimize error for ledger-recorded GPU hours?",
                "family": "relationship / Pareto",
                "artifact": "error_vs_compute_pareto",
                "palette": "five declared width colors; neutral frontier; star budget optimum",
            },
        ],
    }
    fit_path = output_dir / "scaling_law_fits.json"
    fit_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    document_path.parent.mkdir(parents=True, exist_ok=True)
    document_path.write_text(render_document(summary), encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--namespace-dir", type=Path, default=Path("results/benchmark_scaling_laws_v1")
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--document", type=Path, default=Path("docs/scaling_laws.md"))
    parser.add_argument("--metric", default="relative_l2")
    parser.add_argument("--budget-gpu-hours", type=float, default=DEFAULT_BUDGET_GPU_HOURS)
    args = parser.parse_args(argv)
    namespace_dir = args.namespace_dir.resolve()
    output_dir = args.output_dir.resolve() if args.output_dir else namespace_dir / "figures"
    summary = build_artifacts(
        namespace_dir,
        output_dir=output_dir,
        document_path=args.document.resolve(),
        metric=args.metric,
        budget_gpu_hours=args.budget_gpu_hours,
    )
    campaign = summary["campaign"]
    print(
        f"Wrote scaling-law fits and figures to {output_dir}; "
        f"actual cost={campaign['total_gpu_hours']:.6f}/"
        f"{campaign['budget_gpu_hours']:.1f} GPU h"
    )
    print(f"Wrote {args.document.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
