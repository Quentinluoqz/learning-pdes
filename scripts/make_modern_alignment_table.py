#!/usr/bin/env python3
"""Render the T5 official-Darcy F-FNO/Transolver alignment table."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Mapping, Sequence

PUBLISHED = {
    # The original F-FNO paper did not run Darcy. This cross-paper baseline is
    # retained because it is the only published value on the exact 85x85 FNO
    # Darcy benchmark; the limitation is printed in every generated table.
    "ffno": {
        "value": 0.0077,
        "source": "Wu et al. (Transolver, 2024), Table 2 baseline",
    },
    "transolver": {
        "value": 0.0057,
        "source": "Wu et al. (Transolver, 2024), Table 2",
    },
}


def _load(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _status(deviation: float) -> str:
    if deviation <= 15.0:
        return "对齐（≤15%）"
    if deviation <= 50.0:
        return "部分对齐，需解释（15–50%）"
    return "未对齐，必须解释（>50%）"


def _explanation(model: str, deviation: float) -> str:
    if deviation <= 15.0:
        return "达到预声明阈值。"
    if model == "ffno":
        return (
            "原 F-FNO 论文/仓库没有 Darcy 配置或结果；0.0077 是 Transolver 论文的"
            "跨论文 baseline。这里使用 F-FNO 原仓库 24-layer regular-grid recipe，且"
            "沿用 T4 的 100 个测试样本，因此不是作者提供的同配置复现。"
        )
    return (
        "本项目沿用 T4 的 100-test 对账 split，而 Transolver 发布代码使用 200-test；"
        "模型是无 einops/timm 的纯 torch 结构重写。偏差还应结合 derivative loss、"
        "边界差分和三 seed 原始曲线审计，不能仅以单次最好值替代。"
    )


def alignment_rows(namespace_dir: Path) -> list[dict[str, Any]]:
    aggregate = _load(namespace_dir / "aggregated_results.json")
    manifest = _load(namespace_dir / "campaign_manifest.json")
    if not isinstance(aggregate, list) or not isinstance(manifest, Mapping):
        return []
    tasks = manifest.get("tasks")
    if not isinstance(tasks, list) or len(aggregate) != len(tasks):
        return []
    overrides = {
        str(task.get("logical_run_id")): task.get("planned_overrides", {})
        for task in tasks
        if isinstance(task, Mapping)
    }
    grouped: dict[str, list[tuple[int, float, int | None]]] = defaultdict(list)
    for row in aggregate:
        if not isinstance(row, Mapping):
            return []
        model = str(row.get("model_name") or "")
        run_id = str(row.get("logical_run_id") or "")
        planned = row.get("_overrides") or overrides.get(run_id, {})
        if model not in PUBLISHED or not isinstance(planned, Mapping):
            continue
        try:
            seed = int(planned["seed"])
            metric = float(row["relative_l2"])
            params = int(row["param_count"]) if row.get("param_count") is not None else None
        except (KeyError, TypeError, ValueError):
            return []
        if not math.isfinite(metric):
            return []
        grouped[model].append((seed, metric, params))

    result: list[dict[str, Any]] = []
    for model in ("ffno", "transolver"):
        values = grouped.get(model, [])
        if len(values) != 3 or {seed for seed, _, _ in values} != {0, 1, 2}:
            return []
        metrics = [metric for _, metric, _ in values]
        published = float(PUBLISHED[model]["value"])
        observed = mean(metrics)
        deviation = abs(observed - published) / published * 100.0
        params = [value for _, _, value in values if value is not None]
        result.append(
            {
                "model": model,
                "mean": observed,
                "std": stdev(metrics),
                "n": 3,
                "published": published,
                "deviation_percent": deviation,
                "status": _status(deviation),
                "source": PUBLISHED[model]["source"],
                "param_count": int(round(mean(params))) if params else None,
                "explanation": _explanation(model, deviation),
            }
        )
    return result


def render_alignment_table(rows: Sequence[Mapping[str, Any]]) -> str:
    if not rows:
        return (
            "**未运行/未执行。** 缺少 `benchmark_modern_align_v1` 的完整 6-run "
            "manifest/aggregate；不填充估计结果。"
        )
    lines = [
        "| 架构 | 我们的 relative L2（n=3） | 论文发表值 | 偏差 | 判定 | 参数量 | 来源与解释 |",
        "|---|---:|---:|---:|---|---:|---|",
    ]
    for row in rows:
        params = f"{int(row['param_count']):,}" if row.get("param_count") is not None else "—"
        detail = f"{row['source']}。{row['explanation']}".replace("|", "\\|")
        lines.append(
            f"| {row['model']} | {row['mean']:.6f} ± {row['std']:.6f} | "
            f"{row['published']:.4f} | {row['deviation_percent']:.1f}% | "
            f"{row['status']} | {params} | {detail} |"
        )
    lines.append("\n阈值预先固定为：≤15% 对齐，15–50% 部分对齐并解释，>50% 必须书面解释。")
    lines.append(
        "F-FNO 的 0.0077 不是原 F-FNO 论文结果，而是 Transolver 论文 Table 2 "
        "在同一标准 Darcy benchmark 上公布的 baseline；因此它是跨论文对账，不冒充"
        "作者原生复现。"
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--namespace-dir", type=Path, default=Path("results/benchmark_modern_align_v1")
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    text = render_alignment_table(alignment_rows(args.namespace_dir))
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
