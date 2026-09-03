"""Pure Markdown-table renderers for experiment reports.

The functions in this module deliberately know nothing about files, pandas, or
templates.  Callers pass already validated dictionaries and receive Markdown
text, which keeps report assembly easy to test and audit.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


def _cell(value: Any) -> str:
    """Return one escaped Markdown table cell."""
    if value is None:
        return "—"
    return str(value).replace("\\", "\\\\").replace("|", "\\|").replace("\n", "<br>")


def _markdown_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    """Render a deterministic GitHub-flavoured Markdown table."""
    header = "| " + " | ".join(_cell(value) for value in headers) + " |"
    separator = "|" + "|".join("---" for _ in headers) + "|"
    body = ["| " + " | ".join(_cell(value) for value in row) + " |" for row in rows]
    return "\n".join([header, separator, *body])


def _number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _format_scalar(value: Any, *, digits: int = 4) -> str:
    number = _number(value)
    if number is None:
        return "—"
    return f"{number:.{digits}g}"


def _format_mean_std(
    mean: Any,
    std: Any,
    n: Any,
    *,
    digits: int = 4,
    unit: str = "",
) -> str:
    """Format a grouped metric, degrading honestly for a single seed.

    ``group_metrics`` reports ``std=None`` for a one-run group.  In that case
    the table shows a scalar and its sample count instead of inventing a zero
    uncertainty interval.
    """
    mean_number = _number(mean)
    if mean_number is None:
        return "—"
    n_text = f" (n={int(n)})" if _number(n) is not None else ""
    mean_text = f"{mean_number:.{digits}g}{unit}"
    std_number = _number(std)
    if std_number is None:
        return f"{mean_text}{n_text}"
    return f"{mean_text} ± {std_number:.{digits}g}{unit}{n_text}"


def baseline_table(rows: Sequence[Mapping[str, Any]]) -> str:
    """Render the non-collapsed schema-v2 PDE-by-model accuracy table."""
    rendered: list[list[str]] = []
    for row in rows:
        pde = row.get("pde", row.get("data.pde", "—"))
        model = row.get("model", row.get("model.name", "—"))
        param_count = _number(row.get("param_count"))
        rendered.append(
            [
                str(pde),
                str(model),
                _format_mean_std(row.get("mean"), row.get("std"), row.get("n")),
                f"{int(round(param_count)):,}" if param_count is not None else "—",
                _format_mean_std(
                    row.get("train_time_mean"),
                    row.get("train_time_std"),
                    row.get("train_time_n", row.get("n")),
                    digits=3,
                    unit=" s",
                ),
            ]
        )
    return _markdown_table(["PDE", "模型", "Relative L2", "参数量", "训练时长"], rendered)


def baseline_failure_table(rows: Sequence[Mapping[str, Any]]) -> str:
    """Render baseline groups rejected by the result-health gate."""
    rendered: list[list[str]] = []
    for row in rows:
        pde = row.get("pde", row.get("data.pde", "—"))
        model = row.get("model", row.get("model.name", "—"))
        best_epochs = row.get("best_epochs")
        if isinstance(best_epochs, Sequence) and not isinstance(best_epochs, (str, bytes)):
            best_text = ", ".join(str(int(epoch)) for epoch in best_epochs)
        else:
            best_text = "—"
        planned_epochs = _number(row.get("planned_epochs"))
        epoch_text = (
            f"{best_text} / {int(planned_epochs)}" if planned_epochs is not None else best_text
        )
        rendered.append(
            [
                str(pde),
                str(model),
                _format_mean_std(row.get("mean"), row.get("std"), row.get("n")),
                epoch_text,
                "训练塌缩（排除排名）",
            ]
        )
    return _markdown_table(
        ["PDE", "模型", "Relative L2", "best epoch / 计划", "审计结论"],
        rendered,
    )


def ablation_table(rows: Sequence[Mapping[str, Any]]) -> str:
    """Render the AMP/compile 2x2 throughput ablation."""
    rendered: list[list[str]] = []
    for row in rows:
        compile_requested = bool(row.get("compile", row.get("compile_requested", False)))
        active = row.get("compile_active")
        rendered.append(
            [
                "on" if bool(row.get("amp")) else "off",
                "on" if compile_requested else "off",
                "是" if active is True else "否" if active is False else "不适用",
                _format_scalar(row.get("samples_per_sec"), digits=6),
                (
                    f"{float(row['speedup_vs_baseline_percent']):+.2f}%"
                    if _number(row.get("speedup_vs_baseline_percent")) is not None
                    else "—"
                ),
            ]
        )
    return _markdown_table(
        ["AMP", "compile", "compile_active", "samples/s", "相对 eager"], rendered
    )


def ledger_table(rows: Sequence[Mapping[str, Any]]) -> str:
    """Render one compact row per compute-ledger namespace."""
    rendered: list[list[str]] = []
    for row in rows:
        utilization = _number(row.get("avg_gpu_utilization"))
        gpu_hours = _number(row.get("total_gpu_hours"))
        rendered.append(
            [
                str(row.get("namespace", row.get("experiment", "—"))),
                str(row.get("n_runs", "—")),
                f"{gpu_hours:.6f}" if gpu_hours is not None else "—",
                f"{utilization:.2f}%" if utilization is not None else "—",
                str(row.get("status", "complete")),
            ]
        )
    return _markdown_table(["Namespace", "作业数", "GPU·h", "平均 GPU 利用率", "状态"], rendered)


def failure_distribution_table(
    counts: Mapping[str, Any] | Sequence[Mapping[str, Any]],
) -> str:
    """Render failure-class counts from ledger-derived dictionaries."""
    if isinstance(counts, Mapping):
        rows = [
            {"failure_class": failure_class, "count": count}
            for failure_class, count in counts.items()
        ]
    else:
        rows = list(counts)
    rendered = [
        [str(row.get("failure_class", "UNKNOWN")), str(int(row.get("count", 0)))]
        for row in sorted(rows, key=lambda item: str(item.get("failure_class", "")))
    ]
    return _markdown_table(["FailureClass", "台账记录数"], rendered)


__all__ = [
    "ablation_table",
    "baseline_failure_table",
    "baseline_table",
    "failure_distribution_table",
    "ledger_table",
]
