#!/usr/bin/env python3
"""Build an auditable literature-alignment table from campaign artifacts.

The command compares the official-data campaign under
``results/benchmark_official_alignment_v1`` with row-level published values in
``docs/benchmark_provenance.md``.  Missing, partial, or malformed artifacts are
reported explicitly; this script never estimates a missing result.

Published-value table contract
------------------------------
The Markdown provenance file may contain other prose and tables.  An eligible
benchmark table uses these columns (case-insensitive)::

    benchmark_id | pde | model | resolution | metric | published_value |
    alignment_eligible | source_locator | notes

Only rows whose ``alignment_eligible`` value is true are comparison targets.
The parser also accepts common Chinese/English aliases for these columns and a
JSON document containing a top-level ``benchmarks`` or ``references`` list.

Written explanations for deviations above 50 percent can be supplied in
``results/benchmark_official_alignment_v1/alignment_explanations.json`` as either a
``{benchmark_id: explanation}`` mapping or a list of objects with
``benchmark_id`` and ``explanation`` fields.  ``--reason ID=TEXT`` overrides
that sidecar.  A missing mandatory explanation is rendered loudly and makes
the command exit with status 2 after writing the document.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS = Path("results/benchmark_official_alignment_v1")
DEFAULT_PROVENANCE = Path("docs/benchmark_provenance.md")
DEFAULT_OUTPUT = Path("docs/benchmark_alignment.md")
DEFAULT_EXPLANATIONS = Path("results/benchmark_official_alignment_v1/alignment_explanations.json")

ALIGNMENT_THRESHOLD_PERCENT = 15.0
PARTIAL_ALIGNMENT_THRESHOLD_PERCENT = 50.0


@dataclass(frozen=True)
class BenchmarkReference:
    """One published benchmark value with row-level provenance."""

    benchmark_id: str
    pde: str
    model: str
    resolution: int | None
    metric: str
    published_value: float | None
    alignment_eligible: bool = True
    source_locator: str = ""
    notes: str = ""


@dataclass(frozen=True)
class ObservedMetric:
    """One grouped metric from the official-data campaign."""

    pde: str
    model: str
    resolution: int | None
    metric: str
    mean: float
    std: float | None
    n: int
    source: str


@dataclass(frozen=True)
class AlignmentRow:
    """A published/observed pair ready for Markdown rendering."""

    reference: BenchmarkReference
    observed: ObservedMetric | None
    deviation_percent: float | None
    status: str
    explanation: str

    @property
    def missing_mandatory_explanation(self) -> bool:
        return (
            self.deviation_percent is not None
            and self.deviation_percent > PARTIAL_ALIGNMENT_THRESHOLD_PERCENT + 1e-12
            and not self.explanation.strip()
        )


def _load_json(path: Path) -> Any | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None


def _finite_number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str):
        cleaned = value.strip().replace(",", "")
        match = re.search(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?", cleaned)
        if match is None:
            return None
        value = match.group(0)
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _positive_int(value: Any) -> int | None:
    number = _finite_number(value)
    if number is None or number <= 0 or not number.is_integer():
        return None
    return int(number)


def _normalise_token(value: Any) -> str:
    text = str(value or "").strip().lower()
    text = re.sub(r"[`*_]", "", text)
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", text)


def canonical_pde(value: Any) -> str:
    """Map official-loader and prose names to stable scientific PDE names."""
    token = _normalise_token(value)
    if "darcy" in token:
        return "darcy_2d"
    if "burger" in token:
        return "burgers_1d"
    if "navierstokes" in token or "ns2d" in token:
        return "navier_stokes_2d"
    return str(value or "unknown").strip().lower().replace("-", "_")


def canonical_model(value: Any) -> str:
    token = _normalise_token(value)
    if token.startswith("fno") or "fourierneuraloperator" in token:
        return "fno"
    return str(value or "unknown").strip().lower().replace("-", "_")


def canonical_metric(value: Any) -> str:
    token = _normalise_token(value)
    if "relativel2" in token or "meansamplerelativel2" in token or token == "rell2":
        return "relative_l2"
    return str(value or "relative_l2").strip().lower().replace("-", "_")


def _parse_resolution(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return _positive_int(value)
    text = str(value).strip().replace(",", "")
    square = re.findall(r"(\d+)\s*[x×]\s*\1", text, flags=re.IGNORECASE)
    if square:
        return int(square[-1])
    numbers = re.findall(r"\d+", text)
    return int(numbers[-1]) if numbers else None


def _parse_bool(value: Any, *, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    token = _normalise_token(value)
    if token in {"true", "yes", "y", "1", "是", "eligible", "对齐"}:
        return True
    if token in {"false", "no", "n", "0", "否", "ineligible", "不对齐"}:
        return False
    return default


def _first(mapping: Mapping[str, Any], names: Iterable[str], default: Any = None) -> Any:
    for name in names:
        if name in mapping:
            value = mapping[name]
            if value is not None and value != "":
                return value
    return default


def _reference_from_mapping(
    raw: Mapping[str, Any],
    *,
    index: int,
    context: str = "",
) -> BenchmarkReference | None:
    normalised = {_normalise_token(key): value for key, value in raw.items()}
    # Provenance documents also contain protocol, architecture, and artifact
    # tables with PDE columns. Only a table that declares a benchmark ID or a
    # published-value column belongs to the machine-readable target ledger.
    if not {
        "benchmarkid",
        "基准id",
        "基准编号",
        "publishedvalue",
        "publishederror",
        "referencevalue",
        "reportedvalue",
        "论文值",
        "发表值",
        "文献值",
    }.intersection(normalised):
        return None

    pde_raw = _first(normalised, ("pde", "dataset", "数据集", "方程"), context)
    pde = canonical_pde(pde_raw)
    if pde == "unknown":
        return None
    model = canonical_model(_first(normalised, ("model", "模型", "architecture"), "fno"))
    resolution = _parse_resolution(
        _first(
            normalised,
            ("resolution", "targetresolution", "evalresolution", "grid", "分辨率"),
        )
    )
    metric = canonical_metric(_first(normalised, ("metric", "指标", "errormetric"), "relative_l2"))
    published = _finite_number(
        _first(
            normalised,
            (
                "publishedvalue",
                "publishederror",
                "referencevalue",
                "reportedvalue",
                "论文值",
                "发表值",
                "文献值",
            ),
        )
    )
    benchmark_id = str(_first(normalised, ("benchmarkid", "id", "基准id", "基准编号"), "")).strip()
    if not benchmark_id:
        suffix = f"res{resolution}" if resolution is not None else f"row{index}"
        benchmark_id = f"published_{pde}_{model}_{suffix}"
    eligible = _parse_bool(
        _first(normalised, ("alignmenteligible", "eligible", "可对齐"), True),
        default=True,
    )
    source = str(
        _first(
            normalised,
            ("sourcelocator", "source", "provenance", "citation", "出处", "来源"),
            "",
        )
    ).strip()
    notes = str(_first(normalised, ("notes", "note", "备注", "说明"), "")).strip()
    return BenchmarkReference(
        benchmark_id=benchmark_id,
        pde=pde,
        model=model,
        resolution=resolution,
        metric=metric,
        published_value=published,
        alignment_eligible=eligible,
        source_locator=source,
        notes=notes,
    )


def _split_markdown_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|") and not stripped.endswith(r"\|"):
        stripped = stripped[:-1]
    cells = re.split(r"(?<!\\)\|", stripped)
    return [cell.strip().replace(r"\|", "|") for cell in cells]


def _is_separator_row(cells: Sequence[str]) -> bool:
    return bool(cells) and all(re.fullmatch(r":?-{3,}:?", cell.strip()) for cell in cells)


def _markdown_reference_rows(text: str) -> list[tuple[dict[str, str], str]]:
    lines = text.splitlines()
    rows: list[tuple[dict[str, str], str]] = []
    index = 0
    while index + 1 < len(lines):
        if "|" not in lines[index] or "|" not in lines[index + 1]:
            index += 1
            continue
        headers = _split_markdown_row(lines[index])
        separator = _split_markdown_row(lines[index + 1])
        if len(headers) != len(separator) or not _is_separator_row(separator):
            index += 1
            continue
        context = "\n".join(lines[max(0, index - 5) : index])
        index += 2
        while index < len(lines) and "|" in lines[index]:
            cells = _split_markdown_row(lines[index])
            if len(cells) == len(headers):
                rows.append((dict(zip(headers, cells)), context))
            index += 1
    return rows


def load_references(path: Path) -> list[BenchmarkReference]:
    """Load row-level references from JSON or Markdown, tolerating absence."""
    references: list[BenchmarkReference] = []
    if path.suffix.lower() == ".json":
        payload = _load_json(path)
        if isinstance(payload, dict):
            payload = payload.get("benchmarks", payload.get("references", []))
        if isinstance(payload, list):
            for index, raw in enumerate(payload, start=1):
                if isinstance(raw, Mapping):
                    reference = _reference_from_mapping(raw, index=index)
                    if reference is not None:
                        references.append(reference)
    else:
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            text = ""
        for index, (raw, context) in enumerate(_markdown_reference_rows(text), start=1):
            reference = _reference_from_mapping(raw, index=index, context=context)
            if reference is not None:
                references.append(reference)

    deduplicated: list[BenchmarkReference] = []
    seen: set[str] = set()
    for reference in references:
        if reference.benchmark_id in seen:
            continue
        seen.add(reference.benchmark_id)
        deduplicated.append(reference)
    return deduplicated


def _nested_mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _raw_dataset_pde(row: Mapping[str, Any]) -> str:
    """Return the dataset registry key before scientific-name canonicalization."""
    overrides: dict[str, Any] = {}
    for field in ("overrides", "planned_overrides", "_overrides"):
        overrides.update(_nested_mapping(row.get(field)))
    signature = _nested_mapping(row.get("data_signature"))
    return str(
        overrides.get("data.pde")
        or row.get("data.pde")
        or row.get("pde")
        or signature.get("pde")
        or ""
    ).strip()


def _result_metadata(row: Mapping[str, Any]) -> tuple[str, str, int | None]:
    overrides: dict[str, Any] = {}
    for field in ("overrides", "planned_overrides", "_overrides"):
        overrides.update(_nested_mapping(row.get(field)))
    signature = _nested_mapping(row.get("data_signature"))
    protocol = _nested_mapping(_nested_mapping(row.get("scaling_protocol")).get("data"))
    pde = canonical_pde(_raw_dataset_pde(row))
    model = canonical_model(
        _first(
            overrides,
            ("model.name",),
            row.get("model.name") or row.get("model_name") or row.get("model"),
        )
    )
    resolution = None
    for value in (
        signature.get("resolution"),
        overrides.get("data.resolution"),
        row.get("data.resolution"),
        row.get("resolution"),
        protocol.get("resolution"),
    ):
        resolution = _parse_resolution(value)
        if resolution is not None:
            break
    return pde, model, resolution


def _metric_value(row: Mapping[str, Any], metric: str) -> float | None:
    value = row.get(metric)
    if value is None:
        value = _nested_mapping(row.get("metrics")).get(metric)
    number = _finite_number(value)
    return number if number is not None and number >= 0 else None


def _raw_result_rows(results_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    aggregated = _load_json(results_dir / "aggregated_results.json")
    if isinstance(aggregated, dict):
        aggregated = aggregated.get("results")
    if isinstance(aggregated, list):
        rows.extend(dict(row) for row in aggregated if isinstance(row, Mapping))
        # A finalized campaign aggregate is the authoritative task set. Do not
        # append stale, retried, or unplanned run directories to its means.
        return rows

    seen: set[str] = set()
    if results_dir.is_dir():
        for path in sorted(results_dir.glob("*/results.json")):
            payload = _load_json(path)
            if not isinstance(payload, Mapping):
                continue
            run_id = str(payload.get("logical_run_id") or payload.get("run_id") or path.parent)
            if run_id in seen:
                continue
            seen.add(run_id)
            rows.append(dict(payload))
    return rows


def _group_raw_rows(rows: Sequence[Mapping[str, Any]], *, source: str) -> list[ObservedMetric]:
    groups: dict[tuple[str, str, int | None, str], list[float]] = {}
    official_only = any(_raw_dataset_pde(row).endswith("_official") for row in rows)
    for row in rows:
        if official_only and not _raw_dataset_pde(row).endswith("_official"):
            # exp_j intentionally includes a synthetic Darcy arm at the same
            # resolution. It belongs in data-gap diagnosis, never in the
            # literature mean for the official MAT protocol.
            continue
        value = _metric_value(row, "relative_l2")
        if value is None:
            continue
        pde, model, resolution = _result_metadata(row)
        key = (pde, model, resolution, "relative_l2")
        groups.setdefault(key, []).append(value)

    observed: list[ObservedMetric] = []
    for (pde, model, resolution, metric), values in sorted(
        groups.items(), key=lambda item: (item[0][0], item[0][1], item[0][2] or -1)
    ):
        observed.append(
            ObservedMetric(
                pde=pde,
                model=model,
                resolution=resolution,
                metric=metric,
                mean=statistics.fmean(values),
                std=statistics.stdev(values) if len(values) >= 2 else None,
                n=len(values),
                source=source,
            )
        )
    return observed


def _summary_observations(
    results_dir: Path,
    raw_observations: Sequence[ObservedMetric],
) -> list[ObservedMetric]:
    payload = _load_json(results_dir / "summary_stats.json")
    metrics = _nested_mapping(payload).get("metrics")
    if not isinstance(metrics, Mapping):
        return []
    summary_rows = metrics.get("relative_l2", metrics.get("mean_sample_relative_l2"))
    if not isinstance(summary_rows, list):
        return []
    official_only = any(
        isinstance(row, Mapping) and _raw_dataset_pde(row).endswith("_official")
        for row in summary_rows
    )

    observed: list[ObservedMetric] = []
    for row in summary_rows:
        if not isinstance(row, Mapping):
            continue
        if official_only and not _raw_dataset_pde(row).endswith("_official"):
            continue
        mean = _finite_number(row.get("mean"))
        n = _positive_int(row.get("n"))
        if mean is None or mean < 0 or n is None:
            continue
        pde, model, resolution = _result_metadata(row)
        candidates = [
            item
            for item in raw_observations
            if (pde == "unknown" or item.pde == pde) and (model == "unknown" or item.model == model)
        ]
        if pde == "unknown" and len({item.pde for item in candidates}) == 1:
            pde = candidates[0].pde
        if model == "unknown" and len({item.model for item in candidates}) == 1:
            model = candidates[0].model
        candidate_resolutions = {item.resolution for item in candidates}
        if resolution is None and len(candidate_resolutions) == 1:
            resolution = next(iter(candidate_resolutions))
        if resolution is None and len(candidate_resolutions) > 1:
            # A summary that collapsed several resolutions is not a valid
            # literature comparison.  Raw per-resolution rows remain usable.
            continue
        std = _finite_number(row.get("std"))
        observed.append(
            ObservedMetric(
                pde=pde,
                model=model,
                resolution=resolution,
                metric="relative_l2",
                mean=mean,
                std=std if std is not None and std >= 0 else None,
                n=n,
                source=str(results_dir / "summary_stats.json"),
            )
        )
    return observed


def load_observations(results_dir: Path) -> list[ObservedMetric]:
    """Load campaign statistics, falling back to available run artifacts."""
    raw_rows = _raw_result_rows(results_dir)
    raw = _group_raw_rows(raw_rows, source=str(results_dir / "aggregated_results.json"))
    if raw:
        # Recompute directly from immutable per-run metrics whenever they are
        # available; summary_stats remains a fallback, not a competing source.
        return raw
    return _summary_observations(results_dir, raw)


def load_explanations(path: Path) -> dict[str, str]:
    """Load explicit written explanations; malformed sidecars degrade to empty."""
    payload = _load_json(path)
    explanations: dict[str, str] = {}
    if isinstance(payload, Mapping):
        if isinstance(payload.get("explanations"), (Mapping, list)):
            payload = payload["explanations"]
    if isinstance(payload, Mapping):
        for key, value in payload.items():
            if isinstance(value, str) and value.strip():
                explanations[str(key)] = value.strip()
        return explanations
    if isinstance(payload, list):
        for row in payload:
            if not isinstance(row, Mapping):
                continue
            benchmark_id = str(row.get("benchmark_id") or row.get("id") or "").strip()
            explanation = str(row.get("explanation") or row.get("reason") or "").strip()
            if benchmark_id and explanation:
                explanations[benchmark_id] = explanation
    return explanations


def relative_deviation_percent(observed: float, published: float) -> float | None:
    """Return absolute percentage deviation, or ``None`` for an invalid target."""
    if not (math.isfinite(observed) and math.isfinite(published)) or published == 0:
        return None
    return abs(observed - published) / abs(published) * 100.0


def classify_alignment(
    observed: float | None,
    published: float | None,
) -> tuple[float | None, str]:
    """Apply the 15/50 percent literature-alignment decision rule."""
    if observed is None:
        return None, "未运行/未执行"
    if published is None:
        return None, "未找到发表值"
    deviation = relative_deviation_percent(observed, published)
    if deviation is None:
        return None, "发表值无效，无法计算"
    if deviation <= ALIGNMENT_THRESHOLD_PERCENT + 1e-12:
        return deviation, "对齐"
    if deviation <= PARTIAL_ALIGNMENT_THRESHOLD_PERCENT + 1e-12:
        return deviation, "部分对齐，需解释"
    return deviation, "未对齐，必须解释"


def _observation_for_reference(
    reference: BenchmarkReference,
    observations: Sequence[ObservedMetric],
) -> ObservedMetric | None:
    candidates = [
        item
        for item in observations
        if item.pde == reference.pde
        and item.model == reference.model
        and item.metric == reference.metric
    ]
    exact = [item for item in candidates if item.resolution == reference.resolution]
    if len(exact) == 1:
        return exact[0]
    if reference.resolution is None and len(candidates) == 1:
        return candidates[0]
    resolution_unknown = [item for item in candidates if item.resolution is None]
    if len(candidates) == 1 and len(resolution_unknown) == 1:
        return resolution_unknown[0]
    return None


def build_alignment_rows(
    references: Sequence[BenchmarkReference],
    observations: Sequence[ObservedMetric],
    explanations: Mapping[str, str] | None = None,
) -> list[AlignmentRow]:
    """Pair eligible references and observations without cross-resolution mixing."""
    explanation_map = dict(explanations or {})
    rows: list[AlignmentRow] = []
    matched_observations: set[tuple[str, str, int | None, str]] = set()
    for reference in references:
        if not reference.alignment_eligible:
            continue
        observed = _observation_for_reference(reference, observations)
        if observed is not None:
            matched_observations.add(
                (observed.pde, observed.model, observed.resolution, observed.metric)
            )
        deviation, status = classify_alignment(
            observed.mean if observed is not None else None,
            reference.published_value,
        )
        explanation = explanation_map.get(reference.benchmark_id, "").strip()
        rows.append(
            AlignmentRow(
                reference=reference,
                observed=observed,
                deviation_percent=deviation,
                status=status,
                explanation=explanation,
            )
        )

    for observed in observations:
        key = (observed.pde, observed.model, observed.resolution, observed.metric)
        if key in matched_observations:
            continue
        resolution_suffix = observed.resolution if observed.resolution is not None else "unknown"
        benchmark_id = (
            f"unmatched_{observed.pde}_{observed.model}_{observed.metric}_res{resolution_suffix}"
        )
        reference = BenchmarkReference(
            benchmark_id=benchmark_id,
            pde=observed.pde,
            model=observed.model,
            resolution=observed.resolution,
            metric=observed.metric,
            published_value=None,
            source_locator="docs/benchmark_provenance.md 中无匹配条目",
        )
        _, status = classify_alignment(observed.mean, None)
        rows.append(
            AlignmentRow(
                reference=reference,
                observed=observed,
                deviation_percent=None,
                status=status,
                explanation="",
            )
        )
    return rows


def _md_cell(value: Any) -> str:
    if value is None:
        return "—"
    return str(value).replace("\\", "\\\\").replace("|", r"\|").replace("\n", "<br>")


def _display_path(path: Path, project_root: Path) -> str:
    try:
        return path.relative_to(project_root).as_posix()
    except ValueError:
        return str(path)


def _format_metric(value: float | None) -> str:
    return "—" if value is None else f"{value:.6g}"


def _format_observed(observed: ObservedMetric | None) -> str:
    if observed is None:
        return "未运行/未执行"
    mean = _format_metric(observed.mean)
    if observed.std is None:
        return f"{mean} (n={observed.n}；std 不可估)"
    return f"{mean} ± {_format_metric(observed.std)} (n={observed.n})"


def _render_data_gap_diagnosis(payload: Any, project_root: Path) -> str:
    heading = "## 自造数据差异诊断"
    if not isinstance(payload, Mapping):
        return (
            heading + "\n\n**未运行/未执行。** `exp_j` 的受控 synthetic/official Darcy "
            "结果或 `data_gap_diagnosis.json` 尚不存在；不估算“偏易 N 倍”。完成 campaign 后运行 "
            "`python scripts/diagnose_data_gap.py`。"
        )

    synthetic = _nested_mapping(payload.get("synthetic_relative_l2"))
    official = _nested_mapping(payload.get("official_relative_l2"))
    synthetic_mean = _finite_number(synthetic.get("mean"))
    official_mean = _finite_number(official.get("mean"))
    ratio = _finite_number(payload.get("official_to_synthetic_error_ratio"))
    if synthetic_mean is None or official_mean is None or ratio is None:
        return heading + "\n\n**诊断 artifact 不完整。** 未给出偏易性结论。"

    def _summary_cell(summary: Mapping[str, Any]) -> str:
        mean = _finite_number(summary.get("mean"))
        std = _finite_number(summary.get("std"))
        n = _positive_int(summary.get("n"))
        if mean is None:
            return "—"
        if std is None:
            return f"{mean:.6g} (n={n or 1})"
        return f"{mean:.6g} ± {std:.6g} (n={n or '—'})"

    interpretation = (
        f"在相同 FNO/训练协议下，官方分段常数 Darcy 的误差是自造平滑 Darcy 的 "
        f"**{ratio:.2f} 倍**；因此原基准可量化为约 **{ratio:.2f}× 偏易**。"
        if ratio >= 1.0
        else (
            f"在相同 FNO/训练协议下，官方/自造误差比为 **{ratio:.2f}**；"
            "也就是本次自造数据比官方数据更难，反直觉地不支持"
            "“自造基准更容易”的假设。"
        )
    )
    roughness_rows = [
        (
            "相对总变差",
            _finite_number(payload.get("synthetic_relative_total_variation")),
            _finite_number(payload.get("official_relative_total_variation")),
        ),
        (
            "高频能量占比",
            _finite_number(payload.get("synthetic_high_frequency_energy_fraction")),
            _finite_number(payload.get("official_high_frequency_energy_fraction")),
        ),
    ]
    table_lines = [
        "| 诊断量 | 自造 Darcy（光滑） | 官方 Darcy（分段常数） |",
        "|---|---:|---:|",
        f"| rel L2 | {_summary_cell(synthetic)} | {_summary_cell(official)} |",
    ]
    table_lines.extend(
        f"| {label} | {_format_metric(left)} | {_format_metric(right)} |"
        for label, left, right in roughness_rows
    )
    figure = str(payload.get("figure") or "").strip()
    figure_markdown = ""
    if figure:
        figure_path = Path(figure)
        if figure_path.is_absolute():
            try:
                figure = figure_path.relative_to(project_root / "docs").as_posix()
            except ValueError:
                figure = str(figure_path)
        elif figure.startswith("docs/"):
            figure = figure.removeprefix("docs/")
        figure_markdown = f"\n\n![Darcy 数据差异诊断]({figure})"
    return heading + "\n\n" + interpretation + "\n\n" + "\n".join(table_lines) + figure_markdown


def _render_highres_repair(payload: Any, runtime_headline: Any = None) -> str:
    heading = "## res512 精度修复"
    rows: list[Mapping[str, Any]] = []
    if isinstance(payload, list):
        rows = [row for row in payload if isinstance(row, Mapping)]
    elif isinstance(payload, Mapping) and isinstance(payload.get("results"), list):
        rows = [row for row in payload["results"] if isinstance(row, Mapping)]
    candidates: list[tuple[float, str]] = []
    for row in rows:
        if not _raw_result_matches_highres_repair(row):
            continue
        checkpoint = _nested_mapping(row.get("best_checkpoint"))
        checkpoint_metric = _finite_number(checkpoint.get("relative_l2"))
        row_metric = _metric_value(row, "relative_l2")
        checkpoint_sha256 = str(checkpoint.get("sha256") or "").lower()
        if (
            checkpoint_metric is None
            or row_metric is None
            or not math.isclose(checkpoint_metric, row_metric, rel_tol=1e-12, abs_tol=1e-15)
            or re.fullmatch(r"[0-9a-f]{64}", checkpoint_sha256) is None
        ):
            continue
        candidates.append((checkpoint_metric, checkpoint_sha256))
    if not candidates:
        return (
            heading + "\n\n**未运行/未执行。** `configs/experiments/exp_j_darcy_highres.yaml` "
            "已定义修正后的 res512 FNO（width=64, modes=32）；"
            "`results/benchmark_darcy_highres_v1` 尚无 checkpoint SHA 与该 checkpoint 的 "
            "test-set 指标绑定证据，因此当前 T3 speedup "
            "仍只能绑定旧 checkpoint，不能宣称其精度体面。目标为 test-set rel L2 < 0.05。"
        )
    mean = statistics.fmean(value for value, _ in candidates)
    hashes = sorted({digest for _, digest in candidates})
    hash_text = "`, `".join(hashes)
    status = (
        "描述性达到 <0.05 阈值（非独立确认）" if mean < 0.05 else "未达到 <0.05 阈值，需继续调优"
    )
    runtime_row = (
        runtime_headline.get("darcy_2d_res512", {}) if isinstance(runtime_headline, Mapping) else {}
    )
    runtime_error = _finite_number(runtime_row.get("relative_l2"))
    runtime_speedup = _finite_number(runtime_row.get("speedup_cuda_batch1"))
    break_even = _positive_int(runtime_row.get("break_even_samples_ceil"))
    rebound = (
        runtime_error is not None
        and runtime_speedup is not None
        and break_even is not None
        and runtime_error < 0.05
        and any(math.isclose(runtime_error, value, rel_tol=1e-6) for value, _ in candidates)
    )
    runtime_text = (
        "T3 runtime v4 重绑定已完成："
        f"test-set rel L2 = **{runtime_error:.6g}**，CUDA batch-1 speedup = "
        f"**{runtime_speedup:.2f}×**，账本回本点 N* = **{break_even}** 个样本。"
        if rebound
        else ("T3 只能在重新绑定该 checkpoint 的 SHA-256 并重跑 runtime manifest 后更新 headline。")
    )
    return (
        heading
        + f"\n\nres512 tuned FNO test-set rel L2 = **{mean:.6g}** "
        + f"(n={len(candidates)})；checkpoint SHA-256 = `{hash_text}`；"
        + f"**{status}**。该 checkpoint 在同一 test split 上选择；"
        + f"validation-selected successor 重跑前只作探索性证据。{runtime_text}"
    )


def _raw_result_matches_highres_repair(row: Mapping[str, Any]) -> bool:
    overrides: dict[str, Any] = {}
    for field in ("overrides", "planned_overrides", "_overrides"):
        overrides.update(_nested_mapping(row.get(field)))
    pde = str(overrides.get("data.pde") or row.get("pde") or "")
    model = str(overrides.get("model.name") or row.get("model_name") or "")
    resolution = _parse_resolution(
        overrides.get("data.resolution")
        or _nested_mapping(row.get("data_signature")).get("resolution")
        or row.get("resolution")
    )
    return pde == "darcy_2d" and model in {"fno", "fno2d"} and resolution == 512


def render_alignment_table(rows: Sequence[AlignmentRow]) -> str:
    """Render comparison rows as a deterministic Markdown table."""
    headers = [
        "Benchmark ID",
        "PDE",
        "模型",
        "分辨率",
        "指标",
        "我们的结果（mean ± sample std）",
        "发表值",
        "相对偏差",
        "判定",
        "偏差说明",
        "发表值出处",
    ]
    body: list[list[str]] = []
    for row in rows:
        if row.missing_mandatory_explanation:
            explanation = "**缺少书面原因（必须补充）**"
        elif row.explanation:
            explanation = row.explanation
        elif row.status == "部分对齐，需解释":
            explanation = "需补充解释"
        else:
            explanation = "—"
        body.append(
            [
                row.reference.benchmark_id,
                row.reference.pde,
                row.reference.model,
                str(row.reference.resolution or "—"),
                row.reference.metric,
                _format_observed(row.observed),
                (
                    _format_metric(row.reference.published_value)
                    if row.reference.published_value is not None
                    else "未找到发表值"
                ),
                (f"{row.deviation_percent:.2f}%" if row.deviation_percent is not None else "—"),
                row.status,
                explanation,
                row.reference.source_locator or "未提供行级出处",
            ]
        )
    header = "| " + " | ".join(_md_cell(value) for value in headers) + " |"
    separator = "|" + "|".join("---" for _ in headers) + "|"
    rendered = ["| " + " | ".join(_md_cell(value) for value in values) + " |" for values in body]
    return "\n".join([header, separator, *rendered])


def build_alignment_document(
    project_root: Path,
    *,
    results_dir: Path | None = None,
    provenance_path: Path | None = None,
    explanations_path: Path | None = None,
    extra_explanations: Mapping[str, str] | None = None,
    include_title: bool = True,
) -> tuple[str, list[AlignmentRow]]:
    """Build the complete Markdown document without mutating the workspace."""
    project_root = project_root.resolve()
    results_dir = (results_dir or project_root / DEFAULT_RESULTS).resolve()
    provenance_path = (provenance_path or project_root / DEFAULT_PROVENANCE).resolve()
    explanations_path = (explanations_path or project_root / DEFAULT_EXPLANATIONS).resolve()

    references = load_references(provenance_path)
    observations = load_observations(results_dir)
    explanations = load_explanations(explanations_path)
    explanations.update(dict(extra_explanations or {}))
    rows = build_alignment_rows(references, observations, explanations)

    eligible_count = sum(reference.alignment_eligible for reference in references)
    ineligible_count = len(references) - eligible_count
    results_label = _display_path(results_dir, project_root)
    provenance_label = _display_path(provenance_path, project_root)
    parts: list[str] = []
    if include_title:
        parts.append("# 文献对齐验证")
    parts.append(
        "> 本表只读取现有 campaign artifact 与逐行 provenance；缺失结果不估算。"
        "相对偏差定义为 `|ours - published| / |published| × 100%`，判定阈值为："
        "≤15% 对齐，15–50% 部分对齐，>50% 必须给出书面原因。"
    )
    if rows:
        parts.append(render_alignment_table(rows))
    elif not references and not observations:
        parts.append(
            "**未运行/未执行。** 缺少或无法读取 "
            f"`{results_label}`，且 `{provenance_label}` 没有可解析的 eligible 基准行；"
            "未填充替代数字。"
        )
    elif not rows:
        parts.append("**没有 alignment_eligible=true 的可比较基准行。**")

    parts.append(
        _render_data_gap_diagnosis(
            _load_json(results_dir / "data_gap_diagnosis.json"), project_root
        )
    )
    parts.append(
        _render_highres_repair(
            _load_json(
                results_dir.parent / "benchmark_darcy_highres_v1" / "aggregated_results.json"
            ),
            _load_json(results_dir.parent / "runtime_speedup_v4" / "headline_summary.json"),
        )
    )

    eligible_ids = {
        reference.benchmark_id for reference in references if reference.alignment_eligible
    }
    observed_count = sum(
        row.observed is not None and row.reference.benchmark_id in eligible_ids for row in rows
    )
    parts.append(
        "## 审计状态\n\n"
        f"- 本次 campaign 可对齐发表条目：{eligible_count}；"
        f"仅作 provenance/未纳入本次 campaign 条目：{ineligible_count}。\n"
        f"- 已匹配本项目结果：{observed_count}/{eligible_count}；"
        "其余明确保留为“未运行/未执行”。\n"
        f"- 结果来源：`{results_label}`。\n"
        f"- 发表值来源清单：`{provenance_label}`。"
    )
    missing_reasons = [
        row.reference.benchmark_id for row in rows if row.missing_mandatory_explanation
    ]
    if missing_reasons:
        parts.append(
            "## 阻塞项\n\n"
            "以下 >50% 偏差仍缺少书面原因，不能静默视为复现成功："
            + ", ".join(f"`{value}`" for value in missing_reasons)
            + "。"
        )
    return "\n\n".join(parts).rstrip() + "\n", rows


def _resolve_cli_path(project_root: Path, value: Path) -> Path:
    return value if value.is_absolute() else project_root / value


def _parse_reason(value: str) -> tuple[str, str]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("--reason must be BENCHMARK_ID=TEXT")
    benchmark_id, explanation = value.split("=", 1)
    if not benchmark_id.strip() or not explanation.strip():
        raise argparse.ArgumentTypeError("--reason requires non-empty ID and text")
    return benchmark_id.strip(), explanation.strip()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--provenance", type=Path, default=DEFAULT_PROVENANCE)
    parser.add_argument("--explanations", type=Path, default=DEFAULT_EXPLANATIONS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--reason",
        action="append",
        default=[],
        type=_parse_reason,
        metavar="BENCHMARK_ID=TEXT",
        help="explicit explanation (repeatable; overrides the JSON sidecar)",
    )
    parser.add_argument(
        "--allow-missing-reasons",
        action="store_true",
        help="write missing >50%% explanations loudly but return success (diagnostic use only)",
    )
    args = parser.parse_args(argv)

    project_root = args.project_root.resolve()
    results_dir = _resolve_cli_path(project_root, args.results)
    provenance_path = _resolve_cli_path(project_root, args.provenance)
    explanations_path = _resolve_cli_path(project_root, args.explanations)
    output_path = _resolve_cli_path(project_root, args.output)
    document, rows = build_alignment_document(
        project_root,
        results_dir=results_dir,
        provenance_path=provenance_path,
        explanations_path=explanations_path,
        extra_explanations=dict(args.reason),
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(document, encoding="utf-8")
    print(f"Wrote {output_path}")

    missing = [row.reference.benchmark_id for row in rows if row.missing_mandatory_explanation]
    if missing and not args.allow_missing_reasons:
        print(
            "Missing mandatory explanations for >50% deviations: " + ", ".join(missing),
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
