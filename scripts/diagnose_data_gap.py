#!/usr/bin/env python3
# ruff: noqa: E402
"""Diagnose the synthetic-vs-official Darcy benchmark gap.

``exp_j_official_alignment.yaml`` contains both Darcy variants with identical
FNO/training settings.  This command consumes its completed campaign results,
loads raw coefficient samples, writes a coefficient/spectrum figure and a
machine-readable diagnosis, then rebuilds ``docs/benchmark_alignment.md``.
It never substitutes a remembered or hand-entered error for a missing run.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.make_alignment_table import build_alignment_document
from src.config import load_config
from src.registry import build_dataset, resolve_model_config

DEFAULT_CONFIG = Path("configs/experiments/exp_j_official_alignment.yaml")
DEFAULT_RESULTS = Path("results/benchmark_official_alignment_v1")
DEFAULT_FIGURE = Path("docs/figures/darcy_data_gap.png")
DEFAULT_ALIGNMENT = Path("docs/benchmark_alignment.md")
DEFAULT_PROVENANCE = Path("docs/benchmark_provenance.md")


def _load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Missing campaign artifact: {path}. Complete/finalize exp_j first."
        ) from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed JSON campaign artifact: {path}: {exc}") from exc


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _raw_pde(row: Mapping[str, Any]) -> str:
    for field in ("planned_overrides", "_overrides", "overrides"):
        value = _mapping(row.get(field)).get("data.pde")
        if value:
            return str(value)
    signature = _mapping(row.get("data_signature"))
    return str(row.get("pde") or signature.get("pde") or "")


def _raw_model(row: Mapping[str, Any]) -> str:
    for field in ("planned_overrides", "_overrides", "overrides"):
        value = _mapping(row.get(field)).get("model.name")
        if value:
            return str(value)
    return str(row.get("model_name") or row.get("model") or "")


def _relative_l2(row: Mapping[str, Any]) -> float | None:
    value = row.get("relative_l2")
    if value is None:
        value = _mapping(row.get("metrics")).get("relative_l2")
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number >= 0 else None


def _row_seed(row: Mapping[str, Any]) -> int | None:
    for field in ("planned_overrides", "_overrides", "overrides"):
        value = _mapping(row.get(field)).get("seed")
        if value is not None:
            break
    else:
        value = row.get("seed")
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _row_resolution(row: Mapping[str, Any]) -> int | None:
    signature = _mapping(row.get("data_signature"))
    value = signature.get("resolution")
    if value is None:
        for field in ("planned_overrides", "_overrides", "overrides"):
            value = _mapping(row.get(field)).get("data.resolution")
            if value is not None:
                break
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _campaign_values(
    results_dir: Path,
    pde: str,
    *,
    expected_resolution: int,
    expected_signature: Mapping[str, Any] | None = None,
) -> list[float]:
    payload = _load_json(results_dir / "aggregated_results.json")
    if isinstance(payload, Mapping):
        payload = payload.get("results", [])
    if not isinstance(payload, list):
        raise ValueError("aggregated_results.json must contain a list of result rows")
    by_seed: dict[int, float] = {}
    expected_seeds = {0, 1, 2}
    for row in payload:
        if not isinstance(row, Mapping):
            continue
        if _raw_pde(row) != pde or _raw_model(row) not in {"fno", "fno2d"}:
            continue
        if _row_resolution(row) != expected_resolution:
            continue
        seed = _row_seed(row)
        if seed not in expected_seeds:
            raise RuntimeError(f"Unexpected or missing training seed for {pde}: {seed!r}.")
        signature = _mapping(row.get("data_signature"))
        for key, expected in dict(expected_signature or {}).items():
            if signature.get(key) != expected:
                raise RuntimeError(
                    f"Data-signature mismatch for {pde} seed {seed}: {key}="
                    f"{signature.get(key)!r}, expected {expected!r}."
                )
        value = _relative_l2(row)
        if value is not None:
            if seed in by_seed:
                raise RuntimeError(f"Duplicate finalized result for {pde} seed {seed}.")
            by_seed[seed] = value
    if set(by_seed) != expected_seeds:
        raise RuntimeError(
            f"Expected finalized seeds {sorted(expected_seeds)} for data.pde={pde!r} "
            f"at resolution {expected_resolution}, found {sorted(by_seed)} in {results_dir}."
        )
    return [by_seed[seed] for seed in sorted(expected_seeds)]


def _summary(values: Sequence[float]) -> dict[str, float | int | None]:
    return {
        "mean": statistics.fmean(values),
        "std": statistics.stdev(values) if len(values) >= 2 else None,
        "n": len(values),
        "values": list(values),
    }


def _validate_campaign_binding(results_dir: Path) -> None:
    """Require a complete aggregate bound one-to-one to the frozen manifest."""
    manifest = _load_json(results_dir / "campaign_manifest.json")
    aggregate = _load_json(results_dir / "aggregated_results.json")
    tasks = _mapping(manifest).get("tasks")
    if not isinstance(tasks, list) or len(tasks) != 9:
        raise RuntimeError("Official alignment manifest must contain exactly nine tasks.")
    if isinstance(aggregate, Mapping):
        aggregate = aggregate.get("results")
    if not isinstance(aggregate, list):
        raise RuntimeError("Official alignment aggregate must contain a result list.")

    expected: dict[str, str] = {}
    for task in tasks:
        if not isinstance(task, Mapping):
            raise RuntimeError("Official alignment manifest contains a malformed task.")
        run_id = str(task.get("logical_run_id") or "")
        config_hash = str(task.get("resolved_config_sha256") or "")
        if not run_id or not config_hash or run_id in expected:
            raise RuntimeError("Official alignment manifest task identity is malformed.")
        expected[run_id] = config_hash

    actual: dict[str, str] = {}
    for row in aggregate:
        if not isinstance(row, Mapping):
            raise RuntimeError("Official alignment aggregate contains a malformed row.")
        run_id = str(row.get("logical_run_id") or row.get("run_id") or "")
        config_hash = str(row.get("planned_config_sha256") or "")
        if not run_id or not config_hash or run_id in actual:
            raise RuntimeError("Official alignment result identity is malformed or duplicated.")
        actual[run_id] = config_hash
    if actual != expected:
        raise RuntimeError(
            "Official alignment aggregate is not an exact logical-run/config-hash match "
            "for its frozen manifest."
        )


def _coefficient_fields(dataset: Any, pde: str, n_samples: int) -> np.ndarray:
    fields = dataset.inputs[: min(n_samples, len(dataset))].detach().cpu().numpy()
    if pde == "darcy_2d":
        # The synthetic generator stores log(a); the official file stores a.
        fields = np.exp(fields)
    if fields.ndim != 3 or not np.isfinite(fields).all() or np.any(fields <= 0):
        raise ValueError(f"Unexpected Darcy coefficient tensor for {pde}: {fields.shape}")
    return fields.astype(np.float64, copy=False)


def _radial_spectrum(fields: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    centered = fields - fields.mean(axis=(-2, -1), keepdims=True)
    transformed = np.fft.fft2(centered, axes=(-2, -1))
    power = np.mean(np.abs(transformed) ** 2, axis=0)
    nx, ny = power.shape
    fx = np.fft.fftfreq(nx)
    fy = np.fft.fftfreq(ny)
    radius = np.sqrt(fx[:, None] ** 2 + fy[None, :] ** 2)
    edges = np.linspace(0.0, float(radius.max()) + 1e-12, min(nx, ny) // 2 + 2)
    bin_index = np.digitize(radius.ravel(), edges) - 1
    radial = np.zeros(len(edges) - 1, dtype=np.float64)
    counts = np.zeros(len(edges) - 1, dtype=np.int64)
    for index, value in zip(bin_index, power.ravel()):
        if 0 <= index < len(radial):
            radial[index] += value
            counts[index] += 1
    valid = counts > 0
    radial[valid] /= counts[valid]
    frequency = 0.5 * (edges[:-1] + edges[1:])
    total = float(power.sum())
    high_frequency_fraction = float(power[radius >= 0.25].sum() / total) if total > 0 else 0.0
    return frequency[valid], radial[valid], high_frequency_fraction


def _relative_total_variation(fields: np.ndarray) -> float:
    variation = np.abs(np.diff(fields, axis=-2)).mean(axis=(-2, -1))
    variation += np.abs(np.diff(fields, axis=-1)).mean(axis=(-2, -1))
    scale = np.abs(fields).mean(axis=(-2, -1))
    return float(np.mean(variation / np.maximum(scale, 1e-12)))


def _plot_gap(
    synthetic: np.ndarray,
    official: np.ndarray,
    figure_path: Path,
) -> dict[str, float]:
    syn_frequency, syn_power, syn_high = _radial_spectrum(synthetic)
    off_frequency, off_power, off_high = _radial_spectrum(official)
    figure, axes = plt.subplots(2, 2, figsize=(10, 8), constrained_layout=True)
    image0 = axes[0, 0].imshow(synthetic[0], origin="lower", cmap="viridis")
    axes[0, 0].set_title("Synthetic smooth Darcy coefficient a(x)")
    figure.colorbar(image0, ax=axes[0, 0], fraction=0.046)
    image1 = axes[0, 1].imshow(official[0], origin="lower", cmap="viridis")
    axes[0, 1].set_title("Official piecewise-constant coefficient a(x)")
    figure.colorbar(image1, ax=axes[0, 1], fraction=0.046)

    axes[1, 0].loglog(syn_frequency[1:], syn_power[1:] + 1e-30, label="synthetic")
    axes[1, 0].loglog(off_frequency[1:], off_power[1:] + 1e-30, label="official")
    axes[1, 0].set_xlabel("radial spatial frequency (cycles/grid step)")
    axes[1, 0].set_ylabel("mean power")
    axes[1, 0].set_title("Radially averaged coefficient spectrum")
    axes[1, 0].legend()
    labels = ["relative total variation", "high-frequency energy"]
    synthetic_metrics = [_relative_total_variation(synthetic), syn_high]
    official_metrics = [_relative_total_variation(official), off_high]
    positions = np.arange(len(labels))
    width = 0.36
    axes[1, 1].bar(positions - width / 2, synthetic_metrics, width, label="synthetic")
    axes[1, 1].bar(positions + width / 2, official_metrics, width, label="official")
    axes[1, 1].set_xticks(positions, labels, rotation=12)
    axes[1, 1].set_title("Interface/roughness diagnostics")
    axes[1, 1].legend()
    for axis in axes.flat:
        axis.tick_params(labelsize=8)

    figure_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(figure_path, dpi=180)
    plt.close(figure)
    return {
        "synthetic_relative_total_variation": synthetic_metrics[0],
        "official_relative_total_variation": official_metrics[0],
        "synthetic_high_frequency_energy_fraction": synthetic_metrics[1],
        "official_high_frequency_energy_fraction": official_metrics[1],
    }


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        temporary = Path(handle.name)
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _same_model_protocol(synthetic_cfg: Any, official_cfg: Any) -> dict[str, Any]:
    synthetic = resolve_model_config(synthetic_cfg.model, synthetic_cfg.data)
    official = resolve_model_config(official_cfg.model, official_cfg.data)
    fields = (
        "name",
        "width",
        "modes",
        "n_layers",
        "activation",
        "add_grid",
        "activate_last",
        "spectral_weight_init",
        "data_normalization",
    )
    left = {field: getattr(synthetic, field) for field in fields}
    right = {field: getattr(official, field) for field in fields}
    if left != right:
        raise RuntimeError(f"Darcy model protocols differ: synthetic={left}, official={right}")
    if synthetic_cfg.training != official_cfg.training:
        raise RuntimeError("Darcy training protocols differ between synthetic and official arms")
    if synthetic_cfg.data.resolution != official_cfg.data.resolution:
        raise RuntimeError("Darcy comparison requires the same post-downsample resolution")
    return left


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--figure", type=Path, default=DEFAULT_FIGURE)
    parser.add_argument("--alignment-output", type=Path, default=DEFAULT_ALIGNMENT)
    parser.add_argument("--provenance", type=Path, default=DEFAULT_PROVENANCE)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-spectrum-samples", type=int, default=16)
    args = parser.parse_args(argv)
    if args.n_spectrum_samples < 1:
        parser.error("--n-spectrum-samples must be positive")

    root = args.project_root.resolve()

    def resolve(value: Path) -> Path:
        return value if value.is_absolute() else root / value

    config_path = resolve(args.config)
    results_dir = resolve(args.results)
    figure_path = resolve(args.figure)
    output_path = resolve(args.alignment_output)
    provenance_path = resolve(args.provenance)
    _validate_campaign_binding(results_dir)
    shared = {"seed": str(args.seed), "name": results_dir.name}
    synthetic_cfg = load_config(
        config_path, overrides={**shared, "data.pde": "darcy_2d", "model.name": "fno"}
    )
    official_cfg = load_config(
        config_path,
        overrides={**shared, "data.pde": "darcy_official", "model.name": "fno"},
    )
    model_protocol = _same_model_protocol(synthetic_cfg, official_cfg)

    synthetic_ds = build_dataset(synthetic_cfg.data, split="train")
    official_ds = build_dataset(official_cfg.data, split="train")
    synthetic_fields = _coefficient_fields(synthetic_ds, "darcy_2d", args.n_spectrum_samples)
    official_fields = _coefficient_fields(official_ds, "darcy_official", args.n_spectrum_samples)
    field_metrics = _plot_gap(synthetic_fields, official_fields, figure_path)

    synthetic_result = _summary(
        _campaign_values(
            results_dir,
            "darcy_2d",
            expected_resolution=synthetic_cfg.data.resolution,
            expected_signature={
                "pde": "darcy_2d",
                "resolution": synthetic_cfg.data.resolution,
                "seed": synthetic_cfg.data.seed,
                "correlation_length": synthetic_cfg.data.correlation_length,
                "contrast": synthetic_cfg.data.contrast,
            },
        )
    )
    official_result = _summary(
        _campaign_values(
            results_dir,
            "darcy_official",
            expected_resolution=official_cfg.data.resolution,
            expected_signature={
                "pde": "darcy_official",
                "resolution": official_cfg.data.resolution,
                "seed": official_cfg.data.seed,
                "train_source_sha256": official_cfg.data.train_source_sha256,
                "test_source_sha256": official_cfg.data.test_source_sha256,
                "source_resolution": official_cfg.data.source_resolution,
                "downsample_factor": official_cfg.data.downsample_factor,
            },
        )
    )
    ratio = float(official_result["mean"]) / max(float(synthetic_result["mean"]), 1e-15)
    try:
        figure_label = figure_path.relative_to(root).as_posix()
    except ValueError:
        figure_label = str(figure_path)
    diagnosis = {
        "schema_version": 1,
        "synthetic_pde": "darcy_2d",
        "official_pde": "darcy_official",
        "resolution": synthetic_cfg.data.resolution,
        "model_protocol": model_protocol,
        "training_protocol": {
            "epochs": synthetic_cfg.training.epochs,
            "batch_size": synthetic_cfg.training.batch_size,
            "lr": synthetic_cfg.training.lr,
            "scheduler": synthetic_cfg.training.scheduler,
            "step_size": synthetic_cfg.training.step_size,
            "gamma": synthetic_cfg.training.gamma,
        },
        "synthetic_relative_l2": synthetic_result,
        "official_relative_l2": official_result,
        "official_to_synthetic_error_ratio": ratio,
        "figure": figure_label,
        "n_spectrum_samples": min(len(synthetic_fields), len(official_fields)),
        **field_metrics,
    }
    diagnosis_path = results_dir / "data_gap_diagnosis.json"
    _atomic_json(diagnosis_path, diagnosis)

    document, alignment_rows = build_alignment_document(
        root,
        results_dir=results_dir,
        provenance_path=provenance_path,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(document, encoding="utf-8")
    print(f"Wrote {figure_path}")
    print(f"Wrote {diagnosis_path}")
    print(f"Wrote {output_path}")
    missing_reasons = [
        row.reference.benchmark_id for row in alignment_rows if row.missing_mandatory_explanation
    ]
    if missing_reasons:
        print(
            "Missing mandatory explanations for >50% deviations: " + ", ".join(missing_reasons),
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
