"""Plot ASHA progress and rung survival from ``asha_report.json``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _load_report(path: Path) -> dict[str, Any]:
    report = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(report, dict) or not isinstance(report.get("rungs"), list):
        raise ValueError(f"Invalid ASHA report: {path}")
    return report


def plot_report(
    report_path: str | Path,
    out_dir: str | Path | None = None,
) -> list[Path]:
    """Create PNG and PDF progress figures and return their paths."""
    path = Path(report_path).resolve()
    report = _load_report(path)
    study = str(report["study"])
    metric = report["metric"]
    metric_name = str(metric["name"])
    mode = str(metric["mode"])
    figure_dir = Path(out_dir).resolve() if out_dir is not None else path.parent / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    colors = plt.get_cmap("viridis")
    rungs = report["rungs"]
    n_colors = max(1, len(rungs) - 1)
    fig, (progress_ax, survival_ax) = plt.subplots(1, 2, figsize=(12, 4.8))

    cumulative_gpu_hours = 0.0
    best: float | None = None
    curve_x: list[float] = []
    curve_y: list[float] = []
    for rung in rungs:
        rung_index = int(rung["rung"])
        color = colors(rung_index / n_colors)
        rung_x: list[float] = []
        rung_y: list[float] = []
        survivor_x: list[int] = []
        survivor_y: list[float] = []
        promoted_x: list[int] = []
        promoted_y: list[float] = []
        for trial in sorted(rung["trials"], key=lambda item: item["trial_id"]):
            cumulative_gpu_hours += float(trial.get("gpu_hours") or 0.0)
            value = trial.get("metric")
            if value is None:
                continue
            value = float(value)
            rung_x.append(cumulative_gpu_hours)
            rung_y.append(value)
            if best is None or (mode == "min" and value < best) or (mode == "max" and value > best):
                best = value
            curve_x.append(cumulative_gpu_hours)
            curve_y.append(best)
            if trial.get("promotion_eligible"):
                survivor_x.append(int(trial["trial_id"]))
                survivor_y.append(value)
            if trial.get("selected_for_promotion"):
                promoted_x.append(int(trial["trial_id"]))
                promoted_y.append(value)
        progress_ax.scatter(
            rung_x,
            rung_y,
            s=28,
            alpha=0.65,
            color=color,
            label=f"rung {rung_index} ({rung['epochs']} epochs)",
        )
        survival_ax.scatter(
            survivor_x,
            survivor_y,
            s=32,
            alpha=0.75,
            color=color,
            label=f"rung {rung_index}",
        )
        if promoted_x:
            survival_ax.scatter(
                promoted_x,
                promoted_y,
                s=78,
                facecolors="none",
                edgecolors=[color],
                linewidths=1.5,
            )

    if curve_x:
        progress_ax.step(
            curve_x,
            curve_y,
            where="post",
            color="black",
            linewidth=1.8,
            label="best so far",
        )
    progress_ax.set_xlabel("Cumulative estimated GPU·h")
    progress_ax.set_ylabel(metric_name)
    progress_ax.set_title("Best-so-far vs compute")
    progress_ax.grid(alpha=0.25)
    progress_ax.legend(fontsize=8)

    survival_ax.set_xlabel("Initial trial ID")
    survival_ax.set_ylabel(metric_name)
    survival_ax.set_title("Rung survivors (rings = selected)")
    survival_ax.grid(alpha=0.25)
    survival_ax.legend(fontsize=8)
    fig.suptitle(f"Successive Halving: {study}")
    fig.tight_layout()

    outputs = [figure_dir / "asha_progress.png", figure_dir / "asha_progress.pdf"]
    fig.savefig(outputs[0], dpi=180, bbox_inches="tight")
    fig.savefig(outputs[1], bbox_inches="tight")
    plt.close(fig)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, help="Path to asha_report.json")
    parser.add_argument("--study", help="Study name under --results-dir")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument(
        "--out-dir",
        type=Path,
        help="Output directory (default: figures/ next to the report)",
    )
    args = parser.parse_args()
    if args.report is None and not args.study:
        parser.error("pass --report or --study")
    report_path = args.report or args.results_dir / str(args.study) / "asha_report.json"
    for output in plot_report(report_path, args.out_dir):
        print(f"Saved {output}")


if __name__ == "__main__":
    main()
