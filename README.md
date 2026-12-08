# learning-pdes

A reproducible toolkit for learning solution operators of parametric partial
differential equations. It provides config-driven training, evaluation, and
experiment orchestration for Burgers 1D, Darcy 2D, and Navier–Stokes 2D.

> **Status: archived.** This toolkit is no longer maintained. It was the basis
> for a follow-up study, [darcy-regularity](https://github.com/Quentinluoqz/darcy-regularity),
> which shows that the FNO–U-Net ranking on Darcy flow reverses as the
> permeability becomes rougher. That repository has its own compact,
> self-contained code, per-field results and paper.

## Highlights

- Neural operators and baselines: FNO, factorized FNO, DeepONet, U-Net, and
  Transolver.
- Reproducible protocols for accuracy, data efficiency, noise robustness,
  resolution transfer, runtime, and scaling studies.
- Separate fit, validation, and test splits with checkpoint selection based on
  validation metrics.
- Manifest-driven experiment batches with deterministic run identities and
  machine-readable result summaries.
- An optional scheduler with a persistent ledger, bounded retries, circuit
  breakers, and ASHA search.
- CPU, CUDA, Apple Silicon, AMP, `torch.compile`, and distributed-training
  support where available.

## Reference results

The table below reports relative L2 error (mean ± sample standard deviation,
lower is better) for three independent seeds using 1,000 training samples and
a held-out validation split.

| PDE | DeepONet | FNO | U-Net |
|---|---:|---:|---:|
| Burgers 1D | 0.061862 ± 0.000618 | **0.005615 ± 0.000301** | 0.031630 ± 0.001233 |
| Darcy 2D | 0.020608 ± 0.000286 | 0.005584 ± 0.000218 | **0.004042 ± 0.001064** |

These numbers are reference runs, not universal rankings: model quality still
depends on the data generator, grid, optimizer, and training budget. The
experiment configurations needed to rerun the protocols are included under
`configs/`.

## Project layout

```text
agent/                  experiment ledger, scheduler, policies, and ASHA
configs/data/           PDE dataset definitions
configs/models/         model configurations
configs/training/       reusable training protocols
configs/experiments/    benchmark and ablation grids
scripts/                data, training, evaluation, and plotting entry points
src/                    datasets, models, training, evaluation, and utilities
tests/                  unit and integration tests
```

## Installation

Python 3.10 or newer is required.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

For an environment reproduced from the committed lockfile:

```bash
uv sync --locked --python 3.10 --extra dev
```

## Quick start

Generate a small dataset and inspect the baseline experiment grid:

```bash
python scripts/generate_data.py \
  --config configs/experiments/exp_a_baseline.yaml --sweep

python scripts/run_experiment.py \
  --config configs/experiments/exp_a_baseline.yaml --dry-run
```

Run one resolved experiment and aggregate a completed grid:

```bash
python scripts/run_experiment.py \
  --config configs/experiments/exp_a_baseline.yaml --array-index 0

python scripts/run_experiment.py \
  --config configs/experiments/exp_a_baseline.yaml --aggregate-only
```

Use the validation-selected baseline protocol for the main comparison:

```bash
python scripts/run_experiment.py \
  --config configs/experiments/exp_m_validated_baseline.yaml --dry-run
```

Generic Slurm templates for manifest-driven arrays and DDP launches are under
`scripts/slurm/`. Update their partition and service-class directives to match
the target cluster before submitting jobs.

## Quality checks

```bash
uv run --locked ruff format --check .
uv run --locked ruff check .
uv run --locked pytest -q
```

Generated datasets, checkpoints, logs, and result directories are intentionally
excluded from version control.
