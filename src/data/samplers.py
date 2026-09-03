"""Samplers and utilities for creating fractional training subsets.

Used by Experiment B (data efficiency) to train models on 5%, 10%, 25%, 50%,
100% of the available training data while keeping the test set fixed.

Usage:
    from src.data.samplers import create_fractional_subset
    small_ds = create_fractional_subset(full_dataset, fraction=0.25, seed=42)
"""

from __future__ import annotations

import torch
from torch.utils.data import Subset


def create_fractional_subset(
    dataset: torch.utils.data.Dataset,
    fraction: float,
    seed: int = 42,
) -> Subset:
    """Return a deterministic random subset of the dataset.

    Args:
        dataset: Full training dataset.
        fraction: Fraction of samples to keep, in (0, 1].
            - 1.0 returns the full dataset wrapped in a Subset.
            - 0.05 returns 5% of the data.
        seed: Random seed for reproducible subsetting.

    Returns:
        A ``torch.utils.data.Subset`` containing the selected indices.

    Raises:
        ValueError: If fraction is not in (0, 1].

    Example::

        full_ds = Burgers1DDataset(cfg, split="train")
        small_ds = create_fractional_subset(full_ds, fraction=0.10, seed=42)
        assert len(small_ds) == int(0.10 * len(full_ds))
    """
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")

    n_total = len(dataset)
    n_keep = max(1, int(round(n_total * fraction)))

    if n_keep >= n_total:
        return Subset(dataset, list(range(n_total)))

    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n_total, generator=generator)
    indices = perm[:n_keep].sort().values.tolist()

    return Subset(dataset, indices)


def create_fractional_subsets(
    dataset: torch.utils.data.Dataset,
    fractions: list[float],
    seed: int = 42,
) -> dict[float, Subset]:
    """Create multiple fractional subsets from the same dataset.

    Subsets are *nested*: smaller fractions are subsets of larger ones,
    ensuring a fair comparison in data-efficiency experiments.

    Args:
        dataset: Full training dataset.
        fractions: List of fractions to generate, e.g., [0.05, 0.10, 0.25, 0.50, 1.0].
        seed: Random seed.

    Returns:
        Dict mapping each fraction to its Subset.

    Example::

        subsets = create_fractional_subsets(full_ds, [0.25, 0.50, 1.0])
        trainer.train(subsets[0.25])  # train on 25%
    """
    n_total = len(dataset)
    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n_total, generator=generator).sort().values

    result: dict[float, Subset] = {}
    for frac in sorted(fractions):
        n_keep = max(1, int(round(n_total * frac)))
        indices = perm[:n_keep].tolist()
        result[frac] = Subset(dataset, indices)

    return result


def create_train_validation_subsets(
    training_dataset: torch.utils.data.Dataset,
    validation_dataset: torch.utils.data.Dataset,
    *,
    validation_fraction: float,
    seed: int,
) -> tuple[Subset, Subset, list[int], list[int]]:
    """Split one canonical training pool into fit and validation views.

    The two dataset objects must expose the same underlying samples but may
    carry different transforms: noisy augmentation for fitting and a clean
    transform for checkpoint selection.  The split seed should be the
    canonical data seed, not the model seed, so every architecture and
    optimisation seed sees the same physical validation samples.
    """
    if len(training_dataset) != len(validation_dataset):
        raise ValueError("Training and validation dataset views must have the same length")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError(
            f"validation_fraction must be strictly between 0 and 1, got {validation_fraction}"
        )
    n_total = len(training_dataset)
    if n_total < 2:
        raise ValueError("A validation split requires at least two canonical training samples")

    n_validation = max(1, int(round(n_total * validation_fraction)))
    n_validation = min(n_validation, n_total - 1)
    generator = torch.Generator().manual_seed(int(seed))
    permutation = torch.randperm(n_total, generator=generator).tolist()
    validation_indices = sorted(permutation[:n_validation])
    training_indices = sorted(permutation[n_validation:])
    return (
        Subset(training_dataset, training_indices),
        Subset(validation_dataset, validation_indices),
        training_indices,
        validation_indices,
    )
