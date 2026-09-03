"""Global registry for models and datasets using decorator-based registration.

Usage:
    # In src/models/fno1d.py
    from src.registry import register_model

    @register_model("fno1d")
    class FNO1d(nn.Module):
        ...

    # In any script
    from src.registry import build_model, build_dataset
    model = build_model(cfg.model)          # cfg.model.name selects the class
    dataset = build_dataset(cfg.data, split="train")
"""

from __future__ import annotations

import copy
import dataclasses
from typing import Any, Callable, Type

import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# Internal registries
# ---------------------------------------------------------------------------

_MODEL_REGISTRY: dict[str, Type[nn.Module]] = {}
_DATASET_REGISTRY: dict[str, Type] = {}
_DEFAULT_MODELS_IMPORTED = False
_DEFAULT_DATASETS_IMPORTED = False


def _ensure_default_models_imported() -> None:
    """Import bundled model modules so their registration decorators run."""
    global _DEFAULT_MODELS_IMPORTED
    if not _DEFAULT_MODELS_IMPORTED:
        import src.models  # noqa: F401

        _DEFAULT_MODELS_IMPORTED = True


def _ensure_default_datasets_imported() -> None:
    """Import bundled dataset modules so their registration decorators run."""
    global _DEFAULT_DATASETS_IMPORTED
    if not _DEFAULT_DATASETS_IMPORTED:
        import src.data  # noqa: F401

        _DEFAULT_DATASETS_IMPORTED = True


# ---------------------------------------------------------------------------
# Decorators
# ---------------------------------------------------------------------------


def register_model(name: str) -> Callable:
    """Class decorator that registers a nn.Module under the given name.

    Args:
        name: Identifier used in config YAML files (e.g., "fno1d", "deeponet").

    Returns:
        Decorator that adds the class to the global model registry.

    Example::

        @register_model("fno1d")
        class FNO1d(nn.Module):
            def __init__(self, cfg): ...
    """

    def wrapper(cls: Type[nn.Module]) -> Type[nn.Module]:
        if name in _MODEL_REGISTRY:
            raise ValueError(f"Model '{name}' is already registered.")
        _MODEL_REGISTRY[name] = cls
        return cls

    return wrapper


def register_dataset(name: str) -> Callable:
    """Class decorator that registers a dataset class under the given name.

    Args:
        name: Identifier used in config YAML files (e.g., "burgers_1d", "darcy_2d").

    Returns:
        Decorator that adds the class to the global dataset registry.

    Example::

        @register_dataset("burgers_1d")
        class Burgers1DDataset(PDEDataset):
            ...
    """

    def wrapper(cls: Type) -> Type:
        if name in _DATASET_REGISTRY:
            raise ValueError(f"Dataset '{name}' is already registered.")
        _DATASET_REGISTRY[name] = cls
        return cls

    return wrapper


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------


def resolve_model_config(cfg: Any, data_cfg: Any | None = None) -> Any:
    """Resolve architecture-family aliases against a data config.

    The user-facing config can use ``model.name: fno``, ``ffno``, or
    ``transolver`` for architecture-level sweeps.  At build time each family
    becomes its dimension-specific implementation, keeping sweep grids clean.
    """
    name = cfg.name
    family = name if name in {"fno", "ffno", "transolver"} else None
    if family is not None:
        if data_cfg is None:
            raise ValueError(f"model.name={family!r} requires data_cfg to resolve 1D vs 2D.")
        if data_cfg.pde in {"burgers_1d", "burgers_official"}:
            name = f"{family}1d"
        elif data_cfg.pde in {"darcy_2d", "darcy_official", "navier_stokes_2d"}:
            name = f"{family}2d"
        else:
            raise ValueError(f"Cannot resolve {family} implementation for PDE {data_cfg.pde!r}.")
    elif data_cfg is not None:
        one_d_names = {"fno1d", "ffno1d", "transolver1d"}
        two_d_names = {"fno2d", "ffno2d", "transolver2d"}
        if name in one_d_names and data_cfg.pde not in {"burgers_1d", "burgers_official"}:
            raise ValueError(
                f"model.name={name!r} is only valid for Burgers datasets "
                "('burgers_1d' or 'burgers_official')."
            )
        if name in two_d_names and data_cfg.pde not in {
            "darcy_2d",
            "darcy_official",
            "navier_stokes_2d",
        }:
            raise ValueError(
                f"model.name={name!r} is only valid for 2D PDEs "
                "('darcy_2d', 'darcy_official', or 'navier_stokes_2d')."
            )

    in_channels = getattr(cfg, "in_channels", 0)
    out_channels = getattr(cfg, "out_channels", 1)
    width = getattr(cfg, "width", 64)
    modes = getattr(cfg, "modes", 16)
    data_normalization = getattr(cfg, "data_normalization", "none")
    if data_cfg is not None:
        expected_in = getattr(data_cfg, "t_in", 1) if data_cfg.pde == "navier_stokes_2d" else 1
        if in_channels == 0:
            in_channels = expected_in
        out_channels = out_channels or 1
        # Per-PDE config maps are resolved by load_config, where explicit
        # CLI/sweep values can be distinguished and retain highest precedence.

    if (
        name == cfg.name
        and getattr(cfg, "in_channels", 0) == in_channels
        and getattr(cfg, "out_channels", 1) == out_channels
        and getattr(cfg, "width", width) == width
        and getattr(cfg, "modes", modes) == modes
        and getattr(cfg, "data_normalization", data_normalization) == data_normalization
    ):
        return cfg
    if dataclasses.is_dataclass(cfg):
        return dataclasses.replace(
            cfg,
            name=name,
            in_channels=in_channels,
            out_channels=out_channels,
            width=width,
            modes=modes,
            data_normalization=data_normalization,
        )

    resolved = copy.copy(cfg)
    resolved.name = name
    resolved.in_channels = in_channels
    resolved.out_channels = out_channels
    resolved.width = width
    resolved.modes = modes
    resolved.data_normalization = data_normalization
    return resolved


class UnitGaussianNormalizedOperator(nn.Module):
    """Encode inputs and decode predictions with per-grid training statistics.

    The original Darcy FNO trained against physical-unit targets: its input was
    normalized before the network and its prediction was decoded before the
    relative-L2 loss.  Storing the four statistics as buffers makes every
    checkpoint independently reproducible.
    """

    def __init__(
        self,
        operator: nn.Module,
        *,
        spatial_shape: tuple[int, ...],
        stats: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.operator = operator
        stats = stats or {}
        eps = float(stats.get("eps", 1e-5))

        def _stat(name: str, default: float) -> torch.Tensor:
            value = stats.get(name)
            if value is None:
                return torch.full(spatial_shape, default, dtype=torch.float32)
            tensor = torch.as_tensor(value, dtype=torch.float32).detach().clone()
            if tuple(tensor.shape) != spatial_shape:
                raise ValueError(
                    f"Normalizer {name} has shape {tuple(tensor.shape)}, expected {spatial_shape}."
                )
            return tensor

        self.register_buffer("input_mean", _stat("input_mean", 0.0))
        self.register_buffer("input_std", _stat("input_std", 1.0).clamp_min(eps))
        self.register_buffer("target_mean", _stat("target_mean", 0.0))
        self.register_buffer("target_std", _stat("target_std", 1.0).clamp_min(eps))

    @staticmethod
    def _broadcast(stat: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        while stat.ndim < value.ndim:
            stat = stat.unsqueeze(0)
        return stat

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        encoded = (x - self._broadcast(self.input_mean, x)) / self._broadcast(self.input_std, x)
        prediction = self.operator(encoded)
        return prediction * self._broadcast(self.target_std, prediction) + self._broadcast(
            self.target_mean, prediction
        )


def attach_unit_gaussian_stats(
    data_cfg: Any,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    *,
    eps: float = 1e-5,
) -> dict[str, Any]:
    """Attach paper-style sample statistics from a raw training split."""
    # Paper-era utilities3.py used torch.std(x, 0) (sample standard
    # deviation) and encoded with ``std + eps``.  Store that effective scale
    # directly so the checkpoint is self-contained.
    stats = {
        "input_mean": inputs.float().mean(dim=0),
        "input_std": inputs.float().std(dim=0, unbiased=True) + eps,
        "target_mean": targets.float().mean(dim=0),
        "target_std": targets.float().std(dim=0, unbiased=True) + eps,
        "eps": eps,
    }
    data_cfg._official_normalization = stats
    return stats


def build_model(cfg: Any, data_cfg: Any | None = None) -> nn.Module:
    """Instantiate a registered model from its config.

    Args:
        cfg: A ModelConfig dataclass (or any object with a `.name` attribute
             matching a registered model key).
        data_cfg: Optional DataConfig used to resolve architecture aliases
             such as ``model.name == "fno"``.

    Returns:
        Instantiated nn.Module.

    Raises:
        KeyError: If cfg.name is not in the registry.
    """
    _ensure_default_models_imported()
    cfg = resolve_model_config(cfg, data_cfg)
    if cfg.name not in _MODEL_REGISTRY:
        available = ", ".join(sorted(_MODEL_REGISTRY.keys()))
        raise KeyError(f"Unknown model '{cfg.name}'. Registered: [{available}]")
    model = _MODEL_REGISTRY[cfg.name](cfg)
    normalization = getattr(cfg, "data_normalization", "none")
    if normalization == "none":
        return model
    if normalization != "unit_gaussian":
        raise ValueError(f"Unknown model data_normalization={normalization!r}")
    if data_cfg is None:
        raise ValueError("unit_gaussian normalization requires a data config")
    if cfg.name in {"fno1d", "ffno1d", "transolver1d"}:
        spatial_shape = (int(data_cfg.resolution),)
    elif cfg.name in {"fno2d", "ffno2d", "transolver2d"}:
        spatial_shape = (int(data_cfg.resolution), int(data_cfg.resolution))
    else:
        raise ValueError("unit_gaussian normalization requires a dimension-specific grid operator")
    return UnitGaussianNormalizedOperator(
        model,
        spatial_shape=spatial_shape,
        stats=getattr(data_cfg, "_official_normalization", None),
    )


def build_dataset(cfg: Any, split: str, transform: Any = None) -> Any:
    """Instantiate a registered dataset from its config.

    Args:
        cfg: A DataConfig dataclass (or any object with a `.pde` attribute
             matching a registered dataset key).
        split: One of {"train", "test"}.
        transform: Optional callable applied to each sample.

    Returns:
        A torch.utils.data.Dataset instance.

    Raises:
        KeyError: If cfg.pde is not in the registry.
    """
    _ensure_default_datasets_imported()
    if cfg.pde not in _DATASET_REGISTRY:
        available = ", ".join(sorted(_DATASET_REGISTRY.keys()))
        raise KeyError(f"Unknown dataset '{cfg.pde}'. Registered: [{available}]")
    return _DATASET_REGISTRY[cfg.pde](cfg, split=split, transform=transform)


def list_models() -> list[str]:
    """Return sorted list of registered model names."""
    _ensure_default_models_imported()
    return sorted([*_MODEL_REGISTRY.keys(), "fno", "ffno", "transolver"])


def list_datasets() -> list[str]:
    """Return sorted list of registered dataset names."""
    _ensure_default_datasets_imported()
    return sorted(_DATASET_REGISTRY.keys())
