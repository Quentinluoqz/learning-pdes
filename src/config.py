"""Configuration engine: YAML loading, deep-merging, and typed dataclass schema.

Config hierarchy (later overrides earlier):
    1. Hard-coded defaults in dataclasses
    2. defaults.yaml
    3. Experiment YAML (e.g., experiments/exp_b_data_efficiency.yaml)
    4. CLI --override key=value pairs

Usage:
    from src.config import load_config
    cfg = load_config("configs/experiments/exp_a_baseline.yaml", overrides={"model.width": 128})
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml

_AGENT_LAUNCH_OVERRIDE_KEYS = {
    "_agent.init_from",
    "_agent.time_multiplier",
}

# ---------------------------------------------------------------------------
# Typed config dataclasses
# ---------------------------------------------------------------------------


@dataclass
class DataConfig:
    """Parameters controlling PDE dataset generation / loading.

    Attributes:
        pde: Identifier string. One of
            {"burgers_1d", "darcy_2d", "navier_stokes_2d",
            "burgers_official", "darcy_official"}.
        resolution: Spatial grid size.
            - Burgers 1D: number of spatial points (e.g., 64 → 64-point grid).
            - Darcy 2D: grid side length (e.g., 64 → 64x64 grid).
            - Navier-Stokes 2D: periodic grid side length.
        n_train: Number of training samples.
        n_test: Number of test samples.
        noise_std: Std-dev of Gaussian noise injected into inputs/outputs.
            0.0 means clean data. Used by experiments D and E.
        noise_on_target: If True, noise is also added to the output field.
            If False, only the input field is corrupted.
        noise_on_test: Apply the noise transform to held-out data. Defaults to
            False so the robustness protocol is noisy training / clean test.
        viscosity: Viscosity coefficient for Burgers equation (nu).
        T: Final simulation time for Burgers equation.
        ic_type: Initial-condition sampling strategy for Burgers.
            One of {"fourier_sum", "piecewise_constant", "gaussian_bumps"}.
        t_in: Number of uniformly recorded Navier-Stokes vorticity snapshots
            stacked as input channels.
        t_out: Navier-Stokes target snapshot index.  The dataset maps
            snapshots 0..t_in-1 to snapshot t_out.
        record_dt: Physical time between saved Navier-Stokes snapshots.
        correlation_length: Spatial correlation length for Darcy permeability fields.
            Controls smoothness of the random log-permeability field.
        contrast: Ratio of max/min permeability for Darcy flow.
        subsample_factor: Spatial down-sampling factor for resolution-shift experiments.
            1 = no subsampling. 2 = half resolution, etc.
        target_resolution: If > 0, resize inputs/outputs to this resolution at
            evaluation time (for coarse→fine generalization tests).
    """

    pde: str = "burgers_1d"
    data_root: str = "data/generated"
    # This identifies the canonical PDE split and is deliberately independent
    # of ExperimentConfig.seed (model/training randomness).
    seed: int = 42
    resolution: int = 64
    n_train: int = 1000
    n_test: int = 200
    noise_std: float = 0.0
    noise_on_target: bool = False
    noise_on_test: bool = False

    # Burgers-specific
    viscosity: float = 0.01
    T: float = 1.0
    ic_type: str = "fourier_sum"

    # Navier-Stokes-specific
    t_in: int = 10
    t_out: int = 20
    record_dt: float = 1.0

    # Darcy-specific
    correlation_length: float = 0.1
    contrast: float = 10.0

    # Resolution-shift
    subsample_factor: int = 1
    target_resolution: int = 0

    # Published FNO benchmark files.  These fields are intentionally part of
    # the typed config so source hashes survive config snapshots and campaign
    # manifests instead of being hidden in loader implementation details.
    official_root: str = "data/official"
    source_file: str = ""
    source_sha256: str = ""
    train_source_file: str = ""
    train_source_sha256: str = ""
    test_source_file: str = ""
    test_source_sha256: str = ""
    source_resolution: int = 0
    downsample_factor: int = 1
    resolution_by_pde: dict[str, int] = field(default_factory=dict)
    source_resolution_by_pde: dict[str, int] = field(default_factory=dict)
    downsample_factor_by_pde: dict[str, int] = field(default_factory=dict)
    target_resolution_by_pde: dict[str, int] = field(default_factory=dict)

    # Testing / generation only. Training should fail if generated data is missing.
    allow_missing_data: bool = False


@dataclass
class ModelConfig:
    """Architecture hyper-parameters shared across all models.

    Attributes:
        name: Model identifier. Architecture families ``fno``, ``ffno``, and
            ``transolver`` are resolved to dimension-specific implementations
            from the active PDE.
            "fno" is an architecture-family alias resolved to fno1d/fno2d
            from the active PDE.
        width: Hidden channel width used throughout the network.
            - FNO: number of Fourier feature channels.
            - DeepONet: branch/trunk hidden width.
            - U-Net: base channel count.
        modes: Number of retained Fourier modes per layer (FNO only).
            For FNO-2D this is applied to both spatial dimensions.
        n_layers: Number of main network layers.
            - FNO: number of Fourier + local-linear blocks.
            - DeepONet: number of hidden layers in branch and trunk MLPs.
            - U-Net: number of encoder/decoder levels.
        activation: Activation function name. One of {"gelu", "relu", "tanh"}.
        dropout: Dropout probability (0.0 = no dropout).
        branch_width: DeepONet branch-network hidden width (overrides `width` if set).
        trunk_width: DeepONet trunk-network hidden width (overrides `width` if set).
        branch_layers: Number of hidden layers in the branch network.
        trunk_layers: Number of hidden layers in the trunk network.
        in_channels: Input channels for convolutional operator models.
            If 0, the registry resolves this from the data config.
        out_channels: Output channels for convolutional operator models.
    """

    name: str = "fno"
    width: int = 64
    modes: int = 16
    n_layers: int = 4
    activation: str = "gelu"
    dropout: float = 0.0

    # DeepONet-specific (fall back to `width` if 0)
    branch_width: int = 0
    trunk_width: int = 0
    branch_layers: int = 0
    trunk_layers: int = 0
    in_channels: int = 0
    out_channels: int = 1

    # Optional paper-protocol controls.  Defaults preserve the existing model
    # exactly; fno_paper.yaml opts into coordinates, last-layer semantics, and
    # per-PDE hyperparameters from the archived ICLR implementation.
    add_grid: bool = False
    activate_last: bool = True
    spectral_weight_init: str = "normal"
    data_normalization: str = "none"
    width_by_pde: dict[str, int] = field(default_factory=dict)
    modes_by_pde: dict[str, int] = field(default_factory=dict)
    normalization_by_pde: dict[str, str] = field(default_factory=dict)
    width_by_model: dict[str, int] = field(default_factory=dict)
    modes_by_model: dict[str, int] = field(default_factory=dict)
    n_layers_by_model: dict[str, int] = field(default_factory=dict)
    activation_by_model: dict[str, str] = field(default_factory=dict)
    normalization_by_model: dict[str, str] = field(default_factory=dict)

    # Factorized FNO controls.  Names are deliberately architecture-prefixed
    # where they could otherwise be confused with the top-level network depth.
    ff_factor: int = 4
    ff_layers: int = 2
    share_weight: bool = True
    ff_weight_norm: bool = False
    layer_norm: bool = False
    input_dropout: float = 0.0
    spectral_gain: float = 1.0

    # Transolver / Physics-Attention controls.
    n_heads: int = 8
    slice_num: int = 64
    mlp_ratio: int = 1
    ref: int = 8
    unified_pos: bool = True
    attention_kernel: int = 3


@dataclass
class TrainingConfig:
    """Optimizer and training-loop settings.

    Attributes:
        epochs: Total training epochs.
        batch_size: Mini-batch size.
        lr: Peak learning rate.
        scheduler: LR scheduler type. One of {"cosine", "step", "none"}.
        step_size: Period of learning rate decay (only for scheduler="step").
        gamma: Multiplicative factor of learning rate decay (only for scheduler="step").
        weight_decay: L2 regularization coefficient.
        grad_clip: Max gradient norm (0.0 = no clipping).
        log_every: Print training loss every N epochs.
        checkpoint_every: Save checkpoint every N epochs. 0 = only save best.
        resume: Checkpoint resume mode. One of {"auto", "never"}.
        amp: Enable bfloat16 autocast for forward/loss on supported devices.
        compile: Enable ``torch.compile`` for the model when available.
        expected_world_size: Expected number of training ranks.  ``1`` keeps
            ordinary single-process training; scaling jobs fail closed when
            Slurm/torchrun launch a different world size.
        global_batch_size: Optional global batch size witness.  When positive,
            it must equal ``batch_size * actual_world_size``.
        run_tag: Human-readable protocol tag (for example ``"g2"``) that is
            included in non-default run identities.
    """

    epochs: int = 500
    batch_size: int = 32
    lr: float = 1e-3
    scheduler: str = "cosine"
    step_size: int = 100
    gamma: float = 0.5
    weight_decay: float = 1e-4
    grad_clip: float = 0.0
    log_every: int = 10
    checkpoint_every: int = 0
    resume: str = "auto"
    amp: bool = False
    compile: bool = False
    expected_world_size: int = 1
    global_batch_size: int = 0
    run_tag: str = ""
    # Existing campaigns historically interpreted ``epochs`` as an inclusive
    # maximum epoch index. Paper reproductions opt into count semantics so
    # epochs=500 means exactly 500 optimizer passes (indices 0..499).
    exact_epoch_count: bool = False
    optimizer: str = "adam"
    derivative_loss_weight: float = 0.0
    # Historical campaigns selected best.pt on the test split.  Keep that
    # behaviour as an explicit compatibility mode; new scientific protocols
    # should set ``selection_split: validation`` so the test set is evaluated
    # only after checkpoint selection.
    selection_split: str = "test"
    validation_fraction: float = 0.1
    # A non-zero horizon keeps LR schedules invariant when ASHA promotes a
    # checkpoint from a shorter rung into a longer one.
    scheduler_horizon: int = 0
    epochs_by_model: dict[str, int] = field(default_factory=dict)
    batch_size_by_model: dict[str, int] = field(default_factory=dict)
    lr_by_model: dict[str, float] = field(default_factory=dict)
    scheduler_by_model: dict[str, str] = field(default_factory=dict)
    weight_decay_by_model: dict[str, float] = field(default_factory=dict)
    grad_clip_by_model: dict[str, float] = field(default_factory=dict)
    optimizer_by_model: dict[str, str] = field(default_factory=dict)
    derivative_loss_weight_by_model: dict[str, float] = field(default_factory=dict)


@dataclass
class ExperimentConfig:
    """Top-level config composing data, model, training, and experiment metadata.

    Attributes:
        name: Human-readable experiment identifier (used for result directory naming).
        description: One-line description of the experiment purpose.
        seed: Random seed for reproducibility (numpy, torch, python).
        device: Torch device string. One of {"cuda", "cpu", "mps"}.
        data: Data sub-config.
        model: Model sub-config.
        training: Training sub-config.
        sweep: Dict mapping dotted config keys to lists of values.
            Each key defines an axis of a grid search. For example:
                {"data.n_train": [50, 100, 500], "model.name": ["fno1d", "deeponet"]}
            produces 3×2 = 6 runs.
    """

    name: str = "exp_a_baseline"
    description: str = ""
    seed: int = 42
    device: str = "cuda"
    data_dir: str = "data/generated"
    results_dir: str = "results"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    sweep: dict[str, list[Any]] = field(default_factory=dict)
    # Optional union of conditional grids. Each block has ``name``, ``sweep``,
    # and optional fixed ``overrides``. The ordinary ``sweep`` remains a common
    # cross-product applied to every block.
    sweep_blocks: list[dict[str, Any]] = field(default_factory=list)
    sweep_exclude: list[dict[str, Any]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# YAML helpers
# ---------------------------------------------------------------------------


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge *override* into *base* (mutates and returns *base*).

    For nested dicts the merge is recursive. For all other types the override
    value replaces the base value.
    """
    for key, value in override.items():
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value
    return base


def _yaml_to_dataclass(raw: dict, cls: type) -> Any:
    """Instantiate a dataclass and reject misspelled or unsupported fields."""
    import dataclasses

    if not isinstance(raw, dict):
        raise TypeError(f"{cls.__name__} config must be a mapping, got {type(raw).__name__}")
    field_names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(raw) - field_names
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} field(s): " + ", ".join(sorted(unknown)))
    return cls(**raw)


def _validate_override_keys(overrides: dict[str, str]) -> None:
    """Reject CLI/sweep paths that cannot affect the typed config."""
    import dataclasses

    top_level = {f.name for f in dataclasses.fields(ExperimentConfig)}
    nested = {
        "data": {f.name for f in dataclasses.fields(DataConfig)},
        "model": {f.name for f in dataclasses.fields(ModelConfig)},
        "training": {f.name for f in dataclasses.fields(TrainingConfig)},
    }
    for key in overrides:
        parts = key.split(".")
        valid = (
            len(parts) == 1
            and parts[0] in top_level
            or len(parts) == 2
            and parts[0] in nested
            and parts[1] in nested[parts[0]]
        )
        if not valid:
            raise ValueError(f"Unknown config override path: {key!r}")


def _validate_config(cfg: ExperimentConfig) -> None:
    """Validate protocol enums and numeric ranges before any work starts."""
    if cfg.device not in {"cuda", "cpu", "mps"}:
        raise ValueError(f"device must be 'cuda', 'cpu', or 'mps', got {cfg.device!r}")

    data = cfg.data
    if data.pde not in {
        "burgers_1d",
        "burgers_official",
        "darcy_2d",
        "darcy_official",
        "navier_stokes_2d",
    }:
        raise ValueError(f"Unknown data.pde={data.pde!r}")
    for name in ("resolution", "n_train", "n_test", "t_in"):
        if int(getattr(data, name)) <= 0:
            raise ValueError(f"data.{name} must be positive")
    if data.t_out < data.t_in:
        raise ValueError("data.t_out must be greater than or equal to data.t_in")
    if data.noise_std < 0:
        raise ValueError("data.noise_std must be non-negative")
    if data.subsample_factor < 1 or data.downsample_factor < 1:
        raise ValueError("data subsampling factors must be positive")
    if data.target_resolution < 0 or data.source_resolution < 0:
        raise ValueError("data source/target resolutions must be non-negative")

    model = cfg.model
    if model.width <= 0 or model.modes <= 0 or model.n_layers <= 0:
        raise ValueError("model.width, model.modes, and model.n_layers must be positive")
    if not 0.0 <= model.dropout < 1.0 or not 0.0 <= model.input_dropout < 1.0:
        raise ValueError("model dropout values must be in [0, 1)")
    if model.in_channels < 0 or model.out_channels <= 0:
        raise ValueError("model channel counts are invalid")
    if model.n_heads <= 0 or model.slice_num <= 0:
        raise ValueError("model.n_heads and model.slice_num must be positive")

    training = cfg.training
    if training.epochs <= 0 or training.batch_size <= 0:
        raise ValueError("training.epochs and training.batch_size must be positive")
    if training.lr <= 0 or training.step_size <= 0:
        raise ValueError("training.lr and training.step_size must be positive")
    if training.gamma <= 0:
        raise ValueError("training.gamma must be positive")
    if training.weight_decay < 0 or training.grad_clip < 0:
        raise ValueError("training weight decay and gradient clipping must be non-negative")
    if training.log_every <= 0 or training.checkpoint_every < 0:
        raise ValueError("training logging/checkpoint intervals are invalid")
    if training.scheduler not in {"cosine", "step", "onecycle", "none"}:
        raise ValueError(f"Unknown training.scheduler={training.scheduler!r}")
    if training.optimizer not in {"adam", "adamw"}:
        raise ValueError(f"Unknown training.optimizer={training.optimizer!r}")
    if training.resume not in {"auto", "never"}:
        raise ValueError(f"Unknown training.resume={training.resume!r}")
    if training.selection_split not in {"validation", "test"}:
        raise ValueError(f"Unknown training.selection_split={training.selection_split!r}")
    if not 0.0 < training.validation_fraction < 1.0:
        raise ValueError("training.validation_fraction must be strictly between 0 and 1")
    if training.scheduler_horizon < 0:
        raise ValueError("training.scheduler_horizon must be non-negative")
    if training.scheduler_horizon and training.scheduler_horizon < training.epochs:
        raise ValueError("training.scheduler_horizon must be zero or at least training.epochs")
    if training.expected_world_size <= 0 or training.global_batch_size < 0:
        raise ValueError("training world/global batch settings are invalid")


def _resolve_inherits(raw: dict, config_dir: Path) -> dict:
    """Load and merge 'inherits' blocks before resolving the main config.

    The `inherits` key maps sub-config names to YAML file paths relative to
    `config_dir`. Each loaded file is merged into the corresponding sub-dict.
    """
    inherits = raw.pop("inherits", {})
    for sub_key, rel_path in inherits.items():
        parent_path = config_dir / rel_path
        with open(parent_path) as f:
            parent_raw = yaml.safe_load(f) or {}
        raw.setdefault(sub_key, {})
        _deep_merge(parent_raw, raw[sub_key])
        raw[sub_key] = parent_raw
    return raw


def _apply_overrides(raw: dict, overrides: dict[str, str]) -> dict:
    """Apply dotted-path CLI overrides, e.g. {"model.width": "128"}.

    Values are cast to int/float/bool where possible.
    """

    def _cast(val: str) -> Any:
        if val.lower() in ("true", "false"):
            return val.lower() == "true"
        try:
            return int(val)
        except ValueError:
            pass
        try:
            return float(val)
        except ValueError:
            pass
        return val

    for dotted_key, raw_val in overrides.items():
        keys = dotted_key.split(".")
        node = raw
        for k in keys[:-1]:
            node = node.setdefault(k, {})
        node[keys[-1]] = _cast(raw_val)
    return raw


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def load_config(
    path: str | Path,
    overrides: Optional[dict[str, str]] = None,
) -> ExperimentConfig:
    """Load an experiment config from YAML, applying inherits and CLI overrides.

    Args:
        path: Path to the experiment YAML file (e.g., "configs/experiments/exp_a_baseline.yaml").
        overrides: Dotted-path overrides from the command line.

    Returns:
        Fully-resolved ExperimentConfig dataclass instance.

    Example::

        cfg = load_config(
            "configs/experiments/exp_b_data_efficiency.yaml",
            overrides={"model.name": "deeponet", "data.n_train": "250"},
        )
        assert cfg.model.name == "deeponet"
    """
    path = Path(path)
    config_dir = path.parent.parent  # configs/

    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise TypeError(f"Top-level config must be a mapping: {path}")

    defaults_path = config_dir / "defaults.yaml"
    if defaults_path.exists():
        with open(defaults_path) as f:
            defaults_raw = yaml.safe_load(f) or {}
        raw = _deep_merge(defaults_raw, raw)

    raw = _resolve_inherits(raw, config_dir)

    # The scheduler carries launch-only metadata alongside config overrides.
    # It must never enter the typed scientific config or its identity hash.
    provided_overrides = overrides or {}
    unknown_agent_overrides = {
        key
        for key in provided_overrides
        if key.startswith("_agent.") and key not in _AGENT_LAUNCH_OVERRIDE_KEYS
    }
    if unknown_agent_overrides:
        raise ValueError(
            "Unknown agent launch override(s): " + ", ".join(sorted(unknown_agent_overrides))
        )
    config_overrides = {
        key: value
        for key, value in provided_overrides.items()
        if key not in _AGENT_LAUNCH_OVERRIDE_KEYS
    }
    explicit_overrides = set(config_overrides)
    if config_overrides:
        _validate_override_keys(config_overrides)
        raw = _apply_overrides(raw, config_overrides)

    import dataclasses

    top_level_fields = {f.name for f in dataclasses.fields(ExperimentConfig)}
    unknown_top_level = set(raw) - top_level_fields
    if unknown_top_level:
        raise ValueError(
            "Unknown ExperimentConfig field(s): " + ", ".join(sorted(unknown_top_level))
        )

    # Build sub-configs
    data_cfg = _yaml_to_dataclass(raw.get("data", {}), DataConfig)
    data_cfg.data_root = raw.get("data_dir", data_cfg.data_root)
    if "data.resolution" not in explicit_overrides:
        data_cfg.resolution = int(data_cfg.resolution_by_pde.get(data_cfg.pde, data_cfg.resolution))
    if "data.source_resolution" not in explicit_overrides:
        data_cfg.source_resolution = int(
            data_cfg.source_resolution_by_pde.get(data_cfg.pde, data_cfg.source_resolution)
        )
    if "data.downsample_factor" not in explicit_overrides:
        data_cfg.downsample_factor = int(
            data_cfg.downsample_factor_by_pde.get(data_cfg.pde, data_cfg.downsample_factor)
        )
    if "data.target_resolution" not in explicit_overrides:
        data_cfg.target_resolution = int(
            data_cfg.target_resolution_by_pde.get(data_cfg.pde, data_cfg.target_resolution)
        )
    model_cfg = _yaml_to_dataclass(raw.get("model", {}), ModelConfig)
    # Per-PDE defaults are resolved here, after the data PDE is known, while
    # retaining the documented rule that explicit CLI/sweep overrides win.
    if "model.width" not in explicit_overrides:
        model_cfg.width = int(model_cfg.width_by_model.get(model_cfg.name, model_cfg.width))
        model_cfg.width = int(model_cfg.width_by_pde.get(data_cfg.pde, model_cfg.width))
    if "model.modes" not in explicit_overrides:
        model_cfg.modes = int(model_cfg.modes_by_model.get(model_cfg.name, model_cfg.modes))
        model_cfg.modes = int(model_cfg.modes_by_pde.get(data_cfg.pde, model_cfg.modes))
    if "model.n_layers" not in explicit_overrides:
        model_cfg.n_layers = int(
            model_cfg.n_layers_by_model.get(model_cfg.name, model_cfg.n_layers)
        )
    if "model.activation" not in explicit_overrides:
        model_cfg.activation = str(
            model_cfg.activation_by_model.get(model_cfg.name, model_cfg.activation)
        )
    if "model.data_normalization" not in explicit_overrides:
        model_cfg.data_normalization = str(
            model_cfg.normalization_by_model.get(model_cfg.name, model_cfg.data_normalization)
        )
        model_cfg.data_normalization = str(
            model_cfg.normalization_by_pde.get(data_cfg.pde, model_cfg.data_normalization)
        )
    training_cfg = _yaml_to_dataclass(raw.get("training", {}), TrainingConfig)
    training_model_maps = {
        "epochs": training_cfg.epochs_by_model,
        "batch_size": training_cfg.batch_size_by_model,
        "lr": training_cfg.lr_by_model,
        "scheduler": training_cfg.scheduler_by_model,
        "weight_decay": training_cfg.weight_decay_by_model,
        "grad_clip": training_cfg.grad_clip_by_model,
        "optimizer": training_cfg.optimizer_by_model,
        "derivative_loss_weight": training_cfg.derivative_loss_weight_by_model,
    }
    for field_name, values in training_model_maps.items():
        if f"training.{field_name}" not in explicit_overrides and model_cfg.name in values:
            setattr(training_cfg, field_name, values[model_cfg.name])

    cfg = ExperimentConfig(
        name=raw.get("name", "unnamed"),
        description=raw.get("description", ""),
        seed=raw.get("seed", 42),
        device=raw.get("device", "cuda"),
        data_dir=raw.get("data_dir", "data/generated"),
        results_dir=raw.get("results_dir", "results"),
        data=data_cfg,
        model=model_cfg,
        training=training_cfg,
        sweep=raw.get("sweep", {}),
        sweep_blocks=raw.get("sweep_blocks", []),
        sweep_exclude=raw.get("sweep_exclude", []),
    )
    for key in cfg.sweep:
        _validate_override_keys({str(key): ""})
    for block in cfg.sweep_blocks:
        if not isinstance(block, dict):
            raise TypeError("Each sweep_blocks entry must be a mapping")
        for key in block.get("sweep", {}) or {}:
            _validate_override_keys({str(key): ""})
        for key in block.get("overrides", {}) or {}:
            _validate_override_keys({str(key): ""})
    for pattern in cfg.sweep_exclude:
        if not isinstance(pattern, dict):
            raise TypeError("Each sweep_exclude entry must be a mapping")
        for key in pattern:
            _validate_override_keys({str(key): ""})
    _validate_config(cfg)
    return cfg
