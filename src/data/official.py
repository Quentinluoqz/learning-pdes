"""Integrity-checked loaders for the original FNO ``.mat`` datasets.

The official files are fetched separately and kept outside git.  Loading is
deliberately network-free: each configured source must already exist under
``cfg.official_root`` and its SHA-256 digest must match the digest frozen in
the data config before :func:`scipy.io.loadmat` is called.

The original FNO protocol uses two Darcy files (one per split) and one
combined Burgers file.  Darcy fields are ``coeff`` -> ``sol``; importantly,
``coeff`` is the piecewise-constant coefficient itself, not ``log(coeff)``.
Burgers fields are ``a`` -> ``u`` and use the first ``n_train`` samples for
training and the last ``n_test`` samples for testing.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from pathlib import Path
from typing import Any, Callable, Literal, Optional

import numpy as np
import torch
from scipy.io import loadmat

from src.data.base import PDEDataset
from src.data.paths import DATASET_SCHEMA_VERSION
from src.registry import register_dataset

OFFICIAL_DATASET_SCHEMA_VERSION = DATASET_SCHEMA_VERSION
OFFICIAL_NORMALIZATION_EPS = 1e-5
_SHA256_RE = re.compile(r"[0-9a-fA-F]{64}")
_NORMALIZATION_KEYS = ("input_mean", "input_std", "target_mean", "target_std")


def file_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Return the SHA-256 digest of ``path`` without loading it all at once."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_file_sha256(path: str | Path, expected_sha256: str) -> str:
    """Validate a source file and return its actual lowercase SHA-256 digest.

    Hashing happens before MATLAB parsing so a corrupt or substituted source
    fails closed.  An expected digest is mandatory; accepting an unhashed
    official file would make benchmark provenance dependent on a filename.
    """
    source_path = Path(path)
    if not source_path.is_file():
        raise FileNotFoundError(
            f"Official dataset file not found: {source_path}. "
            "Fetch and verify it with `python scripts/fetch_official_data.py`."
        )
    if not isinstance(expected_sha256, str) or _SHA256_RE.fullmatch(expected_sha256) is None:
        raise ValueError("Official dataset source SHA-256 must be exactly 64 hexadecimal digits.")

    expected = expected_sha256.lower()
    actual = file_sha256(source_path)
    if not hmac.compare_digest(actual, expected):
        raise ValueError(
            f"Official dataset SHA-256 mismatch for {source_path}: "
            f"expected {expected}, got {actual}. Refusing to load the file."
        )
    return actual


def official_dataset_signature(
    *,
    dataset: str,
    split: str,
    source_file: str,
    source_sha256: str,
    source_resolution: int,
    downsample_factor: int,
    resolution: int,
    n_samples: int,
) -> dict[str, Any]:
    """Return the canonical provenance signature for one loaded split."""
    return {
        "schema_version": OFFICIAL_DATASET_SCHEMA_VERSION,
        "pde": dataset,
        "split": split,
        "source_file": source_file,
        "source_sha256": source_sha256,
        "source_resolution": source_resolution,
        "downsample_factor": downsample_factor,
        "resolution": resolution,
        "n_samples": n_samples,
    }


def official_signature_sha256(signature: dict[str, Any]) -> str:
    """Hash a canonical official-dataset signature for manifests/results."""
    payload = json.dumps(signature, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _normalization_stats(
    inputs: torch.Tensor,
    targets: torch.Tensor,
) -> dict[str, torch.Tensor | float]:
    """Compute the original FNO protocol's per-grid training statistics."""
    if inputs.shape[0] == 0:
        raise ValueError("Official dataset normalization requires at least one training sample.")
    # Match the paper-era ``UnitGaussianNormalizer`` exactly: ``torch.std``
    # used the sample standard deviation and the epsilon was added to the
    # denominator, rather than used as a lower clamp.
    return {
        "input_mean": inputs.mean(dim=0),
        "input_std": inputs.std(dim=0, unbiased=True) + OFFICIAL_NORMALIZATION_EPS,
        "target_mean": targets.mean(dim=0),
        "target_std": targets.std(dim=0, unbiased=True) + OFFICIAL_NORMALIZATION_EPS,
        "eps": OFFICIAL_NORMALIZATION_EPS,
    }


def _validate_normalization_stats(
    stats: Any,
    spatial_shape: tuple[int, ...],
) -> dict[str, torch.Tensor | float]:
    if not isinstance(stats, dict):
        raise ValueError("cfg._official_normalization must be a dictionary of train statistics.")
    for key in _NORMALIZATION_KEYS:
        value = stats.get(key)
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != spatial_shape:
            raise ValueError(
                f"cfg._official_normalization[{key!r}] must be a tensor with shape {spatial_shape}."
            )
        if not torch.isfinite(value).all():
            raise ValueError(f"cfg._official_normalization[{key!r}] contains NaN or infinity.")
    for key in ("input_std", "target_std"):
        if torch.any(stats[key] < OFFICIAL_NORMALIZATION_EPS):
            raise ValueError(
                f"cfg._official_normalization[{key!r}] must be at least "
                f"{OFFICIAL_NORMALIZATION_EPS}."
            )
    return stats


def _required_cfg_value(cfg: Any, name: str) -> Any:
    if not hasattr(cfg, name):
        raise ValueError(f"Official dataset config is missing required field {name!r}.")
    value = getattr(cfg, name)
    if value is None or (isinstance(value, str) and not value.strip()):
        raise ValueError(f"Official dataset config field {name!r} must not be empty.")
    return value


def _source_path(cfg: Any, filename: str | Path) -> Path:
    path = Path(filename).expanduser()
    if path.is_absolute():
        return path
    root = Path(getattr(cfg, "official_root", "data/official")).expanduser()
    return root / path


def _validated_protocol(cfg: Any) -> tuple[int, int, int]:
    source_resolution = int(_required_cfg_value(cfg, "source_resolution"))
    downsample_factor = int(_required_cfg_value(cfg, "downsample_factor"))
    resolution = int(_required_cfg_value(cfg, "resolution"))
    if source_resolution < 1:
        raise ValueError(f"source_resolution must be positive, got {source_resolution}.")
    if downsample_factor < 1:
        raise ValueError(f"downsample_factor must be positive, got {downsample_factor}.")

    # Python's [::factor] keeps index zero and, for Darcy, the boundary at 420.
    expected_resolution = (source_resolution - 1) // downsample_factor + 1
    if resolution != expected_resolution:
        raise ValueError(
            "Official dataset resolution/downsampling mismatch: "
            f"source_resolution={source_resolution} with downsample_factor="
            f"{downsample_factor} produces {expected_resolution} points, "
            f"but cfg.resolution={resolution}."
        )
    return source_resolution, downsample_factor, resolution


def _sample_count(cfg: Any, split: str) -> int:
    count = int(cfg.n_train if split == "train" else cfg.n_test)
    if count < 0:
        raise ValueError(f"Official dataset sample count must be non-negative, got {count}.")
    return count


def _load_sliced_field(
    path: Path,
    *,
    field: str,
    spatial_rank: int,
    source_resolution: int,
    downsample_factor: int,
    n_samples: int,
    selection: Literal["head", "tail"],
) -> tuple[torch.Tensor, tuple[int, ...]]:
    """Load one MATLAB field, validate its layout, and copy only the used slice."""
    payload = loadmat(path, variable_names=[field])
    if field not in payload:
        visible = sorted(key for key in payload if not key.startswith("__"))
        raise ValueError(
            f"Official dataset field {field!r} is missing from {path}; available fields: {visible}."
        )

    values = np.asarray(payload[field])
    expected_ndim = spatial_rank + 1
    if values.ndim != expected_ndim:
        raise ValueError(
            f"Official dataset field {field!r} in {path} must be {expected_ndim}D "
            f"(samples + {spatial_rank} spatial dimensions), got shape {values.shape}."
        )
    if not np.issubdtype(values.dtype, np.number) or np.iscomplexobj(values):
        raise ValueError(
            f"Official dataset field {field!r} in {path} must contain real numeric values."
        )

    expected_spatial = (source_resolution,) * spatial_rank
    if tuple(values.shape[1:]) != expected_spatial:
        raise ValueError(
            f"Official dataset source-resolution mismatch for field {field!r} in {path}: "
            f"expected spatial shape {expected_spatial}, got {tuple(values.shape[1:])}."
        )
    if n_samples > values.shape[0]:
        raise ValueError(
            f"Official dataset field {field!r} in {path} has {values.shape[0]} samples, "
            f"but this split requests {n_samples}."
        )

    sample_slice = slice(0, n_samples) if selection == "head" else slice(-n_samples, None)
    if n_samples == 0:
        sample_slice = slice(0, 0)
    spatial_slice = (slice(None, None, downsample_factor),) * spatial_rank
    selected = values[(sample_slice, *spatial_slice)]
    if not np.isfinite(selected).all():
        raise ValueError(f"Official dataset field {field!r} in {path} contains NaN or infinity.")

    # Own a compact native-endian float32 buffer; do not retain the full loadmat array.
    compact = np.array(selected, dtype=np.float32, order="C", copy=True)
    return torch.from_numpy(compact), tuple(values.shape)


def _load_official_pair(
    path: Path,
    *,
    input_field: str,
    target_field: str,
    spatial_rank: int,
    source_resolution: int,
    downsample_factor: int,
    resolution: int,
    n_samples: int,
    selection: Literal["head", "tail"],
) -> tuple[torch.Tensor, torch.Tensor, int]:
    inputs, input_source_shape = _load_sliced_field(
        path,
        field=input_field,
        spatial_rank=spatial_rank,
        source_resolution=source_resolution,
        downsample_factor=downsample_factor,
        n_samples=n_samples,
        selection=selection,
    )
    targets, target_source_shape = _load_sliced_field(
        path,
        field=target_field,
        spatial_rank=spatial_rank,
        source_resolution=source_resolution,
        downsample_factor=downsample_factor,
        n_samples=n_samples,
        selection=selection,
    )
    if input_source_shape != target_source_shape:
        raise ValueError(
            f"Official dataset fields in {path} have different source shapes: "
            f"{input_field}={input_source_shape}, {target_field}={target_source_shape}."
        )

    expected_shape = (n_samples,) + (resolution,) * spatial_rank
    if tuple(inputs.shape) != expected_shape or tuple(targets.shape) != expected_shape:
        raise ValueError(
            f"Official dataset downsampled shape mismatch for {path}: expected "
            f"{expected_shape}, got {tuple(inputs.shape)}/{tuple(targets.shape)}."
        )
    return inputs, targets, input_source_shape[0]


class _OfficialMatDataset(PDEDataset):
    """Shared sample protocol and provenance attributes for official datasets."""

    data_signature: dict[str, Any]
    dataset_signature: dict[str, Any]
    signature: dict[str, Any]
    signature_sha256: str
    source_path: Path
    source_sha256: str
    downsample_factor: int
    normalization: dict[str, torch.Tensor | float]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.inputs[idx]
        y = self.targets[idx]
        if self.transform is not None:
            x, y = self.transform(x, y)
        return x, y

    def _bind_signature(
        self,
        *,
        source_path: Path,
        source_sha256: str,
        source_resolution: int,
        n_samples: int,
    ) -> None:
        self.source_path = source_path
        self.source_sha256 = source_sha256
        signature = official_dataset_signature(
            dataset=self.pde_name,
            split=self.split,
            source_file=source_path.name,
            source_sha256=source_sha256,
            source_resolution=source_resolution,
            downsample_factor=self.downsample_factor,
            resolution=int(self.resolution),
            n_samples=n_samples,
        )
        self.data_signature = signature
        # Alias retained for callers that use the generated-data terminology.
        self.dataset_signature = signature
        self.signature = signature
        self.signature_sha256 = official_signature_sha256(signature)

    def _attach_normalization(
        self,
        cfg: Any,
        load_train_pair: Callable[[], tuple[torch.Tensor, torch.Tensor]],
    ) -> None:
        """Bind train-only normalization stats to both the dataset and shared cfg."""
        spatial_shape = tuple(self.inputs.shape[1:])
        configured = getattr(cfg, "_official_normalization", None)
        if configured is None:
            train_inputs, train_targets = (
                (self.inputs, self.targets) if self.split == "train" else load_train_pair()
            )
            configured = _normalization_stats(train_inputs, train_targets)
            setattr(cfg, "_official_normalization", configured)
        self.normalization = _validate_normalization_stats(configured, spatial_shape)


@register_dataset("darcy_official")
class DarcyOfficialDataset(_OfficialMatDataset):
    """Official piecewise-constant Darcy benchmark (``coeff`` -> ``sol``)."""

    def __init__(
        self,
        cfg: Any,
        split: str = "train",
        transform: Optional[Callable] = None,
    ) -> None:
        if split not in {"train", "test"}:
            raise ValueError(f"Unknown dataset split: {split!r}")
        super().__init__(cfg, split=split, transform=transform)
        self.pde_name = "darcy_official"
        source_resolution, self.downsample_factor, self.resolution = _validated_protocol(cfg)
        n_samples = _sample_count(cfg, split)

        filename_attr = f"{split}_source_file"
        digest_attr = f"{split}_source_sha256"
        configured_filename = _required_cfg_value(cfg, filename_attr)
        configured_digest = _required_cfg_value(cfg, digest_attr)
        source_path = _source_path(cfg, configured_filename)
        source_sha256 = validate_file_sha256(source_path, configured_digest)

        self.inputs, self.targets, _ = _load_official_pair(
            source_path,
            input_field="coeff",
            target_field="sol",
            spatial_rank=2,
            source_resolution=source_resolution,
            downsample_factor=self.downsample_factor,
            resolution=self.resolution,
            n_samples=n_samples,
            selection="head",
        )
        self.x_grid = torch.linspace(0, 1, self.resolution)
        self.y_grid = torch.linspace(0, 1, self.resolution)
        self._bind_signature(
            source_path=source_path,
            source_sha256=source_sha256,
            source_resolution=source_resolution,
            n_samples=n_samples,
        )

        def _load_train_pair() -> tuple[torch.Tensor, torch.Tensor]:
            train_filename = _required_cfg_value(cfg, "train_source_file")
            train_digest = _required_cfg_value(cfg, "train_source_sha256")
            train_path = _source_path(cfg, train_filename)
            validate_file_sha256(train_path, train_digest)
            train_inputs, train_targets, _ = _load_official_pair(
                train_path,
                input_field="coeff",
                target_field="sol",
                spatial_rank=2,
                source_resolution=source_resolution,
                downsample_factor=self.downsample_factor,
                resolution=self.resolution,
                n_samples=int(cfg.n_train),
                selection="head",
            )
            return train_inputs, train_targets

        self._attach_normalization(cfg, _load_train_pair)


@register_dataset("burgers_official")
class BurgersOfficialDataset(_OfficialMatDataset):
    """Official Burgers benchmark (``a`` -> ``u``) with disjoint end splits."""

    def __init__(
        self,
        cfg: Any,
        split: str = "train",
        transform: Optional[Callable] = None,
    ) -> None:
        if split not in {"train", "test"}:
            raise ValueError(f"Unknown dataset split: {split!r}")
        super().__init__(cfg, split=split, transform=transform)
        self.pde_name = "burgers_official"
        source_resolution, self.downsample_factor, self.resolution = _validated_protocol(cfg)
        n_samples = _sample_count(cfg, split)

        configured_filename = _required_cfg_value(cfg, "source_file")
        configured_digest = _required_cfg_value(cfg, "source_sha256")
        source_path = _source_path(cfg, configured_filename)
        source_sha256 = validate_file_sha256(source_path, configured_digest)
        selection: Literal["head", "tail"] = "head" if split == "train" else "tail"

        self.inputs, self.targets, source_sample_count = _load_official_pair(
            source_path,
            input_field="a",
            target_field="u",
            spatial_rank=1,
            source_resolution=source_resolution,
            downsample_factor=self.downsample_factor,
            resolution=self.resolution,
            n_samples=n_samples,
            selection=selection,
        )
        if int(cfg.n_train) + int(cfg.n_test) > source_sample_count:
            raise ValueError(
                "Official Burgers train/test split would overlap: "
                f"n_train={cfg.n_train} + n_test={cfg.n_test} exceeds "
                f"the {source_sample_count} available samples."
            )

        self.x_grid = torch.linspace(0, 1, self.resolution)
        self._bind_signature(
            source_path=source_path,
            source_sha256=source_sha256,
            source_resolution=source_resolution,
            n_samples=n_samples,
        )

        def _load_train_pair() -> tuple[torch.Tensor, torch.Tensor]:
            train_inputs, train_targets, _ = _load_official_pair(
                source_path,
                input_field="a",
                target_field="u",
                spatial_rank=1,
                source_resolution=source_resolution,
                downsample_factor=self.downsample_factor,
                resolution=self.resolution,
                n_samples=int(cfg.n_train),
                selection="head",
            )
            return train_inputs, train_targets

        self._attach_normalization(cfg, _load_train_pair)
