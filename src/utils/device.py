"""Device selection and mixed-precision helpers.

Usage::

    from src.utils.device import get_device, autocast_context
    device = get_device("cuda")
    with autocast_context(device):
        output = model(input)
"""

from __future__ import annotations

import os
from contextlib import nullcontext

import torch


def _cuda_is_required() -> bool:
    return os.environ.get("LPDE_REQUIRE_CUDA", "").strip().lower() in {"1", "true", "yes"}


def get_device(requested: str = "cuda") -> torch.device:
    """Resolve a device string to an available torch.device.

    Falls back gracefully:
        - "cuda" → CUDA if available, else MPS (Apple Silicon), else CPU.
        - "mps"  → MPS if available, else CPU.
        - "cpu"  → always CPU.

    Args:
        requested: One of ``"cuda"``, ``"mps"``, ``"cpu"``.

    Returns:
        A ``torch.device`` instance.

    Example::

        device = get_device("cuda")
        model = model.to(device)
    """
    requested = requested.lower()
    require_cuda = _cuda_is_required()

    if require_cuda and requested != "cuda":
        raise RuntimeError(f"LPDE_REQUIRE_CUDA=1 requires config.device='cuda'; got {requested!r}.")

    if requested == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if require_cuda:
            raise RuntimeError(
                "LPDE_REQUIRE_CUDA=1 but torch.cuda.is_available() is false. "
                "Refusing CPU/MPS fallback for a GPU experiment."
            )
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            print("CUDA not available, falling back to MPS.")
            return torch.device("mps")
        print("CUDA not available, falling back to CPU.")
        return torch.device("cpu")

    if requested == "mps":
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        print("MPS not available, falling back to CPU.")
        return torch.device("cpu")

    if requested == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unknown device {requested!r}; expected 'cuda', 'mps', or 'cpu'")


def distributed_env() -> dict[str, int] | None:
    """Return validated torchrun metadata, rejecting a partial rank environment."""
    keys = ("RANK", "WORLD_SIZE", "LOCAL_RANK")
    present = {key: key in os.environ for key in keys}
    if not any(present.values()):
        return None
    if not all(present.values()):
        missing = ", ".join(key for key in keys if not present[key])
        raise RuntimeError(
            "Partial distributed environment detected; missing "
            f"{missing}. Launch all ranks through torchrun/srun."
        )
    try:
        env = {key.lower(): int(os.environ[key]) for key in keys}
    except ValueError as exc:
        raise RuntimeError("RANK, WORLD_SIZE, and LOCAL_RANK must be integers.") from exc
    # Normalise the public field names rather than leaking environment spelling.
    rank = env["rank"]
    world_size = env["world_size"]
    local_rank = env["local_rank"]
    if world_size < 1 or not 0 <= rank < world_size or local_rank < 0:
        raise RuntimeError(
            "Invalid distributed environment: "
            f"RANK={rank}, WORLD_SIZE={world_size}, LOCAL_RANK={local_rank}."
        )
    return {"rank": rank, "world_size": world_size, "local_rank": local_rank}


def distributed_world_size() -> int:
    """Return torchrun's world size, or one for standard single-process jobs."""
    env = distributed_env()
    return env["world_size"] if env is not None else 1


def is_main_process() -> bool:
    """Return true for rank zero (and for a non-distributed invocation)."""
    env = distributed_env()
    return env is None or env["rank"] == 0


def bind_device_to_local_rank(device: torch.device | str) -> torch.device:
    """Bind CUDA workers to their validated LOCAL_RANK device."""
    resolved = torch.device(device)
    env = distributed_env()
    if env is None or resolved.type != "cuda":
        return resolved
    count = torch.cuda.device_count()
    if env["local_rank"] >= count:
        raise RuntimeError(
            f"LOCAL_RANK={env['local_rank']} exceeds visible CUDA device count {count}."
        )
    torch.cuda.set_device(env["local_rank"])
    return torch.device("cuda", env["local_rank"])


def autocast_context(device: torch.device | str, enabled: bool = True):
    """Return a torch.autocast context manager for mixed-precision training.

    On CUDA and CPU, this enables bfloat16 autocast.  On MPS, autocast is
    disabled because mixed-precision operator coverage is still incomplete.

    Args:
        device: The torch device being used.
        enabled: If False, returns a no-op context.

    Returns:
        A context manager for mixed-precision forward passes.

    Example::

        with autocast_context(device):
            loss = criterion(model(x), y)
        loss.backward()
    """
    if not enabled:
        return nullcontext()

    device = torch.device(device)

    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    elif device.type == "mps":
        # MPS autocast not fully supported yet; fall back to float32
        return nullcontext()
    else:
        return torch.autocast(device_type="cpu", dtype=torch.bfloat16)
