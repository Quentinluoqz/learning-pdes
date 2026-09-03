"""Portable compute-node preflight for CUDA training environments.

The checks cover CUDA/PyTorch compatibility, required Torch internals, SymPy,
and U-Net lazy-layer device placement. A JSON artifact is written even when a
check fails so diagnostics can be inspected without rerunning a training array.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def _git_commit() -> str | None:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return completed.stdout.strip() or None


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _run_check(name: str, check: Callable[[], dict[str, Any] | None]) -> dict[str, Any]:
    try:
        details = check() or {}
    except BaseException as exc:  # Persist diagnostics from import/runtime failures too.
        return {
            "name": name,
            "ok": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }
    return {"name": name, "ok": True, "details": details}


def _synchronize_cuda(torch_module: Any, device: Any) -> None:
    """Turn asynchronous CUDA launch failures into a failing preflight check."""
    torch_module.cuda.synchronize(device)


def _cuda_check() -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("torch.cuda.is_available() is false on this compute allocation")
    device = torch.device("cuda")
    sample = torch.ones(8, device=device)
    sample.square_()
    _synchronize_cuda(torch, device)
    return {
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "device_name": torch.cuda.get_device_name(0),
        "device_capability": list(torch.cuda.get_device_capability(0)),
        "visible_device_count": torch.cuda.device_count(),
    }


def _torch_internal_imports() -> dict[str, Any]:
    import sympy
    import torch._dynamo.variables.functions  # noqa: F401
    import torch._higher_order_ops.triton_kernel_wrap  # noqa: F401

    return {"sympy_version": sympy.__version__}


def _prepare_unet_sample(sample: Any, device: Any) -> Any:
    """Apply the same channel convention used by the training entrypoint."""
    from src.models.input_utils import ensure_channel_first

    return ensure_channel_first(sample).to(device)


def _unet_cuda_forward() -> dict[str, Any]:
    import torch

    from src.config import ModelConfig
    from src.models.input_utils import initialize_model
    from src.models.unet_baseline import UNetBaseline

    model = UNetBaseline(ModelConfig(name="unet", width=8, n_layers=2))
    sample = _prepare_unet_sample(torch.randn(2, 64), "cuda")
    model = initialize_model(model, sample, device="cuda")
    output = model(sample)
    _synchronize_cuda(torch, torch.device("cuda"))
    if output.device.type != "cuda":
        raise RuntimeError(f"U-Net forward returned {output.device}, expected CUDA")
    return {"input_shape": list(sample.shape), "output_shape": list(output.shape)}


def _ddp_nccl_all_reduce(expected_world_size: int) -> dict[str, Any]:
    """Exercise one CUDA rank per GPU through a real NCCL collective.

    This is deliberately separate from the one-GPU preflight checks: it is
    launched by ``torchrun`` only after Slurm has granted an exact g2/g4
    allocation.  The result proves that local-rank device binding, rendezvous,
    NCCL initialisation, synchronization, and an all-reduce all work on the
    allocated node.
    """
    import torch
    import torch.distributed as dist

    required = ("RANK", "WORLD_SIZE", "LOCAL_RANK")
    missing = [name for name in required if not os.environ.get(name)]
    if missing:
        raise RuntimeError(
            "NCCL smoke must be launched with torchrun; missing " + ", ".join(missing)
        )
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    if world_size != expected_world_size:
        raise RuntimeError(
            f"NCCL smoke world-size mismatch: expected {expected_world_size}, got {world_size}"
        )
    if not torch.cuda.is_available():
        raise RuntimeError("torch.cuda.is_available() is false for NCCL smoke")
    visible_device_count = torch.cuda.device_count()
    if visible_device_count != expected_world_size:
        raise RuntimeError(
            "NCCL smoke requires one visible CUDA device per rank: "
            f"expected {expected_world_size}, found {visible_device_count}"
        )
    if not 0 <= local_rank < visible_device_count:
        raise RuntimeError(
            f"LOCAL_RANK={local_rank} is outside visible CUDA device range {visible_device_count}"
        )

    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    owns_process_group = not dist.is_initialized()
    try:
        if owns_process_group:
            dist.init_process_group(backend="nccl")
        if dist.get_backend() != "nccl":
            raise RuntimeError(f"NCCL smoke requires nccl backend, got {dist.get_backend()}")
        value = torch.tensor(float(rank + 1), device=device)
        _synchronize_cuda(torch, device)
        dist.all_reduce(value, op=dist.ReduceOp.SUM)
        _synchronize_cuda(torch, device)
        expected_sum = expected_world_size * (expected_world_size + 1) / 2
        actual_sum = float(value.item())
        if actual_sum != expected_sum:
            raise RuntimeError(f"NCCL all-reduce returned {actual_sum}, expected {expected_sum}")
        dist.barrier()
        _synchronize_cuda(torch, device)
        return {
            "rank": rank,
            "world_size": world_size,
            "local_rank": local_rank,
            "device_name": torch.cuda.get_device_name(local_rank),
            "all_reduce_sum": actual_sum,
        }
    finally:
        if owns_process_group and dist.is_initialized():
            dist.destroy_process_group()


def _pip_check() -> dict[str, Any]:
    completed = subprocess.run(
        [sys.executable, "-m", "pip", "check"], capture_output=True, text=True, check=False
    )
    if completed.returncode:
        raise RuntimeError(completed.stdout + completed.stderr)
    return {"output": completed.stdout.strip()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate the platform GPU training environment")
    parser.add_argument("--output", required=True, help="JSON artifact path")
    parser.add_argument(
        "--ddp-world-size",
        type=int,
        help="run only the torchrun/NCCL all-reduce smoke at this exact world size",
    )
    args = parser.parse_args(argv)

    if args.ddp_world_size is not None:
        if args.ddp_world_size not in {2, 4}:
            parser.error("--ddp-world-size must be 2 or 4 for the controlled scaling smoke")
        checks = [
            _run_check(
                "ddp_nccl_all_reduce",
                lambda: _ddp_nccl_all_reduce(args.ddp_world_size),
            )
        ]
        mode = "ddp_nccl_smoke"
    else:
        checks = [
            _run_check("cuda", _cuda_check),
            _run_check("torch_internal_imports_and_sympy", _torch_internal_imports),
            _run_check("unet_cuda_forward", _unet_cuda_forward),
            _run_check("pip_check", _pip_check),
        ]
        mode = "single_gpu_preflight"
    rank = int(os.environ.get("RANK", "0"))
    payload = {
        "schema_version": 1,
        "mode": mode,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "host": os.environ.get("SLURMD_NODENAME"),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "partition": os.environ.get("SLURM_JOB_PARTITION"),
        "git_commit": _git_commit(),
        "python": sys.version.split()[0],
        "checks": checks,
        "ok": all(check["ok"] for check in checks),
    }
    # torchrun starts one process per rank; only rank zero owns the shared
    # artifact path.  Every rank still exits non-zero on its own failed check.
    if rank == 0:
        _atomic_json(Path(args.output), payload)
        print(json.dumps(payload, indent=2))
    return 0 if payload["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
