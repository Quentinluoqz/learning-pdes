"""Deterministic failure classification and bounded recovery policies.

The classifier intentionally consumes only the Slurm state and stderr tail.
It does not know about trainer log formats, models, or datasets.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Literal, Mapping


class FailureClass(str, Enum):
    """Failure categories understood by the scheduler's recovery policy."""

    OOM = "OOM"
    TIMEOUT = "TIMEOUT"
    PREEMPTED = "PREEMPTED"
    NODE_FAIL = "NODE_FAIL"
    ENV_ERROR = "ENV_ERROR"
    CODE_ERROR = "CODE_ERROR"
    UNKNOWN = "UNKNOWN"


ActionKind = Literal["resubmit", "abandon", "halt_all"]


@dataclass(frozen=True)
class Action:
    """A proposed scheduler action; constructing it has no external effect."""

    kind: ActionKind
    new_overrides: dict[str, Any]
    time_multiplier: float
    reason: str


def classify(err_tail: str, slurm_state: str) -> FailureClass:
    """Classify one failure from its stderr tail and Slurm accounting state.

    Rules run from specific, authoritative evidence to the generic Python
    traceback fallback.  Case-insensitive matching makes the policy tolerant
    of minor CUDA and Slurm presentation differences.
    """

    error = str(err_tail or "")
    error_lower = error.lower()
    state = str(slurm_state or "").upper()

    # Slurm can report the OOM in
    # accounting even when the Python CUDA exception never reaches stderr.
    if "OUT_OF_MEMORY" in state or "cuda out of memory" in error_lower:
        return FailureClass.OOM

    if "TIMEOUT" in state or "due to time limit" in error_lower:
        return FailureClass.TIMEOUT

    if "PREEMPTED" in state:
        return FailureClass.PREEMPTED

    # Architecture 5.3 records BOOT_FAIL as the same infrastructure class.
    if "NODE_FAIL" in state or "BOOT_FAIL" in state:
        return FailureClass.NODE_FAIL

    # CUDA builds can lack kernels for a newer compute capability.
    if "no kernel image is available" in error_lower or "cuda capability sm_" in error_lower:
        return FailureClass.ENV_ERROR

    # A broken dependency and
    # missing torch._higher_order_ops.triton_kernel_wrap are environment
    # failures, despite both stderr tails also containing Python tracebacks.
    if (
        "modulenotfounderror:" in error_lower
        or "importerror:" in error_lower
        or "cannot import name" in error_lower
    ):
        return FailureClass.ENV_ERROR

    # Treat common shared-filesystem outages as environment failures while
    # leaving ordinary application FileNotFoundError instances as code errors.
    shared_fs_markers = (
        "stale file handle",
        "transport endpoint is not connected",
        "input/output error on shared filesystem",
    )
    if any(marker in error_lower for marker in shared_fs_markers):
        return FailureClass.ENV_ERROR

    # A tail-truncated device-placement error may omit the traceback header.
    if "input type (torch.cuda.floattensor) and weight type (torch.floattensor)" in error_lower:
        return FailureClass.CODE_ERROR

    if "traceback (most recent call last)" in error_lower:
        return FailureClass.CODE_ERROR

    return FailureClass.UNKNOWN


def _copy_overrides(overrides: Mapping[str, Any] | None) -> dict[str, Any]:
    return dict(overrides or {})


def _halved_batch_overrides(overrides: Mapping[str, Any] | None) -> dict[str, Any]:
    updated = _copy_overrides(overrides)
    key = "training.batch_size" if "training.batch_size" in updated else "batch_size"
    if key not in updated:
        raise ValueError("OOM recovery requires a training.batch_size override")

    raw_batch_size = updated[key]
    try:
        batch_size = int(raw_batch_size)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"batch_size must be an integer, got {raw_batch_size!r}") from exc
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    halved = max(1, batch_size // 2)
    updated[key] = str(halved) if isinstance(raw_batch_size, str) else halved
    return updated


def decide(
    failure_class: FailureClass,
    attempts: int,
    overrides: Mapping[str, Any] | None,
) -> Action:
    """Return the bounded action for ``failure_class`` without executing it.

    ``attempts`` counts prior automatic policy resubmissions, not the initial
    submission.  PREEMPTED and NODE_FAIL resubmissions deliberately do not
    increment that counter in the scheduler.
    """

    if not isinstance(failure_class, FailureClass):
        failure_class = FailureClass(str(failure_class))
    if isinstance(attempts, bool) or int(attempts) < 0:
        raise ValueError("attempts must be a non-negative integer")
    attempts = int(attempts)
    current = _copy_overrides(overrides)

    if failure_class is FailureClass.OOM:
        if attempts >= 2:
            return Action(
                "abandon",
                current,
                1.0,
                "OOM retry limit reached after two automatic batch-size reductions.",
            )
        updated = _halved_batch_overrides(current)
        return Action(
            "resubmit",
            updated,
            1.0,
            "CUDA OOM: halve training.batch_size and resubmit the same logical run.",
        )

    if failure_class is FailureClass.TIMEOUT:
        if attempts >= 3:
            return Action(
                "abandon",
                current,
                1.0,
                "TIMEOUT retry limit reached after three checkpoint-resume attempts.",
            )
        return Action(
            "resubmit",
            current,
            1.5,
            "TIMEOUT: resubmit unchanged so P03 last.pt resume can continue with 1.5x time.",
        )

    if failure_class in {FailureClass.PREEMPTED, FailureClass.NODE_FAIL}:
        return Action(
            "resubmit",
            current,
            1.0,
            f"{failure_class.value} is an infrastructure failure; resubmit unchanged "
            "without charging an attempt.",
        )

    if failure_class is FailureClass.ENV_ERROR:
        return Action(
            "halt_all",
            current,
            1.0,
            "Environment failure: cancel every in-flight job and require preflight review.",
        )

    if failure_class is FailureClass.CODE_ERROR:
        return Action(
            "abandon",
            current,
            1.0,
            "Python/code failure is not safe to retry automatically; preserve the traceback.",
        )

    if attempts >= 1:
        return Action(
            "abandon",
            current,
            1.0,
            "UNKNOWN retry limit reached after one diagnostic resubmission.",
        )
    return Action(
        "resubmit",
        current,
        1.0,
        "Unknown failure: allow one unchanged diagnostic resubmission.",
    )


__all__ = ["Action", "ActionKind", "FailureClass", "classify", "decide"]
