from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from src.evaluation import profiler


class IdentityModel(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


@pytest.mark.parametrize(
    ("pde", "t_in", "expected"),
    [
        ("burgers_1d", 10, (1, 64)),
        ("burgers_official", 10, (1, 64)),
        ("darcy_2d", 10, (1, 64, 64)),
        ("darcy_official", 10, (1, 64, 64)),
        ("navier_stokes_2d", 10, (10, 64, 64)),
    ],
)
def test_input_shape_matches_dataset_channels(
    pde: str,
    t_in: int,
    expected: tuple[int, ...],
) -> None:
    data_cfg = SimpleNamespace(pde=pde, t_in=t_in)

    assert profiler.input_shape_for_data(data_cfg, 64) == expected


def test_batch_size_benchmark_uses_every_requested_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed: list[tuple[tuple[int, ...], int]] = []

    def fake_benchmark(
        _model: nn.Module,
        input_shape: tuple[int, ...],
        *,
        batch_size: int,
        **_kwargs: object,
    ) -> dict[str, float]:
        observed.append((input_shape, batch_size))
        return {"mean_ms": float(batch_size)}

    monkeypatch.setattr(profiler, "benchmark_inference", fake_benchmark)
    results = profiler.benchmark_across_batch_sizes(
        IdentityModel(),
        (1, 32),
        [1, 8, 32],
        device="cpu",
    )

    assert observed == [((1, 32), 1), ((1, 32), 8), ((1, 32), 32)]
    assert list(results) == [1, 8, 32]


def test_benchmark_rejects_zero_timed_runs() -> None:
    with pytest.raises(ValueError, match="n_runs must be positive"):
        profiler.benchmark_inference(
            IdentityModel(),
            (1, 8),
            device="cpu",
            n_warmup=0,
            n_runs=0,
        )
