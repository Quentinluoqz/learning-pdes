"""Model evaluator: runs a trained model on a test set and returns metrics.

The ``Evaluator`` class loads a checkpoint, runs inference on a DataLoader,
and computes all standard metrics (relative L2, MSE, MAE, max error).

Usage::

    from src.evaluation.evaluator import Evaluator
    evaluator = Evaluator(model, test_loader, device="cuda")
    results = evaluator.evaluate()
    # results = {"relative_l2": 0.012, "mse": 3.4e-5, ...}

    # With checkpoint loading:
    evaluator = Evaluator.from_checkpoint(
        "results/exp_a/fno1d_42/checkpoints/best.pt",
        model, test_loader, device="cuda"
    )
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.data import DataLoader

from src.models.input_utils import ensure_batch_channel_first
from src.training.metrics import compute_all_metrics, count_parameters, model_size_mb


class Evaluator:
    """Run a trained model on a test set and collect metrics.

    Args:
        model: A trained ``nn.Module`` (already on the correct device).
        test_loader: DataLoader for the test split.
        device: Torch device string.
    """

    def __init__(
        self,
        model: nn.Module,
        test_loader: DataLoader,
        device: str = "cuda",
    ) -> None:
        self.model = model.to(device)
        self.test_loader = test_loader
        self.device = device

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        model: nn.Module,
        test_loader: DataLoader,
        device: str = "cuda",
    ) -> "Evaluator":
        """Create an evaluator by loading model weights from a checkpoint.

        Args:
            checkpoint_path: Path to a ``.pt`` checkpoint saved by ``Trainer``.
            model: An untrained model instance with the correct architecture.
            test_loader: DataLoader for the test split.
            device: Torch device string.

        Returns:
            Initialised ``Evaluator`` with loaded weights.
        """
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        return cls(model, test_loader, device)

    @torch.no_grad()
    def evaluate(self) -> dict[str, Any]:
        """Run inference on the full test set and compute metrics.

        Returns:
            Dict with keys:
                - ``"relative_l2"``: Mean relative L2 error.
                - ``"mse"``: Mean squared error.
                - ``"mae"``: Mean absolute error.
                - ``"max_error"``: Worst-case absolute error.
                - ``"param_count"``: Number of trainable parameters.
                - ``"model_size_mb"``: Model memory footprint.
                - ``"n_test_samples"``: Number of test samples evaluated.
        """
        self.model.eval()

        all_preds: list[Tensor] = []
        all_targets: list[Tensor] = []

        for batch in self.test_loader:
            x, y = self._unpack_batch(batch)
            x = x.to(self.device)
            y = y.to(self.device)

            pred = self.model(x)
            all_preds.append(pred.cpu())
            all_targets.append(y.cpu())

        preds = torch.cat(all_preds, dim=0)
        targets = torch.cat(all_targets, dim=0)

        metrics = compute_all_metrics(preds, targets)
        metrics["param_count"] = count_parameters(self.model)
        metrics["model_size_mb"] = model_size_mb(self.model)
        metrics["n_test_samples"] = preds.shape[0]

        return metrics

    @torch.no_grad()
    def predict(self) -> tuple[Tensor, Tensor]:
        """Run inference and return all predictions and targets.

        Returns:
            preds:   ``(N, *spatial)`` tensor of model predictions.
            targets: ``(N, *spatial)`` tensor of ground-truth targets.
        """
        self.model.eval()
        all_preds: list[Tensor] = []
        all_targets: list[Tensor] = []

        for batch in self.test_loader:
            x, y = self._unpack_batch(batch)
            x = x.to(self.device)
            pred = self.model(x)
            all_preds.append(pred.cpu())
            all_targets.append(y)

        return torch.cat(all_preds, dim=0), torch.cat(all_targets, dim=0)

    def _unpack_batch(self, batch: Any) -> tuple[Tensor, Tensor]:
        if isinstance(batch, (tuple, list)):
            return ensure_batch_channel_first(batch[0], batch[1])
        if isinstance(batch, dict):
            return ensure_batch_channel_first(batch["input"], batch["target"])
        raise TypeError(f"Unsupported batch type: {type(batch)}")
