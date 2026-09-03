"""Generic training loop for all model architectures.

The ``Trainer`` class is model-agnostic: it receives a ``nn.Module``, a pair
of DataLoaders (train / val), and a ``TrainingConfig``, then runs the
standard train → validate → checkpoint loop.

Usage::

    from src.training.trainer import Trainer
    trainer = Trainer(model, train_loader, val_loader, cfg, device="cuda")
    best_metrics = trainer.train()

The trainer logs metrics incrementally to ``results/<run_dir>/metrics.json``
so that partial runs still produce usable data.
"""

from __future__ import annotations

import json
import os
import random
import signal
import time
import warnings
from collections import OrderedDict
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch import Tensor
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from src.models.input_utils import ensure_batch_channel_first
from src.training.losses import relative_gradient_l2_loss, relative_l2_loss
from src.training.metrics import count_parameters
from src.utils.device import autocast_context, distributed_env

_STATE_PREFIXES = ("module.", "_orig_mod.")


def _strip_state_prefixes(key: str) -> str:
    """Remove nested DDP/compile wrapper prefixes from a checkpoint key."""
    changed = True
    while changed:
        changed = False
        for prefix in _STATE_PREFIXES:
            if key.startswith(prefix):
                key = key.removeprefix(prefix)
                changed = True
    return key


def strip_compile_prefix_from_state_dict(
    state_dict: Mapping[str, Tensor],
) -> OrderedDict[str, Tensor]:
    """Remove DDP and ``torch.compile`` wrapper prefixes from state-dict keys."""
    stripped = OrderedDict(
        (
            _strip_state_prefixes(key),
            value,
        )
        for key, value in state_dict.items()
    )

    metadata = getattr(state_dict, "_metadata", None)
    if metadata is not None:
        stripped._metadata = OrderedDict(  # type: ignore[attr-defined]
            (
                _strip_state_prefixes(key),
                value,
            )
            for key, value in metadata.items()
        )
    return stripped


class Trainer:
    """Model-agnostic training loop with checkpointing and metric logging.

    Args:
        model: Any ``nn.Module`` whose ``forward(x) -> pred`` matches the
               dataset tensor shapes.
        train_loader: DataLoader for training split.
        val_loader: DataLoader for validation / test split.
        cfg: TrainingConfig with optimizer and scheduler settings.
        device: Torch device string (e.g., "cuda", "cpu", "mps").
        run_dir: Directory for checkpoints and metrics.  Created if needed.
        loss_fn: Loss function.  Defaults to ``relative_l2_loss``.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        cfg: Any,
        device: str = "cuda",
        run_dir: str | Path = "results/run",
        loss_fn: Optional[Any] = None,
        sampler_seed: int = 0,
        init_from: str | Path | None = None,
    ) -> None:
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.cfg = cfg
        self.sampler_seed = int(sampler_seed)
        self._validate_resume_mode()
        self.device = torch.device(device)
        self._setup_distributed()
        try:
            self._validate_distributed_protocol()
        except BaseException:
            self._destroy_distributed()
            raise
        if self.is_distributed:
            self.train_loader = self._with_distributed_sampler(train_loader, shuffle=True)
        self._checkpoint_model = model.to(self.device)
        self._forward_model = self._maybe_compile_model(self._checkpoint_model)
        self.model = self._wrap_distributed_model(self._forward_model)
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir = self.run_dir / "checkpoints"
        self.last_checkpoint_path = self.checkpoint_dir / "last.pt"
        self.init_from = Path(init_from).expanduser() if init_from is not None else None

        # Optimizer
        optimizer_name = str(getattr(cfg, "optimizer", "adam")).lower()
        optimizer_cls = {
            "adam": torch.optim.Adam,
            "adamw": torch.optim.AdamW,
        }.get(optimizer_name)
        if optimizer_cls is None:
            raise ValueError(f"Unknown optimizer {optimizer_name!r}; expected 'adam' or 'adamw'")
        self.optimizer = optimizer_cls(
            self.model.parameters(),
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
        )

        # Scheduler
        self.scheduler = self._build_scheduler()

        # Loss
        self.loss_fn = loss_fn or relative_l2_loss

        # Tracking
        self.best_val_loss = float("inf")
        self.metrics_history: list[dict[str, Any]] = []
        self.start_epoch = 1
        self._checkpoint_exit_requested = False

        self._install_signal_handlers()
        # A checkpoint owned by this run directory is always the authoritative
        # continuation source.  ``init_from`` exists for ASHA promotion into a
        # *new* run directory and therefore only applies to a genuine cold
        # start.  With resume="never", an existing local checkpoint means an
        # intentional fresh restart, so the external checkpoint is ignored too.
        if self.last_checkpoint_path.exists():
            if getattr(self.cfg, "resume", "auto") == "auto":
                self._load_last_checkpoint(self.last_checkpoint_path, promoted=False)
        elif self.init_from is not None:
            self._load_last_checkpoint(self.init_from, promoted=True)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def train(self) -> dict[str, Any]:
        """Run the full training loop.

        Returns:
            Dict with keys ``"best_val_loss"``, ``"best_epoch"``,
            ``"total_time_sec"``, and ``"param_count"``.
        """
        start_time = time.time()
        param_count = count_parameters(self._checkpoint_model)
        try:
            exact_epoch_count = bool(getattr(self.cfg, "exact_epoch_count", False))
            # Historical project runs number epochs from 1 through ``epochs``.
            # Paper-faithful runs instead mirror ``range(epochs)`` from the
            # archived executable: a fresh run is 0..epochs-1, while a resumed
            # run continues at completed_epoch+1 as usual.
            first_epoch = (
                0
                if exact_epoch_count and self.start_epoch == 1 and not self.metrics_history
                else self.start_epoch
            )
            stop_epoch = self.cfg.epochs if exact_epoch_count else self.cfg.epochs + 1
            for epoch in range(first_epoch, stop_epoch):
                epoch_start = time.time()
                train_start = time.time()
                train_loss, n_train_samples = self._train_epoch(epoch)
                training_wall_time = self._max_across_ranks(time.time() - train_start)
                validation_start = time.time()
                val_loss = self._validate()
                epoch_wall_time = self._max_across_ranks(time.time() - epoch_start)
                validation_wall_time = self._max_across_ranks(time.time() - validation_start)
                # Strong-scaling throughput is training throughput. Validation
                # intentionally runs on rank zero over the full test split and
                # is reported separately rather than biasing this denominator.
                samples_per_sec = n_train_samples / max(training_wall_time, 1e-12)
                if self.cfg.scheduler != "onecycle":
                    self.scheduler.step()

                record = {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "lr": self.optimizer.param_groups[0]["lr"],
                    "samples_per_sec": samples_per_sec,
                    "training_wall_seconds": training_wall_time,
                    "validation_wall_seconds": validation_wall_time,
                    "epoch_wall_seconds": epoch_wall_time,
                }
                self.metrics_history.append(record)

                if self.is_main_process and epoch % self.cfg.log_every == 0:
                    print(
                        f"[{epoch}/{self.cfg.epochs}] "
                        f"train={train_loss:.6f}  val={val_loss:.6f}  "
                        f"lr={record['lr']:.2e}"
                    )

                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self._save_checkpoint("best.pt", epoch)
                    self._checkpoint_barrier()

                if self.cfg.checkpoint_every > 0 and epoch % self.cfg.checkpoint_every == 0:
                    self._save_checkpoint(f"epoch_{epoch}.pt", epoch)
                    self._checkpoint_barrier()

                self._save_last_checkpoint(epoch)
                self._checkpoint_barrier()
                if self._exit_requested_across_ranks():
                    if self.is_main_process:
                        print(f"Saved checkpoint at epoch {epoch}; exiting with code 3")
                    raise SystemExit(3)

            total_time = self._max_across_ranks(time.time() - start_time)
            self._save_metrics()
            return {
                "best_val_loss": self.best_val_loss,
                "best_epoch": self._best_epoch(),
                "total_time_sec": total_time,
                "param_count": param_count,
                "samples_per_sec": self._mean_samples_per_sec(),
                "amp_requested": bool(getattr(self.cfg, "amp", False)),
                "amp_active": bool(
                    getattr(self.cfg, "amp", False) and self.device.type in {"cuda", "cpu"}
                ),
                "compile_requested": bool(getattr(self.cfg, "compile", False)),
                "compile_active": bool(self._compiled_model_active),
            }
        finally:
            self._destroy_distributed()

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _validate_resume_mode(self) -> None:
        """Validate checkpoint resume mode early for clear config failures."""
        if getattr(self.cfg, "resume", "auto") not in {"auto", "never"}:
            raise ValueError(f"training.resume must be 'auto' or 'never', got {self.cfg.resume!r}")

    def _setup_distributed(self) -> None:
        """Initialise torchrun DDP for multi-rank launches only."""
        env = distributed_env()
        self.rank = 0 if env is None else env["rank"]
        self.world_size = 1 if env is None else env["world_size"]
        self.local_rank = 0 if env is None else env["local_rank"]
        self.is_distributed = self.world_size > 1
        self._owns_process_group = False
        if not self.is_distributed:
            return
        if not dist.is_available():
            raise RuntimeError("torch.distributed is unavailable in this PyTorch build.")
        if self.device.type == "cuda":
            torch.cuda.set_device(self.local_rank)
            self.device = torch.device("cuda", self.local_rank)
            backend = "nccl"
        else:
            # CPU/Gloo is intentionally useful for unit tests.  Production GPU
            # jobs set LPDE_REQUIRE_CUDA in the Slurm wrapper and fail earlier.
            backend = "gloo"
        if not dist.is_initialized():
            dist.init_process_group(backend=backend)
            self._owns_process_group = True

    def _validate_distributed_protocol(self) -> None:
        """Fail closed when the planned scaling protocol differs from launch."""
        expected = int(getattr(self.cfg, "expected_world_size", 1))
        if expected < 1:
            raise ValueError("training.expected_world_size must be positive")
        if expected != self.world_size:
            raise RuntimeError(
                "Distributed world-size mismatch: "
                f"config expects {expected}, launch has {self.world_size}."
            )
        global_batch = int(getattr(self.cfg, "global_batch_size", 0))
        if global_batch < 0:
            raise ValueError("training.global_batch_size must be non-negative")
        if global_batch and global_batch != int(self.cfg.batch_size) * self.world_size:
            raise RuntimeError(
                "Global batch mismatch: "
                f"per-rank batch {self.cfg.batch_size} × world size {self.world_size} "
                f"!= configured global batch {global_batch}."
            )

    @property
    def is_main_process(self) -> bool:
        """True for rank zero and for ordinary single-process training."""
        return self.rank == 0

    def _with_distributed_sampler(self, loader: DataLoader, *, shuffle: bool) -> DataLoader:
        """Clone a train DataLoader with a rank-aware sampler.

        Validation is deliberately *not* distributed.  Rank zero evaluates the
        complete clean test set with the underlying module, then broadcasts its
        scalar; this avoids padded/duplicated evaluation samples.
        """
        sampler = DistributedSampler(
            loader.dataset,
            num_replicas=self.world_size,
            rank=self.rank,
            shuffle=shuffle,
            # Each rank may have a different model/data RNG seed. Sampler
            # shuffling must still start from one shared permutation, otherwise
            # rank shards overlap and omit samples.
            seed=self.sampler_seed,
            drop_last=loader.drop_last,
        )
        kwargs: dict[str, Any] = {
            "dataset": loader.dataset,
            "batch_size": loader.batch_size,
            "sampler": sampler,
            "num_workers": loader.num_workers,
            "collate_fn": loader.collate_fn,
            "pin_memory": loader.pin_memory,
            "drop_last": loader.drop_last,
            "timeout": loader.timeout,
            "worker_init_fn": loader.worker_init_fn,
            "generator": loader.generator,
        }
        if loader.num_workers > 0:
            kwargs["prefetch_factor"] = loader.prefetch_factor
            kwargs["persistent_workers"] = loader.persistent_workers
        pin_memory_device = getattr(loader, "pin_memory_device", "")
        if pin_memory_device:
            kwargs["pin_memory_device"] = pin_memory_device
        return DataLoader(**kwargs)

    def _wrap_distributed_model(self, model: nn.Module) -> nn.Module:
        """Wrap a model for gradient synchronisation only when needed."""
        if not self.is_distributed:
            return model
        if self.device.type == "cuda":
            return DistributedDataParallel(
                model,
                device_ids=[self.local_rank],
                output_device=self.local_rank,
            )
        return DistributedDataParallel(model)

    def _sum_across_ranks(self, value: float) -> float:
        if not self.is_distributed:
            return value
        tensor = torch.tensor(value, dtype=torch.float64, device=self.device)
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        return float(tensor.item())

    def _max_across_ranks(self, value: float) -> float:
        if not self.is_distributed:
            return value
        tensor = torch.tensor(value, dtype=torch.float64, device=self.device)
        dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
        return float(tensor.item())

    def _broadcast_from_main(self, value: float) -> float:
        if not self.is_distributed:
            return value
        tensor = torch.tensor(
            value if self.is_main_process else 0.0,
            dtype=torch.float64,
            device=self.device,
        )
        dist.broadcast(tensor, src=0)
        return float(tensor.item())

    def _checkpoint_barrier(self) -> None:
        if self.is_distributed:
            dist.barrier()

    def _exit_requested_across_ranks(self) -> bool:
        if not self.is_distributed:
            return self._checkpoint_exit_requested
        flag = torch.tensor(
            1 if self._checkpoint_exit_requested else 0,
            dtype=torch.int32,
            device=self.device,
        )
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        return bool(flag.item())

    def _destroy_distributed(self) -> None:
        if self.is_distributed and self._owns_process_group and dist.is_initialized():
            dist.destroy_process_group()

    def _maybe_compile_model(self, model: nn.Module) -> nn.Module:
        """Compile the model when requested, warning and falling back on failure."""
        self._compile_requested = bool(getattr(self.cfg, "compile", False))
        self._compiled_model_active = False
        if self.is_distributed and self._compile_requested:
            raise RuntimeError(
                "training.compile=true is not supported for the first DDP protocol release; "
                "set training.compile=false for a reproducible scaling run."
            )
        if not self._compile_requested:
            return model
        if not hasattr(torch, "compile"):
            warnings.warn(
                "training.compile=true requested, but this PyTorch version "
                "does not provide torch.compile; using the original model.",
                RuntimeWarning,
                stacklevel=2,
            )
            return model
        try:
            compiled_model = torch.compile(model)
        except Exception as exc:
            warnings.warn(
                f"torch.compile failed during setup; using the original model. Reason: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
            return model
        self._compiled_model_active = True
        return compiled_model

    def _install_signal_handlers(self) -> None:
        """Request a clean checkpointed exit when Slurm sends SIGUSR1."""
        if not hasattr(signal, "SIGUSR1"):
            return

        def _handle_sigusr1(signum: int, frame: Any) -> None:
            self._checkpoint_exit_requested = True

        try:
            signal.signal(signal.SIGUSR1, _handle_sigusr1)
        except (OSError, RuntimeError, ValueError):
            # Signal handlers can only be installed from the main thread.
            pass

    def _train_epoch(self, epoch: int) -> tuple[float, int]:
        """Run one training epoch.

        Returns:
            Mean training loss and number of training samples processed.
        """
        sampler = getattr(self.train_loader, "sampler", None)
        if isinstance(sampler, DistributedSampler):
            sampler.set_epoch(epoch)

        self.model.train()
        total_loss = 0.0
        n_samples = 0

        for batch in self.train_loader:
            x, y = self._unpack_batch(batch)
            x, y = x.to(self.device), y.to(self.device)

            with autocast_context(self.device, enabled=getattr(self.cfg, "amp", False)):
                pred = self._forward(x)
                loss = self.loss_fn(pred, y)
                derivative_weight = float(getattr(self.cfg, "derivative_loss_weight", 0.0))
                if derivative_weight:
                    loss = loss + derivative_weight * relative_gradient_l2_loss(pred, y)

            self.optimizer.zero_grad()
            loss.backward()
            if self.cfg.grad_clip > 0:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
            self.optimizer.step()
            if self.cfg.scheduler == "onecycle":
                self.scheduler.step()

            batch_size = int(x.shape[0])
            total_loss += loss.item() * batch_size
            n_samples += batch_size

        total_loss = self._sum_across_ranks(total_loss)
        n_samples = int(self._sum_across_ranks(float(n_samples)))
        return total_loss / max(n_samples, 1), n_samples

    @torch.no_grad()
    def _validate(self) -> float:
        """Run validation and return mean loss.

        Returns:
            Mean validation loss over all batches.
        """
        # Do not shard validation with DistributedSampler: it pads non-even
        # datasets and silently duplicates examples.  The bare underlying
        # module on rank zero can evaluate without DDP forward collectives.
        if self.is_distributed and not self.is_main_process:
            return self._broadcast_from_main(0.0)

        self._checkpoint_model.eval()
        total_loss = 0.0
        n_samples = 0
        for batch in self.val_loader:
            x, y = self._unpack_batch(batch)
            x, y = x.to(self.device), y.to(self.device)
            with autocast_context(self.device, enabled=getattr(self.cfg, "amp", False)):
                pred = self._checkpoint_model(x)
                loss = self.loss_fn(pred, y)
            batch_size = int(x.shape[0])
            total_loss += loss.item() * batch_size
            n_samples += batch_size
        value = total_loss / max(n_samples, 1)
        return self._broadcast_from_main(value)

    def _forward(self, x: Tensor) -> Tensor:
        """Run model forward pass, handling DeepONet's extra coord input if needed.

        Args:
            x: Input tensor from the dataset.

        Returns:
            Model prediction with same shape as target.
        """
        # For DeepONetGrid or standard models, forward(x) works directly.
        # If the model is a raw DeepONet, it would need coords — handled by
        # DeepONetGrid wrapper in the model module.
        try:
            return self.model(x)
        except Exception as exc:
            if not self._compiled_model_active:
                raise
            warnings.warn(
                "torch.compile failed during model execution; using the "
                f"original model for the rest of this run. Reason: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
            self._forward_model = self._checkpoint_model
            self.model = self._wrap_distributed_model(self._forward_model)
            self._compiled_model_active = False
            return self.model(x)

    def _unpack_batch(self, batch: tuple | list | dict) -> tuple[Tensor, Tensor]:
        """Extract (input, target) from a batch of various formats.

        Supports:
            - tuple/list of (x, y)
            - dict with keys "input" and "target"
        """
        if isinstance(batch, (tuple, list)):
            return ensure_batch_channel_first(batch[0], batch[1])
        if isinstance(batch, dict):
            return ensure_batch_channel_first(batch["input"], batch["target"])
        raise TypeError(f"Unsupported batch type: {type(batch)}")

    def _build_scheduler(self) -> torch.optim.lr_scheduler.LRScheduler:
        """Build LR scheduler from config.

        Returns:
            A PyTorch LR scheduler.
        """
        horizon = int(getattr(self.cfg, "scheduler_horizon", 0)) or int(self.cfg.epochs)
        if horizon < int(self.cfg.epochs):
            raise ValueError(
                "training.scheduler_horizon must be zero or at least "
                f"training.epochs; got {horizon} < {self.cfg.epochs}"
            )
        if self.cfg.scheduler == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=horizon,
            )
        elif self.cfg.scheduler == "step":
            return torch.optim.lr_scheduler.StepLR(
                self.optimizer, step_size=self.cfg.step_size, gamma=self.cfg.gamma
            )
        elif self.cfg.scheduler == "onecycle":
            return torch.optim.lr_scheduler.OneCycleLR(
                self.optimizer,
                max_lr=self.cfg.lr,
                epochs=horizon,
                steps_per_epoch=len(self.train_loader),
            )
        elif self.cfg.scheduler == "none":
            return torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=lambda e: 1.0)
        raise ValueError(
            "Unknown training scheduler "
            f"{self.cfg.scheduler!r}; expected 'cosine', 'step', 'onecycle', or 'none'"
        )

    def _save_checkpoint(self, filename: str, epoch: int) -> None:
        """Save model and optimizer state to disk.

        Args:
            filename: Name of the checkpoint file.
            epoch: Current epoch number.
        """
        if not self.is_main_process:
            return
        path = self.checkpoint_dir / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": self._checkpoint_state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "scheduler_state_dict": self.scheduler.state_dict(),
                "best_val_loss": self.best_val_loss,
            },
            path,
        )

    def _save_last_checkpoint(self, epoch: int) -> None:
        """Atomically save a full resumable training checkpoint."""
        # Every DDP rank has an intentionally distinct RNG stream.  Gather
        # those streams before rank zero writes the shared checkpoint so that
        # a subsequent multi-rank resume restores the stream belonging to the
        # current rank rather than cloning rank zero's stream everywhere.
        rng_states_by_rank = self._checkpoint_rng_states()
        if not self.is_main_process:
            return
        path = self.last_checkpoint_path
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        try:
            torch.save(
                {
                    "epoch": epoch,
                    "completed_epoch": epoch,
                    "model_state_dict": self._checkpoint_state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "scheduler_state_dict": self.scheduler.state_dict(),
                    "best_val_loss": self.best_val_loss,
                    "metrics_history": self.metrics_history,
                    # ``rng_state`` remains for backwards-compatible
                    # single-process checkpoints.  Distributed restores must use
                    # the rank-indexed representation below.
                    "rng_state": rng_states_by_rank[0],
                    "rng_states_by_rank": rng_states_by_rank,
                    "rng_state_world_size": self.world_size,
                },
                tmp_path,
            )
            os.replace(tmp_path, path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink()

    def _load_last_checkpoint(self, path: Path, *, promoted: bool) -> None:
        """Restore all training state from a local resume or promotion checkpoint."""
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint for --init-from does not exist: {path}")
        checkpoint = torch.load(
            path,
            map_location=self.device,
            weights_only=True,
        )
        self._checkpoint_model.load_state_dict(
            strip_compile_prefix_from_state_dict(checkpoint["model_state_dict"])
        )
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler_state = checkpoint["scheduler_state_dict"]
        current_scheduler_state = self.scheduler.state_dict()
        for field in ("T_max", "total_steps", "step_size"):
            if (
                field in scheduler_state
                and field in current_scheduler_state
                and scheduler_state[field] != current_scheduler_state[field]
            ):
                raise RuntimeError(
                    "Checkpoint scheduler horizon is incompatible with the "
                    f"current config: {field}={scheduler_state[field]!r} in "
                    f"{path}, expected {current_scheduler_state[field]!r}. "
                    "For ASHA or extended training, set one fixed "
                    "training.scheduler_horizon on every rung."
                )
        self.scheduler.load_state_dict(scheduler_state)
        self.best_val_loss = float(checkpoint["best_val_loss"])
        self.metrics_history = list(checkpoint["metrics_history"])
        self._restore_rng_state(self._rng_state_for_current_rank(checkpoint))

        completed_epoch = int(checkpoint.get("completed_epoch", checkpoint["epoch"]))
        self.start_epoch = completed_epoch + 1
        if self.is_main_process:
            if promoted:
                print(f"Initialized from {path} at epoch {completed_epoch}")
            else:
                print(f"Resumed from epoch {completed_epoch}")

    def _best_epoch(self) -> int:
        """Return the epoch with the best validation loss, or 0 if no epochs ran."""
        if not self.metrics_history:
            return 0
        return self.metrics_history[
            min(range(len(self.metrics_history)), key=lambda i: self.metrics_history[i]["val_loss"])
        ]["epoch"]

    def _checkpoint_state_dict(self) -> OrderedDict[str, Tensor]:
        """Return a checkpoint-compatible state dict without compile prefixes."""
        return strip_compile_prefix_from_state_dict(self._checkpoint_model.state_dict())

    def _mean_samples_per_sec(self) -> float:
        """Return the mean per-epoch training throughput."""
        values = [
            float(record["samples_per_sec"])
            for record in self.metrics_history
            if "samples_per_sec" in record
        ]
        if not values:
            return 0.0
        return float(np.mean(values))

    def _capture_rng_state(self) -> dict[str, Any]:
        """Capture Python, NumPy, Torch CPU, and optional Torch CUDA RNG state."""
        numpy_state = np.random.get_state()
        return {
            "python": random.getstate(),
            "numpy": {
                "bit_generator": numpy_state[0],
                "state": numpy_state[1].tolist(),
                "pos": numpy_state[2],
                "has_gauss": numpy_state[3],
                "cached_gaussian": numpy_state[4],
            },
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": (
                # Object collectives serialise these states when DDP writes a
                # checkpoint.  Keeping them explicitly on CPU avoids an
                # accidental device-to-device object-collective dependency.
                [state.detach().cpu() for state in torch.cuda.get_rng_state_all()]
                if torch.cuda.is_available()
                else None
            ),
        }

    def _checkpoint_rng_states(self) -> list[dict[str, Any]]:
        """Collect one resumable RNG snapshot per active rank.

        Only rank zero writes ``last.pt``, but all ranks must participate in
        this collective.  A single rank-zero snapshot is not a valid DDP
        resume artifact because it would make every restored rank consume the
        same Python/NumPy/Torch random stream.
        """
        local_state = self._capture_rng_state()
        if not self.is_distributed:
            return [local_state]

        gathered: list[Any] = [None] * self.world_size
        dist.all_gather_object(gathered, local_state)
        if not all(isinstance(state, dict) for state in gathered):
            raise RuntimeError("DDP checkpoint RNG collection returned an invalid rank state.")
        return [dict(state) for state in gathered]

    def _rng_state_for_current_rank(self, checkpoint: Mapping[str, Any]) -> dict[str, Any]:
        """Select the current rank's RNG state from a resumable checkpoint."""
        rank_states = checkpoint.get("rng_states_by_rank")
        if rank_states is None:
            if self.is_distributed:
                raise RuntimeError(
                    "Refusing DDP resume from a checkpoint without per-rank RNG states. "
                    "Start a fresh scaling run or resume with the original single rank."
                )
            state = checkpoint.get("rng_state")
            if not isinstance(state, dict):
                raise RuntimeError("Checkpoint is missing a valid RNG state.")
            return state

        if not isinstance(rank_states, list) or not all(
            isinstance(state, dict) for state in rank_states
        ):
            raise RuntimeError("Checkpoint has an invalid per-rank RNG-state payload.")
        saved_world_size = int(checkpoint.get("rng_state_world_size", len(rank_states)))
        if saved_world_size != self.world_size or len(rank_states) != self.world_size:
            raise RuntimeError(
                "Refusing resume with a different DDP world size: "
                f"checkpoint has {saved_world_size}, launch has {self.world_size}."
            )
        return dict(rank_states[self.rank])

    def _restore_rng_state(self, rng_state: dict[str, Any]) -> None:
        """Restore RNG state captured by ``_capture_rng_state``."""
        random.setstate(rng_state["python"])

        numpy_state = rng_state["numpy"]
        if isinstance(numpy_state, dict):
            np.random.set_state(
                (
                    numpy_state["bit_generator"],
                    np.array(numpy_state["state"], dtype=np.uint32),
                    numpy_state["pos"],
                    numpy_state["has_gauss"],
                    numpy_state["cached_gaussian"],
                )
            )
        else:
            np.random.set_state(numpy_state)

        torch.set_rng_state(rng_state["torch_cpu"].cpu())

        cuda_state = rng_state.get("torch_cuda")
        if cuda_state is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([state.cpu() for state in cuda_state])

    def _save_metrics(self) -> None:
        """Write the full metrics history to a JSON file."""
        if not self.is_main_process:
            return
        path = self.run_dir / "metrics.json"
        with open(path, "w") as f:
            json.dump(self.metrics_history, f, indent=2)
