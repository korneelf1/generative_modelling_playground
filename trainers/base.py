"""
Base trainer class for diffusion model training algorithms.

Implement your training method by subclassing BaseTrainer and implementing
the required abstract methods.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, Callable, List
from tqdm import tqdm
import math

from utils import DiffusionSchedule


@dataclass
class TrainerConfig:
    """Configuration for training."""

    # Optimization
    lr: float = 1e-4
    weight_decay: float = 0.0
    betas: tuple = (0.9, 0.999)
    eps: float = 1e-8
    grad_clip: Optional[float] = 1.0

    # Schedule
    n_steps: int = 1000
    schedule_type: str = "cosine"
    schedule_kwargs: Dict[str, Any] = field(default_factory=dict)

    # Training
    ema_decay: Optional[float] = 0.9999
    warmup_steps: int = 0

    # Sampling
    sampling_steps: Optional[int] = None  # None = use n_steps


class EMA:
    """Exponential Moving Average of model parameters."""

    def __init__(self, model: nn.Module, decay: float = 0.9999):
        self.decay = decay
        self.shadow = {}
        self.backup = {}

        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self, model: nn.Module):
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = (
                    self.decay * self.shadow[name] + (1 - self.decay) * param.data
                )

    def apply(self, model: nn.Module):
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data.clone()
                param.data = self.shadow[name]

    def restore(self, model: nn.Module):
        for name, param in model.named_parameters():
            if param.requires_grad:
                param.data = self.backup[name]
        self.backup = {}


class BaseTrainer(ABC):
    """
    Abstract base class for diffusion training algorithms.

    Subclass this and implement the abstract methods to create your own
    training algorithm (DDPM, DDIM, Flow Matching, Consistency, etc.)

    Required methods to implement:
        - compute_loss: Core training objective
        - sample: Generate samples from noise

    Optional methods to override:
        - forward_diffusion: How to add noise (default: standard Gaussian)
        - get_loss_weight: Timestep-dependent loss weighting
        - on_train_step_end: Hook after each training step
        - on_epoch_end: Hook after each epoch
    """

    def __init__(
        self,
        model: nn.Module,
        config: Optional[TrainerConfig] = None,
        device: Optional[torch.device] = None,
    ):
        self.config = config or TrainerConfig()
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.model = model.to(self.device)
        self.optimizer: Optional[torch.optim.Optimizer] = None
        self.scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None
        self.ema: Optional[EMA] = None

        # Initialize noise schedule
        self.noise_schedule = DiffusionSchedule.from_name(
            self.config.schedule_type,
            self.config.n_steps,
            **self.config.schedule_kwargs,
        ).to(self.device)

        # Training state
        self.global_step = 0
        self.current_epoch = 0
        self.loss_history: List[float] = []

    # =========================================================================
    # ABSTRACT METHODS - Must implement these
    # =========================================================================

    @abstractmethod
    def compute_loss(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        noise: torch.Tensor,
        noisy_x: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute training loss for a batch.

        This is where your training objective goes. Common choices:
        - DDPM: MSE between predicted and actual noise
        - Score matching: MSE on score function
        - Flow matching: MSE on velocity field
        - v-prediction: MSE on v = sqrt(alpha)*noise - sqrt(1-alpha)*x

        Args:
            x: Clean data, shape (batch, ...)
            t: Timesteps, shape (batch,)
            noise: Sampled noise, shape (batch, ...)
            noisy_x: Noisy data at timestep t, shape (batch, ...)
            cond: Optional conditioning, shape (batch, cond_dim)

        Returns:
            Scalar loss tensor
        """
        pass

    @abstractmethod
    @torch.no_grad()
    def sample(
        self,
        shape: tuple,
        cond: Optional[torch.Tensor] = None,
        n_steps: Optional[int] = None,
        return_trajectory: bool = False,
    ) -> torch.Tensor:
        """
        Generate samples by reversing the diffusion process.

        This is where your sampling algorithm goes. Common choices:
        - DDPM: Ancestral sampling
        - DDIM: Deterministic sampling
        - ODE solvers: Euler, Heun, DPM-Solver
        - SDE solvers: Euler-Maruyama, etc.

        Args:
            shape: Shape of samples to generate, e.g. (batch, dim) or (batch, C, H, W)
            cond: Optional conditioning
            n_steps: Number of sampling steps (None = use training steps)
            return_trajectory: If True, return intermediate samples

        Returns:
            Generated samples, shape same as `shape`
            If return_trajectory=True, returns (samples, trajectory)
        """
        pass

    # =========================================================================
    # OPTIONAL METHODS - Override to customize
    # =========================================================================

    def forward_diffusion(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Forward diffusion process: q(x_t | x_0).

        Default: Standard Gaussian diffusion.
        Override for: Flow matching, different noise types, etc.

        Args:
            x: Clean data
            t: Timesteps
            noise: Optional pre-sampled noise

        Returns:
            (noisy_x, noise)
        """
        return self.noise_schedule.add_noise(x, t, noise)

    def get_loss_weight(self, t: torch.Tensor) -> torch.Tensor:
        """
        Get per-timestep loss weighting.

        Default: Uniform weighting.
        Override for: SNR weighting, min-SNR, P2 weighting, etc.

        Args:
            t: Timesteps

        Returns:
            Weights, shape (batch,)
        """
        return torch.ones_like(t, dtype=torch.float32)

    def sample_timesteps(self, batch_size: int) -> torch.Tensor:
        """
        Sample timesteps for training.

        Default: Uniform over [0, n_steps).
        Override for: Importance sampling, stratified sampling, etc.

        Args:
            batch_size: Number of timesteps to sample

        Returns:
            Timesteps, shape (batch_size,)
        """
        return torch.randint(
            0, self.config.n_steps, (batch_size,), device=self.device
        )

    def on_train_step_end(self, loss: float, batch_idx: int):
        """Hook called after each training step."""
        pass

    def on_epoch_end(self, epoch: int, avg_loss: float):
        """Hook called after each epoch."""
        pass

    def model_forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass through the model.

        Override if your model has a different interface.

        Args:
            x: Input (noisy data)
            t: Timesteps
            cond: Optional conditioning

        Returns:
            Model output (noise prediction, score, velocity, etc.)
        """
        return self.model(x, t, cond)

    # =========================================================================
    # TRAINING METHODS
    # =========================================================================

    def configure_optimizer(self) -> torch.optim.Optimizer:
        """Create optimizer. Override to customize."""
        return torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.lr,
            weight_decay=self.config.weight_decay,
            betas=self.config.betas,
            eps=self.config.eps,
        )

    def configure_scheduler(
        self, optimizer: torch.optim.Optimizer, total_steps: int
    ) -> Optional[torch.optim.lr_scheduler._LRScheduler]:
        """Create LR scheduler. Override to customize."""
        if self.config.warmup_steps > 0:
            return torch.optim.lr_scheduler.LinearLR(
                optimizer,
                start_factor=0.01,
                end_factor=1.0,
                total_iters=self.config.warmup_steps,
            )
        return None

    def training_step(
        self,
        x: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Execute a single training step.

        Args:
            x: Batch of clean data
            cond: Optional conditioning

        Returns:
            Loss value
        """
        x = x.to(self.device)
        if cond is not None:
            cond = cond.to(self.device)

        batch_size = x.shape[0]

        # Sample timesteps
        t = self.sample_timesteps(batch_size)

        # Sample noise
        noise = torch.randn_like(x)

        # Forward diffusion
        noisy_x, noise = self.forward_diffusion(x, t, noise)

        # Compute loss
        loss = self.compute_loss(x, t, noise, noisy_x, cond)

        # Apply loss weighting
        weight = self.get_loss_weight(t)
        loss = (loss * weight).mean() if loss.dim() > 0 else loss

        return loss

    def fit(
        self,
        dataloader: DataLoader,
        n_epochs: int,
        validation_fn: Optional[Callable] = None,
        log_every: int = 100,
        sample_every: Optional[int] = None,
        verbose: bool = True,
    ) -> Dict[str, List[float]]:
        """
        Full training loop.

        Args:
            dataloader: Training data loader
            n_epochs: Number of epochs
            validation_fn: Optional validation function called each epoch
            log_every: Log loss every N steps
            sample_every: Generate samples every N epochs (None = disabled)
            verbose: Show progress bar

        Returns:
            Dictionary with training history
        """
        # Setup
        self.optimizer = self.configure_optimizer()
        total_steps = len(dataloader) * n_epochs
        self.scheduler = self.configure_scheduler(self.optimizer, total_steps)

        if self.config.ema_decay is not None:
            self.ema = EMA(self.model, self.config.ema_decay)

        history = {"loss": [], "val_loss": [], "lr": []}

        # Training loop
        for epoch in range(n_epochs):
            self.current_epoch = epoch
            self.model.train()
            epoch_loss = 0.0

            pbar = tqdm(dataloader, disable=not verbose, desc=f"Epoch {epoch+1}/{n_epochs}")

            for batch_idx, batch in enumerate(pbar):
                # Handle both (x,) and (x, cond) batches
                if isinstance(batch, (list, tuple)):
                    x, cond = batch[0], batch[1] if len(batch) > 1 else None
                else:
                    x, cond = batch, None

                # Training step
                self.optimizer.zero_grad()
                loss = self.training_step(x, cond)
                loss.backward()

                # Gradient clipping
                if self.config.grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.config.grad_clip
                    )

                self.optimizer.step()

                # EMA update
                if self.ema is not None:
                    self.ema.update(self.model)

                # LR scheduler step
                if self.scheduler is not None:
                    self.scheduler.step()

                # Logging
                loss_val = loss.item()
                epoch_loss += loss_val
                self.loss_history.append(loss_val)
                self.global_step += 1

                if self.global_step % log_every == 0:
                    pbar.set_postfix(loss=f"{loss_val:.4f}")

                self.on_train_step_end(loss_val, batch_idx)

            # Epoch end
            avg_loss = epoch_loss / len(dataloader)
            history["loss"].append(avg_loss)
            history["lr"].append(self.optimizer.param_groups[0]["lr"])

            # Validation
            if validation_fn is not None:
                val_loss = validation_fn(self)
                history["val_loss"].append(val_loss)

            self.on_epoch_end(epoch, avg_loss)

            if verbose:
                print(f"Epoch {epoch+1}/{n_epochs} - Loss: {avg_loss:.4f}")

        return history

    # =========================================================================
    # UTILITIES
    # =========================================================================

    def save_checkpoint(self, path: str):
        """Save model checkpoint."""
        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict() if self.optimizer else None,
            "global_step": self.global_step,
            "current_epoch": self.current_epoch,
            "config": self.config,
            "loss_history": self.loss_history,
        }
        if self.ema is not None:
            checkpoint["ema_shadow"] = self.ema.shadow
        torch.save(checkpoint, path)

    def load_checkpoint(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.global_step = checkpoint.get("global_step", 0)
        self.current_epoch = checkpoint.get("current_epoch", 0)
        self.loss_history = checkpoint.get("loss_history", [])

        if self.ema is not None and "ema_shadow" in checkpoint:
            self.ema.shadow = checkpoint["ema_shadow"]

    @torch.no_grad()
    def sample_with_ema(
        self,
        shape: tuple,
        cond: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        """Generate samples using EMA weights."""
        if self.ema is None:
            return self.sample(shape, cond, **kwargs)

        self.ema.apply(self.model)
        samples = self.sample(shape, cond, **kwargs)
        self.ema.restore(self.model)
        return samples

    @property
    def n_parameters(self) -> int:
        """Total number of trainable parameters."""
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)
