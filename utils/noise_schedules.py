import torch
import numpy as np
from typing import Tuple, Optional
from dataclasses import dataclass


def linear_schedule(
    n_steps: int, beta_start: float = 1e-4, beta_end: float = 0.02
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Linear noise schedule.

    Args:
        n_steps: Number of diffusion steps
        beta_start: Starting beta value
        beta_end: Ending beta value

    Returns:
        betas: Noise schedule (n_steps,)
        alphas: 1 - betas (n_steps,)
        alpha_bars: Cumulative product of alphas (n_steps,)
    """
    betas = torch.linspace(beta_start, beta_end, n_steps)
    alphas = 1 - betas
    alpha_bars = torch.cumprod(alphas, dim=0)
    return betas, alphas, alpha_bars


def cosine_schedule(
    n_steps: int, s: float = 0.008
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cosine noise schedule from 'Improved Denoising Diffusion Probabilistic Models'.

    Args:
        n_steps: Number of diffusion steps
        s: Small offset to prevent singularity at t=0

    Returns:
        betas, alphas, alpha_bars
    """
    t = torch.linspace(0, n_steps, n_steps + 1)
    f_t = torch.cos((t / n_steps + s) / (1 + s) * np.pi / 2) ** 2
    alpha_bars = f_t / f_t[0]
    alpha_bars = alpha_bars[1:]  # Remove first element
    alpha_bars_prev = torch.cat([torch.tensor([1.0]), alpha_bars[:-1]])
    betas = 1 - alpha_bars / alpha_bars_prev
    betas = torch.clamp(betas, 0.0, 0.999)
    alphas = 1 - betas
    return betas, alphas, alpha_bars


def sigmoid_schedule(
    n_steps: int, beta_start: float = 1e-4, beta_end: float = 0.02
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sigmoid noise schedule.

    Args:
        n_steps: Number of diffusion steps
        beta_start: Starting beta value
        beta_end: Ending beta value

    Returns:
        betas, alphas, alpha_bars
    """
    t = torch.linspace(-6, 6, n_steps)
    betas = torch.sigmoid(t) * (beta_end - beta_start) + beta_start
    alphas = 1 - betas
    alpha_bars = torch.cumprod(alphas, dim=0)
    return betas, alphas, alpha_bars


def get_schedule(
    name: str, n_steps: int, **kwargs
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Get noise schedule by name.

    Args:
        name: Schedule name ('linear', 'cosine', 'sigmoid')
        n_steps: Number of diffusion steps
        **kwargs: Additional arguments for specific schedules

    Returns:
        betas, alphas, alpha_bars
    """
    schedules = {
        "linear": linear_schedule,
        "cosine": cosine_schedule,
        "sigmoid": sigmoid_schedule,
    }
    if name not in schedules:
        raise ValueError(f"Unknown schedule: {name}. Choose from {list(schedules.keys())}")
    return schedules[name](n_steps, **kwargs)


@dataclass
class DiffusionSchedule:
    """Container for diffusion schedule parameters.

    Provides convenient methods for adding noise and computing loss weights.
    """

    betas: torch.Tensor
    alphas: torch.Tensor
    alpha_bars: torch.Tensor

    @classmethod
    def from_name(cls, name: str, n_steps: int, **kwargs) -> "DiffusionSchedule":
        betas, alphas, alpha_bars = get_schedule(name, n_steps, **kwargs)
        return cls(betas=betas, alphas=alphas, alpha_bars=alpha_bars)

    @property
    def n_steps(self) -> int:
        return len(self.betas)

    def to(self, device: torch.device) -> "DiffusionSchedule":
        return DiffusionSchedule(
            betas=self.betas.to(device),
            alphas=self.alphas.to(device),
            alpha_bars=self.alpha_bars.to(device),
        )

    def add_noise(
        self, x: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Add noise to data at timestep t.

        q(x_t | x_0) = N(x_t; sqrt(alpha_bar_t) * x_0, (1 - alpha_bar_t) * I)

        Args:
            x: Clean data of shape (batch, ...)
            t: Timesteps of shape (batch,) with values in [0, n_steps)
            noise: Optional pre-sampled noise

        Returns:
            noisy_x: Noisy data
            noise: The noise that was added
        """
        if noise is None:
            noise = torch.randn_like(x)

        alpha_bar_t = self.alpha_bars[t]
        # Reshape for broadcasting
        while alpha_bar_t.dim() < x.dim():
            alpha_bar_t = alpha_bar_t.unsqueeze(-1)

        sqrt_alpha_bar = torch.sqrt(alpha_bar_t)
        sqrt_one_minus_alpha_bar = torch.sqrt(1 - alpha_bar_t)

        noisy_x = sqrt_alpha_bar * x + sqrt_one_minus_alpha_bar * noise
        return noisy_x, noise

    def sample_timesteps(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Sample random timesteps for training."""
        return torch.randint(0, self.n_steps, (batch_size,), device=device)

    def get_snr(self, t: torch.Tensor) -> torch.Tensor:
        """Get signal-to-noise ratio at timestep t."""
        alpha_bar_t = self.alpha_bars[t]
        return alpha_bar_t / (1 - alpha_bar_t)

    def get_loss_weight(self, t: torch.Tensor, weighting: str = "uniform") -> torch.Tensor:
        """Get loss weighting at timestep t.

        Args:
            t: Timesteps
            weighting: Type of weighting
                - 'uniform': Equal weight for all timesteps
                - 'snr': Weight by signal-to-noise ratio
                - 'min_snr': Min-SNR weighting (from 'Efficient Diffusion Training...')
        """
        if weighting == "uniform":
            return torch.ones_like(t, dtype=torch.float32)
        elif weighting == "snr":
            return self.get_snr(t)
        elif weighting == "min_snr":
            snr = self.get_snr(t)
            return torch.clamp(snr, max=5.0)
        else:
            raise ValueError(f"Unknown weighting: {weighting}")
