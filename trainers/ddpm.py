"""
DDPM trainer implementation.

Reference implementation showing how to use BaseTrainer.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from .base import BaseTrainer, TrainerConfig


class DDPMTrainer(BaseTrainer):
    """
    Denoising Diffusion Probabilistic Models (DDPM).

    Ho et al., "Denoising Diffusion Probabilistic Models", NeurIPS 2020.

    Trains a model to predict noise epsilon from noisy data x_t.
    Loss: E[||epsilon - epsilon_theta(x_t, t)||^2]
    """

    def __init__(
        self,
        model: nn.Module,
        config: Optional[TrainerConfig] = None,
        device: Optional[torch.device] = None,
        prediction_type: str = "epsilon",  # "epsilon", "x0", "v"
    ):
        super().__init__(model, config, device)
        self.prediction_type = prediction_type

    def compute_loss(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        noise: torch.Tensor,
        noisy_x: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute MSE loss between predicted and actual noise."""
        # Model prediction
        pred = self.model_forward(noisy_x, t.float(), cond)

        # Compute target based on prediction type
        if self.prediction_type == "epsilon":
            target = noise
        elif self.prediction_type == "x0":
            target = x
        elif self.prediction_type == "v":
            # v = sqrt(alpha_bar) * epsilon - sqrt(1 - alpha_bar) * x
            alpha_bar = self.noise_schedule.alpha_bars[t]
            while alpha_bar.dim() < x.dim():
                alpha_bar = alpha_bar.unsqueeze(-1)
            target = torch.sqrt(alpha_bar) * noise - torch.sqrt(1 - alpha_bar) * x
        else:
            raise ValueError(f"Unknown prediction type: {self.prediction_type}")

        # MSE loss (per-sample, will be weighted in training_step)
        loss = F.mse_loss(pred, target, reduction="none")
        return loss.mean(dim=list(range(1, loss.dim())))  # Mean over non-batch dims

    @torch.no_grad()
    def sample(
        self,
        shape: tuple,
        cond: Optional[torch.Tensor] = None,
        n_steps: Optional[int] = None,
        return_trajectory: bool = False,
    ) -> torch.Tensor:
        """Generate samples via ancestral sampling."""
        self.model.eval()
        n_steps = n_steps or self.config.n_steps

        # Start from pure noise
        x = torch.randn(shape, device=self.device)

        if cond is not None:
            cond = cond.to(self.device)

        trajectory = [x.clone()] if return_trajectory else None

        # Reverse diffusion
        for i in reversed(range(n_steps)):
            t = torch.full((shape[0],), i, device=self.device, dtype=torch.long)

            # Predict noise
            pred = self.model_forward(x, t.float(), cond)

            # Get schedule values
            alpha = self.noise_schedule.alphas[i]
            alpha_bar = self.noise_schedule.alpha_bars[i]
            beta = self.noise_schedule.betas[i]

            # Convert prediction to noise if needed
            if self.prediction_type == "epsilon":
                pred_noise = pred
            elif self.prediction_type == "x0":
                # epsilon = (x_t - sqrt(alpha_bar) * x0) / sqrt(1 - alpha_bar)
                pred_noise = (x - torch.sqrt(alpha_bar) * pred) / torch.sqrt(1 - alpha_bar)
            elif self.prediction_type == "v":
                # epsilon = sqrt(alpha_bar) * v + sqrt(1 - alpha_bar) * x_t
                pred_noise = torch.sqrt(alpha_bar) * pred + torch.sqrt(1 - alpha_bar) * x

            # Compute mean
            coef1 = 1 / torch.sqrt(alpha)
            coef2 = beta / torch.sqrt(1 - alpha_bar)
            mean = coef1 * (x - coef2 * pred_noise)

            # Add noise (except at t=0)
            if i > 0:
                noise = torch.randn_like(x)
                sigma = torch.sqrt(beta)
                x = mean + sigma * noise
            else:
                x = mean

            if return_trajectory:
                trajectory.append(x.clone())

        self.model.train()

        if return_trajectory:
            return x, trajectory
        return x


class DDIMTrainer(BaseTrainer):
    """
    Denoising Diffusion Implicit Models (DDIM).

    Song et al., "Denoising Diffusion Implicit Models", ICLR 2021.

    Same training as DDPM, but with deterministic sampling.
    """

    def __init__(
        self,
        model: nn.Module,
        config: Optional[TrainerConfig] = None,
        device: Optional[torch.device] = None,
        eta: float = 0.0,  # 0 = deterministic, 1 = DDPM
    ):
        super().__init__(model, config, device)
        self.eta = eta

    def compute_loss(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        noise: torch.Tensor,
        noisy_x: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Same as DDPM - predict noise."""
        pred = self.model_forward(noisy_x, t.float(), cond)
        loss = F.mse_loss(pred, noise, reduction="none")
        return loss.mean(dim=list(range(1, loss.dim())))

    @torch.no_grad()
    def sample(
        self,
        shape: tuple,
        cond: Optional[torch.Tensor] = None,
        n_steps: Optional[int] = None,
        return_trajectory: bool = False,
    ) -> torch.Tensor:
        """Generate samples via DDIM sampling (can use fewer steps)."""
        self.model.eval()
        n_steps = n_steps or self.config.sampling_steps or self.config.n_steps

        # Create timestep schedule (evenly spaced)
        step_size = self.config.n_steps // n_steps
        timesteps = list(range(0, self.config.n_steps, step_size))[::-1]

        # Start from pure noise
        x = torch.randn(shape, device=self.device)

        if cond is not None:
            cond = cond.to(self.device)

        trajectory = [x.clone()] if return_trajectory else None

        for i, t_curr in enumerate(timesteps):
            t = torch.full((shape[0],), t_curr, device=self.device, dtype=torch.long)

            # Predict noise
            pred_noise = self.model_forward(x, t.float(), cond)

            # Get alpha_bar values
            alpha_bar_t = self.noise_schedule.alpha_bars[t_curr]

            if i < len(timesteps) - 1:
                t_prev = timesteps[i + 1]
                alpha_bar_t_prev = self.noise_schedule.alpha_bars[t_prev]
            else:
                alpha_bar_t_prev = torch.tensor(1.0, device=self.device)

            # Predict x0
            pred_x0 = (x - torch.sqrt(1 - alpha_bar_t) * pred_noise) / torch.sqrt(alpha_bar_t)

            # Compute variance
            sigma = self.eta * torch.sqrt(
                (1 - alpha_bar_t_prev) / (1 - alpha_bar_t) * (1 - alpha_bar_t / alpha_bar_t_prev)
            )

            # Direction pointing to x_t
            dir_xt = torch.sqrt(1 - alpha_bar_t_prev - sigma**2) * pred_noise

            # Compute x_{t-1}
            x = torch.sqrt(alpha_bar_t_prev) * pred_x0 + dir_xt

            if self.eta > 0 and i < len(timesteps) - 1:
                x = x + sigma * torch.randn_like(x)

            if return_trajectory:
                trajectory.append(x.clone())

        self.model.train()

        if return_trajectory:
            return x, trajectory
        return x
