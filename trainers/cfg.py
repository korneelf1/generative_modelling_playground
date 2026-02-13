"""
Classifier-Free Guidance (CFG) trainer.

CFG trains a conditional model u(x, t | y) that can generate samples
conditioned on class labels, with controllable guidance strength.

Training: With probability η, drop the label (set y = NULL_LABEL)
Sampling: u_cfg = (1 - w) * u(x|NULL) + w * u(x|y)

Reference: Ho & Salimans, "Classifier-Free Diffusion Guidance", 2022
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
from tqdm import tqdm

from .base import BaseTrainer, TrainerConfig
from core import (
    ConditionalProbabilityPath,
    GaussianConditionalProbabilityPath,
    ODE,
    EulerSimulator,
    make_time_schedule,
)


# Null label for unconditional generation (typically num_classes)
NULL_LABEL = 10  # For MNIST (classes 0-9, null = 10)


class CFGFlowMatchingTrainer(BaseTrainer):
    """
    Classifier-Free Guidance trainer for Flow Matching.

    Trains a conditional vector field u_theta(x, t, y) where y is the class label.
    During training, labels are randomly dropped with probability eta.
    """

    def __init__(
        self,
        model: nn.Module,
        path: ConditionalProbabilityPath,
        config: Optional[TrainerConfig] = None,
        device: Optional[torch.device] = None,
        eta: float = 0.1,
        null_label: int = NULL_LABEL,
    ):
        """
        Args:
            model: Conditional neural network u_theta(x, t, y)
            path: Conditional probability path
            config: Training configuration
            device: Device to train on
            eta: Probability of dropping labels during training (0 < eta < 1)
            null_label: Value used for "no label" condition
        """
        assert 0 < eta < 1, "eta must be in (0, 1)"

        super().__init__(model, config, device)
        self.path = path.to(self.device)
        self.eta = eta
        self.null_label = null_label

    def compute_loss(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        noise: torch.Tensor,
        noisy_x: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Not used - see training_step."""
        raise NotImplementedError("Use training_step directly for CFG")

    def training_step(
        self,
        batch_size: int,
        cond: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Execute a single CFG training step.

        1. Sample (z, y) from p_data
        2. With probability eta, replace y with null_label
        3. Sample t ~ U[0,1) and x ~ p_t(x|z)
        4. Regress u_theta(x, t, y) against u_ref(x|z)
        """
        # Step 1: Sample z, y from p_data
        z, y = self.path.sample_conditioning_variable(batch_size)
        z = z.to(self.device)
        y = y.to(self.device)

        # Step 2: Drop labels with probability eta
        drop_mask = torch.rand(batch_size, device=self.device) < self.eta
        y = torch.where(drop_mask, torch.full_like(y, self.null_label), y)

        # Step 3: Sample t and x
        t = torch.rand(batch_size, 1, device=self.device)

        # Reshape t for broadcasting
        t_broadcast = t
        while t_broadcast.dim() < z.dim():
            t_broadcast = t_broadcast.unsqueeze(-1)

        x = self.path.sample_conditional_path(z, t_broadcast)

        # Step 4: Compute loss
        target = self.path.conditional_vector_field(x, z, t_broadcast)
        pred = self.model(x, t_broadcast, y)

        loss = F.mse_loss(pred, target)

        return loss

    @torch.no_grad()
    def sample(
        self,
        shape: tuple,
        y: torch.Tensor,
        guidance_scale: float = 1.0,
        n_steps: int = 100,
        return_trajectory: bool = False,
    ) -> torch.Tensor:
        """
        Generate samples with classifier-free guidance.

        u_cfg(x|y) = (1 - w) * u(x|NULL) + w * u(x|y)

        Args:
            shape: Shape of samples (batch, ...)
            y: Class labels, shape (batch,)
            guidance_scale: Guidance weight w (1.0 = no extra guidance)
            n_steps: Number of integration steps
            return_trajectory: Whether to return full trajectory

        Returns:
            Generated samples
        """
        self.model.eval()

        # Create CFG ODE
        ode = CFGVectorFieldODE(
            self.model,
            guidance_scale=guidance_scale,
            null_label=self.null_label,
        )
        simulator = EulerSimulator(ode)

        # Start from noise
        x = torch.randn(shape, device=self.device)
        y = y.to(self.device)

        # Create time schedule
        dim = len(shape) - 1
        ts = make_time_schedule(
            shape[0], n_steps, self.device,
            t_start=0.0, t_end=1.0, dim=dim
        )

        # Simulate
        if return_trajectory:
            trajectory = simulator.simulate_with_trajectory(x, ts, y=y, show_progress=True)
            self.model.train()
            return trajectory[:, -1], trajectory
        else:
            x_final = simulator.simulate(x, ts, y=y, show_progress=True)
            self.model.train()
            return x_final


class CFGVectorFieldODE(ODE):
    """
    ODE with Classifier-Free Guidance.

    drift = (1 - w) * u(x, t | NULL) + w * u(x, t | y)
    """

    def __init__(
        self,
        model: nn.Module,
        guidance_scale: float = 1.0,
        null_label: int = NULL_LABEL,
    ):
        """
        Args:
            model: Conditional vector field u(x, t, y)
            guidance_scale: Guidance weight w
            null_label: Value for unconditional generation
        """
        self.model = model
        self.guidance_scale = guidance_scale
        self.null_label = null_label

    def drift_coefficient(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        y: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        """
        Compute CFG drift: (1 - w) * u(x|NULL) + w * u(x|y)
        """
        batch_size = x.shape[0]

        # Conditional vector field u(x, t | y)
        u_cond = self.model(x, t, y)

        # Unconditional vector field u(x, t | NULL)
        y_null = torch.full_like(y, self.null_label)
        u_uncond = self.model(x, t, y_null)

        # CFG combination
        return (1 - self.guidance_scale) * u_uncond + self.guidance_scale * u_cond


class CFGDDPMTrainer(BaseTrainer):
    """
    Classifier-Free Guidance trainer for DDPM-style noise prediction.

    Same CFG principle but for epsilon-prediction models.
    """

    def __init__(
        self,
        model: nn.Module,
        config: Optional[TrainerConfig] = None,
        device: Optional[torch.device] = None,
        eta: float = 0.1,
        null_label: int = NULL_LABEL,
    ):
        """
        Args:
            model: Conditional noise predictor epsilon_theta(x, t, y)
            config: Training configuration
            device: Device to train on
            eta: Label drop probability
            null_label: Value for unconditional
        """
        assert 0 < eta < 1, "eta must be in (0, 1)"

        super().__init__(model, config, device)
        self.eta = eta
        self.null_label = null_label

    def compute_loss(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        noise: torch.Tensor,
        noisy_x: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute CFG loss for DDPM.

        Args:
            x: Clean data
            t: Timesteps (integer indices)
            noise: Noise added
            noisy_x: Noisy data
            cond: Class labels

        Returns:
            MSE loss
        """
        if cond is None:
            raise ValueError("CFG requires class labels")

        # Drop labels with probability eta
        batch_size = x.shape[0]
        drop_mask = torch.rand(batch_size, device=self.device) < self.eta
        y = torch.where(drop_mask, torch.full_like(cond, self.null_label), cond)

        # Predict noise
        pred = self.model(noisy_x, t.float(), y)

        # MSE loss
        loss = F.mse_loss(pred, noise, reduction="none")
        return loss.mean(dim=list(range(1, loss.dim())))

    @torch.no_grad()
    def sample(
        self,
        shape: tuple,
        y: torch.Tensor,
        guidance_scale: float = 1.0,
        n_steps: Optional[int] = None,
        return_trajectory: bool = False,
    ) -> torch.Tensor:
        """
        Generate samples with CFG.

        epsilon_cfg = (1 - w) * epsilon(x|NULL) + w * epsilon(x|y)
        """
        self.model.eval()
        n_steps = n_steps or self.config.n_steps
        y = y.to(self.device)

        # Start from noise
        x = torch.randn(shape, device=self.device)

        trajectory = [x.clone()] if return_trajectory else None

        # Reverse diffusion
        for i in tqdm(reversed(range(n_steps)), desc="Sampling", total=n_steps):
            t = torch.full((shape[0],), i, device=self.device, dtype=torch.long)

            # Conditional prediction
            eps_cond = self.model(x, t.float(), y)

            # Unconditional prediction
            y_null = torch.full_like(y, self.null_label)
            eps_uncond = self.model(x, t.float(), y_null)

            # CFG combination
            eps = (1 - guidance_scale) * eps_uncond + guidance_scale * eps_cond

            # Get schedule values
            alpha = self.noise_schedule.alphas[i]
            alpha_bar = self.noise_schedule.alpha_bars[i]
            beta = self.noise_schedule.betas[i]

            # Compute mean
            coef1 = 1 / torch.sqrt(alpha)
            coef2 = beta / torch.sqrt(1 - alpha_bar)
            mean = coef1 * (x - coef2 * eps)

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
