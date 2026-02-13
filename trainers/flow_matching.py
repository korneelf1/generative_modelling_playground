"""
Flow Matching and Score Matching trainers.

These trainers implement the conditional flow matching objective:
    L_CFM = E[||u_theta(x, t) - u_ref(x|z)||^2]

And the conditional score matching objective:
    L_CSM = E[||s_theta(x, t) - ∇log p_t(x|z)||^2]
"""

import torch
import torch.nn as nn
from typing import Optional

from .base import BaseTrainer, TrainerConfig
from core import (
    ConditionalProbabilityPath,
    GaussianConditionalProbabilityPath,
    EulerSimulator,
    VectorFieldODE,
    make_time_schedule,
)


class FlowMatchingTrainer(BaseTrainer):
    """
    Conditional Flow Matching trainer.

    Trains a model to predict the conditional vector field u_t(x|z).

    Loss: L_CFM = E_{t, z~p_data, x~p_t(x|z)} [||u_theta(x, t) - u_ref(x|z)||^2]
    """

    def __init__(
        self,
        model: nn.Module,
        path: ConditionalProbabilityPath,
        config: Optional[TrainerConfig] = None,
        device: Optional[torch.device] = None,
    ):
        """
        Args:
            model: Neural network u_theta(x, t) -> vector field
            path: Conditional probability path (Gaussian or Linear)
            config: Training configuration
            device: Device to train on
        """
        # Initialize base with dummy schedule (flow matching uses t in [0,1])
        super().__init__(model, config, device)
        self.path = path.to(self.device)

    def compute_loss(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        noise: torch.Tensor,
        noisy_x: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        This method is overridden - flow matching doesn't use the DDPM-style interface.
        See training_step for the actual implementation.
        """
        raise NotImplementedError("Use training_step directly for flow matching")

    def training_step(
        self,
        batch_size: int,
        cond: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Execute a single training step.

        Args:
            batch_size: Number of samples
            cond: Optional conditioning (not used in basic flow matching)

        Returns:
            Loss value
        """
        # Sample z ~ p_data
        z, y = self.path.sample_conditioning_variable(batch_size)
        z = z.to(self.device)

        # Sample t ~ U[0, 1)
        t = torch.rand(batch_size, 1, device=self.device)

        # Reshape t for proper broadcasting (images need (B, 1, 1, 1))
        t_broadcast = t
        while t_broadcast.dim() < z.dim():
            t_broadcast = t_broadcast.unsqueeze(-1)

        # Sample x ~ p_t(x|z)
        x = self.path.sample_conditional_path(z, t_broadcast)

        # Compute target: conditional vector field u_t(x|z)
        target = self.path.conditional_vector_field(x, z, t_broadcast)

        # Model prediction
        pred = self.model(x, t.squeeze(-1))

        # MSE loss
        loss = torch.mean((pred - target) ** 2)

        return loss

    @torch.no_grad()
    def sample(
        self,
        shape: tuple,
        cond: Optional[torch.Tensor] = None,
        n_steps: int = 100,
        return_trajectory: bool = False,
    ) -> torch.Tensor:
        """
        Generate samples by integrating the learned vector field.

        Args:
            shape: Shape of samples to generate
            cond: Optional conditioning
            n_steps: Number of integration steps
            return_trajectory: Whether to return full trajectory

        Returns:
            Generated samples
        """
        self.model.eval()

        # Create ODE from learned vector field
        ode = VectorFieldODE(self.model)
        simulator = EulerSimulator(ode)

        # Start from noise
        x = torch.randn(shape, device=self.device)

        # Create time schedule
        dim = len(shape) - 1  # Exclude batch dimension
        ts = make_time_schedule(
            shape[0], n_steps, self.device,
            t_start=0.0, t_end=1.0, dim=dim
        )

        # Simulate
        if return_trajectory:
            trajectory = simulator.simulate_with_trajectory(x, ts, show_progress=True)
            self.model.train()
            return trajectory[:, -1], trajectory
        else:
            x_final = simulator.simulate(x, ts, show_progress=True)
            self.model.train()
            return x_final


class ScoreMatchingTrainer(BaseTrainer):
    """
    Conditional Score Matching trainer.

    Trains a model to predict the conditional score ∇log p_t(x|z).

    Loss: L_CSM = E_{t, z~p_data, x~p_t(x|z)} [||s_theta(x, t) - ∇log p_t(x|z)||^2]

    Note: Only works with GaussianConditionalProbabilityPath.
    """

    def __init__(
        self,
        model: nn.Module,
        path: GaussianConditionalProbabilityPath,
        config: Optional[TrainerConfig] = None,
        device: Optional[torch.device] = None,
    ):
        """
        Args:
            model: Neural network s_theta(x, t) -> score
            path: Gaussian conditional probability path (required for score)
            config: Training configuration
            device: Device to train on
        """
        if not isinstance(path, GaussianConditionalProbabilityPath):
            raise ValueError(
                "ScoreMatchingTrainer requires GaussianConditionalProbabilityPath"
            )

        super().__init__(model, config, device)
        self.path = path.to(self.device)

    def compute_loss(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        noise: torch.Tensor,
        noisy_x: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Not used - see training_step."""
        raise NotImplementedError("Use training_step directly for score matching")

    def training_step(
        self,
        batch_size: int,
        cond: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Execute a single training step.
        """
        # Sample z ~ p_data
        z, y = self.path.sample_conditioning_variable(batch_size)
        z = z.to(self.device)

        # Sample t ~ U[0, 1)
        t = torch.rand(batch_size, 1, device=self.device)

        # Reshape t for proper broadcasting
        t_broadcast = t
        while t_broadcast.dim() < z.dim():
            t_broadcast = t_broadcast.unsqueeze(-1)

        # Sample x ~ p_t(x|z)
        x = self.path.sample_conditional_path(z, t_broadcast)

        # Compute target: conditional score ∇log p_t(x|z)
        target = self.path.conditional_score(x, z, t_broadcast)

        # Model prediction
        pred = self.model(x, t.squeeze(-1))

        # MSE loss
        loss = torch.mean((pred - target) ** 2)

        return loss

    @torch.no_grad()
    def sample(
        self,
        shape: tuple,
        cond: Optional[torch.Tensor] = None,
        n_steps: int = 100,
        return_trajectory: bool = False,
    ) -> torch.Tensor:
        """
        Score-based models typically need to be converted to flow for sampling.
        Use the ScoreFromVectorField utility or train a flow model.
        """
        raise NotImplementedError(
            "Direct sampling from score model requires additional setup. "
            "Consider using FlowMatchingTrainer or converting score to flow."
        )
