"""
ODE and SDE simulators for flow-based generative models.

This module provides:
- ODE/SDE base classes defining drift and diffusion coefficients
- Simulator classes for numerical integration (Euler, Euler-Maruyama)
"""

import torch
from abc import ABC, abstractmethod
from typing import Optional, List
from tqdm import tqdm


class ODE(ABC):
    """
    Abstract base class for Ordinary Differential Equations.

    Defines: dx/dt = drift(x, t)
    """

    @abstractmethod
    def drift_coefficient(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        """
        Compute the drift coefficient f(x, t).

        Args:
            x: State at time t, shape (batch, ...)
            t: Time, shape (batch, 1) or (batch, 1, 1, 1)
            **kwargs: Additional arguments (e.g., conditioning)

        Returns:
            drift: Shape (batch, ...)
        """
        pass


class SDE(ABC):
    """
    Abstract base class for Stochastic Differential Equations.

    Defines: dx = drift(x, t) dt + diffusion(x, t) dW
    """

    @abstractmethod
    def drift_coefficient(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        """
        Compute the drift coefficient f(x, t).

        Args:
            x: State at time t, shape (batch, ...)
            t: Time, shape (batch, 1) or (batch, 1, 1, 1)
            **kwargs: Additional arguments

        Returns:
            drift: Shape (batch, ...)
        """
        pass

    @abstractmethod
    def diffusion_coefficient(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        """
        Compute the diffusion coefficient g(x, t).

        Args:
            x: State at time t, shape (batch, ...)
            t: Time, shape (batch, 1) or (batch, 1, 1, 1)
            **kwargs: Additional arguments

        Returns:
            diffusion: Shape (batch, ...) or scalar
        """
        pass


class Simulator(ABC):
    """
    Abstract base class for ODE/SDE simulators.
    """

    @abstractmethod
    def step(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        dt: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        """
        Take one simulation step.

        Args:
            x: Current state, shape (batch, ...)
            t: Current time, shape (batch, 1) or (batch, 1, 1, 1)
            dt: Time step, shape (batch, 1) or (batch, 1, 1, 1)
            **kwargs: Additional arguments

        Returns:
            x_next: State at time t + dt, shape (batch, ...)
        """
        pass

    @torch.no_grad()
    def simulate(
        self,
        x: torch.Tensor,
        ts: torch.Tensor,
        show_progress: bool = True,
        **kwargs,
    ) -> torch.Tensor:
        """
        Simulate the dynamics from t=ts[0] to t=ts[-1].

        Args:
            x: Initial state, shape (batch, ...)
            ts: Time steps, shape (batch, num_steps, 1) or (batch, num_steps, 1, 1, 1)
            show_progress: Whether to show progress bar
            **kwargs: Additional arguments passed to step()

        Returns:
            x_final: Final state at time ts[-1], shape (batch, ...)
        """
        num_steps = ts.shape[1]
        iterator = range(num_steps - 1)
        if show_progress:
            iterator = tqdm(iterator, desc="Simulating")

        for i in iterator:
            t = ts[:, i]
            dt = ts[:, i + 1] - ts[:, i]
            x = self.step(x, t, dt, **kwargs)

        return x

    @torch.no_grad()
    def simulate_with_trajectory(
        self,
        x: torch.Tensor,
        ts: torch.Tensor,
        show_progress: bool = True,
        **kwargs,
    ) -> torch.Tensor:
        """
        Simulate and return the full trajectory.

        Args:
            x: Initial state, shape (batch, ...)
            ts: Time steps, shape (batch, num_steps, 1) or (batch, num_steps, 1, 1, 1)
            show_progress: Whether to show progress bar
            **kwargs: Additional arguments

        Returns:
            trajectory: Shape (batch, num_steps, ...)
        """
        trajectory = [x.clone()]
        num_steps = ts.shape[1]
        iterator = range(num_steps - 1)
        if show_progress:
            iterator = tqdm(iterator, desc="Simulating")

        for i in iterator:
            t = ts[:, i]
            dt = ts[:, i + 1] - ts[:, i]
            x = self.step(x, t, dt, **kwargs)
            trajectory.append(x.clone())

        return torch.stack(trajectory, dim=1)


class EulerSimulator(Simulator):
    """
    Euler method for ODE integration.

    x_{t+dt} = x_t + drift(x_t, t) * dt
    """

    def __init__(self, ode: ODE):
        self.ode = ode

    def step(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        dt: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        drift = self.ode.drift_coefficient(x, t, **kwargs)

        # Ensure dt broadcasts correctly
        while dt.dim() < drift.dim():
            dt = dt.unsqueeze(-1)

        return x + drift * dt


class EulerMaruyamaSimulator(Simulator):
    """
    Euler-Maruyama method for SDE integration.

    x_{t+dt} = x_t + drift(x_t, t) * dt + diffusion(x_t, t) * sqrt(dt) * noise
    """

    def __init__(self, sde: SDE):
        self.sde = sde

    def step(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        dt: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        drift = self.sde.drift_coefficient(x, t, **kwargs)
        diffusion = self.sde.diffusion_coefficient(x, t, **kwargs)

        # Ensure dt broadcasts correctly
        while dt.dim() < drift.dim():
            dt = dt.unsqueeze(-1)

        noise = torch.randn_like(x)
        return x + drift * dt + diffusion * torch.sqrt(dt) * noise


# =============================================================================
# Convenience ODEs/SDEs
# =============================================================================

class VectorFieldODE(ODE):
    """
    ODE defined by a learned vector field model.

    dx/dt = model(x, t)
    """

    def __init__(self, model: torch.nn.Module):
        """
        Args:
            model: Neural network that takes (x, t) and returns vector field
        """
        self.model = model

    def drift_coefficient(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        # Flatten t for model input if needed
        t_input = t.view(t.shape[0], -1)[:, 0] if t.dim() > 1 else t
        return self.model(x, t_input, **kwargs)


class LangevinSDE(SDE):
    """
    SDE with Langevin dynamics added to a base vector field.

    dx = [u(x, t) + 0.5 * sigma^2 * score(x, t)] dt + sigma * dW

    This preserves the marginal distribution p_t(x) while adding stochasticity.
    """

    def __init__(
        self,
        vector_field_model: torch.nn.Module,
        score_model: torch.nn.Module,
        sigma: float = 0.1,
    ):
        """
        Args:
            vector_field_model: Model for u(x, t)
            score_model: Model for score(x, t) = ∇ log p_t(x)
            sigma: Noise scale
        """
        self.vector_field_model = vector_field_model
        self.score_model = score_model
        self.sigma = sigma

    def drift_coefficient(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        t_input = t.view(t.shape[0], -1)[:, 0] if t.dim() > 1 else t
        u = self.vector_field_model(x, t_input, **kwargs)
        score = self.score_model(x, t_input, **kwargs)
        return u + 0.5 * (self.sigma ** 2) * score

    def diffusion_coefficient(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        return torch.tensor(self.sigma, device=x.device)


class ScoreFromVectorField(torch.nn.Module):
    """
    Derive score from learned vector field using the relation:

        score(x, t) = (u(x, t) - a_t * x) / b_t

    Where (a_t, b_t) are coefficients from the Gaussian probability path.
    """

    def __init__(
        self,
        vector_field_model: torch.nn.Module,
        alpha,
        beta,
    ):
        """
        Args:
            vector_field_model: Learned vector field u(x, t)
            alpha: Alpha schedule
            beta: Beta schedule
        """
        super().__init__()
        self.vector_field_model = vector_field_model
        self.alpha = alpha
        self.beta = beta

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        """
        Compute score from vector field.

        score = (u - a_t * x) / b_t
        where a_t = d_alpha / alpha, b_t = beta^2 * d_alpha / alpha - d_beta * beta
        """
        # Reshape t for schedule functions
        t_sched = t.view(-1, 1) if t.dim() == 1 else t

        alpha_t = self.alpha(t_sched).clamp(min=1e-6)
        beta_t = self.beta(t_sched).clamp(min=1e-6)
        d_alpha_t = self.alpha.dt(t_sched)
        d_beta_t = self.beta.dt(t_sched)

        # Compute coefficients
        a_t = d_alpha_t / alpha_t
        b_t = beta_t**2 * d_alpha_t / alpha_t - d_beta_t * beta_t

        # Ensure proper broadcasting
        while a_t.dim() < x.dim():
            a_t = a_t.unsqueeze(-1)
            b_t = b_t.unsqueeze(-1)

        # Avoid division by zero
        b_t = b_t.clamp(min=1e-6)

        # Get vector field
        u = self.vector_field_model(x, t, **kwargs)

        return (u - a_t * x) / b_t


def make_time_schedule(
    num_samples: int,
    num_steps: int,
    device: torch.device,
    t_start: float = 0.0,
    t_end: float = 1.0,
    dim: int = 1,
) -> torch.Tensor:
    """
    Create a time schedule tensor for simulation.

    Args:
        num_samples: Batch size
        num_steps: Number of time steps
        device: Device to create tensor on
        t_start: Start time (default 0)
        t_end: End time (default 1)
        dim: Number of dimensions to add (1 for 2D data, 3 for images)

    Returns:
        ts: Shape (num_samples, num_steps, 1, ...) with `dim` trailing dimensions
    """
    ts = torch.linspace(t_start, t_end, num_steps, device=device)
    ts = ts.view(1, num_steps, *([1] * dim))
    ts = ts.expand(num_samples, -1, *([1] * dim))
    return ts
