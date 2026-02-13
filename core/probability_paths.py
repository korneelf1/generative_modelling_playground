"""
Conditional Probability Paths for Flow Matching.

This module implements the core abstractions for flow matching:
- Alpha/Beta schedules for interpolation
- Gaussian conditional probability paths
- Linear (OT) conditional probability paths
"""

import torch
import torch.nn as nn
from abc import ABC, abstractmethod
from typing import Tuple, Optional, List
import math

from .sampleable import Sampleable, IsotropicGaussian


# =============================================================================
# Alpha and Beta Schedules
# =============================================================================

class Alpha(ABC):
    """
    Schedule for alpha_t in Gaussian probability paths.

    Must satisfy: alpha(0) = 0, alpha(1) = 1
    """

    def __init__(self):
        # Verify boundary conditions
        assert torch.allclose(
            self(torch.zeros(1)), torch.zeros(1), atol=1e-6
        ), "alpha(0) must equal 0"
        assert torch.allclose(
            self(torch.ones(1)), torch.ones(1), atol=1e-6
        ), "alpha(1) must equal 1"

    @abstractmethod
    def __call__(self, t: torch.Tensor) -> torch.Tensor:
        """
        Evaluate alpha_t.

        Args:
            t: Time values in [0, 1], shape (batch,) or (batch, 1, ...)

        Returns:
            alpha_t: Same shape as t
        """
        pass

    @abstractmethod
    def dt(self, t: torch.Tensor) -> torch.Tensor:
        """
        Evaluate d/dt alpha_t.

        Args:
            t: Time values, shape (batch,) or (batch, 1, ...)

        Returns:
            d/dt alpha_t: Same shape as t
        """
        pass


class Beta(ABC):
    """
    Schedule for beta_t in Gaussian probability paths.

    Must satisfy: beta(0) = 1, beta(1) = 0
    """

    def __init__(self):
        # Verify boundary conditions
        assert torch.allclose(
            self(torch.zeros(1)), torch.ones(1), atol=1e-6
        ), "beta(0) must equal 1"
        assert torch.allclose(
            self(torch.ones(1)), torch.zeros(1), atol=1e-6
        ), "beta(1) must equal 0"

    @abstractmethod
    def __call__(self, t: torch.Tensor) -> torch.Tensor:
        """
        Evaluate beta_t.

        Args:
            t: Time values in [0, 1]

        Returns:
            beta_t: Same shape as t
        """
        pass

    @abstractmethod
    def dt(self, t: torch.Tensor) -> torch.Tensor:
        """
        Evaluate d/dt beta_t.

        Args:
            t: Time values

        Returns:
            d/dt beta_t: Same shape as t
        """
        pass


class LinearAlpha(Alpha):
    """Linear schedule: alpha_t = t"""

    def __call__(self, t: torch.Tensor) -> torch.Tensor:
        return t

    def dt(self, t: torch.Tensor) -> torch.Tensor:
        return torch.ones_like(t)


class LinearBeta(Beta):
    """Linear schedule: beta_t = 1 - t"""

    def __call__(self, t: torch.Tensor) -> torch.Tensor:
        return 1 - t

    def dt(self, t: torch.Tensor) -> torch.Tensor:
        return -torch.ones_like(t)


class SquareRootBeta(Beta):
    """Square root schedule: beta_t = sqrt(1 - t)"""

    def __call__(self, t: torch.Tensor) -> torch.Tensor:
        return torch.sqrt(1 - t)

    def dt(self, t: torch.Tensor) -> torch.Tensor:
        return -0.5 / torch.sqrt(1 - t + 1e-8)


class CosineAlpha(Alpha):
    """Cosine schedule: alpha_t = sin(t * pi/2)"""

    def __call__(self, t: torch.Tensor) -> torch.Tensor:
        return torch.sin(t * math.pi / 2)

    def dt(self, t: torch.Tensor) -> torch.Tensor:
        return (math.pi / 2) * torch.cos(t * math.pi / 2)


class CosineBeta(Beta):
    """Cosine schedule: beta_t = cos(t * pi/2)"""

    def __call__(self, t: torch.Tensor) -> torch.Tensor:
        return torch.cos(t * math.pi / 2)

    def dt(self, t: torch.Tensor) -> torch.Tensor:
        return -(math.pi / 2) * torch.sin(t * math.pi / 2)


# =============================================================================
# Conditional Probability Paths
# =============================================================================

class ConditionalProbabilityPath(nn.Module, ABC):
    """
    Abstract base class for conditional probability paths.

    A conditional probability path p_t(x|z) interpolates between:
    - t=0: p_0(x|z) = p_simple(x)  (e.g., Gaussian noise)
    - t=1: p_1(x|z) = delta_z(x)   (concentrated at data point z)

    This is the core abstraction for flow matching.
    """

    def __init__(self, p_simple: Sampleable, p_data: Sampleable):
        """
        Args:
            p_simple: Source distribution (e.g., Gaussian)
            p_data: Target data distribution
        """
        super().__init__()
        self.p_simple = p_simple
        self.p_data = p_data

    def sample_marginal_path(self, t: torch.Tensor) -> torch.Tensor:
        """
        Sample from the marginal distribution p_t(x) = E_z[p_t(x|z)].

        Args:
            t: Time values, shape (num_samples, 1) or (num_samples, 1, 1, 1)

        Returns:
            x: Samples from p_t(x), shape (num_samples, ...)
        """
        num_samples = t.shape[0]
        z, _ = self.sample_conditioning_variable(num_samples)
        x = self.sample_conditional_path(z, t)
        return x

    def sample_conditioning_variable(
        self, num_samples: int
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Sample conditioning variable z (and optional label y) from p_data.

        Args:
            num_samples: Number of samples

        Returns:
            z: Data samples, shape (num_samples, ...)
            y: Labels if available, shape (num_samples,) or None
        """
        return self.p_data.sample(num_samples)

    @abstractmethod
    def sample_conditional_path(
        self, z: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        """
        Sample from the conditional distribution p_t(x|z).

        Args:
            z: Conditioning variable (data point), shape (num_samples, ...)
            t: Time, shape (num_samples, 1) or (num_samples, 1, 1, 1)

        Returns:
            x: Samples from p_t(x|z), shape (num_samples, ...)
        """
        pass

    @abstractmethod
    def conditional_vector_field(
        self, x: torch.Tensor, z: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        """
        Evaluate the conditional vector field u_t(x|z).

        This is the regression target for flow matching.

        Args:
            x: Position, shape (num_samples, ...)
            z: Conditioning variable, shape (num_samples, ...)
            t: Time, shape (num_samples, 1) or (num_samples, 1, 1, 1)

        Returns:
            u_t(x|z): Conditional vector field, shape (num_samples, ...)
        """
        pass

    def conditional_score(
        self, x: torch.Tensor, z: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        """
        Evaluate the conditional score ∇_x log p_t(x|z).

        Only available for certain probability paths (e.g., Gaussian).

        Args:
            x: Position, shape (num_samples, ...)
            z: Conditioning variable, shape (num_samples, ...)
            t: Time, shape (num_samples, 1) or (num_samples, 1, 1, 1)

        Returns:
            score: Conditional score, shape (num_samples, ...)
        """
        raise NotImplementedError(
            "Conditional score not available for this probability path"
        )


class GaussianConditionalProbabilityPath(ConditionalProbabilityPath):
    """
    Gaussian conditional probability path:

        p_t(x|z) = N(x; alpha_t * z, beta_t^2 * I)

    Where:
    - alpha_t: 0 -> 1 (signal schedule)
    - beta_t: 1 -> 0 (noise schedule)

    The conditional vector field is:
        u_t(x|z) = (d_alpha/dt - d_beta/dt * alpha / beta) * z + (d_beta/dt / beta) * x

    The conditional score is:
        ∇_x log p_t(x|z) = (alpha_t * z - x) / beta_t^2
    """

    def __init__(
        self,
        p_data: Sampleable,
        data_shape: List[int],
        alpha: Alpha,
        beta: Beta,
    ):
        """
        Args:
            p_data: Data distribution
            data_shape: Shape of data samples (excluding batch dim)
            alpha: Alpha schedule (0 -> 1)
            beta: Beta schedule (1 -> 0)
        """
        p_simple = IsotropicGaussian(shape=data_shape, std=1.0)
        super().__init__(p_simple, p_data)
        self.alpha = alpha
        self.beta = beta
        self.data_shape = data_shape

    def sample_conditional_path(
        self, z: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        """
        Sample x ~ p_t(x|z) = N(alpha_t * z, beta_t^2 * I).
        """
        alpha_t = self.alpha(t)
        beta_t = self.beta(t)

        # Ensure proper broadcasting
        while alpha_t.dim() < z.dim():
            alpha_t = alpha_t.unsqueeze(-1)
            beta_t = beta_t.unsqueeze(-1)

        noise = torch.randn_like(z)
        return alpha_t * z + beta_t * noise

    def conditional_vector_field(
        self, x: torch.Tensor, z: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute u_t(x|z) for Gaussian path.

        u_t(x|z) = (d_alpha - d_beta/beta * alpha) * z + (d_beta/beta) * x
        """
        alpha_t = self.alpha(t)
        beta_t = self.beta(t)
        d_alpha_t = self.alpha.dt(t)
        d_beta_t = self.beta.dt(t)

        # Ensure proper broadcasting
        while alpha_t.dim() < z.dim():
            alpha_t = alpha_t.unsqueeze(-1)
            beta_t = beta_t.unsqueeze(-1)
            d_alpha_t = d_alpha_t.unsqueeze(-1)
            d_beta_t = d_beta_t.unsqueeze(-1)

        # Avoid division by zero near t=1
        beta_t = beta_t.clamp(min=1e-6)

        coef_z = d_alpha_t - (d_beta_t / beta_t) * alpha_t
        coef_x = d_beta_t / beta_t

        return coef_z * z + coef_x * x

    def conditional_score(
        self, x: torch.Tensor, z: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute ∇_x log p_t(x|z) = (alpha_t * z - x) / beta_t^2.
        """
        alpha_t = self.alpha(t)
        beta_t = self.beta(t)

        # Ensure proper broadcasting
        while alpha_t.dim() < z.dim():
            alpha_t = alpha_t.unsqueeze(-1)
            beta_t = beta_t.unsqueeze(-1)

        # Avoid division by zero near t=1
        beta_t = beta_t.clamp(min=1e-6)

        return (alpha_t * z - x) / (beta_t ** 2)

    def get_score_coefficients(self, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get (a_t, b_t) for the relation: u_t(x) = a_t * x + b_t * score(x).

        Useful for converting between flow and score parameterizations.
        """
        alpha_t = self.alpha(t)
        beta_t = self.beta(t).clamp(min=1e-6)
        d_alpha_t = self.alpha.dt(t)
        d_beta_t = self.beta.dt(t)

        a_t = d_alpha_t / alpha_t.clamp(min=1e-6)
        b_t = beta_t**2 * d_alpha_t / alpha_t.clamp(min=1e-6) - d_beta_t * beta_t

        return a_t, b_t


class LinearConditionalProbabilityPath(ConditionalProbabilityPath):
    """
    Linear (Optimal Transport) conditional probability path:

        x_t = (1 - t) * x_0 + t * z,  where x_0 ~ p_simple

    This gives:
        p_t(x|z) is the distribution of the interpolant

    The conditional vector field is:
        u_t(x|z) = (z - x) / (1 - t)

    Note: No closed-form conditional score for this path.
    """

    def __init__(
        self,
        p_data: Sampleable,
        p_simple: Sampleable,
    ):
        """
        Args:
            p_data: Target data distribution
            p_simple: Source distribution (can be any distribution, not just Gaussian!)
        """
        super().__init__(p_simple, p_data)

    def sample_conditional_path(
        self, z: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        """
        Sample x_t = (1 - t) * x_0 + t * z where x_0 ~ p_simple.
        """
        num_samples = z.shape[0]
        x_0, _ = self.p_simple.sample(num_samples)
        x_0 = x_0.to(z.device)

        # Ensure proper broadcasting
        while t.dim() < z.dim():
            t = t.unsqueeze(-1)

        return (1 - t) * x_0 + t * z

    def conditional_vector_field(
        self, x: torch.Tensor, z: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute u_t(x|z) = (z - x) / (1 - t).
        """
        # Ensure proper broadcasting
        while t.dim() < z.dim():
            t = t.unsqueeze(-1)

        # Avoid division by zero near t=1
        denom = (1 - t).clamp(min=1e-6)

        return (z - x) / denom

    def conditional_score(
        self, x: torch.Tensor, z: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        """Linear paths don't have a closed-form conditional score."""
        raise NotImplementedError(
            "Linear conditional probability path does not have a closed-form score. "
            "Use Gaussian probability path if you need score matching."
        )
