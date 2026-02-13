import torch
import torch.nn as nn
import math
from typing import Optional


class SinusoidalEmbedding(nn.Module):
    """Sinusoidal positional embedding for timesteps."""

    def __init__(self, dim: int, max_period: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.max_period = max_period

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            t: Tensor of shape (batch,) with timesteps in [0, 1] or integer steps
        Returns:
            Embeddings of shape (batch, dim)
        """
        half_dim = self.dim // 2
        freqs = torch.exp(
            -math.log(self.max_period)
            * torch.arange(half_dim, device=t.device, dtype=torch.float32)
            / half_dim
        )
        args = t[:, None].float() * freqs[None, :]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if self.dim % 2:
            embedding = torch.cat(
                [embedding, torch.zeros_like(embedding[:, :1])], dim=-1
            )
        return embedding


class MLPDenoiser(nn.Module):
    """Simple MLP denoiser for low-dimensional diffusion.

    Good for 2D toy datasets (checkerboard, gaussians, etc.)
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        n_layers: int = 4,
        time_emb_dim: int = 128,
        cond_dim: Optional[int] = None,
        dropout: float = 0.0,
        activation: str = "silu",
    ):
        """
        Args:
            input_dim: Dimension of input data (e.g., 2 for 2D points)
            hidden_dim: Hidden layer dimension
            n_layers: Number of hidden layers
            time_emb_dim: Dimension of time embedding
            cond_dim: Optional conditioning dimension
            dropout: Dropout rate
            activation: Activation function ('silu', 'relu', 'gelu')
        """
        super().__init__()
        self.input_dim = input_dim
        self.cond_dim = cond_dim

        # Time embedding
        self.time_embed = nn.Sequential(
            SinusoidalEmbedding(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim * 2),
            nn.SiLU(),
            nn.Linear(time_emb_dim * 2, time_emb_dim),
        )

        # Conditioning embedding
        if cond_dim is not None:
            self.cond_embed = nn.Linear(cond_dim, time_emb_dim)
        else:
            self.cond_embed = None

        # Activation
        act_fn = {"silu": nn.SiLU, "relu": nn.ReLU, "gelu": nn.GELU}[activation]

        # Input projection
        self.input_proj = nn.Linear(input_dim + time_emb_dim, hidden_dim)

        # Hidden layers with residual connections
        self.layers = nn.ModuleList()
        for _ in range(n_layers):
            self.layers.append(
                nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim),
                    act_fn(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, hidden_dim),
                )
            )
            self.layers.append(nn.LayerNorm(hidden_dim))

        # Output projection
        self.output_proj = nn.Linear(hidden_dim, input_dim)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: Noisy input of shape (batch, input_dim)
            t: Timesteps of shape (batch,)
            cond: Optional conditioning of shape (batch, cond_dim)
        Returns:
            Predicted noise of shape (batch, input_dim)
        """
        # Time embedding
        t_emb = self.time_embed(t)

        # Add conditioning if provided
        if cond is not None and self.cond_embed is not None:
            t_emb = t_emb + self.cond_embed(cond)

        # Concatenate input with time embedding
        h = torch.cat([x, t_emb], dim=-1)
        h = self.input_proj(h)

        # Hidden layers with residuals
        for i in range(0, len(self.layers), 2):
            h = h + self.layers[i](h)
            h = self.layers[i + 1](h)

        return self.output_proj(h)


class MLPScoreNet(nn.Module):
    """MLP for score-based models (predicts score instead of noise)."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        n_layers: int = 4,
        time_emb_dim: int = 128,
    ):
        super().__init__()
        self.net = MLPDenoiser(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            n_layers=n_layers,
            time_emb_dim=time_emb_dim,
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Returns score (gradient of log density)."""
        return self.net(x, t)
