import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional
from einops import rearrange, repeat


class SinusoidalEmbedding(nn.Module):
    """Sinusoidal timestep embedding."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        device = t.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = t[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        return emb


class AdaLN(nn.Module):
    """Adaptive Layer Normalization (used in DiT)."""

    def __init__(self, hidden_dim: int, cond_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.proj = nn.Linear(cond_dim, hidden_dim * 2)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        scale, shift = self.proj(cond).chunk(2, dim=-1)
        return self.norm(x) * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class TransformerBlock(nn.Module):
    """Transformer block with optional AdaLN."""

    def __init__(
        self,
        hidden_dim: int,
        n_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        use_adaln: bool = True,
        cond_dim: Optional[int] = None,
    ):
        super().__init__()
        self.use_adaln = use_adaln

        # Attention
        self.attn = nn.MultiheadAttention(
            hidden_dim, n_heads, dropout=dropout, batch_first=True
        )

        # MLP
        mlp_hidden = int(hidden_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, hidden_dim),
            nn.Dropout(dropout),
        )

        if use_adaln and cond_dim is not None:
            self.norm1 = AdaLN(hidden_dim, cond_dim)
            self.norm2 = AdaLN(hidden_dim, cond_dim)
        else:
            self.norm1 = nn.LayerNorm(hidden_dim)
            self.norm2 = nn.LayerNorm(hidden_dim)

    def forward(
        self, x: torch.Tensor, cond: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if self.use_adaln and cond is not None:
            x_norm = self.norm1(x, cond)
        else:
            x_norm = self.norm1(x)

        x = x + self.attn(x_norm, x_norm, x_norm, need_weights=False)[0]

        if self.use_adaln and cond is not None:
            x_norm = self.norm2(x, cond)
        else:
            x_norm = self.norm2(x)

        x = x + self.mlp(x_norm)
        return x


class DiT(nn.Module):
    """Diffusion Transformer (DiT) for image generation.

    Based on "Scalable Diffusion Models with Transformers" (Peebles & Xie, 2022).
    """

    def __init__(
        self,
        img_size: int = 28,
        patch_size: int = 4,
        in_channels: int = 1,
        hidden_dim: int = 384,
        depth: int = 6,
        n_heads: int = 6,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        time_emb_dim: int = 256,
    ):
        """
        Args:
            img_size: Input image size (assumes square)
            patch_size: Size of image patches
            in_channels: Number of input channels
            hidden_dim: Transformer hidden dimension
            depth: Number of transformer blocks
            n_heads: Number of attention heads
            mlp_ratio: MLP hidden dim ratio
            dropout: Dropout rate
            time_emb_dim: Time embedding dimension
        """
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.n_patches = (img_size // patch_size) ** 2
        patch_dim = patch_size * patch_size * in_channels

        # Patch embedding
        self.patch_embed = nn.Linear(patch_dim, hidden_dim)

        # Positional embedding
        self.pos_embed = nn.Parameter(torch.zeros(1, self.n_patches, hidden_dim))

        # Time embedding
        self.time_mlp = nn.Sequential(
            SinusoidalEmbedding(time_emb_dim),
            nn.Linear(time_emb_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )

        # Transformer blocks
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    hidden_dim,
                    n_heads,
                    mlp_ratio,
                    dropout,
                    use_adaln=True,
                    cond_dim=hidden_dim,
                )
                for _ in range(depth)
            ]
        )

        # Output
        self.norm_out = nn.LayerNorm(hidden_dim)
        self.proj_out = nn.Linear(hidden_dim, patch_dim)

        # Initialize
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        """Convert images to patches."""
        b, c, h, w = x.shape
        p = self.patch_size
        x = rearrange(x, "b c (h p1) (w p2) -> b (h w) (p1 p2 c)", p1=p, p2=p)
        return x

    def unpatchify(self, x: torch.Tensor) -> torch.Tensor:
        """Convert patches back to images."""
        p = self.patch_size
        h = w = self.img_size // p
        c = self.in_channels
        x = rearrange(x, "b (h w) (p1 p2 c) -> b c (h p1) (w p2)", h=h, w=w, p1=p, p2=p, c=c)
        return x

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: Images of shape (batch, channels, height, width)
            t: Timesteps of shape (batch,)
            cond: Optional extra conditioning
        Returns:
            Predicted noise of same shape as input
        """
        # Patchify
        x = self.patchify(x)
        x = self.patch_embed(x)
        x = x + self.pos_embed

        # Time conditioning
        t_emb = self.time_mlp(t)

        # Transformer blocks
        for block in self.blocks:
            x = block(x, t_emb)

        # Output
        x = self.norm_out(x)
        x = self.proj_out(x)
        x = self.unpatchify(x)

        return x


class TransformerDenoiser(nn.Module):
    """Simple transformer denoiser for 1D/sequence data.

    Good for trajectory diffusion and low-dimensional tasks.
    """

    def __init__(
        self,
        input_dim: int,
        seq_len: int = 1,
        hidden_dim: int = 256,
        depth: int = 4,
        n_heads: int = 4,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        time_emb_dim: int = 128,
        cond_dim: Optional[int] = None,
    ):
        """
        Args:
            input_dim: Input dimension (per sequence position)
            seq_len: Sequence length (1 for non-sequential)
            hidden_dim: Transformer hidden dimension
            depth: Number of transformer blocks
            n_heads: Number of attention heads
            mlp_ratio: MLP hidden dim ratio
            dropout: Dropout rate
            time_emb_dim: Time embedding dimension
            cond_dim: Optional conditioning dimension
        """
        super().__init__()
        self.input_dim = input_dim
        self.seq_len = seq_len
        self.cond_dim = cond_dim

        # Input projection
        self.input_proj = nn.Linear(input_dim, hidden_dim)

        # Positional embedding (for sequences)
        if seq_len > 1:
            self.pos_embed = nn.Parameter(torch.zeros(1, seq_len, hidden_dim))
            nn.init.trunc_normal_(self.pos_embed, std=0.02)
        else:
            self.pos_embed = None

        # Time embedding
        self.time_mlp = nn.Sequential(
            SinusoidalEmbedding(time_emb_dim),
            nn.Linear(time_emb_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )

        # Condition embedding
        if cond_dim is not None:
            self.cond_proj = nn.Linear(cond_dim, hidden_dim)
        else:
            self.cond_proj = None

        # Transformer blocks
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    hidden_dim,
                    n_heads,
                    mlp_ratio,
                    dropout,
                    use_adaln=True,
                    cond_dim=hidden_dim,
                )
                for _ in range(depth)
            ]
        )

        # Output
        self.norm_out = nn.LayerNorm(hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, input_dim)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: Input of shape (batch, input_dim) or (batch, seq_len, input_dim)
            t: Timesteps of shape (batch,)
            cond: Optional conditioning of shape (batch, cond_dim)
        Returns:
            Output of same shape as input
        """
        # Handle non-sequential input
        squeeze_output = False
        if x.dim() == 2:
            x = x.unsqueeze(1)  # (B, D) -> (B, 1, D)
            squeeze_output = True

        # Project input
        h = self.input_proj(x)

        # Add positional embedding
        if self.pos_embed is not None:
            h = h + self.pos_embed

        # Time conditioning
        t_emb = self.time_mlp(t)

        # Add extra conditioning
        if cond is not None and self.cond_proj is not None:
            t_emb = t_emb + self.cond_proj(cond)

        # Transformer blocks
        for block in self.blocks:
            h = block(h, t_emb)

        # Output
        h = self.norm_out(h)
        h = self.output_proj(h)

        if squeeze_output:
            h = h.squeeze(1)

        return h
