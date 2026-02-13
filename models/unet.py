import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, List, Tuple
from einops import rearrange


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


class ResBlock(nn.Module):
    """Residual block with time embedding."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_emb_dim: int,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.norm1 = nn.GroupNorm(8, in_channels)
        self.norm2 = nn.GroupNorm(8, out_channels)
        self.time_mlp = nn.Linear(time_emb_dim, out_channels)
        self.dropout = nn.Dropout(dropout)

        if in_channels != out_channels:
            self.skip = nn.Conv2d(in_channels, out_channels, 1)
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        h = F.silu(h)
        h = self.conv1(h)

        # Add time embedding
        h = h + self.time_mlp(t_emb)[:, :, None, None]

        h = self.norm2(h)
        h = F.silu(h)
        h = self.dropout(h)
        h = self.conv2(h)

        return h + self.skip(x)


class AttentionBlock(nn.Module):
    """Self-attention block."""

    def __init__(self, channels: int, n_heads: int = 4):
        super().__init__()
        self.n_heads = n_heads
        self.norm = nn.GroupNorm(8, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.proj = nn.Conv2d(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        head_dim = c // self.n_heads

        x_norm = self.norm(x)
        qkv = self.qkv(x_norm)
        q, k, v = qkv.chunk(3, dim=1)

        # Reshape for attention
        q = rearrange(q, "b (heads d) h w -> b heads (h w) d", heads=self.n_heads)
        k = rearrange(k, "b (heads d) h w -> b heads (h w) d", heads=self.n_heads)
        v = rearrange(v, "b (heads d) h w -> b heads (h w) d", heads=self.n_heads)

        # Attention
        scale = head_dim**-0.5
        attn = torch.einsum("bhid,bhjd->bhij", q, k) * scale
        attn = attn.softmax(dim=-1)

        out = torch.einsum("bhij,bhjd->bhid", attn, v)
        out = rearrange(out, "b heads (h w) d -> b (heads d) h w", h=h, w=w)

        return x + self.proj(out)


class DownBlock(nn.Module):
    """Downsampling block."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_emb_dim: int,
        n_layers: int = 2,
        use_attention: bool = False,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.res_blocks = nn.ModuleList()
        self.attn_blocks = nn.ModuleList()

        for i in range(n_layers):
            ch_in = in_channels if i == 0 else out_channels
            self.res_blocks.append(ResBlock(ch_in, out_channels, time_emb_dim, dropout))
            if use_attention:
                self.attn_blocks.append(AttentionBlock(out_channels))
            else:
                self.attn_blocks.append(nn.Identity())

        self.downsample = nn.Conv2d(out_channels, out_channels, 3, stride=2, padding=1)

    def forward(
        self, x: torch.Tensor, t_emb: torch.Tensor
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        skip_connections = []

        for res, attn in zip(self.res_blocks, self.attn_blocks):
            x = res(x, t_emb)
            x = attn(x)
            skip_connections.append(x)

        x = self.downsample(x)
        return x, skip_connections


class UpBlock(nn.Module):
    """Upsampling block."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_emb_dim: int,
        n_layers: int = 2,
        use_attention: bool = False,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.upsample = nn.ConvTranspose2d(in_channels, in_channels, 4, stride=2, padding=1)

        self.res_blocks = nn.ModuleList()
        self.attn_blocks = nn.ModuleList()

        for i in range(n_layers):
            ch_in = in_channels + out_channels if i == 0 else out_channels
            self.res_blocks.append(ResBlock(ch_in, out_channels, time_emb_dim, dropout))
            if use_attention:
                self.attn_blocks.append(AttentionBlock(out_channels))
            else:
                self.attn_blocks.append(nn.Identity())

    def forward(
        self, x: torch.Tensor, t_emb: torch.Tensor, skip_connections: List[torch.Tensor]
    ) -> torch.Tensor:
        x = self.upsample(x)

        for i, (res, attn) in enumerate(zip(self.res_blocks, self.attn_blocks)):
            skip = skip_connections.pop() if skip_connections else None
            if skip is not None:
                x = torch.cat([x, skip], dim=1)
            x = res(x, t_emb)
            x = attn(x)

        return x


class UNet(nn.Module):
    """U-Net for 2D image diffusion (e.g., MNIST 28x28).

    Standard U-Net architecture with:
    - Sinusoidal time embeddings
    - Residual blocks
    - Optional self-attention
    - Skip connections
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 64,
        channel_mults: Tuple[int, ...] = (1, 2, 4),
        n_res_blocks: int = 2,
        attention_levels: Tuple[int, ...] = (2,),
        dropout: float = 0.0,
        time_emb_dim: int = 256,
    ):
        """
        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels
            base_channels: Base channel count
            channel_mults: Channel multipliers for each level
            n_res_blocks: Residual blocks per level
            attention_levels: Levels at which to use attention (0-indexed)
            dropout: Dropout rate
            time_emb_dim: Time embedding dimension
        """
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels

        # Time embedding
        self.time_mlp = nn.Sequential(
            SinusoidalEmbedding(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim * 4),
            nn.SiLU(),
            nn.Linear(time_emb_dim * 4, time_emb_dim),
        )

        # Initial convolution
        self.conv_in = nn.Conv2d(in_channels, base_channels, 3, padding=1)

        # Downsampling
        self.down_blocks = nn.ModuleList()
        channels = [base_channels]
        ch = base_channels

        for i, mult in enumerate(channel_mults):
            out_ch = base_channels * mult
            self.down_blocks.append(
                DownBlock(
                    ch,
                    out_ch,
                    time_emb_dim,
                    n_res_blocks,
                    use_attention=(i in attention_levels),
                    dropout=dropout,
                )
            )
            ch = out_ch
            channels.append(ch)

        # Middle
        self.mid_block1 = ResBlock(ch, ch, time_emb_dim, dropout)
        self.mid_attn = AttentionBlock(ch)
        self.mid_block2 = ResBlock(ch, ch, time_emb_dim, dropout)

        # Upsampling
        self.up_blocks = nn.ModuleList()
        for i, mult in reversed(list(enumerate(channel_mults))):
            out_ch = base_channels * mult
            in_ch = ch
            self.up_blocks.append(
                UpBlock(
                    in_ch,
                    out_ch,
                    time_emb_dim,
                    n_res_blocks,
                    use_attention=(i in attention_levels),
                    dropout=dropout,
                )
            )
            ch = out_ch

        # Output
        self.norm_out = nn.GroupNorm(8, ch)
        self.conv_out = nn.Conv2d(ch, out_channels, 3, padding=1)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: Input of shape (batch, channels, height, width)
            t: Timesteps of shape (batch,)
            cond: Optional conditioning (not used in base UNet)
        Returns:
            Output of shape (batch, channels, height, width)
        """
        # Time embedding
        t_emb = self.time_mlp(t)

        # Initial conv
        h = self.conv_in(x)

        # Downsampling
        all_skips = []
        for down in self.down_blocks:
            h, skips = down(h, t_emb)
            all_skips.extend(skips)

        # Middle
        h = self.mid_block1(h, t_emb)
        h = self.mid_attn(h)
        h = self.mid_block2(h, t_emb)

        # Upsampling
        for up in self.up_blocks:
            # Get skip connections for this level
            n_skips = len(up.res_blocks)
            skips = all_skips[-n_skips:]
            all_skips = all_skips[:-n_skips]
            h = up(h, t_emb, skips)

        # Output
        h = self.norm_out(h)
        h = F.silu(h)
        h = self.conv_out(h)

        return h


class ResBlock1D(nn.Module):
    """1D Residual block for sequence data."""

    def __init__(self, in_dim: int, out_dim: int, time_emb_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, out_dim)
        self.fc2 = nn.Linear(out_dim, out_dim)
        self.norm1 = nn.LayerNorm(in_dim)
        self.norm2 = nn.LayerNorm(out_dim)
        self.time_mlp = nn.Linear(time_emb_dim, out_dim)

        if in_dim != out_dim:
            self.skip = nn.Linear(in_dim, out_dim)
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        h = F.silu(h)
        h = self.fc1(h)
        h = h + self.time_mlp(t_emb).unsqueeze(1)
        h = self.norm2(h)
        h = F.silu(h)
        h = self.fc2(h)
        return h + self.skip(x)


class UNet1D(nn.Module):
    """1D U-Net for sequence/trajectory diffusion.

    Useful for trajectory-based RL diffusion models.
    """

    def __init__(
        self,
        seq_len: int,
        input_dim: int,
        hidden_dim: int = 256,
        time_emb_dim: int = 128,
        n_layers: int = 4,
    ):
        """
        Args:
            seq_len: Sequence length (horizon)
            input_dim: Dimension per timestep
            hidden_dim: Hidden dimension
            time_emb_dim: Time embedding dimension
            n_layers: Number of layers in encoder/decoder
        """
        super().__init__()
        self.seq_len = seq_len
        self.input_dim = input_dim

        # Time embedding
        self.time_mlp = nn.Sequential(
            SinusoidalEmbedding(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim * 2),
            nn.SiLU(),
            nn.Linear(time_emb_dim * 2, time_emb_dim),
        )

        # Input projection
        self.input_proj = nn.Linear(input_dim, hidden_dim)

        # Encoder
        self.encoder = nn.ModuleList()
        for _ in range(n_layers):
            self.encoder.append(ResBlock1D(hidden_dim, hidden_dim, time_emb_dim))

        # Decoder
        self.decoder = nn.ModuleList()
        for _ in range(n_layers):
            self.decoder.append(ResBlock1D(hidden_dim * 2, hidden_dim, time_emb_dim))

        # Output
        self.output_proj = nn.Linear(hidden_dim, input_dim)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: Input of shape (batch, seq_len, input_dim)
            t: Timesteps of shape (batch,)
            cond: Optional conditioning
        Returns:
            Output of shape (batch, seq_len, input_dim)
        """
        t_emb = self.time_mlp(t)
        h = self.input_proj(x)

        # Encoder with skip connections
        skips = []
        for layer in self.encoder:
            h = layer(h, t_emb)
            skips.append(h)

        # Decoder
        for layer, skip in zip(self.decoder, reversed(skips)):
            h = torch.cat([h, skip], dim=-1)
            h = layer(h, t_emb)

        return self.output_proj(h)
