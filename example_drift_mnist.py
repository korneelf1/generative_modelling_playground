"""
Drift Model Training on MNIST

This script trains a Drift model (single-step generation) on MNIST.
Drift models don't use time conditioning - they directly map noise to images.

Reference: https://arxiv.org/pdf/2602.04770
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from tqdm import tqdm
import os
import time
from einops import rearrange

# Add parent to path for imports
import sys
sys.path.insert(0, '/Users/korneel/code/personal/diffusion')

from datasets import MNISTDataset
from trainers import TrainerConfig, DriftTrainer


# =============================================================================
# U-Net Generator (No Time Conditioning)
# =============================================================================

class ResBlock(nn.Module):
    """Residual block with optional label conditioning."""

    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0, cond_dim: int = None):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.norm1 = nn.GroupNorm(8, in_channels)
        self.norm2 = nn.GroupNorm(8, out_channels)
        self.dropout = nn.Dropout(dropout)

        if in_channels != out_channels:
            self.skip = nn.Conv2d(in_channels, out_channels, 1)
        else:
            self.skip = nn.Identity()

        # Conditioning projection
        self.cond_proj = nn.Linear(cond_dim, out_channels) if cond_dim else None

    def forward(self, x: torch.Tensor, cond: torch.Tensor = None) -> torch.Tensor:
        h = self.norm1(x)
        h = F.silu(h)
        h = self.conv1(h)

        # Add conditioning
        if self.cond_proj is not None and cond is not None:
            h = h + self.cond_proj(cond)[:, :, None, None]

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

        q = rearrange(q, "b (heads d) h w -> b heads (h w) d", heads=self.n_heads)
        k = rearrange(k, "b (heads d) h w -> b heads (h w) d", heads=self.n_heads)
        v = rearrange(v, "b (heads d) h w -> b heads (h w) d", heads=self.n_heads)

        scale = head_dim ** -0.5
        attn = torch.einsum("bhid,bhjd->bhij", q, k) * scale
        attn = attn.softmax(dim=-1)

        out = torch.einsum("bhij,bhjd->bhid", attn, v)
        out = rearrange(out, "b heads (h w) d -> b (heads d) h w", h=h, w=w)

        return x + self.proj(out)


class UNetGenerator(nn.Module):
    """U-Net generator for Drift with class conditioning.

    Maps noise -> images directly in one forward pass.
    Supports classifier-free guidance via label embedding.
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 64,
        channel_mults: tuple = (1, 2, 4),
        n_res_blocks: int = 2,
        attention_levels: tuple = (2,),
        dropout: float = 0.0,
        n_classes: int = 11,  # 10 digits + 1 null class
        cond_dim: int = 128,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        # Label embedding
        self.label_emb = nn.Embedding(n_classes, cond_dim)

        # Initial convolution
        self.conv_in = nn.Conv2d(in_channels, base_channels, 3, padding=1)

        # Downsampling
        self.down_blocks = nn.ModuleList()
        self.down_samples = nn.ModuleList()
        ch = base_channels
        channels_list = [ch]

        for i, mult in enumerate(channel_mults):
            out_ch = base_channels * mult
            block_list = nn.ModuleList()
            for _ in range(n_res_blocks):
                block_list.append(ResBlock(ch, out_ch, dropout, cond_dim=cond_dim))
                ch = out_ch
                if i in attention_levels:
                    block_list.append(AttentionBlock(ch))
            self.down_blocks.append(block_list)
            channels_list.append(ch)
            if i < len(channel_mults) - 1:
                self.down_samples.append(nn.Conv2d(ch, ch, 3, stride=2, padding=1))
            else:
                self.down_samples.append(nn.Identity())

        # Middle
        self.mid_block1 = ResBlock(ch, ch, dropout, cond_dim=cond_dim)
        self.mid_attn = AttentionBlock(ch)
        self.mid_block2 = ResBlock(ch, ch, dropout, cond_dim=cond_dim)

        # Upsampling
        self.up_blocks = nn.ModuleList()
        self.up_samples = nn.ModuleList()

        for i, mult in reversed(list(enumerate(channel_mults))):
            out_ch = base_channels * mult

            # Create upsample FIRST using current ch (before blocks update it)
            # Mirror the down_samples: last down block has Identity, so first up block should too
            if i < len(channel_mults) - 1:
                self.up_samples.append(nn.ConvTranspose2d(ch, ch, 4, stride=2, padding=1))
            else:
                self.up_samples.append(nn.Identity())

            block_list = nn.ModuleList()
            for j in range(n_res_blocks + 1):
                skip_ch = channels_list.pop() if j == 0 else 0
                block_list.append(ResBlock(ch + skip_ch, out_ch, dropout, cond_dim=cond_dim))
                ch = out_ch
                if i in attention_levels:
                    block_list.append(AttentionBlock(ch))
            self.up_blocks.append(block_list)

        # Output
        self.norm_out = nn.GroupNorm(8, ch)
        self.conv_out = nn.Conv2d(ch, out_channels, 3, padding=1)

    def forward(self, x: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Noise tensor of shape (batch, channels, height, width)
            labels: Class labels of shape (batch,)
        Returns:
            Generated images of same shape
        """
        # Get label embedding
        cond = self.label_emb(labels)

        h = self.conv_in(x)

        # Downsampling with skip connections
        skips = [h]
        for blocks, downsample in zip(self.down_blocks, self.down_samples):
            for block in blocks:
                if isinstance(block, ResBlock):
                    h = block(h, cond)
                else:
                    h = block(h)
            skips.append(h)
            h = downsample(h)

        # Middle
        h = self.mid_block1(h, cond)
        h = self.mid_attn(h)
        h = self.mid_block2(h, cond)

        # Upsampling
        for blocks, upsample in zip(self.up_blocks, self.up_samples):
            h = upsample(h)
            for i, block in enumerate(blocks):
                if i == 0 and skips:
                    skip = skips.pop()
                    h = torch.cat([h, skip], dim=1)
                if isinstance(block, ResBlock):
                    h = block(h, cond)
                else:
                    h = block(h)

        # Output
        h = self.norm_out(h)
        h = F.silu(h)
        h = self.conv_out(h)

        return h


# =============================================================================
# Training
# =============================================================================

def save_checkpoint(model, optimizer, epoch, losses, path):
    """Save model checkpoint."""
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'losses': losses,
    }, path)
    print(f"\nCheckpoint saved: {path}")


def visualize_samples(trainer, real_images, epoch, save_path=None, cfg_scale=2.0):
    """Visualize generated samples per class with CFG."""
    trainer.model.eval()

    # Generate one sample per class (0-9) with CFG
    n_classes = 10
    labels = torch.arange(n_classes, device=trainer.device)
    with torch.no_grad():
        gen_samples = trainer.sample((n_classes, 1, 28, 28), labels=labels, cfg_scale=cfg_scale)

    fig, axes = plt.subplots(2, 10, figsize=(20, 4))

    # Real images (first 10)
    for i in range(min(10, len(real_images))):
        img = real_images[i].cpu().numpy().squeeze()
        img = (img + 1) / 2  # [-1, 1] -> [0, 1]
        axes[0, i].imshow(img, cmap='gray')
        axes[0, i].axis('off')
        if i == 0:
            axes[0, i].set_title('Real', fontsize=12)

    # Generated images (one per class)
    for i in range(n_classes):
        img = gen_samples[i].cpu().numpy().squeeze()
        img = (img + 1) / 2  # [-1, 1] -> [0, 1]
        img = np.clip(img, 0, 1)
        axes[1, i].imshow(img, cmap='gray')
        axes[1, i].axis('off')
        axes[1, i].set_xlabel(f'{i}', fontsize=10)
        if i == 0:
            axes[1, i].set_title(f'CFG={cfg_scale}', fontsize=12)

    plt.suptitle(f'Epoch {epoch} - Conditional Generation', fontsize=14)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()

    trainer.model.train()


def train_drift_mnist(
    n_epochs: int = 100,
    batch_size: int = 128,
    lr: float = 1e-4,
    temperature: float = 0.1,
    checkpoint_dir: str = "mnist/drift",
    device: torch.device = None,
):
    """Train Drift model on MNIST."""
    if device is None:
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")

    print(f"Using device: {device}")
    os.makedirs(checkpoint_dir, exist_ok=True)

    # Dataset (with labels for conditional generation)
    dataset = MNISTDataset(train=True, normalize=False, flatten=False, return_labels=True)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    print(f"Dataset: MNIST, {len(dataset)} samples")
    print(f"Image shape: {dataset.shape}")

    # Model
    model = UNetGenerator(
        in_channels=1,
        out_channels=1,
        base_channels=64,
        channel_mults=(1, 2, 4),
        n_res_blocks=2,
        attention_levels=(2,),
        dropout=0.1,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")

    # Trainer
    config = TrainerConfig(lr=lr)
    trainer = DriftTrainer(model, config, device, temperature=temperature)

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, n_epochs)

    # Training loop
    losses = []
    model.train()

    print(f"\nTraining for {n_epochs} epochs...")
    print(f"Batch size: {batch_size}, Temperature: {temperature}")
    print("="*60)

    for epoch in range(n_epochs):
        epoch_losses = []
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{n_epochs}")

        for images, labels in pbar:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            loss = trainer.training_step(images, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_losses.append(loss.item())
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step()
        avg_loss = np.mean(epoch_losses)
        losses.append(avg_loss)
        print(f"Epoch {epoch+1}: Loss = {avg_loss:.4f}, LR = {scheduler.get_last_lr()[0]:.6f}")

        # Generate and save 10 samples (one per class) every epoch
        model.eval()
        with torch.no_grad():
            sample_labels = torch.arange(10, device=device)
            samples = trainer.sample((10, 1, 28, 28), labels=sample_labels, cfg_scale=2.0)

            fig, axes = plt.subplots(1, 10, figsize=(20, 2))
            for i in range(10):
                img = samples[i].cpu().numpy().squeeze()
                img = (img + 1) / 2
                img = np.clip(img, 0, 1)
                axes[i].imshow(img, cmap='gray')
                axes[i].axis('off')
                axes[i].set_title(f'{i}')
            plt.suptitle(f'Epoch {epoch+1}')
            plt.tight_layout()
            plt.savefig(os.path.join(checkpoint_dir, f"samples_epoch_{epoch+1}.png"), dpi=150)
            plt.close()
        model.train()

        # Save checkpoint every epoch
        save_checkpoint(
            model, optimizer, epoch + 1, losses,
            os.path.join(checkpoint_dir, f"checkpoint_epoch_{epoch+1}.pt")
        )

    # Plot loss curve
    plt.figure(figsize=(10, 5))
    plt.plot(losses)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Drift MNIST Training Loss')
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(checkpoint_dir, 'loss_curve.png'), dpi=150)
    plt.close()

    return trainer, losses


def visualize_cfg_comparison(trainer, save_path=None):
    """Compare samples generated with different CFG scales."""
    trainer.model.eval()

    cfg_scales = [1.0, 1.5, 2.0, 3.0, 5.0]
    n_classes = 10

    fig, axes = plt.subplots(len(cfg_scales), n_classes, figsize=(20, 10))

    for row, cfg_scale in enumerate(cfg_scales):
        labels = torch.arange(n_classes, device=trainer.device)
        with torch.no_grad():
            samples = trainer.sample((n_classes, 1, 28, 28), labels=labels, cfg_scale=cfg_scale)

        for col in range(n_classes):
            img = samples[col].cpu().numpy().squeeze()
            img = (img + 1) / 2
            img = np.clip(img, 0, 1)
            axes[row, col].imshow(img, cmap='gray')
            axes[row, col].axis('off')
            if col == 0:
                axes[row, col].set_ylabel(f'CFG={cfg_scale}', fontsize=12)
            if row == 0:
                axes[row, col].set_title(f'{col}', fontsize=12)

    plt.suptitle('Classifier-Free Guidance Comparison', fontsize=14)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()

    trainer.model.train()


def benchmark_inference(trainer, n_runs: int = 10, n_samples: int = 100):
    """Benchmark inference speed."""
    print("\n" + "="*60)
    print("INFERENCE BENCHMARK")
    print("="*60)

    device = trainer.device
    labels = torch.randint(0, 10, (n_samples,), device=device)

    # Warm-up
    with torch.no_grad():
        _ = trainer.sample((10, 1, 28, 28), labels=labels[:10])

    # Benchmark without CFG
    times = []
    for _ in range(n_runs):
        start = time.time()
        with torch.no_grad():
            _ = trainer.sample((n_samples, 1, 28, 28), labels=labels, cfg_scale=1.0)
        times.append(time.time() - start)

    print(f"\n{n_runs} runs, {n_samples} samples each (no CFG):")
    print(f"  Mean: {np.mean(times)*1000:.2f}ms")
    print(f"  Std:  {np.std(times)*1000:.2f}ms")
    print(f"  Throughput: {n_samples/np.mean(times):.0f} samples/s")

    # Benchmark with CFG
    times_cfg = []
    for _ in range(n_runs):
        start = time.time()
        with torch.no_grad():
            _ = trainer.sample((n_samples, 1, 28, 28), labels=labels, cfg_scale=2.0)
        times_cfg.append(time.time() - start)

    print(f"\n{n_runs} runs, {n_samples} samples each (CFG=2.0):")
    print(f"  Mean: {np.mean(times_cfg)*1000:.2f}ms")
    print(f"  Std:  {np.std(times_cfg)*1000:.2f}ms")
    print(f"  Throughput: {n_samples/np.mean(times_cfg):.0f} samples/s")


def main():
    trainer, losses = train_drift_mnist(
        n_epochs=100,
        batch_size=4,
        lr=1e-4,
        temperature=0.1,
        checkpoint_dir="mnist/drift",
    )

    # Show CFG comparison
    visualize_cfg_comparison(
        trainer,
        save_path="mnist/drift/cfg_comparison.png"
    )

    benchmark_inference(trainer, n_runs=10, n_samples=100)


if __name__ == "__main__":
    main()
