"""
Comparison: Flow Matching vs Drift

Compares two generative modeling paradigms on Gaussian → Checkerboard:
1. Flow Matching - Multi-step ODE integration
2. Drift - Single-step generation

We compare:
- Training loss curves (loss vs epochs)
- Sample quality (visual comparison)
- Generation speed
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import time
import os

# Add parent to path for imports
import sys
sys.path.insert(0, '/Users/korneel/code/personal/diffusion')

from datasets import CheckerboardDataset
from models import MLPDenoiser
from trainers import TrainerConfig, DriftTrainer
from trainers.flow_matching import FlowMatchingTrainer
from core import (
    LinearConditionalProbabilityPath,
    IsotropicGaussian,
    DatasetSampler,
)


# =============================================================================
# Simple Generator for Drift (no time conditioning needed)
# =============================================================================

class SimpleGenerator(nn.Module):
    """Simple MLP generator for drift models (no time input)."""

    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int = 256, n_layers: int = 4):
        super().__init__()

        layers = [nn.Linear(input_dim, hidden_dim), nn.SiLU()]
        for _ in range(n_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.SiLU()])
        layers.append(nn.Linear(hidden_dim, output_dim))

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# =============================================================================
# Training Functions
# =============================================================================

def train_flow_matching(dataset, device, n_epochs=10000, batch_size=2000, checkpoint_dir="checkpoints", kl_eval_samples=2000):
    """Train Flow Matching and return loss history and KL divergence."""
    print("\n" + "="*60)
    print("Training Flow Matching")
    print("="*60)

    # Create checkpoint directory
    os.makedirs(checkpoint_dir, exist_ok=True)

    # Wrap dataset as Sampleable
    p_data = DatasetSampler(dataset, has_labels=False).to(device)

    # Get reference samples for KL divergence calculation
    real_samples, _ = p_data.sample(kl_eval_samples)

    # Create probability path (Linear OT path - same as lab notebook)
    path = LinearConditionalProbabilityPath(
        p_data=p_data,
        p_simple=IsotropicGaussian(shape=[2], std=1.0).to(device),
    ).to(device)

    model = MLPDenoiser(input_dim=2, hidden_dim=256, n_layers=4, time_emb_dim=64).to(device)
    config = TrainerConfig(lr=1e-3, n_steps=1000)
    trainer = FlowMatchingTrainer(model, path, config, device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    model.train()

    losses = []
    kl_divs = []
    kl_epochs = []

    pbar = tqdm(total=n_epochs, desc="Flow Matching")
    for epoch in range(n_epochs):
        optimizer.zero_grad()
        loss = trainer.training_step(batch_size=batch_size)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

        # Calculate KL divergence every 100 epochs
        if epoch % 100 == 0:
            model.eval()
            with torch.no_grad():
                gen_samples = trainer.sample((kl_eval_samples, 2), n_steps=100)
            kl = estimate_kl_divergence(real_samples, gen_samples)
            kl_divs.append(kl)
            kl_epochs.append(epoch)
            pbar.set_postfix(loss=f"{loss.item():.4f}", kl=f"{kl:.4f}")
            model.train()

        pbar.update(1)

        # Save checkpoint every 1000 epochs
        if (epoch + 1) % 1000 == 0:
            save_checkpoint(
                model, optimizer, epoch + 1, losses,
                os.path.join(checkpoint_dir, f"flow_matching_epoch_{epoch + 1}.pt")
            )

    pbar.close()
    # Save final checkpoint
    save_checkpoint(
        model, optimizer, n_epochs, losses,
        os.path.join(checkpoint_dir, "flow_matching_final.pt")
    )
    return trainer, losses, kl_divs, kl_epochs


def save_checkpoint(model, optimizer, epoch, losses, path):
    """Save model checkpoint."""
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'losses': losses,
    }, path)
    print(f"\nCheckpoint saved: {path}")


def train_drift(dataset, device, n_epochs=10000, batch_size=2000, checkpoint_dir="checkpoints", kl_eval_samples=2000):
    """Train Drift model and return loss history and KL divergence."""
    print("\n" + "="*60)
    print("Training Drift (Single-Step)")
    print("="*60)

    # Create checkpoint directory
    os.makedirs(checkpoint_dir, exist_ok=True)

    # Wrap dataset as Sampleable for consistent sampling
    p_data = DatasetSampler(dataset, has_labels=False).to(device)

    # Get reference samples for KL divergence calculation
    real_samples, _ = p_data.sample(kl_eval_samples)

    # Drift uses a simple generator (no time conditioning)
    model = SimpleGenerator(input_dim=2, output_dim=2, hidden_dim=256, n_layers=4).to(device)
    config = TrainerConfig(lr=1e-3)
    trainer = DriftTrainer(model, config, device, temperature=0.1)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    model.train()

    losses = []
    kl_divs = []
    kl_epochs = []

    pbar = tqdm(total=n_epochs, desc="Drift")
    for epoch in range(n_epochs):
        # Sample fresh batch each epoch (like flow matching)
        batch, _ = p_data.sample(batch_size)
        optimizer.zero_grad()
        loss = trainer.training_step(batch)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

        # Calculate KL divergence every 100 epochs
        if epoch % 100 == 0:
            model.eval()
            with torch.no_grad():
                gen_samples = trainer.sample((kl_eval_samples, 2))
            kl = estimate_kl_divergence(real_samples, gen_samples)
            kl_divs.append(kl)
            kl_epochs.append(epoch)
            pbar.set_postfix(loss=f"{loss.item():.4f}", kl=f"{kl:.4f}")
            model.train()

        pbar.update(1)

        # Save checkpoint every 1000 epochs
        if (epoch + 1) % 1000 == 0:
            save_checkpoint(
                model, optimizer, epoch + 1, losses,
                os.path.join(checkpoint_dir, f"drift_epoch_{epoch + 1}.pt")
            )

    pbar.close()
    # Save final checkpoint
    save_checkpoint(
        model, optimizer, n_epochs, losses,
        os.path.join(checkpoint_dir, "drift_final.pt")
    )
    return trainer, losses, kl_divs, kl_epochs


# =============================================================================
# Sampling and Evaluation
# =============================================================================

def sample_and_time(trainer, name, shape, n_steps=None):
    """Sample from a trainer and measure time."""
    start = time.time()

    if name == "Flow Matching":
        samples = trainer.sample(shape, n_steps=n_steps or 100)
    elif name == "Drift":
        samples = trainer.sample(shape)  # Single step!

    elapsed = time.time() - start
    return samples, elapsed


def smooth_curve(values, window=50):
    """Apply moving average smoothing."""
    if len(values) < window:
        return values
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode='valid')


def estimate_kl_divergence(samples_p, samples_q, n_bins=50, bounds=(-1.5, 1.5), eps=1e-10):
    """
    Estimate KL divergence KL(P || Q) using 2D histograms.

    Args:
        samples_p: Samples from P (target distribution)
        samples_q: Samples from Q (model distribution)
        n_bins: Number of bins per dimension
        bounds: (min, max) bounds for histogram
        eps: Small value for numerical stability

    Returns:
        KL divergence estimate
    """
    # Convert to numpy if needed
    if torch.is_tensor(samples_p):
        samples_p = samples_p.cpu().numpy()
    if torch.is_tensor(samples_q):
        samples_q = samples_q.cpu().numpy()

    # Create 2D histograms
    range_2d = [[bounds[0], bounds[1]], [bounds[0], bounds[1]]]

    hist_p, _, _ = np.histogram2d(samples_p[:, 0], samples_p[:, 1],
                                   bins=n_bins, range=range_2d, density=True)
    hist_q, _, _ = np.histogram2d(samples_q[:, 0], samples_q[:, 1],
                                   bins=n_bins, range=range_2d, density=True)

    # Normalize to get probabilities
    hist_p = hist_p / (hist_p.sum() + eps)
    hist_q = hist_q / (hist_q.sum() + eps)

    # Add eps for numerical stability
    hist_p = hist_p + eps
    hist_q = hist_q + eps

    # Renormalize
    hist_p = hist_p / hist_p.sum()
    hist_q = hist_q / hist_q.sum()

    # KL(P || Q) = sum_i P(i) * log(P(i) / Q(i))
    kl_div = np.sum(hist_p * np.log(hist_p / hist_q))

    return kl_div


# =============================================================================
# Main Comparison
# =============================================================================

def main():
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    # Dataset: Checkerboard (target distribution)
    dataset = CheckerboardDataset(n_samples=10000, grid_size=4, noise=0.05)
    print(f"Dataset: Checkerboard (4x4 grid), 10k samples")
    print(f"Task: Gaussian -> Checkerboard")

    # Training parameters (matching lab notebook)
    n_epochs = 10000
    batch_size = 2000

    # Train both methods
    fm_trainer, fm_losses, fm_kl_divs, fm_kl_epochs = train_flow_matching(dataset, device, n_epochs, batch_size)
    drift_trainer, drift_losses, drift_kl_divs, drift_kl_epochs = train_drift(dataset, device, n_epochs, batch_size)

    # ==========================================================================
    # Plot 1: KL Divergence (comparable across methods)
    # ==========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # KL divergence by samples seen
    ax1 = axes[0]
    fm_samples_seen = [e * batch_size for e in fm_kl_epochs]
    drift_samples_seen = [e * batch_size for e in drift_kl_epochs]
    ax1.semilogy(fm_samples_seen, fm_kl_divs, label='Flow Matching', linewidth=2, color='blue', marker='o', markersize=2)
    ax1.semilogy(drift_samples_seen, drift_kl_divs, label='Drift', linewidth=2, color='red', marker='o', markersize=2)
    ax1.set_xlabel('Samples Seen')
    ax1.set_ylabel('KL Divergence (log scale)')
    ax1.set_title('KL Divergence vs Target Distribution')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Training loss (for reference)
    ax2 = axes[1]
    window = 100
    # Plot Flow Matching loss
    if len(fm_losses) > window:
        ax2.semilogy(range(window-1, len(fm_losses)), smooth_curve(fm_losses, window),
                     label='Flow Matching', linewidth=2, color='blue')
    # Plot Drift loss
    if len(drift_losses) > window:
        ax2.semilogy(range(window-1, len(drift_losses)), smooth_curve(drift_losses, window),
                     label='Drift', linewidth=2, color='red')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss (log scale)')
    ax2.set_title('Training Loss (Smoothed)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('loss_comparison.png', dpi=150)
    plt.show()

    # ==========================================================================
    # Plot 2: Sample Quality
    # ==========================================================================
    print("\nGenerating samples...")

    n_gen = 1000

    drift_samples_gen, drift_time = sample_and_time(drift_trainer, "Drift", (n_gen, 2))
    fm_samples_gen, fm_time = sample_and_time(fm_trainer, "Flow Matching", (n_gen, 2))

    print(f"\nSampling time for {n_gen} samples:")
    print(f"  Drift (1 step): {drift_time:.3f}s")
    print(f"  Flow Matching (many steps): {fm_time:.3f}s")

    # Plot samples
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Real data (checkerboard)
    real_data = dataset.data[:n_gen].numpy()
    axes[0].scatter(real_data[:, 0], real_data[:, 1], alpha=0.5, s=10, c='black')
    axes[0].set_xlim(-1.5, 1.5)
    axes[0].set_ylim(-1.5, 1.5)
    axes[0].set_title('Target: Checkerboard')
    axes[0].set_aspect('equal')
    axes[0].grid(True, alpha=0.3)

    # Flow Matching
    fm_np = fm_samples_gen.cpu().numpy()
    axes[1].scatter(fm_np[:, 0], fm_np[:, 1], alpha=0.5, s=10, c='blue')
    axes[1].set_xlim(-1.5, 1.5)
    axes[1].set_ylim(-1.5, 1.5)
    axes[1].set_title(f'Flow Matching\n{fm_time:.3f}s')
    axes[1].set_aspect('equal')
    axes[1].grid(True, alpha=0.3)

    # Drift
    drift_np = drift_samples_gen.cpu().numpy()
    axes[2].scatter(drift_np[:, 0], drift_np[:, 1], alpha=0.5, s=10, c='red')
    axes[2].set_xlim(-1.5, 1.5)
    axes[2].set_ylim(-1.5, 1.5)
    axes[2].set_title(f'Drift (1 step)\n{drift_time:.3f}s')
    axes[2].set_aspect('equal')
    axes[2].grid(True, alpha=0.3)

    plt.suptitle('Gaussian -> Checkerboard: Sample Quality', fontsize=14)
    plt.tight_layout()
    plt.savefig('samples_comparison.png', dpi=150)
    plt.show()

    # ==========================================================================
    # Print Summary
    # ==========================================================================
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"\nFinal KL Divergence:")
    print(f"  Flow Matching: {fm_kl_divs[-1]:.4f}")
    print(f"  Drift: {drift_kl_divs[-1]:.4f}")

    print(f"\nFinal Loss (last 100 epochs):")
    print(f"  Flow Matching: {np.mean(fm_losses[-100:]):.4f}")
    print(f"  Drift: {np.mean(drift_losses[-100:]):.4f}")

    print(f"\nSampling Speed ({n_gen} samples):")
    print(f"  Flow Matching (many steps): {fm_time:.3f}s ({n_gen/fm_time:.0f} samples/s)")
    print(f"  Drift (1 step): {drift_time:.3f}s ({n_gen/drift_time:.0f} samples/s)")

    # ==========================================================================
    # Inference Timing Benchmark
    # ==========================================================================
    print("\n" + "="*60)
    print("INFERENCE TIMING BENCHMARK")
    print("="*60)

    n_runs = 10
    n_samples = 1000

    # Warm-up run
    with torch.no_grad():
        _ = fm_trainer.sample((100, 2), n_steps=100)
        _ = drift_trainer.sample((100, 2))

    # Flow Matching timing
    fm_times = []
    for i in range(n_runs):
        start = time.time()
        with torch.no_grad():
            _ = fm_trainer.sample((n_samples, 2), n_steps=100)
        fm_times.append(time.time() - start)

    # Drift timing
    drift_times = []
    for i in range(n_runs):
        start = time.time()
        with torch.no_grad():
            _ = drift_trainer.sample((n_samples, 2))
        drift_times.append(time.time() - start)

    print(f"\n{n_runs} runs, {n_samples} samples each:")
    print(f"\nFlow Matching (100 steps):")
    print(f"  Mean: {np.mean(fm_times)*1000:.2f}ms")
    print(f"  Std:  {np.std(fm_times)*1000:.2f}ms")
    print(f"  Throughput: {n_samples/np.mean(fm_times):.0f} samples/s")

    print(f"\nDrift (1 step):")
    print(f"  Mean: {np.mean(drift_times)*1000:.2f}ms")
    print(f"  Std:  {np.std(drift_times)*1000:.2f}ms")
    print(f"  Throughput: {n_samples/np.mean(drift_times):.0f} samples/s")

    print(f"\nSpeedup: {np.mean(fm_times)/np.mean(drift_times):.1f}x faster (Drift vs Flow Matching)")


if __name__ == "__main__":
    main()
