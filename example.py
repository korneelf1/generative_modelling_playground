"""
Example: Training diffusion models with different algorithms.

This shows how to use the BaseTrainer class and implement custom training methods.
See trainers/ddpm.py for reference implementations.
"""

import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

# Import from our library
from datasets import CheckerboardDataset, GaussianMixtureDataset, MNISTDataset
from models import MLPDenoiser, UNet
from trainers import BaseTrainer, TrainerConfig, DDPMTrainer, DDIMTrainer
from utils import plot_2d_samples, compare_distributions


# ============================================================================
# EXAMPLE 1: Using built-in DDPM trainer
# ============================================================================

def example_ddpm_2d():
    """Train DDPM on 2D toy data using the built-in trainer."""
    print("=" * 60)
    print("Example 1: DDPM on 2D Gaussian Mixture")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Dataset
    dataset = GaussianMixtureDataset(n_samples=10000, n_modes=8)
    dataloader = DataLoader(dataset, batch_size=256, shuffle=True)

    # Model
    model = MLPDenoiser(input_dim=2, hidden_dim=256, n_layers=4)

    # Config
    config = TrainerConfig(
        lr=1e-3,
        n_steps=1000,
        schedule_type="cosine",
        ema_decay=0.9999,
    )

    # Trainer
    trainer = DDPMTrainer(model, config, device)
    print(f"Parameters: {trainer.n_parameters:,}")

    # Train
    history = trainer.fit(dataloader, n_epochs=50, log_every=50)

    # Sample
    samples = trainer.sample_with_ema(shape=(1000, 2))

    # Visualize
    compare_distributions(dataset.data[:1000], samples, "DDPM Results")
    plt.show()

    return trainer


# ============================================================================
# EXAMPLE 2: Using DDIM for faster sampling
# ============================================================================

def example_ddim_2d():
    """Train with DDPM loss but sample with DDIM (fewer steps)."""
    print("=" * 60)
    print("Example 2: DDIM Sampling (50 steps vs 1000)")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Dataset
    dataset = GaussianMixtureDataset(n_samples=10000, n_modes=8)
    dataloader = DataLoader(dataset, batch_size=256, shuffle=True)

    # Model
    model = MLPDenoiser(input_dim=2, hidden_dim=256, n_layers=4)

    # Config with faster sampling
    config = TrainerConfig(
        lr=1e-3,
        n_steps=1000,
        schedule_type="cosine",
        sampling_steps=50,  # Use only 50 steps for sampling!
    )

    # DDIM trainer (deterministic sampling with eta=0)
    trainer = DDIMTrainer(model, config, device, eta=0.0)

    # Train
    trainer.fit(dataloader, n_epochs=50, log_every=50)

    # Sample with fewer steps
    samples = trainer.sample(shape=(1000, 2), n_steps=50)

    compare_distributions(dataset.data[:1000], samples, "DDIM (50 steps)")
    plt.show()


# ============================================================================
# EXAMPLE 3: Custom trainer implementation
# ============================================================================

class MyCustomTrainer(BaseTrainer):
    """
    Example: Implement your own training algorithm.

    This shows a simple modification - you could implement:
    - Flow Matching
    - Consistency Models
    - Score-based methods
    - etc.
    """

    def __init__(self, model, config=None, device=None, loss_type="mse"):
        super().__init__(model, config, device)
        self.loss_type = loss_type

    def compute_loss(self, x, t, noise, noisy_x, cond=None):
        """Your custom loss function here."""
        pred = self.model_forward(noisy_x, t.float(), cond)

        if self.loss_type == "mse":
            loss = torch.nn.functional.mse_loss(pred, noise, reduction="none")
        elif self.loss_type == "huber":
            loss = torch.nn.functional.huber_loss(pred, noise, reduction="none")
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")

        return loss.mean(dim=list(range(1, loss.dim())))

    def get_loss_weight(self, t):
        """Example: SNR-based weighting."""
        snr = self.noise_schedule.get_snr(t)
        return torch.clamp(snr, max=5.0)  # min-SNR weighting

    @torch.no_grad()
    def sample(self, shape, cond=None, n_steps=None, return_trajectory=False):
        """Your custom sampling method here."""
        self.model.eval()
        n_steps = n_steps or self.config.n_steps

        x = torch.randn(shape, device=self.device)
        trajectory = [x.clone()] if return_trajectory else None

        # Simple ancestral sampling (same as DDPM)
        for i in reversed(range(n_steps)):
            t = torch.full((shape[0],), i, device=self.device)
            pred_noise = self.model_forward(x, t.float(), cond)

            alpha = self.noise_schedule.alphas[i]
            alpha_bar = self.noise_schedule.alpha_bars[i]
            beta = self.noise_schedule.betas[i]

            mean = (x - beta / torch.sqrt(1 - alpha_bar) * pred_noise) / torch.sqrt(alpha)

            if i > 0:
                x = mean + torch.sqrt(beta) * torch.randn_like(x)
            else:
                x = mean

            if return_trajectory:
                trajectory.append(x.clone())

        self.model.train()
        return (x, trajectory) if return_trajectory else x


def example_custom_trainer():
    """Use a custom trainer implementation."""
    print("=" * 60)
    print("Example 3: Custom Trainer with SNR Weighting")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = GaussianMixtureDataset(n_samples=10000, n_modes=8)
    dataloader = DataLoader(dataset, batch_size=256, shuffle=True)

    model = MLPDenoiser(input_dim=2, hidden_dim=256, n_layers=4)
    config = TrainerConfig(lr=1e-3, n_steps=1000, schedule_type="cosine")

    trainer = MyCustomTrainer(model, config, device, loss_type="huber")
    trainer.fit(dataloader, n_epochs=50, log_every=50)

    samples = trainer.sample(shape=(1000, 2))
    compare_distributions(dataset.data[:1000], samples, "Custom Trainer")
    plt.show()


# ============================================================================
# EXAMPLE 4: MNIST with UNet
# ============================================================================

def example_mnist():
    """Train on MNIST images."""
    print("=" * 60)
    print("Example 4: MNIST Setup")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Dataset
    dataset = MNISTDataset(normalize=True)
    dataloader = DataLoader(dataset, batch_size=64, shuffle=True)

    # UNet model for images
    model = UNet(
        in_channels=1,
        out_channels=1,
        base_channels=32,
        channel_mults=(1, 2, 2),
    )

    config = TrainerConfig(
        lr=1e-4,
        n_steps=1000,
        schedule_type="cosine",
        ema_decay=0.9999,
    )

    trainer = DDPMTrainer(model, config, device)
    print(f"Model parameters: {trainer.n_parameters:,}")
    print(f"Sample shape: {dataset[0].shape}")

    # Training would be:
    # trainer.fit(dataloader, n_epochs=100)
    # samples = trainer.sample_with_ema(shape=(64, 1, 28, 28))


# ============================================================================
# EXAMPLE 5: Trajectory diffusion for RL
# ============================================================================

def example_trajectories():
    """Train on RL trajectories."""
    print("=" * 60)
    print("Example 5: Trajectory Diffusion Setup")
    print("=" * 60)

    from datasets import TrajectoryDataset
    from models import TransformerDenoiser

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Trajectory dataset
    dataset = TrajectoryDataset(
        n_trajectories=5000,
        horizon=20,
        mode="state_action",
    )
    dataloader = DataLoader(dataset, batch_size=64, shuffle=True)

    # Transformer for sequences
    model = TransformerDenoiser(
        input_dim=dataset.dim,
        seq_len=dataset.horizon,
        hidden_dim=128,
        depth=4,
    )

    config = TrainerConfig(
        lr=1e-4,
        n_steps=100,  # Fewer steps for trajectories
        schedule_type="linear",
    )

    trainer = DDPMTrainer(model, config, device)
    print(f"Trajectory shape: {dataset.shape}")
    print(f"Model parameters: {trainer.n_parameters:,}")

    # Training would be:
    # trainer.fit(dataloader, n_epochs=100)
    # trajectories = trainer.sample(shape=(10, 20, dataset.dim))


if __name__ == "__main__":
    # Run examples
    example_ddpm_2d()
    # example_ddim_2d()
    # example_custom_trainer()
    # example_mnist()
    # example_trajectories()
