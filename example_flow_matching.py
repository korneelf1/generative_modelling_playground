"""
Example: Flow Matching on 2D toy data.

This demonstrates the flow matching framework from the labs:
- Gaussian conditional probability paths
- Linear (OT) conditional probability paths
- Flow matching training
- ODE simulation for sampling
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

# Import from our library
from datasets import GaussianMixtureDataset, TwoMoonsDataset
from models import MLPDenoiser
from trainers import FlowMatchingTrainer, TrainerConfig
from core import (
    GaussianConditionalProbabilityPath,
    LinearConditionalProbabilityPath,
    LinearAlpha,
    LinearBeta,
    SquareRootBeta,
    IsotropicGaussian,
    DatasetSampler,
    EulerSimulator,
    VectorFieldODE,
    make_time_schedule,
)
from utils import compare_distributions


# =============================================================================
# Example 1: Flow Matching with Gaussian Probability Path
# =============================================================================

def example_gaussian_flow_matching():
    """Flow matching with Gaussian conditional probability path."""
    print("=" * 60)
    print("Example 1: Gaussian Flow Matching on 2D Gaussians")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Create dataset and wrap it as Sampleable
    dataset = GaussianMixtureDataset(n_samples=10000, n_modes=8)
    p_data = DatasetSampler(dataset, has_labels=False).to(device)

    # Create Gaussian probability path with linear alpha and sqrt beta
    # p_t(x|z) = N(x; alpha_t * z, beta_t^2 * I)
    path = GaussianConditionalProbabilityPath(
        p_data=p_data,
        data_shape=[2],
        alpha=LinearAlpha(),
        beta=SquareRootBeta(),  # beta_t = sqrt(1-t)
    ).to(device)

    # Model: MLP that predicts vector field
    model = MLPDenoiser(
        input_dim=2,
        hidden_dim=256,
        n_layers=4,
        time_emb_dim=64,
    )

    # Trainer
    config = TrainerConfig(lr=1e-3, n_steps=1000)
    trainer = FlowMatchingTrainer(model, path, config, device)

    print(f"Parameters: {trainer.n_parameters:,}")

    # Training loop (manual for flow matching)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    model.train()

    losses = []
    for step in range(2000):
        optimizer.zero_grad()
        loss = trainer.training_step(batch_size=256)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

        if (step + 1) % 500 == 0:
            print(f"Step {step+1}, Loss: {loss.item():.4f}")

    # Sample
    print("Generating samples...")
    samples = trainer.sample(shape=(1000, 2), n_steps=100)

    # Visualize
    fig = compare_distributions(
        dataset.data[:1000].numpy(),
        samples.cpu().numpy(),
        title="Gaussian Flow Matching",
    )
    plt.show()

    return model, samples


# =============================================================================
# Example 2: Flow Matching with Linear (OT) Probability Path
# =============================================================================

def example_linear_flow_matching():
    """Flow matching with linear (optimal transport) probability path."""
    print("=" * 60)
    print("Example 2: Linear (OT) Flow Matching")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Create dataset
    dataset = GaussianMixtureDataset(n_samples=10000, n_modes=8)
    p_data = DatasetSampler(dataset, has_labels=False).to(device)

    # Source distribution (Gaussian noise)
    p_simple = IsotropicGaussian(shape=[2], std=1.0).to(device)

    # Linear probability path: x_t = (1-t) * x_0 + t * z
    path = LinearConditionalProbabilityPath(
        p_data=p_data,
        p_simple=p_simple,
    ).to(device)

    # Model
    model = MLPDenoiser(
        input_dim=2,
        hidden_dim=256,
        n_layers=4,
        time_emb_dim=64,
    )

    # Train
    config = TrainerConfig(lr=1e-3, n_steps=1000)
    trainer = FlowMatchingTrainer(model, path, config, device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    model.train()

    for step in range(2000):
        optimizer.zero_grad()
        loss = trainer.training_step(batch_size=256)
        loss.backward()
        optimizer.step()

        if (step + 1) % 500 == 0:
            print(f"Step {step+1}, Loss: {loss.item():.4f}")

    # Sample
    samples = trainer.sample(shape=(1000, 2), n_steps=100)

    # Visualize
    fig = compare_distributions(
        dataset.data[:1000].numpy(),
        samples.cpu().numpy(),
        title="Linear (OT) Flow Matching",
    )
    plt.show()


# =============================================================================
# Example 3: Visualizing the Probability Path
# =============================================================================

def example_visualize_path():
    """Visualize samples along the probability path."""
    print("=" * 60)
    print("Example 3: Visualizing Probability Path")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Create dataset
    dataset = GaussianMixtureDataset(n_samples=10000, n_modes=8)
    p_data = DatasetSampler(dataset, has_labels=False).to(device)

    # Create path
    path = GaussianConditionalProbabilityPath(
        p_data=p_data,
        data_shape=[2],
        alpha=LinearAlpha(),
        beta=LinearBeta(),
    ).to(device)

    # Visualize path at different times
    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    times = [0.0, 0.25, 0.5, 0.75, 1.0]

    for ax, t_val in zip(axes, times):
        # Sample z from data
        z, _ = path.sample_conditioning_variable(500)

        # Sample x at time t
        t = torch.full((500, 1), t_val, device=device)
        x = path.sample_conditional_path(z, t)

        x_np = x.cpu().numpy()
        ax.scatter(x_np[:, 0], x_np[:, 1], alpha=0.5, s=10)
        ax.set_xlim(-1.5, 1.5)
        ax.set_ylim(-1.5, 1.5)
        ax.set_title(f"t = {t_val:.2f}")
        ax.set_aspect("equal")

    plt.suptitle("Gaussian Probability Path: p_t(x|z) at different times")
    plt.tight_layout()
    plt.show()


# =============================================================================
# Example 4: Manual ODE Simulation
# =============================================================================

def example_manual_simulation():
    """Demonstrate manual ODE simulation with learned vector field."""
    print("=" * 60)
    print("Example 4: Manual ODE Simulation")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # First train a model (abbreviated)
    dataset = GaussianMixtureDataset(n_samples=10000, n_modes=8)
    p_data = DatasetSampler(dataset, has_labels=False).to(device)

    path = GaussianConditionalProbabilityPath(
        p_data=p_data,
        data_shape=[2],
        alpha=LinearAlpha(),
        beta=SquareRootBeta(),
    ).to(device)

    model = MLPDenoiser(input_dim=2, hidden_dim=128, n_layers=3).to(device)

    # Quick training
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for step in range(1000):
        optimizer.zero_grad()
        z, _ = path.sample_conditioning_variable(128)
        t = torch.rand(128, 1, device=device)
        x = path.sample_conditional_path(z, t)
        target = path.conditional_vector_field(x, z, t)
        pred = model(x, t.squeeze(-1))
        loss = torch.mean((pred - target) ** 2)
        loss.backward()
        optimizer.step()

    print(f"Final loss: {loss.item():.4f}")

    # Manual simulation
    model.eval()
    with torch.no_grad():
        # Create ODE from model
        ode = VectorFieldODE(model)
        simulator = EulerSimulator(ode)

        # Start from noise
        x = torch.randn(500, 2, device=device)

        # Create time schedule: t goes from 0 to 1
        ts = make_time_schedule(500, 100, device, t_start=0.0, t_end=1.0, dim=1)

        # Simulate and get trajectory
        trajectory = simulator.simulate_with_trajectory(x, ts, show_progress=False)

        # Plot trajectory at different times
        fig, axes = plt.subplots(1, 5, figsize=(20, 4))
        indices = [0, 25, 50, 75, 99]

        for ax, idx in zip(axes, indices):
            x_t = trajectory[:, idx].cpu().numpy()
            ax.scatter(x_t[:, 0], x_t[:, 1], alpha=0.5, s=10)
            ax.scatter(
                dataset.data[:500, 0],
                dataset.data[:500, 1],
                alpha=0.2, s=5, c="red", label="Data"
            )
            ax.set_xlim(-1.5, 1.5)
            ax.set_ylim(-1.5, 1.5)
            ax.set_title(f"t = {idx/99:.2f}")
            ax.set_aspect("equal")

        plt.suptitle("ODE Trajectory: Noise → Data")
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    # Run examples
    example_gaussian_flow_matching()
    # example_linear_flow_matching()
    # example_visualize_path()
    # example_manual_simulation()
