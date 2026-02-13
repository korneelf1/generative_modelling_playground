import torch
import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, List, Union
from pathlib import Path


def plot_2d_samples(
    samples: Union[torch.Tensor, np.ndarray],
    title: str = "Samples",
    ax: Optional[plt.Axes] = None,
    alpha: float = 0.5,
    s: float = 10,
    color: str = "blue",
    xlim: tuple = (-1.5, 1.5),
    ylim: tuple = (-1.5, 1.5),
    save_path: Optional[str] = None,
) -> plt.Axes:
    """Plot 2D point samples.

    Args:
        samples: Points of shape (n_samples, 2)
        title: Plot title
        ax: Optional matplotlib axes
        alpha: Point transparency
        s: Point size
        color: Point color
        xlim: X-axis limits
        ylim: Y-axis limits
        save_path: Optional path to save figure

    Returns:
        Matplotlib axes
    """
    if isinstance(samples, torch.Tensor):
        samples = samples.detach().cpu().numpy()

    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 6))

    ax.scatter(samples[:, 0], samples[:, 1], alpha=alpha, s=s, c=color)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    return ax


def plot_diffusion_process(
    samples_list: List[Union[torch.Tensor, np.ndarray]],
    timesteps: Optional[List[int]] = None,
    n_cols: int = 5,
    figsize: tuple = (15, 3),
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot samples at different diffusion timesteps.

    Args:
        samples_list: List of sample tensors at different timesteps
        timesteps: Optional list of timestep labels
        n_cols: Number of columns
        figsize: Figure size
        save_path: Optional path to save figure

    Returns:
        Matplotlib figure
    """
    n_steps = len(samples_list)
    n_rows = (n_steps + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    axes = np.array(axes).flatten()

    for i, samples in enumerate(samples_list):
        if isinstance(samples, torch.Tensor):
            samples = samples.detach().cpu().numpy()

        ax = axes[i]
        ax.scatter(samples[:, 0], samples[:, 1], alpha=0.5, s=5)
        ax.set_xlim(-2, 2)
        ax.set_ylim(-2, 2)
        ax.set_aspect("equal")

        if timesteps is not None:
            ax.set_title(f"t={timesteps[i]}")
        else:
            ax.set_title(f"Step {i}")

    # Hide unused axes
    for i in range(n_steps, len(axes)):
        axes[i].axis("off")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_training_curves(
    losses: List[float],
    title: str = "Training Loss",
    log_scale: bool = True,
    window_size: int = 100,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot training loss curves.

    Args:
        losses: List of loss values
        title: Plot title
        log_scale: Whether to use log scale for y-axis
        window_size: Window size for moving average
        save_path: Optional path to save figure

    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(10, 4))

    # Raw losses
    ax.plot(losses, alpha=0.3, label="Raw")

    # Smoothed losses
    if len(losses) >= window_size:
        smoothed = np.convolve(
            losses, np.ones(window_size) / window_size, mode="valid"
        )
        ax.plot(
            range(window_size - 1, len(losses)),
            smoothed,
            label=f"Smoothed (window={window_size})",
        )

    ax.set_xlabel("Step")
    ax.set_ylabel("Loss")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)

    if log_scale:
        ax.set_yscale("log")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_image_grid(
    images: Union[torch.Tensor, np.ndarray],
    n_cols: int = 8,
    figsize: Optional[tuple] = None,
    normalize: bool = True,
    title: Optional[str] = None,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot a grid of images.

    Args:
        images: Images of shape (n_images, C, H, W) or (n_images, H, W)
        n_cols: Number of columns
        figsize: Figure size (auto-computed if None)
        normalize: Whether to normalize images to [0, 1]
        title: Optional title
        save_path: Optional path to save figure

    Returns:
        Matplotlib figure
    """
    if isinstance(images, torch.Tensor):
        images = images.detach().cpu().numpy()

    n_images = len(images)
    n_rows = (n_images + n_cols - 1) // n_cols

    # Handle channel dimension
    if images.ndim == 4:
        if images.shape[1] == 1:
            images = images.squeeze(1)  # (N, 1, H, W) -> (N, H, W)
        else:
            images = np.transpose(images, (0, 2, 3, 1))  # (N, C, H, W) -> (N, H, W, C)

    # Normalize to [0, 1]
    if normalize:
        images = (images - images.min()) / (images.max() - images.min() + 1e-8)

    if figsize is None:
        img_size = images.shape[1]
        figsize = (n_cols * 1.5, n_rows * 1.5)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    axes = np.array(axes).reshape(-1)

    for i in range(n_images):
        ax = axes[i]
        if images.ndim == 3:
            ax.imshow(images[i], cmap="gray")
        else:
            ax.imshow(images[i])
        ax.axis("off")

    # Hide unused axes
    for i in range(n_images, len(axes)):
        axes[i].axis("off")

    if title:
        fig.suptitle(title)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def visualize_trajectory(
    trajectory: Union[torch.Tensor, np.ndarray],
    goal: Optional[np.ndarray] = None,
    ax: Optional[plt.Axes] = None,
    title: str = "Trajectory",
    save_path: Optional[str] = None,
) -> plt.Axes:
    """Visualize a 2D trajectory.

    Args:
        trajectory: Trajectory of shape (horizon, state_dim) or (horizon, state_dim + action_dim)
        goal: Optional goal position
        ax: Optional matplotlib axes
        title: Plot title
        save_path: Optional path to save figure

    Returns:
        Matplotlib axes
    """
    if isinstance(trajectory, torch.Tensor):
        trajectory = trajectory.detach().cpu().numpy()

    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 6))

    # Extract positions (first 2 dims are assumed to be x, y)
    positions = trajectory[:, :2]

    # Plot trajectory
    ax.plot(positions[:, 0], positions[:, 1], "b-", alpha=0.7, linewidth=2)
    ax.scatter(
        positions[0, 0], positions[0, 1], c="green", s=100, marker="o", label="Start"
    )
    ax.scatter(
        positions[-1, 0], positions[-1, 1], c="red", s=100, marker="x", label="End"
    )

    if goal is not None:
        ax.scatter(goal[0], goal[1], c="gold", s=200, marker="*", label="Goal")

    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-1.2, 1.2)
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    return ax


def compare_distributions(
    real_samples: Union[torch.Tensor, np.ndarray],
    generated_samples: Union[torch.Tensor, np.ndarray],
    title: str = "Real vs Generated",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Compare real and generated sample distributions.

    Args:
        real_samples: Real samples of shape (n_samples, 2)
        generated_samples: Generated samples of shape (n_samples, 2)
        title: Plot title
        save_path: Optional path to save figure

    Returns:
        Matplotlib figure
    """
    if isinstance(real_samples, torch.Tensor):
        real_samples = real_samples.detach().cpu().numpy()
    if isinstance(generated_samples, torch.Tensor):
        generated_samples = generated_samples.detach().cpu().numpy()

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Real samples
    axes[0].scatter(real_samples[:, 0], real_samples[:, 1], alpha=0.5, s=10, c="blue")
    axes[0].set_title("Real Samples")
    axes[0].set_xlim(-1.5, 1.5)
    axes[0].set_ylim(-1.5, 1.5)
    axes[0].set_aspect("equal")
    axes[0].grid(True, alpha=0.3)

    # Generated samples
    axes[1].scatter(
        generated_samples[:, 0], generated_samples[:, 1], alpha=0.5, s=10, c="red"
    )
    axes[1].set_title("Generated Samples")
    axes[1].set_xlim(-1.5, 1.5)
    axes[1].set_ylim(-1.5, 1.5)
    axes[1].set_aspect("equal")
    axes[1].grid(True, alpha=0.3)

    # Overlay
    axes[2].scatter(
        real_samples[:, 0], real_samples[:, 1], alpha=0.3, s=10, c="blue", label="Real"
    )
    axes[2].scatter(
        generated_samples[:, 0],
        generated_samples[:, 1],
        alpha=0.3,
        s=10,
        c="red",
        label="Generated",
    )
    axes[2].set_title("Overlay")
    axes[2].set_xlim(-1.5, 1.5)
    axes[2].set_ylim(-1.5, 1.5)
    axes[2].set_aspect("equal")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    fig.suptitle(title)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig
