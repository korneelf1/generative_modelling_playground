import torch
from torch.utils.data import Dataset
import numpy as np
from typing import Optional


class GaussianMixtureDataset(Dataset):
    """Multi-modal Gaussian mixture dataset for diffusion model training."""

    def __init__(
        self,
        n_samples: int = 10000,
        n_modes: int = 8,
        dim: int = 2,
        std: float = 0.1,
        radius: float = 0.8,
        centers: Optional[np.ndarray] = None,
    ):
        """
        Args:
            n_samples: Number of samples to generate
            n_modes: Number of Gaussian modes (arranged in circle if centers not provided)
            dim: Dimensionality (only first 2 dims used for circular arrangement)
            std: Standard deviation of each Gaussian
            radius: Radius of circle on which modes are placed
            centers: Optional custom centers array of shape (n_modes, dim)
        """
        self.n_samples = n_samples
        self.n_modes = n_modes
        self._dim = dim
        self.std = std
        self.radius = radius

        if centers is not None:
            self.centers = centers
        else:
            self.centers = self._create_circular_centers()

        self.data = self._generate_data()

    def _create_circular_centers(self) -> np.ndarray:
        """Arrange modes in a circle (uses first 2 dimensions)."""
        angles = np.linspace(0, 2 * np.pi, self.n_modes, endpoint=False)
        centers = np.zeros((self.n_modes, self._dim))
        centers[:, 0] = self.radius * np.cos(angles)
        centers[:, 1] = self.radius * np.sin(angles)
        return centers

    def _generate_data(self) -> torch.Tensor:
        # Assign each sample to a random mode
        mode_assignments = np.random.randint(0, self.n_modes, size=self.n_samples)

        # Sample from Gaussians centered at the assigned modes
        samples = np.random.randn(self.n_samples, self._dim) * self.std
        samples += self.centers[mode_assignments]

        return torch.tensor(samples, dtype=torch.float32)

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.data[idx]

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def shape(self) -> tuple:
        return (self._dim,)


class TwoMoonsDataset(Dataset):
    """Classic two moons dataset."""

    def __init__(self, n_samples: int = 10000, noise: float = 0.05):
        self.n_samples = n_samples
        self.noise = noise
        self.data = self._generate_data()

    def _generate_data(self) -> torch.Tensor:
        n_samples_out = self.n_samples // 2
        n_samples_in = self.n_samples - n_samples_out

        # Outer moon
        outer_circ_x = np.cos(np.linspace(0, np.pi, n_samples_out))
        outer_circ_y = np.sin(np.linspace(0, np.pi, n_samples_out))

        # Inner moon
        inner_circ_x = 1 - np.cos(np.linspace(0, np.pi, n_samples_in))
        inner_circ_y = 1 - np.sin(np.linspace(0, np.pi, n_samples_in)) - 0.5

        X = np.vstack(
            [
                np.append(outer_circ_x, inner_circ_x),
                np.append(outer_circ_y, inner_circ_y),
            ]
        ).T

        X += np.random.randn(*X.shape) * self.noise

        # Center and scale
        X = (X - X.mean(axis=0)) / X.std()

        return torch.tensor(X, dtype=torch.float32)

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.data[idx]

    @property
    def dim(self) -> int:
        return 2

    @property
    def shape(self) -> tuple:
        return (2,)
