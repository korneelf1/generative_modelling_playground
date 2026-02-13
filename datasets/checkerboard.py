import torch
from torch.utils.data import Dataset
import numpy as np


class CheckerboardDataset(Dataset):
    """2D checkerboard pattern dataset for diffusion model training."""

    def __init__(self, n_samples: int = 10000, grid_size: int = 4, noise: float = 0.05):
        """
        Args:
            n_samples: Number of samples to generate
            grid_size: Number of squares per side (must be even for pattern)
            noise: Gaussian noise std added to samples
        """
        self.n_samples = n_samples
        self.grid_size = grid_size
        self.noise = noise
        self.data = self._generate_data()

    def _generate_data(self) -> torch.Tensor:
        samples = []
        cell_size = 2.0 / self.grid_size  # Range is [-1, 1]

        while len(samples) < self.n_samples:
            # Sample uniformly in [-1, 1]^2
            x = np.random.uniform(-1, 1, size=(self.n_samples * 2, 2))

            # Determine which cell each point is in
            cell_x = ((x[:, 0] + 1) / cell_size).astype(int)
            cell_y = ((x[:, 1] + 1) / cell_size).astype(int)

            # Keep points in "black" squares (where sum of indices is even)
            mask = (cell_x + cell_y) % 2 == 0
            valid_samples = x[mask]
            samples.extend(valid_samples.tolist())

        samples = np.array(samples[: self.n_samples])
        samples += np.random.randn(*samples.shape) * self.noise

        return torch.tensor(samples, dtype=torch.float32)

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
