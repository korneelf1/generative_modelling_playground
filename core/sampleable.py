"""
Sampleable distributions - base abstraction for data and noise distributions.
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset
from abc import ABC, abstractmethod
from typing import Tuple, Optional, List


class Sampleable(ABC):
    """
    Base class for distributions that can be sampled from.

    Returns both samples and optional labels (for conditional generation).
    """

    @abstractmethod
    def sample(self, num_samples: int) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Sample from the distribution.

        Args:
            num_samples: Number of samples to draw

        Returns:
            samples: Shape (num_samples, ...)
            labels: Shape (num_samples,) or None if unlabeled
        """
        pass

    @property
    def device(self) -> torch.device:
        """Return the device samples will be on."""
        return torch.device("cpu")


class IsotropicGaussian(nn.Module, Sampleable):
    """
    Standard isotropic Gaussian distribution N(0, std^2 * I).
    """

    def __init__(self, shape: List[int], std: float = 1.0):
        """
        Args:
            shape: Shape of each sample (excluding batch dim)
            std: Standard deviation
        """
        super().__init__()
        self.shape = shape
        self.std = std
        # Dummy buffer to track device
        self.register_buffer("_dummy", torch.zeros(1))

    def sample(self, num_samples: int) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Sample from N(0, std^2 * I)."""
        samples = self.std * torch.randn(num_samples, *self.shape, device=self._dummy.device)
        return samples, None

    @property
    def device(self) -> torch.device:
        return self._dummy.device


class DatasetSampler(nn.Module, Sampleable):
    """
    Wraps a PyTorch Dataset as a Sampleable.

    Handles both labeled datasets (returns x, y) and unlabeled (returns x only).
    """

    def __init__(self, dataset: Dataset, has_labels: bool = True):
        """
        Args:
            dataset: PyTorch dataset to wrap
            has_labels: Whether dataset returns (x, y) tuples
        """
        super().__init__()
        self.dataset = dataset
        self.has_labels = has_labels
        self.register_buffer("_dummy", torch.zeros(1))

    def sample(self, num_samples: int) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Sample random items from the dataset."""
        if num_samples > len(self.dataset):
            raise ValueError(f"num_samples ({num_samples}) > dataset size ({len(self.dataset)})")

        indices = torch.randperm(len(self.dataset))[:num_samples]

        if self.has_labels:
            samples, labels = zip(*[self.dataset[i] for i in indices])
            samples = torch.stack(samples).to(self._dummy.device)
            labels = torch.tensor(labels, dtype=torch.long, device=self._dummy.device)
        else:
            samples = torch.stack([self.dataset[i] for i in indices]).to(self._dummy.device)
            labels = None

        return samples, labels

    @property
    def device(self) -> torch.device:
        return self._dummy.device

    def __len__(self) -> int:
        return len(self.dataset)
