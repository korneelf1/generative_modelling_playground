import torch
from torch.utils.data import Dataset
from torchvision import datasets, transforms
from typing import Optional, Tuple
import os


class MNISTDataset(Dataset):
    """MNIST dataset wrapper for diffusion model training."""

    def __init__(
        self,
        root: str = "./data",
        train: bool = True,
        normalize: bool = True,
        flatten: bool = False,
        digit_filter: Optional[list] = None,
        return_labels: bool = False,
    ):
        """
        Args:
            root: Directory to store/load MNIST data
            train: If True, use training set, else test set
            normalize: If True, normalize to [-1, 1], else [0, 1]
            flatten: If True, return flattened vectors (784,), else images (1, 28, 28)
            digit_filter: Optional list of digits to include (e.g., [0, 1] for binary)
            return_labels: If True, return (image, label) tuples
        """
        self.normalize = normalize
        self.flatten = flatten
        self.digit_filter = digit_filter
        self.return_labels = return_labels

        transform = transforms.Compose([transforms.ToTensor()])

        self.mnist = datasets.MNIST(
            root=root, train=train, download=True, transform=transform
        )

        if digit_filter is not None:
            mask = torch.tensor(
                [label in digit_filter for label in self.mnist.targets]
            )
            self.indices = torch.where(mask)[0]
        else:
            self.indices = torch.arange(len(self.mnist))

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        real_idx = self.indices[idx].item()
        img, label = self.mnist[real_idx]

        if self.normalize:
            img = img * 2 - 1  # [0, 1] -> [-1, 1]

        if self.flatten:
            img = img.view(-1)

        if self.return_labels:
            return img, label
        return img

    @property
    def dim(self) -> int:
        return 784 if self.flatten else 28 * 28

    @property
    def shape(self) -> Tuple[int, ...]:
        return (784,) if self.flatten else (1, 28, 28)


class FashionMNISTDataset(Dataset):
    """Fashion-MNIST dataset wrapper for diffusion model training."""

    def __init__(
        self,
        root: str = "./data",
        train: bool = True,
        normalize: bool = True,
        flatten: bool = False,
        class_filter: Optional[list] = None,
    ):
        """
        Args:
            root: Directory to store/load data
            train: If True, use training set, else test set
            normalize: If True, normalize to [-1, 1], else [0, 1]
            flatten: If True, return flattened vectors (784,), else images (1, 28, 28)
            class_filter: Optional list of classes to include
        """
        self.normalize = normalize
        self.flatten = flatten
        self.class_filter = class_filter

        transform = transforms.Compose([transforms.ToTensor()])

        self.fmnist = datasets.FashionMNIST(
            root=root, train=train, download=True, transform=transform
        )

        if class_filter is not None:
            mask = torch.tensor(
                [label in class_filter for label in self.fmnist.targets]
            )
            self.indices = torch.where(mask)[0]
        else:
            self.indices = torch.arange(len(self.fmnist))

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> torch.Tensor:
        real_idx = self.indices[idx].item()
        img, _ = self.fmnist[real_idx]

        if self.normalize:
            img = img * 2 - 1

        if self.flatten:
            img = img.view(-1)

        return img

    @property
    def dim(self) -> int:
        return 784 if self.flatten else 28 * 28

    @property
    def shape(self) -> Tuple[int, ...]:
        return (784,) if self.flatten else (1, 28, 28)
