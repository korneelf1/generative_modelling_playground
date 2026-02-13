import torch
from torch.utils.data import Dataset
import numpy as np
from typing import Tuple, Optional
from dataclasses import dataclass


@dataclass
class PointMassEnv:
    """Simple 2D point mass environment for trajectory generation."""

    dt: float = 0.1
    max_speed: float = 1.0
    goal: np.ndarray = None

    def __post_init__(self):
        if self.goal is None:
            self.goal = np.array([0.8, 0.8])

    def reset(self) -> np.ndarray:
        """Reset to random starting position."""
        return np.random.uniform(-1, 1, size=2)

    def step(self, state: np.ndarray, action: np.ndarray) -> np.ndarray:
        """Take a step: action is velocity, clipped to max_speed."""
        action = np.clip(action, -self.max_speed, self.max_speed)
        next_state = state + action * self.dt
        next_state = np.clip(next_state, -1, 1)
        return next_state

    def reward(self, state: np.ndarray) -> float:
        """Negative distance to goal."""
        return -np.linalg.norm(state - self.goal)


class TrajectoryDataset(Dataset):
    """Dataset of expert trajectories for diffusion-based planning/policy learning.

    Generates trajectories from a simple point-mass reaching task.
    Useful for experimenting with:
    - Diffuser-style trajectory diffusion
    - Decision Diffusion
    - Behavior cloning with diffusion
    """

    def __init__(
        self,
        n_trajectories: int = 1000,
        horizon: int = 20,
        state_dim: int = 2,
        action_dim: int = 2,
        mode: str = "state_action",  # "state_action", "state_only", "action_only"
        noise: float = 0.02,
        include_returns: bool = False,
        goal: Optional[np.ndarray] = None,
    ):
        """
        Args:
            n_trajectories: Number of trajectories to generate
            horizon: Length of each trajectory
            state_dim: State dimensionality
            action_dim: Action dimensionality
            mode: What to include in trajectory representation
            noise: Action noise for diverse trajectories
            include_returns: If True, prepend return-to-go to each timestep
            goal: Goal position (defaults to [0.8, 0.8])
        """
        self.n_trajectories = n_trajectories
        self.horizon = horizon
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.mode = mode
        self.noise = noise
        self.include_returns = include_returns

        self.env = PointMassEnv(goal=goal)
        self.data, self.returns = self._generate_trajectories()

    def _expert_policy(self, state: np.ndarray) -> np.ndarray:
        """Simple expert: move towards goal with noise."""
        direction = self.env.goal - state
        direction = direction / (np.linalg.norm(direction) + 1e-8)
        action = direction * self.env.max_speed
        action += np.random.randn(self.action_dim) * self.noise
        return action

    def _generate_trajectories(self) -> Tuple[torch.Tensor, torch.Tensor]:
        trajectories = []
        returns = []

        for _ in range(self.n_trajectories):
            state = self.env.reset()
            traj = []
            rewards = []

            for t in range(self.horizon):
                action = self._expert_policy(state)
                next_state = self.env.step(state, action)
                reward = self.env.reward(next_state)

                if self.mode == "state_action":
                    traj.append(np.concatenate([state, action]))
                elif self.mode == "state_only":
                    traj.append(state)
                elif self.mode == "action_only":
                    traj.append(action)

                rewards.append(reward)
                state = next_state

            trajectories.append(np.stack(traj))

            # Compute returns-to-go
            rtg = np.cumsum(rewards[::-1])[::-1]
            returns.append(rtg)

        trajectories = torch.tensor(np.stack(trajectories), dtype=torch.float32)
        returns = torch.tensor(np.stack(returns), dtype=torch.float32)

        return trajectories, returns

    def __len__(self) -> int:
        return self.n_trajectories

    def __getitem__(self, idx: int) -> torch.Tensor:
        traj = self.data[idx]
        if self.include_returns:
            rtg = self.returns[idx].unsqueeze(-1)
            traj = torch.cat([rtg, traj], dim=-1)
        return traj

    @property
    def dim(self) -> int:
        """Dimension per timestep."""
        base_dim = {
            "state_action": self.state_dim + self.action_dim,
            "state_only": self.state_dim,
            "action_only": self.action_dim,
        }[self.mode]
        return base_dim + (1 if self.include_returns else 0)

    @property
    def shape(self) -> Tuple[int, int]:
        return (self.horizon, self.dim)


class BanditDataset(Dataset):
    """Contextual bandit dataset for simpler RL diffusion experiments.

    Models p(action | context) for optimal actions.
    """

    def __init__(
        self,
        n_samples: int = 10000,
        context_dim: int = 4,
        action_dim: int = 2,
        n_contexts: int = 5,
    ):
        """
        Args:
            n_samples: Number of samples
            context_dim: Context vector dimension
            action_dim: Action dimension
            n_contexts: Number of distinct context clusters
        """
        self.n_samples = n_samples
        self.context_dim = context_dim
        self.action_dim = action_dim
        self.n_contexts = n_contexts

        self.contexts, self.actions = self._generate_data()

    def _generate_data(self) -> Tuple[torch.Tensor, torch.Tensor]:
        # Create context clusters
        context_centers = np.random.randn(self.n_contexts, self.context_dim)

        # Each context has an associated optimal action direction
        action_directions = np.random.randn(self.n_contexts, self.action_dim)
        action_directions /= np.linalg.norm(action_directions, axis=1, keepdims=True)

        contexts = []
        actions = []

        for _ in range(self.n_samples):
            # Sample a context cluster
            cluster = np.random.randint(self.n_contexts)
            context = context_centers[cluster] + np.random.randn(self.context_dim) * 0.1

            # Sample optimal action for this context
            action = action_directions[cluster] + np.random.randn(self.action_dim) * 0.05

            contexts.append(context)
            actions.append(action)

        return (
            torch.tensor(np.stack(contexts), dtype=torch.float32),
            torch.tensor(np.stack(actions), dtype=torch.float32),
        )

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.contexts[idx], self.actions[idx]

    @property
    def dim(self) -> int:
        return self.action_dim

    @property
    def shape(self) -> Tuple[int]:
        return (self.action_dim,)
