import torch
import torch.nn as nn
from typing import Optional
from .base import BaseTrainer, TrainerConfig


class DriftTrainer(BaseTrainer):
    """
    Implementation of the Drifting Models Paradigm.
    Where conventional diffusion or flow-based models pushforward the data distribution iteratively,
    this model pushes forward the distribution in one step naturally.
    The method is driven by positive and negative samples, similar to contrastive learning.
    We learn a model to push p_init to p_data (p).
    A drifting field V models the drifting from p_data to the models' output distribution (q).
    When the model is trained, this drifting field should be stationary, i.e. p_data (p) = p_model (q).

    The loss is defined as:
    L = E[||f(eps) - no_grad(V(x)+f(eps))||^2]
    Note that this essentially minimizes V, but V depends on the entire data distribution and is therefore hard to optimize.
    Instead, we optimize f to minimize the final drifting, which is easier to optimize.
    Note this drifting is anti-symmetric, i.e. V is 0 if p_data = p_model.
    and V_p->q = -V_q->p

    This implementation is based on the following paper:
    Reference:
    https://arxiv.org/pdf/2602.04770
    """
    def __init__(
        self,
        model: nn.Module,
        config: Optional[TrainerConfig] = None,
        device: Optional[torch.device] = None,
        temperature: float = 1.0,
        cond_eta: float = 0.1,
        null_label: int = 10,
    ):
        super().__init__(model, config, device)
        self.temperature = temperature
        self.cond_eta = cond_eta
        self.null_label = null_label
    def training_step(
        self,
        x: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Execute a single training step.

        Args:
            x: Clean data samples (positive samples from p_data)
            cond: Optional conditioning

        Returns:
            loss: The computed loss value
        """
        x = x.to(self.device)
        batch_size = x.shape[0]

        if labels is None:
            labels = torch.full((batch_size,), self.null_label, device=self.device)
        else:
            labels = labels.to(self.device)

        # Label dropout for classifier-free guidance training
        drop_mask = torch.rand(batch_size, device=self.device) < self.cond_eta
        labels = torch.where(drop_mask, torch.full_like(labels, self.null_label), labels)

        # Sample noise and generate model output
        noise = torch.randn_like(x)

        # Model takes noise and outputs generated samples (one-step generation)
        # Note: model signature is (noise) -> generated_sample for drift
        model_out = self.model(noise, labels)

        # Compute loss
        loss = self.compute_loss(x, model_out)

        return loss

    def compute_loss(
        self,
        x: torch.Tensor,
        model_out: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute the loss for the drifting model.
        L = E[||f(eps) - no_grad(V(x, f(eps)) + f(eps))||^2]

        This minimizes the drift V, pushing model outputs toward data distribution.

        Args:
            x: Positive samples (from p_data)
            model_out: Negative samples (from p_model = generator output)

        Returns:
            loss: MSE between model output and drifted target
        """
        y_pos = x  # positive samples (belong to p = p_data)
        y_neg = model_out  # negative samples (belong to q = p_model)

        # Compute drift field V
        V = self._compute_V(model_out, y_pos, y_neg, self.temperature)

        # Target: model_out drifted toward data (stop gradient on target)
        x_drifted = (model_out + V).detach()

        # Loss: push model output toward the drifted target
        loss = torch.mean((model_out - x_drifted) ** 2)
        return loss

    @torch.no_grad()
    def sample(
        self,
        shape: tuple,
        labels: Optional[torch.Tensor] = None,
        cfg_scale: float = 1.0,
        n_steps: Optional[int] = None,  # Not used - single step!
        return_trajectory: bool = False,
    ) -> torch.Tensor:
        """
        Generate samples in a single forward pass with classifier-free guidance.

        Unlike diffusion, drift models generate in ONE step.

        Args:
            shape: Shape of samples to generate (batch, ...)
            labels: Optional class labels for conditional generation
            cfg_scale: Classifier-free guidance scale (1.0 = no guidance)
            n_steps: Ignored - drift is single-step
            return_trajectory: If True, returns (samples, [noise, samples])

        Returns:
            Generated samples
        """
        self.model.eval()
        batch_size = shape[0]

        # Single step generation: noise -> sample
        noise = torch.randn(shape, device=self.device)

        if labels is None:
            labels = torch.full((batch_size,), self.null_label, device=self.device)
        else:
            labels = labels.to(self.device)

        # Classifier-free guidance
        if cfg_scale != 1.0:
            # Unconditional pass (with null labels)
            null_labels = torch.full((batch_size,), self.null_label, device=self.device)
            uncond_out = self.model(noise, null_labels)

            # Conditional pass
            cond_out = self.model(noise, labels)

            # CFG: output = uncond + cfg_scale * (cond - uncond)
            samples = uncond_out + cfg_scale * (cond_out - uncond_out)
        else:
            samples = self.model(noise, labels)

        self.model.train()

        if return_trajectory:
            return samples, [noise, samples]
        return samples

    def _compute_V(
        self,
        x: torch.Tensor,
        y_pos: torch.Tensor,
        y_neg: torch.Tensor,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        # Store original shape for reshaping output
        original_shape = x.shape

        # Flatten to [N, D] for distance computation
        x_flat = x.view(x.shape[0], -1)
        y_pos_flat = y_pos.view(y_pos.shape[0], -1)
        y_neg_flat = y_neg.view(y_neg.shape[0], -1)

        # computing pairwise distance
        dist_pos = torch.cdist(x_flat, y_pos_flat, p=2)
        dist_neg = torch.cdist(x_flat, y_neg_flat, p=2)

        # compute logits
        logits_pos = -dist_pos / temperature
        logits_neg = -dist_neg / temperature

        # concatenate for normalization
        logits = torch.cat([logits_pos, logits_neg], dim=1)

        # normalize along both dims
        A_row = torch.softmax(logits, dim=-1)
        A_col = torch.softmax(logits, dim=-2)
        A = torch.sqrt(A_row * A_col)

        # go back to [N, N_pos] and [N, N_neg]
        A_pos, A_neg = A.split(x.shape[0], dim=1)

        # compute the weights (avoid inplace operations)
        W_pos = A_pos * A_neg.sum(dim=1, keepdim=True)  # [N, N_pos]
        W_neg = A_neg * A_pos.sum(dim=1, keepdim=True)  # [N, N_neg]

        drift_pos = W_pos @ y_pos_flat  # [N_x, D]
        drift_neg = W_neg @ y_neg_flat  # [N_x, D]

        V = drift_pos - drift_neg  # [N_x, D]

        # Reshape back to original shape
        V = V.view(original_shape)

        return V