"""Mutual Information Neural Estimation (MINE) for Bayesian fusion.

Implements:
- MINE network for estimating mutual information
- Proper training loop with exponential moving average
- Attention-based fusion mechanism
- Uncertainty quantification
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger


@dataclass
class MINEConfig:
    hidden_dim: int = 128
    num_layers: int = 3
    ema_decay: float = 0.99
    learning_rate: float = 1e-3
    activation: str = "relu"


class MINENetwork(nn.Module):
    """MINE network T(x, z) for estimating mutual information."""
    
    def __init__(self, x_dim: int, z_dim: int, config: MINEConfig):
        super().__init__()
        self.config = config
        
        # Build network
        layers = []
        input_dim = x_dim + z_dim
        dims = [input_dim] + [config.hidden_dim] * config.num_layers + [1]
        
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:  # No activation on output
                if config.activation == "relu":
                    layers.append(nn.ReLU())
                elif config.activation == "gelu":
                    layers.append(nn.GELU())
                elif config.activation == "tanh":
                    layers.append(nn.Tanh())
        
        self.net = nn.Sequential(*layers)
        self.ema = None  # Exponential moving average for denominator
    
    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Compute T(x, z)."""
        xz = torch.cat([x, z], dim=-1)
        return self.net(xz).squeeze(-1)
    
    def compute_loss(self, x: torch.Tensor, z: torch.Tensor) -> Tuple[torch.Tensor, float]:
        """Compute MINE loss with exponential moving average.
        
        Returns:
            loss: Negative MI estimate (to minimize)
            mi_estimate: Mutual information estimate
        """
        batch_size = x.shape[0]
        
        # Joint distribution T(x, z)
        t_joint = self.forward(x, z)
        
        # Marginal distribution: shuffle z
        z_marginal = z[torch.randperm(batch_size)]
        t_marginal = self.forward(x, z_marginal)
        
        # MINE lower bound: E[T(x,z)] - log(E[exp(T(x,z'))])
        # Use exponential moving average for stability
        exp_t_marginal = torch.exp(t_marginal)
        
        if self.ema is None:
            self.ema = exp_t_marginal.mean().item()
        else:
            self.ema = self.config.ema_decay * self.ema + \
                      (1 - self.config.ema_decay) * exp_t_marginal.mean().item()
        
        mi_estimate = t_joint.mean() - torch.log(torch.tensor(self.ema + 1e-8))
        loss = -mi_estimate  # Maximize MI = minimize negative MI
        
        return loss, mi_estimate.item()


class AttentionFusion(nn.Module):
    """Attention-based fusion of multimodal features with uncertainty."""
    
    def __init__(self, eeg_dim: int, behavior_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.eeg_dim = eeg_dim
        self.behavior_dim = behavior_dim
        
        # Project modalities to common space
        self.eeg_proj = nn.Linear(eeg_dim, hidden_dim)
        self.behavior_proj = nn.Linear(behavior_dim, hidden_dim)
        
        # Attention mechanism
        self.query = nn.Linear(hidden_dim, hidden_dim)
        self.key = nn.Linear(hidden_dim, hidden_dim)
        self.value = nn.Linear(hidden_dim, hidden_dim)
        
        # Uncertainty estimation
        self.uncertainty_net = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2)  # mean and log_var
        )
        
        self.scale = hidden_dim ** -0.5
    
    def forward(
        self,
        eeg_features: torch.Tensor,
        behavior_features: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fuse multimodal features with attention.
        
        Returns:
            fused: Fused features (batch, hidden_dim)
            attention_weights: Attention weights (batch, 2)
            uncertainty: Uncertainty estimates (batch, 2) - mean and log_var
        """
        # Project to common space
        eeg_h = self.eeg_proj(eeg_features)  # (batch, hidden)
        behavior_h = self.behavior_proj(behavior_features)  # (batch, hidden)
        
        # Stack modalities
        modalities = torch.stack([eeg_h, behavior_h], dim=1)  # (batch, 2, hidden)
        
        # Compute attention
        q = self.query(modalities.mean(dim=1, keepdim=True))  # (batch, 1, hidden)
        k = self.key(modalities)  # (batch, 2, hidden)
        v = self.value(modalities)  # (batch, 2, hidden)
        
        # Scaled dot-product attention
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (batch, 1, 2)
        attention_weights = F.softmax(scores, dim=-1)  # (batch, 1, 2)
        
        # Weighted sum
        fused = torch.matmul(attention_weights, v).squeeze(1)  # (batch, hidden)
        
        # Estimate uncertainty
        concat = torch.cat([eeg_h, behavior_h], dim=-1)
        uncertainty = self.uncertainty_net(concat)  # (batch, 2)
        
        return fused, attention_weights.squeeze(1), uncertainty


class BayesianFusion(nn.Module):
    """Bayesian fusion module combining MINE and attention-based fusion."""
    
    def __init__(
        self,
        eeg_dim: int,
        behavior_dim: int,
        hidden_dim: int = 128,
        mine_config: MINEConfig | None = None
    ):
        super().__init__()
        self.eeg_dim = eeg_dim
        self.behavior_dim = behavior_dim
        self.hidden_dim = hidden_dim
        
        # MINE for MI estimation
        if mine_config is None:
            mine_config = MINEConfig()
        self.mine = MINENetwork(eeg_dim, behavior_dim, mine_config)
        
        # Attention fusion
        self.fusion = AttentionFusion(eeg_dim, behavior_dim, hidden_dim)
        
        logger.info(f"Initialized BayesianFusion with eeg_dim={eeg_dim}, "
                   f"behavior_dim={behavior_dim}, hidden_dim={hidden_dim}")
    
    def forward(
        self,
        eeg_features: torch.Tensor,
        behavior_features: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Forward pass through Bayesian fusion.
        
        Returns:
            Dictionary containing:
            - fused: Fused features
            - attention_weights: Attention weights
            - uncertainty: Uncertainty estimates
            - mi_estimate: Mutual information estimate
        """
        # Compute attention-based fusion
        fused, attention_weights, uncertainty = self.fusion(eeg_features, behavior_features)
        
        # Compute MI (for monitoring, not used in forward pass)
        with torch.no_grad():
            t_joint = self.mine(eeg_features, behavior_features)
            mi_estimate = t_joint.mean()
        
        return {
            "fused": fused,
            "attention_weights": attention_weights,
            "uncertainty": uncertainty,
            "mi_estimate": mi_estimate
        }
    
    def train_mine(
        self,
        eeg_features: torch.Tensor,
        behavior_features: torch.Tensor,
        optimizer: torch.optim.Optimizer
    ) -> float:
        """Train MINE network for one step.
        
        Returns:
            mi_estimate: Current MI estimate
        """
        optimizer.zero_grad()
        loss, mi_estimate = self.mine.compute_loss(eeg_features, behavior_features)
        loss.backward()
        optimizer.step()
        return mi_estimate


__all__ = ["BayesianFusion", "MINENetwork", "AttentionFusion", "MINEConfig"]
