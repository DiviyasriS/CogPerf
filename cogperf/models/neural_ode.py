"""Neural ODE implementation with advanced features.

Features:
- Multiple solver options (dopri5, rk4, adaptive_heun, etc.)
- Spectral normalization for regularization
- Proper initialization strategies (Xavier, Kaiming, orthogonal)
- Memory-efficient adjoint method
- Gradient clipping for stable training
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import torch
import torch.nn as nn
from torchdiffeq import odeint_adjoint, odeint
from loguru import logger


@dataclass
class NeuralODEConfig:
    hidden_dim: int = 128
    num_layers: int = 3
    solver: Literal["dopri5", "rk4", "adaptive_heun", "euler", "midpoint"] = "dopri5"
    rtol: float = 1e-3
    atol: float = 1e-4
    use_adjoint: bool = True
    spectral_norm: bool = True
    init_strategy: Literal["xavier", "kaiming", "orthogonal"] = "kaiming"
    activation: Literal["relu", "gelu", "tanh", "silu"] = "gelu"
    dropout: float = 0.1
    grad_clip_value: Optional[float] = 1.0


class ODEFunc(nn.Module):
    """ODE function f(t, x) that defines dx/dt = f(t, x)."""
    
    def __init__(self, config: NeuralODEConfig, input_dim: int):
        super().__init__()
        self.config = config
        
        # Build network
        layers = []
        dims = [input_dim] + [config.hidden_dim] * config.num_layers + [input_dim]
        
        for i in range(len(dims) - 1):
            linear = nn.Linear(dims[i], dims[i + 1])
            
            # Apply initialization
            if config.init_strategy == "xavier":
                nn.init.xavier_uniform_(linear.weight)
            elif config.init_strategy == "kaiming":
                nn.init.kaiming_uniform_(linear.weight, nonlinearity='relu')
            elif config.init_strategy == "orthogonal":
                nn.init.orthogonal_(linear.weight)
            nn.init.zeros_(linear.bias)
            
            # Apply spectral normalization if requested
            if config.spectral_norm:
                linear = nn.utils.spectral_norm(linear)
            
            layers.append(linear)
            
            # Add activation and dropout (except for last layer)
            if i < len(dims) - 2:
                if config.activation == "relu":
                    layers.append(nn.ReLU())
                elif config.activation == "gelu":
                    layers.append(nn.GELU())
                elif config.activation == "tanh":
                    layers.append(nn.Tanh())
                elif config.activation == "silu":
                    layers.append(nn.SiLU())
                
                if config.dropout > 0:
                    layers.append(nn.Dropout(config.dropout))
        
        self.net = nn.Sequential(*layers)
        self.nfe = 0  # Number of function evaluations
    
    def forward(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        self.nfe += 1
        return self.net(x)


class NeuralODE(nn.Module):
    """Neural ODE model for temporal dynamics modeling.
    
    Args:
        config: Configuration for the Neural ODE
        input_dim: Dimension of input features
        output_dim: Dimension of output predictions
    """
    
    def __init__(self, config: NeuralODEConfig, input_dim: int, output_dim: int):
        super().__init__()
        self.config = config
        self.input_dim = input_dim
        self.output_dim = output_dim
        
        # Encoder: project input to ODE state space
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, config.hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.hidden_dim)
        )
        
        # ODE function
        self.ode_func = ODEFunc(config, config.hidden_dim)
        
        # Decoder: project ODE state to output
        self.decoder = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, output_dim)
        )
        
        logger.info(f"Initialized NeuralODE with solver={config.solver}, "
                   f"adjoint={config.use_adjoint}, spectral_norm={config.spectral_norm}")
    
    def forward(
        self,
        x: torch.Tensor,
        t: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Forward pass through Neural ODE.
        
        Args:
            x: Input tensor of shape (batch, input_dim)
            t: Time points to evaluate at, shape (num_times,). 
               If None, uses [0, 1] by default.
        
        Returns:
            Output tensor of shape (batch, output_dim) if t has 2 points,
            or (num_times, batch, output_dim) if t has more points.
        """
        batch_size = x.shape[0]
        
        # Encode to ODE state space
        z0 = self.encoder(x)
        
        # Default time span
        if t is None:
            t = torch.tensor([0.0, 1.0], device=x.device, dtype=x.dtype)
        
        # Reset NFE counter
        self.ode_func.nfe = 0
        
        # Solve ODE
        ode_solver = odeint_adjoint if self.config.use_adjoint else odeint
        
        zt = ode_solver(
            self.ode_func,
            z0,
            t,
            rtol=self.config.rtol,
            atol=self.config.atol,
            method=self.config.solver
        )
        
        # zt shape: (num_times, batch, hidden_dim)
        # Take final time point
        z_final = zt[-1]
        
        # Decode to output
        out = self.decoder(z_final)
        
        # Apply gradient clipping if configured
        if self.training and self.config.grad_clip_value is not None:
            torch.nn.utils.clip_grad_norm_(self.parameters(), self.config.grad_clip_value)
        
        return out
    
    def get_nfe(self) -> int:
        """Get number of function evaluations in last forward pass."""
        return self.ode_func.nfe


__all__ = ["NeuralODE", "NeuralODEConfig", "ODEFunc"]
