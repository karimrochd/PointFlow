"""
Custom layers for Continuous Normalizing Flows.

This module contains the building blocks for the CNF architecture:
- ConcatSquash: Gated linear layer conditioned on context
- MovingBatchNorm1d: Invertible batch normalization for flows
"""

import torch
import torch.nn as nn


class ConcatSquash(nn.Module):
    """
    ConcatSquash layer for continuous normalizing flows.
    
    Implements a gated linear transformation conditioned on a context vector.
    The output is computed as: linear_x(x) * sigmoid(linear_ctx(ctx)) + bias_ctx(ctx)
    
    Args:
        input_dim: Dimension of the input features
        hidden_dim: Dimension of the output features
        context_dim: Dimension of the context vector (typically time + latent dim)
    """

    def __init__(self, input_dim: int, hidden_dim: int, context_dim: int):
        super().__init__()
        self.linear_x = nn.Conv1d(input_dim, hidden_dim, 1)
        self.linear_sig_ctx = nn.Conv1d(context_dim, hidden_dim, 1)
        self.linear_bias_ctx = nn.Conv1d(context_dim, hidden_dim, 1)

    def forward(self, x: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, input_dim, num_points)
            ctx: Context tensor of shape (batch_size, context_dim, 1)
            
        Returns:
            Output tensor of shape (batch_size, hidden_dim, num_points)
        """
        gate = torch.sigmoid(self.linear_sig_ctx(ctx))
        bias = self.linear_bias_ctx(ctx)
        return self.linear_x(x) * gate + bias


class MovingBatchNorm1d(nn.Module):
    """
    Moving Batch Normalization for invertible normalizing flows.
    
    Unlike standard BatchNorm, this uses running statistics for both
    training and inference to maintain invertibility. The normalization
    can be reversed exactly using the inverse() method.
    
    Args:
        num_features: Number of features (channels)
        eps: Small constant for numerical stability
        momentum: Momentum for running statistics updates
    """

    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.1):
        super().__init__()
        self.register_buffer('running_mean', torch.zeros(num_features))
        self.register_buffer('running_var', torch.ones(num_features))
        self.gamma = nn.Parameter(torch.ones(num_features))
        self.beta = nn.Parameter(torch.zeros(num_features))
        self.eps = eps
        self.momentum = momentum

    def forward(
        self, 
        x: torch.Tensor, 
        logpx: torch.Tensor = None, 
        reverse: bool = False
    ) -> tuple:
        """
        Forward or inverse transformation.
        
        Args:
            x: Input tensor of shape (batch_size, num_features, num_points)
            logpx: Log probability tensor (optional, for computing log-determinant)
            reverse: If True, compute the inverse transformation
            
        Returns:
            Tuple of (transformed_x, updated_logpx) if logpx provided and not reverse,
            otherwise just transformed_x
        """
        if not reverse:
            # Forward transformation
            if self.training:
                with torch.no_grad():
                    batch_mean = x.mean(dim=(0, 2))
                    batch_var = x.var(dim=(0, 2))
                    self.running_mean.mul_(1 - self.momentum).add_(batch_mean * self.momentum)
                    self.running_var.mul_(1 - self.momentum).add_(batch_var * self.momentum)

            mean = self.running_mean.view(1, -1, 1)
            std = torch.sqrt(self.running_var + self.eps).view(1, -1, 1)
            gamma = self.gamma.view(1, -1, 1)
            beta = self.beta.view(1, -1, 1)
            x = (x - mean) / std * gamma + beta

            if logpx is not None:
                logdet = torch.sum(torch.log(torch.abs(self.gamma)) - torch.log(std.view(-1)))
                logpx = logpx - logdet
            return x, logpx
        else:
            # Inverse transformation
            mean = self.running_mean.view(1, -1, 1)
            std = torch.sqrt(self.running_var + self.eps).view(1, -1, 1)
            gamma = self.gamma.view(1, -1, 1)
            beta = self.beta.view(1, -1, 1)
            return (x - beta) / gamma * std + mean
