"""
Continuous Normalizing Flow (CNF) components.

This module implements:
- CNFPrior: Models the shape prior distribution P(z)
- CNFDecoder: Models the point distribution given shape P(x|z)
- ODEfunc: Wraps dynamics with Hutchinson trace estimator
"""

import torch
import torch.nn as nn

from .layers import ConcatSquash


class CNFPrior(nn.Module):
    """
    CNF for the shape prior distribution P_psi(z).
    
    Transforms samples from a standard Gaussian to the learned shape
    distribution using continuous-time dynamics.
    
    Architecture:
        - 3 ConcatSquash layers with tanh activations
        - Context is just time t
    
    Args:
        dz: Dimension of the latent space (default: 128)
        hidden_dim: Hidden dimension for ConcatSquash layers (default: 256)
    """

    def __init__(self, dz: int = 128, hidden_dim: int = 256):
        super().__init__()
        self.cs1 = ConcatSquash(dz, hidden_dim, 1)
        self.cs2 = ConcatSquash(hidden_dim, hidden_dim, 1)
        self.cs3 = ConcatSquash(hidden_dim, dz, 1)
        self.tanh = nn.Tanh()

    def forward(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """
        Compute the dynamics dz/dt.
        
        Args:
            t: Current time (scalar tensor)
            z: Current state of shape (batch_size, dz, 1)
            
        Returns:
            Velocity dz/dt of shape (batch_size, dz, 1)
        """
        ctx = t.view(1, 1, 1).expand(z.size(0), 1, 1)
        out = self.tanh(self.cs1(z, ctx))
        out = self.tanh(self.cs2(out, ctx))
        return self.cs3(out, ctx)


class CNFDecoder(nn.Module):
    """
    CNF decoder for point generation P_theta(x|z).
    
    Transforms samples from a standard 3D Gaussian to points on the
    shape surface, conditioned on the shape latent z.
    
    Architecture:
        - 4 ConcatSquash layers with tanh activations
        - Context is concatenation of time t and latent z
    
    Args:
        dz: Dimension of the latent space (default: 128)
        hidden_dim: Hidden dimension for ConcatSquash layers (default: 512)
    """

    def __init__(self, dz: int = 128, hidden_dim: int = 512):
        super().__init__()
        context_dim = 1 + dz  # time + latent
        self.cs1 = ConcatSquash(3, hidden_dim, context_dim)
        self.cs2 = ConcatSquash(hidden_dim, hidden_dim, context_dim)
        self.cs3 = ConcatSquash(hidden_dim, hidden_dim, context_dim)
        self.cs4 = ConcatSquash(hidden_dim, 3, context_dim)
        self.tanh = nn.Tanh()

    def forward(
        self, 
        t: torch.Tensor, 
        x: torch.Tensor, 
        z: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute the dynamics dx/dt conditioned on shape latent z.
        
        Args:
            t: Current time (scalar tensor)
            x: Current point positions of shape (batch_size, 3, num_points)
            z: Shape latent of shape (batch_size, dz, 1)
            
        Returns:
            Velocity dx/dt of shape (batch_size, 3, num_points)
        """
        batch_size = x.size(0)
        t_ctx = t.view(1, 1, 1).expand(batch_size, 1, 1)
        ctx = torch.cat([t_ctx, z], dim=1)
        out = self.tanh(self.cs1(x, ctx))
        out = self.tanh(self.cs2(out, ctx))
        out = self.tanh(self.cs3(out, ctx))
        return self.cs4(out, ctx)


class ODEfunc(nn.Module):
    """
    ODE dynamics wrapper with Hutchinson trace estimator.
    
    Wraps the CNF dynamics to compute both the state evolution and
    the log-probability change using the Hutchinson trace estimator
    for efficient Jacobian trace computation.
    
    Args:
        model: The CNF model (CNFPrior or CNFDecoder)
        z: Optional shape latent for conditional generation
    """

    def __init__(self, model: nn.Module, z: torch.Tensor = None):
        super().__init__()
        self.model = model
        self.z = z
        self.noise = None

    def forward(self, t: torch.Tensor, states: tuple) -> tuple:
        """
        Compute dynamics and log-probability change.
        
        Args:
            t: Current time
            states: Tuple of (x, log_p) where x is the state and log_p is
                    the accumulated log-probability change
                    
        Returns:
            Tuple of (dx/dt, -tr(df/dx)) for the ODE solver
        """
        x = states[0]

        with torch.set_grad_enabled(True):
            x.requires_grad_(True)
            
            # Compute dynamics
            if self.z is not None:
                dx_dt = self.model(t, x, self.z)
            else:
                dx_dt = self.model(t, x)

            # Hutchinson trace estimator
            if self.noise is None:
                self.noise = torch.randn_like(dx_dt)

            vjp = torch.autograd.grad(dx_dt, x, self.noise, create_graph=True)[0]
            tr_jac = (vjp * self.noise).sum(dim=1, keepdim=True)

        return dx_dt, -tr_jac
