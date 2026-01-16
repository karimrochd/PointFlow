"""
PointFlow: 3D Point Cloud Generation with Continuous Normalizing Flows.

This module implements the full PointFlow model that combines:
- VAE encoder for shape embedding
- CNF prior for shape distribution
- CNF decoder for point generation
"""

import numpy as np
import torch
import torch.nn as nn
from torchdiffeq import odeint_adjoint as odeint

from .layers import MovingBatchNorm1d
from .encoder import PointEncoder
from .cnf import CNFPrior, CNFDecoder, ODEfunc


class PointFlow(nn.Module):
    """
    PointFlow: 3D Point Cloud Generation with Continuous Normalizing Flows.
    
    A hierarchical generative model that learns:
    1. A distribution over shape latents P(z) using a CNF prior
    2. A distribution over points given a shape P(x|z) using a CNF decoder
    
    The model is trained by maximizing the Evidence Lower Bound (ELBO):
        L = E[log P(x|z)] + E[log P(z)] + H[Q(z|x)]
    
    Args:
        encoder: PointNet-style encoder Q_phi(z|x)
        cnf_prior: CNF for prior P_psi(z)
        cnf_decoder: CNF for decoder P_theta(x|z)
        dz: Dimension of the latent space
    """

    def __init__(
        self, 
        encoder: PointEncoder, 
        cnf_prior: CNFPrior, 
        cnf_decoder: CNFDecoder, 
        dz: int = 128
    ):
        super().__init__()
        self.encoder = encoder
        self.cnf_prior = cnf_prior
        self.cnf_decoder = cnf_decoder
        self.dz = dz
        
        # Moving batch normalization for invertible transforms
        self.mbn_prior = MovingBatchNorm1d(dz)
        self.mbn_dec = MovingBatchNorm1d(3)
        
        # Integration time (learnable)
        self.t0 = 0.0
        self.t1 = nn.Parameter(torch.tensor([1.0]))

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """
        Reparameterization trick for sampling from the posterior.
        
        Args:
            mu: Mean of the posterior
            logvar: Log-variance of the posterior
            
        Returns:
            Sampled latent z = mu + std * epsilon, epsilon ~ N(0, I)
        """
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def standard_normal_logprob(self, z: torch.Tensor) -> torch.Tensor:
        """
        Compute log-probability under standard normal distribution.
        
        Args:
            z: Tensor of shape (batch_size, dim)
            
        Returns:
            Log-probability of shape (batch_size,)
        """
        dim = z.size(1)
        return -0.5 * dim * np.log(2 * np.pi) - 0.5 * (z ** 2).sum(dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute the negative ELBO loss for training.
        
        Args:
            x: Point cloud tensor of shape (batch_size, 3, num_points)
            
        Returns:
            Negative ELBO loss (scalar)
        """
        batch_size, _, num_points = x.size()
        device = x.device

        # ===== Encode =====
        mu, logvar = self.encoder(x)
        
        # Entropy term: H[Q(z|x)] for diagonal Gaussian
        entropy = 0.5 * self.dz * (1.0 + np.log(2 * np.pi)) + 0.5 * logvar.sum(dim=1)
        
        # Sample latent using reparameterization trick
        z = self.reparameterize(mu, logvar).unsqueeze(-1)

        # ===== Prior term: E[log P(z)] =====
        z_norm, logdet_prior = self.mbn_prior(
            z, torch.zeros(batch_size, 1, 1, device=device)
        )
        t_space = torch.tensor([self.t1.item(), self.t0], device=device)

        prior_func = ODEfunc(self.cnf_prior)
        w, delta_logp_prior = odeint(
            prior_func,
            (z_norm, torch.zeros(batch_size, 1, 1, device=device)),
            t_space,
            method='dopri5',
            atol=1e-5,
            rtol=1e-5
        )
        w, delta_logp_prior = w[-1], delta_logp_prior[-1]

        logpw = self.standard_normal_logprob(w.squeeze(-1))
        logpz = logpw - delta_logp_prior.view(-1) - logdet_prior.view(-1)

        # ===== Reconstruction term: E[log P(x|z)] =====
        x_norm, logdet_dec = self.mbn_dec(
            x, torch.zeros(batch_size, 1, num_points, device=device)
        )

        dec_func = ODEfunc(self.cnf_decoder, z=z)
        y, delta_logp_recon = odeint(
            dec_func,
            (x_norm, torch.zeros(batch_size, 1, num_points, device=device)),
            t_space,
            method='dopri5',
            atol=1e-5,
            rtol=1e-5
        )
        y, delta_logp_recon = y[-1], delta_logp_recon[-1]

        # Log-probability of points under base distribution
        logpy = (-0.5 * 3 * np.log(2 * np.pi) - 0.5 * (y ** 2).sum(dim=1)).sum(dim=1)
        logpx_given_z = (
            logpy 
            - delta_logp_recon.sum(dim=2).view(-1) 
            - logdet_dec.sum(dim=2).view(-1)
        )

        # ===== ELBO =====
        elbo = logpz + logpx_given_z + entropy
        return -elbo.mean()

    @torch.no_grad()
    def sample(
        self, 
        batch_size: int = 1, 
        num_points: int = 2048, 
        device: str = 'cuda'
    ) -> torch.Tensor:
        """
        Generate point clouds by sampling from the model.
        
        Args:
            batch_size: Number of point clouds to generate
            num_points: Number of points per cloud
            device: Device to generate on
            
        Returns:
            Generated point clouds of shape (batch_size, 3, num_points)
        """
        self.eval()

        # ===== Sample z from prior =====
        w = torch.randn(batch_size, self.dz, 1, device=device)
        t_space = torch.tensor([self.t0, self.t1.item()], device=device)

        prior_func = ODEfunc(self.cnf_prior)
        z_norm, _ = odeint(
            prior_func,
            (w, torch.zeros(batch_size, 1, 1, device=device)),
            t_space,
            method='dopri5'
        )
        z = self.mbn_prior(z_norm[-1], reverse=True)

        # ===== Sample points from P(x|z) =====
        y = torch.randn(batch_size, 3, num_points, device=device)
        dec_func = ODEfunc(self.cnf_decoder, z=z)
        x_norm, _ = odeint(
            dec_func,
            (y, torch.zeros(batch_size, 1, num_points, device=device)),
            t_space,
            method='dopri5'
        )

        return self.mbn_dec(x_norm[-1], reverse=True)


def build_model(
    dz: int = 128, 
    prior_hidden: int = 256, 
    decoder_hidden: int = 512
) -> PointFlow:
    """
    Build a PointFlow model with specified hyperparameters.
    
    Args:
        dz: Latent dimension (default: 128)
        prior_hidden: Hidden dimension for prior CNF (default: 256)
        decoder_hidden: Hidden dimension for decoder CNF (default: 512)
        
    Returns:
        Initialized PointFlow model
    """
    encoder = PointEncoder(dz=dz)
    cnf_prior = CNFPrior(dz=dz, hidden_dim=prior_hidden)
    cnf_decoder = CNFDecoder(dz=dz, hidden_dim=decoder_hidden)
    model = PointFlow(encoder, cnf_prior, cnf_decoder, dz=dz)

    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,} ({num_params/1e6:.2f}M)")

    return model
