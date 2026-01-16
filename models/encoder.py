"""
PointNet-style encoder for point cloud encoding.

This module implements the encoder Q_phi that maps point clouds to a
latent distribution, following the architecture from Achlioptas et al.
"""

import torch
import torch.nn as nn


class PointEncoder(nn.Module):
    """
    PointNet-style encoder for 3D point clouds.
    
    Encodes a point cloud into a latent distribution parameterized by
    mean (mu) and log-variance (logvar) for the reparameterization trick.
    
    Architecture:
        - 4 Conv1d layers with BatchNorm: 3 -> 128 -> 128 -> 256 -> 512
        - Max pooling for permutation invariance
        - MLP: 512 -> 256 -> 128
        - Two heads for mu and logvar
    
    Args:
        dz: Dimension of the latent space (default: 128)
    """

    def __init__(self, dz: int = 128):
        super().__init__()
        
        # Point-wise feature extraction
        self.conv1 = nn.Conv1d(3, 128, 1)
        self.conv2 = nn.Conv1d(128, 128, 1)
        self.conv3 = nn.Conv1d(128, 256, 1)
        self.conv4 = nn.Conv1d(256, 512, 1)
        
        # Batch normalization layers
        self.bn1 = nn.BatchNorm1d(128)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(256)
        self.bn4 = nn.BatchNorm1d(512)
        
        # MLP for global feature processing
        self.mlp = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU()
        )
        
        # Output heads for variational parameters
        self.fc_mu = nn.Linear(128, dz)
        self.fc_logvar = nn.Linear(128, dz)

    def forward(self, x: torch.Tensor) -> tuple:
        """
        Encode a point cloud to latent distribution parameters.
        
        Args:
            x: Point cloud tensor of shape (batch_size, 3, num_points)
            
        Returns:
            Tuple of (mu, logvar), each of shape (batch_size, dz)
        """
        # Point-wise feature extraction with BatchNorm and ReLU
        x = torch.relu(self.bn1(self.conv1(x)))
        x = torch.relu(self.bn2(self.conv2(x)))
        x = torch.relu(self.bn3(self.conv3(x)))
        x = torch.relu(self.bn4(self.conv4(x)))
        
        # Global feature via max pooling (permutation invariant)
        x = torch.max(x, dim=-1)[0]
        
        # MLP processing
        h = self.mlp(x)
        
        # Output distribution parameters
        return self.fc_mu(h), self.fc_logvar(h)
