"""
Configuration for PointFlow training and evaluation.

This module defines default hyperparameters and paths that can be
overridden via command-line arguments in the training script.
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class DataConfig:
    """Dataset configuration."""
    
    data_url: str = "https://huggingface.co/datasets/Msun/modelnet40/resolve/d5dc795541800feeb7a4b3bd3142729a0d2adf7a/modelnet40_ply_hdf5_2048.zip"
    data_dir: str = "./data"
    data_path: str = "./data/modelnet40_ply_hdf5_2048"
    category: str = "airplane"  # Options: airplane, chair, car, table, etc.
    num_points: int = 1024


@dataclass
class ModelConfig:
    """Model architecture configuration."""
    
    dz: int = 128  # Latent dimension
    prior_hidden: int = 256  # Hidden dimension for prior CNF
    decoder_hidden: int = 512  # Hidden dimension for decoder CNF


@dataclass
class TrainingConfig:
    """Training configuration."""
    
    batch_size: int = 32
    num_epochs: int = 2000
    learning_rate: float = 2e-3
    lr_decay_start: float = 0.5  # Start decay after this fraction of epochs
    grad_clip: float = 1.0
    num_workers: int = 2
    save_every: int = 500  # Save checkpoint every N epochs
    

@dataclass
class EvaluationConfig:
    """Evaluation configuration."""
    
    num_eval_samples: int = 20  # Number of samples for evaluation
    subsample_emd: int = 512  # Points to subsample for EMD computation


@dataclass
class Config:
    """Complete configuration."""
    
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    
    # Paths
    checkpoint_dir: str = "./checkpoints"
    output_dir: str = "./outputs"
    
    # Device
    device: str = "cuda"  # or "cpu"
    
    def __post_init__(self):
        """Validate configuration."""
        valid_categories = [
            'airplane', 'bathtub', 'bed', 'bench', 'bookshelf', 'bottle', 
            'bowl', 'car', 'chair', 'cone', 'cup', 'curtain', 'desk', 
            'door', 'dresser', 'flower_pot', 'glass_box', 'guitar', 
            'keyboard', 'lamp', 'laptop', 'mantel', 'monitor', 'night_stand',
            'person', 'piano', 'plant', 'radio', 'range_hood', 'sink',
            'sofa', 'stairs', 'stool', 'table', 'tent', 'toilet', 
            'tv_stand', 'vase', 'wardrobe', 'xbox'
        ]
        
        if self.data.category not in valid_categories:
            raise ValueError(
                f"Invalid category: {self.data.category}\n"
                f"Valid categories: {valid_categories}"
            )


def get_default_config() -> Config:
    """Get default configuration."""
    return Config()
