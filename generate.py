#!/usr/bin/env python3
"""
Generation script for PointFlow.

Usage:
    python generate.py --checkpoint checkpoints/best_model.pt --num_samples 8
"""

import argparse
import os

import numpy as np
import torch

from models import build_model
from utils import visualize_point_clouds, visualize_single_point_cloud


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Generate point clouds with PointFlow")
    
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--num_samples', type=int, default=8,
                        help='Number of samples to generate')
    parser.add_argument('--num_points', type=int, default=1024,
                        help='Number of points per cloud')
    parser.add_argument('--latent_dim', type=int, default=128,
                        help='Latent dimension (must match training)')
    parser.add_argument('--output_dir', type=str, default='./generated',
                        help='Directory for saving generated samples')
    parser.add_argument('--save_npy', action='store_true',
                        help='Save samples as .npy file')
    
    return parser.parse_args()


def generate(args):
    """Main generation function."""
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Build and load model
    print("Loading model...")
    model = build_model(dz=args.latent_dim).to(device)
    
    checkpoint = torch.load(args.checkpoint, map_location=device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        category = checkpoint.get('category', 'unknown')
    else:
        model.load_state_dict(checkpoint)
        category = 'unknown'
    
    model.eval()
    print("Model loaded successfully!")
    
    # Generate samples
    print(f"\nGenerating {args.num_samples} point clouds with {args.num_points} points each...")
    
    with torch.no_grad():
        samples = model.sample(
            batch_size=args.num_samples,
            num_points=args.num_points,
            device=device
        )
    
    samples_np = samples.cpu().numpy()  # (B, 3, N)
    print(f"Generated samples with shape: {samples_np.shape}")
    
    # Visualize
    print("\nVisualizing generated samples...")
    visualize_point_clouds(
        samples_np,
        title=f"Generated {category.capitalize()} Point Clouds",
        save_path=os.path.join(args.output_dir, 'generated_samples.png')
    )
    
    # Visualize first sample in detail
    if args.num_samples > 0:
        visualize_single_point_cloud(
            samples_np[0],
            title=f"Generated {category.capitalize()} (Detail)",
            save_path=os.path.join(args.output_dir, 'generated_detail.png')
        )
    
    # Save as numpy file
    if args.save_npy:
        npy_path = os.path.join(args.output_dir, 'generated_samples.npy')
        np.save(npy_path, samples_np.transpose(0, 2, 1))  # Save as (B, N, 3)
        print(f"Saved samples to {npy_path}")
    
    print("\nGeneration complete!")
    return samples_np


if __name__ == '__main__':
    args = parse_args()
    generate(args)
