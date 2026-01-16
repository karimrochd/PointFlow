#!/usr/bin/env python3
"""
Sample generation script for PointFlow.

Usage:
    python sample.py --checkpoint checkpoints/best_model.pt --num_samples 8
"""

import argparse
import os

import numpy as np
import torch

from models import build_model
from utils import visualize_point_clouds, visualize_single_point_cloud


def generate_samples(args):
    """Generate and visualize point cloud samples."""
    
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU")
        device = "cpu"

    print(f"\n{'='*60}")
    print("PointFlow Sample Generation")
    print(f"{'='*60}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Num samples: {args.num_samples}")
    print(f"Num points: {args.num_points}")
    print(f"Device: {device}")
    print(f"{'='*60}\n")

    # Load checkpoint
    print("Loading checkpoint...")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    
    # Get config from checkpoint or use defaults
    if 'config' in checkpoint:
        dz = checkpoint['config'].get('dz', args.dz)
        category = checkpoint['config'].get('category', 'unknown')
    elif 'dz' in checkpoint:
        dz = checkpoint['dz']
        category = checkpoint.get('category', 'unknown')
    else:
        dz = args.dz
        category = 'unknown'

    # Build model
    model = build_model(dz=dz).to(device)
    
    # Load weights
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model.eval()
    print(f"Model loaded! Category: {category}")

    # Generate samples
    print(f"\nGenerating {args.num_samples} point clouds...")
    
    with torch.no_grad():
        samples = model.sample(
            batch_size=args.num_samples,
            num_points=args.num_points,
            device=device
        )

    samples_np = samples.cpu().numpy()  # (B, 3, N)
    print(f"Generated {args.num_samples} point clouds with shape {samples_np.shape}")

    # Visualize
    if not args.no_visualize:
        visualize_point_clouds(
            samples_np,
            title=f"Generated {category.capitalize()} Point Clouds",
            save_path=args.save_fig
        )

    # Save samples
    if args.output:
        # Save as (B, N, 3) format
        np.save(args.output, samples_np.transpose(0, 2, 1))
        print(f"Samples saved to {args.output}")

    return samples_np


def main():
    parser = argparse.ArgumentParser(
        description="Generate point cloud samples with PointFlow",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        '--checkpoint', type=str, required=True,
        help='Path to model checkpoint'
    )
    parser.add_argument(
        '--num_samples', type=int, default=8,
        help='Number of samples to generate'
    )
    parser.add_argument(
        '--num_points', type=int, default=1024,
        help='Number of points per cloud'
    )
    parser.add_argument(
        '--dz', type=int, default=128,
        help='Latent dimension (if not in checkpoint)'
    )
    parser.add_argument(
        '--device', type=str, default='cuda',
        help='Device (cuda or cpu)'
    )
    parser.add_argument(
        '--output', type=str, default=None,
        help='Path to save samples (.npy)'
    )
    parser.add_argument(
        '--save_fig', type=str, default=None,
        help='Path to save visualization'
    )
    parser.add_argument(
        '--no_visualize', action='store_true',
        help='Skip visualization'
    )
    
    args = parser.parse_args()
    generate_samples(args)


if __name__ == '__main__':
    main()
