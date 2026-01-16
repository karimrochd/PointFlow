#!/usr/bin/env python3
"""
Evaluation script for PointFlow.

Usage:
    python evaluate.py --checkpoint checkpoints/best_model.pt --category airplane
"""

import argparse
import os

import numpy as np
import torch

from models import build_model
from data import ModelNet40Dataset
from utils import evaluate_generation


def evaluate(args):
    """Run evaluation on trained model."""
    
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU")
        device = "cpu"

    print(f"\n{'='*60}")
    print("PointFlow Evaluation")
    print(f"{'='*60}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Category: {args.category}")
    print(f"Num samples: {args.num_samples}")
    print(f"Device: {device}")
    print(f"{'='*60}\n")

    # Load checkpoint
    print("Loading checkpoint...")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    
    # Get config from checkpoint or use defaults
    if 'config' in checkpoint:
        dz = checkpoint['config'].get('dz', args.dz)
        num_points = checkpoint['config'].get('num_points', args.num_points)
    else:
        dz = args.dz
        num_points = args.num_points

    # Build model
    model = build_model(dz=dz).to(device)
    
    # Load weights
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model.eval()
    print("Model loaded successfully!")

    # Load test dataset
    print(f"\nLoading test dataset for {args.category}...")
    test_dataset = ModelNet40Dataset(
        args.data_path,
        args.category,
        'test',
        num_points
    )

    # Generate samples
    print(f"\nGenerating {args.num_samples} samples...")
    gen_list = []
    batch_size = 16
    
    with torch.no_grad():
        for i in range(0, args.num_samples, batch_size):
            n = min(batch_size, args.num_samples - i)
            batch = model.sample(n, num_points, device).cpu().numpy()
            gen_list.extend([batch[j].T for j in range(n)])  # (N, 3)

    # Load reference samples
    ref_indices = np.random.choice(
        len(test_dataset), 
        min(args.num_samples, len(test_dataset)), 
        replace=False
    )
    ref_list = [test_dataset[i].numpy().T for i in ref_indices]

    print(f"Generated: {len(gen_list)}, Reference: {len(ref_list)}")

    # Run evaluation
    print("\n" + "=" * 60)
    results = evaluate_generation(
        gen_list, 
        ref_list,
        subsample_emd=args.subsample_emd,
        verbose=True
    )

    # Print comparison with paper results
    print("\n📊 REFERENCE (PointFlow paper - ShapeNet Airplane):")
    print("-" * 70)
    print(f"{'Metric':<20} {'Paper':<15} {'Yours':<15}")
    print("-" * 70)
    print(f"{'JSD (×10²)':<20} {'4.92':<15} {results['jsd']*100:.4f}")
    print(f"{'MMD-CD (×10³)':<20} {'0.217':<15} {results['mmd_cd']*1000:.4f}")
    print(f"{'MMD-EMD (×10²)':<20} {'3.24':<15} {results['mmd_emd']*100:.4f}")
    print(f"{'COV-CD (%)':<20} {'46.91':<15} {results['cov_cd']*100:.2f}")
    print(f"{'COV-EMD (%)':<20} {'48.40':<15} {results['cov_emd']*100:.2f}")
    print(f"{'1-NNA-CD (%)':<20} {'75.68':<15} {results['1nna_cd']*100:.2f}")
    print(f"{'1-NNA-EMD (%)':<20} {'75.06':<15} {results['1nna_emd']*100:.2f}")
    print("-" * 70)

    # Save results
    if args.output:
        np.savez(
            args.output,
            **results,
            generated=gen_list,
            reference=ref_list
        )
        print(f"\nResults saved to {args.output}")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate PointFlow model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        '--checkpoint', type=str, required=True,
        help='Path to model checkpoint'
    )
    parser.add_argument(
        '--category', type=str, default='airplane',
        help='ModelNet40 category'
    )
    parser.add_argument(
        '--data_path', type=str, 
        default='./data/modelnet40_ply_hdf5_2048',
        help='Path to ModelNet40 dataset'
    )
    parser.add_argument(
        '--num_samples', type=int, default=20,
        help='Number of samples for evaluation'
    )
    parser.add_argument(
        '--num_points', type=int, default=1024,
        help='Number of points per cloud'
    )
    parser.add_argument(
        '--dz', type=int, default=128,
        help='Latent dimension'
    )
    parser.add_argument(
        '--subsample_emd', type=int, default=512,
        help='Points to subsample for EMD'
    )
    parser.add_argument(
        '--device', type=str, default='cuda',
        help='Device (cuda or cpu)'
    )
    parser.add_argument(
        '--output', type=str, default=None,
        help='Path to save results'
    )
    
    args = parser.parse_args()
    evaluate(args)


if __name__ == '__main__':
    main()
