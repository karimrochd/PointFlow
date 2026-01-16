#!/usr/bin/env python3
"""
Training script for PointFlow.

Usage:
    python train.py --category airplane --epochs 2000 --batch_size 32
    
For quick testing:
    python train.py --category airplane --epochs 10 --batch_size 16
"""

import argparse
import os
import time
import urllib.request
import zipfile

import torch
from torch.utils.data import DataLoader

from models import build_model
from data import ModelNet40Dataset
from config import Config, DataConfig, ModelConfig, TrainingConfig


def download_dataset(config: DataConfig) -> None:
    """Download ModelNet40 dataset if not present."""
    if os.path.exists(config.data_path):
        print(f"Dataset already exists at {config.data_path}")
        return

    os.makedirs(config.data_dir, exist_ok=True)
    zip_path = os.path.join(config.data_dir, "modelnet40.zip")

    print("Downloading ModelNet40 (~400MB)...")
    urllib.request.urlretrieve(config.data_url, zip_path)

    print("Extracting...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(config.data_dir)

    os.remove(zip_path)
    print("Done!")


def train(config: Config) -> None:
    """Main training function."""
    
    # Download dataset if needed
    download_dataset(config.data)
    
    # Create output directories
    os.makedirs(config.checkpoint_dir, exist_ok=True)
    os.makedirs(config.output_dir, exist_ok=True)
    
    # Device setup
    device = config.device
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU")
        device = "cpu"
    
    print(f"\n{'='*60}")
    print("PointFlow Training")
    print(f"{'='*60}")
    print(f"Category: {config.data.category}")
    print(f"Points: {config.data.num_points}")
    print(f"Batch size: {config.training.batch_size}")
    print(f"Epochs: {config.training.num_epochs}")
    print(f"Device: {device}")
    print(f"{'='*60}\n")

    # Create datasets and loaders
    train_dataset = ModelNet40Dataset(
        config.data.data_path,
        config.data.category,
        'train',
        config.data.num_points
    )
    test_dataset = ModelNet40Dataset(
        config.data.data_path,
        config.data.category,
        'test',
        config.data.num_points
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=config.training.num_workers,
        pin_memory=True,
        drop_last=True
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=config.training.num_workers,
        pin_memory=True
    )

    print(f"Train batches: {len(train_loader)}")
    print(f"Test batches: {len(test_loader)}\n")

    # Build model
    model = build_model(
        dz=config.model.dz,
        prior_hidden=config.model.prior_hidden,
        decoder_hidden=config.model.decoder_hidden
    ).to(device)

    # Optimizer
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.training.learning_rate,
        betas=(0.9, 0.999)
    )

    # Training loop
    train_losses = []
    best_loss = float('inf')
    num_epochs = config.training.num_epochs
    save_every = config.training.save_every
    decay_start = int(num_epochs * config.training.lr_decay_start)

    print(f"Starting training for {num_epochs} epochs...")
    print(f"Saving checkpoints every {save_every} epochs")
    print("=" * 60 + "\n")

    for epoch in range(1, num_epochs + 1):
        model.train()
        epoch_loss = 0
        start_time = time.time()

        # Linear LR decay after decay_start epochs
        if epoch > decay_start:
            progress = (epoch - decay_start) / (num_epochs - decay_start)
            lr = config.training.learning_rate * (1 - progress)
            for param_group in optimizer.param_groups:
                param_group['lr'] = max(lr, 1e-6)

        for batch_idx, pc in enumerate(train_loader):
            pc = pc.to(device)

            optimizer.zero_grad()
            loss = model(pc)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 
                max_norm=config.training.grad_clip
            )
            optimizer.step()

            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(train_loader)
        train_losses.append(avg_loss)
        elapsed = time.time() - start_time

        # Save best model
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(
                model.state_dict(),
                os.path.join(config.checkpoint_dir, 'best_model.pt')
            )

        # Save periodic checkpoint
        if epoch % save_every == 0:
            checkpoint_path = os.path.join(
                config.checkpoint_dir,
                f'checkpoint_epoch_{epoch}.pt'
            )
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss,
                'train_losses': train_losses,
                'config': {
                    'category': config.data.category,
                    'dz': config.model.dz,
                    'num_points': config.data.num_points,
                }
            }, checkpoint_path)
            print(f"💾 Saved {checkpoint_path}")

        # Print progress
        if epoch % 5 == 0 or epoch == 1:
            lr = optimizer.param_groups[0]['lr']
            print(
                f"Epoch {epoch:3d}/{num_epochs} | "
                f"Loss: {avg_loss:.4f} | "
                f"Best: {best_loss:.4f} | "
                f"LR: {lr:.6f} | "
                f"Time: {elapsed:.1f}s"
            )

    print("\n" + "=" * 60)
    print(f"Training complete! Best loss: {best_loss:.4f}")
    print(f"Model saved to {config.checkpoint_dir}")
    print("=" * 60)

    # Save final model
    final_path = os.path.join(
        config.checkpoint_dir,
        f'pointflow_{config.data.category}_final.pt'
    )
    torch.save({
        'model_state_dict': model.state_dict(),
        'category': config.data.category,
        'dz': config.model.dz,
        'num_points': config.data.num_points,
        'train_losses': train_losses
    }, final_path)
    print(f"Final model saved to {final_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Train PointFlow on ModelNet40",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Data arguments
    parser.add_argument(
        '--category', type=str, default='airplane',
        help='ModelNet40 category to train on'
    )
    parser.add_argument(
        '--num_points', type=int, default=1024,
        help='Number of points per cloud'
    )
    parser.add_argument(
        '--data_dir', type=str, default='./data',
        help='Directory for dataset'
    )
    
    # Model arguments
    parser.add_argument(
        '--dz', type=int, default=128,
        help='Latent dimension'
    )
    
    # Training arguments
    parser.add_argument(
        '--epochs', type=int, default=2000,
        help='Number of training epochs'
    )
    parser.add_argument(
        '--batch_size', type=int, default=32,
        help='Batch size'
    )
    parser.add_argument(
        '--lr', type=float, default=2e-3,
        help='Learning rate'
    )
    parser.add_argument(
        '--save_every', type=int, default=500,
        help='Save checkpoint every N epochs'
    )
    
    # Other arguments
    parser.add_argument(
        '--device', type=str, default='cuda',
        help='Device (cuda or cpu)'
    )
    parser.add_argument(
        '--checkpoint_dir', type=str, default='./checkpoints',
        help='Directory for checkpoints'
    )
    
    args = parser.parse_args()
    
    # Build config from arguments
    config = Config(
        data=DataConfig(
            data_dir=args.data_dir,
            data_path=os.path.join(args.data_dir, 'modelnet40_ply_hdf5_2048'),
            category=args.category,
            num_points=args.num_points
        ),
        model=ModelConfig(dz=args.dz),
        training=TrainingConfig(
            batch_size=args.batch_size,
            num_epochs=args.epochs,
            learning_rate=args.lr,
            save_every=args.save_every
        ),
        checkpoint_dir=args.checkpoint_dir,
        device=args.device
    )
    
    train(config)


if __name__ == '__main__':
    main()
