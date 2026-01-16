# PointFlow: 3D Point Cloud Generation with Continuous Normalizing Flows

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.9+-ee4c2c.svg)](https://pytorch.org/)


A PyTorch implementation of [PointFlow: 3D Point Cloud Generation with Continuous Normalizing Flows](https://arxiv.org/abs/1906.12320) (NeurIPS 2019).

<p align="center">
  <img src="assets/pointflow_transformation.png" alt="PointFlow transforms Gaussian noise into realistic 3D shapes" width="80%">
</p>

## Overview

PointFlow is a principled probabilistic framework for generating 3D point clouds by modeling them as a **distribution of distributions**:

1. **Shape Distribution (Prior)**: Models the distribution over shape latents P(z) using a Continuous Normalizing Flow (CNF)
2. **Point Distribution (Decoder)**: Models the distribution of points given a shape P(x|z) using another CNF

The model is trained end-to-end by maximizing the Evidence Lower Bound (ELBO), avoiding the complexities of GAN training or hand-crafted distance metrics.


## Installation

### Requirements

- Python 3.8+
- PyTorch 1.9+
- CUDA (recommended for training)

### Setup

```bash
# Clone the repository
git clone https://github.com/karimrochd/PointFlow.git
cd PointFlow

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### Training

```bash
# Train on airplane category (default settings)
python train.py --category airplane --epochs 2000

# Quick test run
python train.py --category airplane --epochs 10 --batch_size 16

# Train on different category with custom settings
python train.py --category chair --epochs 1000 --batch_size 32 --num_points 2048
```

### Generate Samples

```bash
# Generate 8 point clouds
python sample.py --checkpoint checkpoints/best_model.pt --num_samples 8

# Save samples to file
python sample.py --checkpoint checkpoints/best_model.pt --output samples.npy
```

### Evaluate Model

```bash
# Run full evaluation with all metrics from the paper
python evaluate.py --checkpoint checkpoints/best_model.pt --category airplane --num_samples 50
```

## Project Structure

```
PointFlow/
├── models/
│   ├── __init__.py
│   ├── layers.py          # ConcatSquash, MovingBatchNorm1d
│   ├── encoder.py         # PointNet-style encoder
│   ├── cnf.py             # CNF Prior and Decoder
│   └── pointflow.py       # Main PointFlow model
├── data/
│   ├── __init__.py
│   └── dataset.py         # ModelNet40 dataset loader
├── utils/
│   ├── __init__.py
│   ├── metrics.py         # Evaluation metrics (CD, EMD, JSD, etc.)
│   └── visualization.py   # Point cloud visualization
├── train.py               # Training script
├── evaluate.py            # Evaluation script
├── sample.py              # Sample generation script
├── config.py              # Configuration dataclasses
├── requirements.txt
└── README.md
```


## Evaluation Metrics

The implementation includes all metrics from the PointFlow paper:

| Metric | Description | Optimal |
|--------|-------------|---------|
| **JSD** | Jensen-Shannon Divergence on marginal point distributions | Lower |
| **MMD-CD** | Minimum Matching Distance using Chamfer Distance | Lower |
| **MMD-EMD** | Minimum Matching Distance using Earth Mover's Distance | Lower |
| **COV-CD** | Coverage using Chamfer Distance | Higher |
| **COV-EMD** | Coverage using Earth Mover's Distance | Higher |
| **1-NNA-CD** | 1-Nearest Neighbor Accuracy using CD | ~50% |
| **1-NNA-EMD** | 1-Nearest Neighbor Accuracy using EMD | ~50% |

> **Note**: The 1-NNA metric is the most reliable as it directly measures distributional similarity without the limitations of other metrics.



## Configuration Options

### Training Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--category` | airplane | ModelNet40 category |
| `--epochs` | 2000 | Number of training epochs |
| `--batch_size` | 32 | Batch size |
| `--lr` | 2e-3 | Learning rate |
| `--num_points` | 1024 | Points per cloud |
| `--dz` | 128 | Latent dimension |

### Available Categories

All 40 ModelNet40 categories are supported:
```
airplane, bathtub, bed, bench, bookshelf, bottle, bowl, car,
chair, cone, cup, curtain, desk, door, dresser, flower_pot,
glass_box, guitar, keyboard, lamp, laptop, mantel, monitor,
night_stand, person, piano, plant, radio, range_hood, sink,
sofa, stairs, stool, table, tent, toilet, tv_stand, vase,
wardrobe, xbox
```

## Citation

If you use this code, please cite the original paper:

```bibtex
@inproceedings{yang2019pointflow,
  title={PointFlow: 3D Point Cloud Generation with Continuous Normalizing Flows},
  author={Yang, Guandao and Huang, Xun and Hao, Zekun and Liu, Ming-Yu and Belongie, Serge and Hariharan, Bharath},
  booktitle={Proceedings of the IEEE/CVF International Conference on Computer Vision},
  pages={4541--4550},
  year={2019}
}
```

## Acknowledgements

- Original paper: [PointFlow: 3D Point Cloud Generation with Continuous Normalizing Flows](https://arxiv.org/abs/1906.12320)
- Official implementation: [stevenygd/PointFlow](https://github.com/stevenygd/PointFlow)
- FFJORD: [rtqichen/ffjord](https://github.com/rtqichen/ffjord)


