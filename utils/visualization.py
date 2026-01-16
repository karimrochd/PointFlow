"""
Visualization utilities for point clouds.

This module provides functions for visualizing point clouds using
matplotlib and optionally plotly for interactive 3D visualization.
"""

from typing import List, Optional

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


def visualize_point_clouds(
    point_clouds: List[np.ndarray],
    title: str = "Point Clouds",
    subsample: int = 1024,
    figsize_per_cloud: int = 4,
    save_path: Optional[str] = None
) -> None:
    """
    Visualize multiple point clouds in a grid layout.
    
    Args:
        point_clouds: List of point clouds, each of shape (3, N) or (N, 3)
        title: Figure title
        subsample: Maximum points to display per cloud (for performance)
        figsize_per_cloud: Figure size multiplier per cloud
        save_path: If provided, save figure to this path
    """
    n = len(point_clouds)
    cols = min(4, n)
    rows = (n + cols - 1) // cols

    fig = plt.figure(figsize=(figsize_per_cloud * cols, figsize_per_cloud * rows))
    fig.suptitle(title, fontsize=14)

    for i, pc in enumerate(point_clouds):
        ax = fig.add_subplot(rows, cols, i + 1, projection='3d')

        # Handle both (3, N) and (N, 3) formats
        points = pc.T if pc.shape[0] == 3 else pc

        # Subsample for faster rendering
        if len(points) > subsample:
            idx = np.random.choice(len(points), subsample, replace=False)
            points = points[idx]

        ax.scatter(
            points[:, 0], points[:, 1], points[:, 2],
            s=1, c=points[:, 2], cmap='viridis', alpha=0.8
        )

        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title(f'Sample {i + 1}')

        # Equal aspect ratio
        max_range = np.max(np.abs(points)) * 1.1
        ax.set_xlim([-max_range, max_range])
        ax.set_ylim([-max_range, max_range])
        ax.set_zlim([-max_range, max_range])

    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to {save_path}")
    
    plt.show()


def visualize_single_point_cloud(
    point_cloud: np.ndarray,
    title: str = "Point Cloud",
    point_size: int = 50,
    figsize: tuple = (8, 8),
    save_path: Optional[str] = None
) -> None:
    """
    Visualize a single point cloud with larger points.
    
    Args:
        point_cloud: Point cloud of shape (3, N) or (N, 3)
        title: Figure title
        point_size: Size of each point
        figsize: Figure size
        save_path: If provided, save figure to this path
    """
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='3d')

    # Handle both formats
    points = point_cloud.T if point_cloud.shape[0] == 3 else point_cloud

    ax.scatter(
        points[:, 0], points[:, 1], points[:, 2],
        s=point_size, c=points[:, 2], cmap='viridis', alpha=0.8
    )

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title(title)

    max_range = np.max(np.abs(points)) * 1.1
    ax.set_xlim([-max_range, max_range])
    ax.set_ylim([-max_range, max_range])
    ax.set_zlim([-max_range, max_range])

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to {save_path}")

    plt.show()


def interactive_visualize(
    point_clouds: List[np.ndarray],
    title: str = "Point Clouds",
    subsample: int = 1024
) -> None:
    """
    Interactive 3D visualization using plotly.
    
    Requires plotly to be installed: pip install plotly
    
    Args:
        point_clouds: List of point clouds, each of shape (3, N) or (N, 3)
        title: Figure title
        subsample: Maximum points per cloud
    """
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError:
        print("Plotly not installed. Install with: pip install plotly")
        return

    n = len(point_clouds)
    cols = min(4, n)
    rows = (n + cols - 1) // cols

    specs = [[{'type': 'scatter3d'} for _ in range(cols)] for _ in range(rows)]
    fig = make_subplots(
        rows=rows, cols=cols, specs=specs,
        subplot_titles=[f'Sample {i + 1}' for i in range(n)]
    )

    for i, pc in enumerate(point_clouds):
        points = pc.T if pc.shape[0] == 3 else pc

        # Subsample
        if len(points) > subsample:
            idx = np.random.choice(len(points), subsample, replace=False)
            points = points[idx]

        row = i // cols + 1
        col = i % cols + 1

        fig.add_trace(
            go.Scatter3d(
                x=points[:, 0], y=points[:, 1], z=points[:, 2],
                mode='markers',
                marker=dict(size=1, color=points[:, 2], colorscale='Viridis')
            ),
            row=row, col=col
        )

    fig.update_layout(title=title, showlegend=False, height=400 * rows)
    fig.show()
