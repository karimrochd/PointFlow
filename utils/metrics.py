"""
Evaluation metrics for point cloud generation.

This module implements the metrics from the PointFlow paper:
- Chamfer Distance (CD)
- Earth Mover's Distance (EMD)
- Jensen-Shannon Divergence (JSD)
- Coverage (COV)
- Minimum Matching Distance (MMD)
- 1-Nearest Neighbor Accuracy (1-NNA)
"""

from typing import List, Tuple, Dict

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import entropy
from scipy.optimize import linear_sum_assignment
from tqdm import tqdm


def chamfer_distance(pc1: np.ndarray, pc2: np.ndarray) -> float:
    """
    Compute Chamfer Distance between two point clouds.
    
    CD measures the average squared distance from each point in one
    set to its nearest neighbor in the other set.
    
    Args:
        pc1: First point cloud of shape (N, 3)
        pc2: Second point cloud of shape (M, 3)
        
    Returns:
        Chamfer distance (lower is better)
    """
    dist_matrix = cdist(pc1, pc2, metric='sqeuclidean')
    cd1 = np.min(dist_matrix, axis=1).mean()
    cd2 = np.min(dist_matrix, axis=0).mean()
    return cd1 + cd2


def emd_approx(pc1: np.ndarray, pc2: np.ndarray) -> float:
    """
    Compute approximate Earth Mover's Distance using linear assignment.
    
    Both point clouds should have the same number of points.
    If they differ, points are randomly subsampled.
    
    Args:
        pc1: First point cloud of shape (N, 3)
        pc2: Second point cloud of shape (M, 3)
        
    Returns:
        Approximate EMD (lower is better)
    """
    n = min(len(pc1), len(pc2))
    
    # Subsample to same size if needed
    if len(pc1) > n:
        idx = np.random.choice(len(pc1), n, replace=False)
        pc1 = pc1[idx]
    if len(pc2) > n:
        idx = np.random.choice(len(pc2), n, replace=False)
        pc2 = pc2[idx]

    dist_matrix = cdist(pc1, pc2, metric='euclidean')
    row_ind, col_ind = linear_sum_assignment(dist_matrix)
    return dist_matrix[row_ind, col_ind].mean()


def compute_distance_matrices(
    generated: List[np.ndarray], 
    reference: List[np.ndarray],
    subsample_emd: int = 512
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute pairwise CD and EMD distance matrices.
    
    Args:
        generated: List of generated point clouds, each of shape (N, 3)
        reference: List of reference point clouds, each of shape (N, 3)
        subsample_emd: Number of points to subsample for EMD computation
        
    Returns:
        Tuple of (cd_matrix, emd_matrix), each of shape (n_gen, n_ref)
    """
    n_gen, n_ref = len(generated), len(reference)
    cd_matrix = np.zeros((n_gen, n_ref))
    emd_matrix = np.zeros((n_gen, n_ref))

    for i in tqdm(range(n_gen), desc="Computing distances"):
        for j in range(n_ref):
            cd_matrix[i, j] = chamfer_distance(generated[i], reference[j])
            
            # Subsample for EMD (much faster)
            g_sub = generated[i][
                np.random.choice(len(generated[i]), subsample_emd, replace=False)
            ]
            r_sub = reference[j][
                np.random.choice(len(reference[j]), subsample_emd, replace=False)
            ]
            emd_matrix[i, j] = emd_approx(g_sub, r_sub)

    return cd_matrix, emd_matrix


def compute_jsd(
    generated: List[np.ndarray], 
    reference: List[np.ndarray],
    resolution: int = 28
) -> float:
    """
    Compute Jensen-Shannon Divergence on marginal point distributions.
    
    Discretizes the 3D space into a voxel grid and computes JSD
    between the point distributions.
    
    Args:
        generated: List of generated point clouds
        reference: List of reference point clouds
        resolution: Voxel grid resolution (default: 28, as in paper)
        
    Returns:
        JSD value (lower is better)
    """
    # Combine all points
    gen_points = np.concatenate(generated, axis=0)
    ref_points = np.concatenate(reference, axis=0)

    # Find bounds
    all_points = np.concatenate([gen_points, ref_points], axis=0)
    min_vals = all_points.min(axis=0)
    max_vals = all_points.max(axis=0)

    def points_to_hist(points, min_v, max_v, res):
        """Convert points to voxel histogram."""
        # Normalize to [0, res-1]
        normalized = (points - min_v) / (max_v - min_v + 1e-8) * (res - 1)
        normalized = np.clip(normalized, 0, res - 1).astype(int)
        
        # Flatten to 1D index
        indices = normalized[:, 0] * res * res + normalized[:, 1] * res + normalized[:, 2]
        
        # Count and normalize
        hist = np.bincount(indices, minlength=res**3).astype(float)
        hist /= hist.sum() + 1e-8
        return hist

    p = points_to_hist(gen_points, min_vals, max_vals, resolution)
    q = points_to_hist(ref_points, min_vals, max_vals, resolution)

    # JSD = 0.5 * KL(P||M) + 0.5 * KL(Q||M), where M = 0.5*(P+Q)
    m = 0.5 * (p + q)

    # Add small epsilon to avoid log(0)
    eps = 1e-10
    p = p + eps
    q = q + eps
    m = m + eps

    kl_pm = entropy(p, m)
    kl_qm = entropy(q, m)
    return 0.5 * kl_pm + 0.5 * kl_qm


def coverage(dist_matrix: np.ndarray) -> float:
    """
    Compute Coverage: fraction of references matched by at least one generated.
    
    Args:
        dist_matrix: Distance matrix of shape (n_gen, n_ref)
        
    Returns:
        Coverage ratio (higher is better)
    """
    nearest_ref = np.argmin(dist_matrix, axis=1)
    return len(np.unique(nearest_ref)) / dist_matrix.shape[1]


def mmd(dist_matrix: np.ndarray) -> float:
    """
    Compute Minimum Matching Distance.
    
    Average distance from each reference to its nearest generated sample.
    
    Args:
        dist_matrix: Distance matrix of shape (n_gen, n_ref)
        
    Returns:
        MMD value (lower is better)
    """
    return np.mean(np.min(dist_matrix, axis=0))


def compute_1nna(
    generated: List[np.ndarray], 
    reference: List[np.ndarray],
    use_emd: bool = False,
    subsample_emd: int = 512
) -> float:
    """
    Compute 1-Nearest Neighbor Accuracy.
    
    Tests whether a 1-NN classifier can distinguish generated from real
    samples. If both distributions are identical, accuracy should be ~50%.
    
    Args:
        generated: List of generated point clouds
        reference: List of reference point clouds
        use_emd: If True, use EMD instead of CD for distances
        subsample_emd: Points to subsample for EMD computation
        
    Returns:
        1-NNA value (closer to 50% is better)
    """
    n_gen, n_ref = len(generated), len(reference)
    all_samples = generated + reference
    n = len(all_samples)

    dist = np.zeros((n, n))
    
    metric_name = 'EMD' if use_emd else 'CD'
    for i in tqdm(range(n), desc=f"1-NNA ({metric_name})"):
        for j in range(i + 1, n):
            if use_emd:
                g_sub = all_samples[i][
                    np.random.choice(len(all_samples[i]), subsample_emd, replace=False)
                ]
                r_sub = all_samples[j][
                    np.random.choice(len(all_samples[j]), subsample_emd, replace=False)
                ]
                d = emd_approx(g_sub, r_sub)
            else:
                d = chamfer_distance(all_samples[i], all_samples[j])
            dist[i, j] = dist[j, i] = d

    np.fill_diagonal(dist, np.inf)
    nn_idx = np.argmin(dist, axis=1)
    labels = np.array([0] * n_gen + [1] * n_ref)
    return (labels == labels[nn_idx]).sum() / n


def evaluate_generation(
    generated: List[np.ndarray],
    reference: List[np.ndarray],
    subsample_emd: int = 512,
    verbose: bool = True
) -> Dict[str, float]:
    """
    Run full evaluation with all metrics from the PointFlow paper.
    
    Args:
        generated: List of generated point clouds, each of shape (N, 3)
        reference: List of reference point clouds, each of shape (N, 3)
        subsample_emd: Points to subsample for EMD computation
        verbose: If True, print progress and results
        
    Returns:
        Dictionary with all metric values
    """
    if verbose:
        print("Computing all metrics from PointFlow paper...")
        print("This will take several minutes.\n")

    # Distance matrices
    cd_matrix, emd_matrix = compute_distance_matrices(
        generated, reference, subsample_emd
    )

    # JSD
    if verbose:
        print("\nComputing JSD...")
    jsd = compute_jsd(generated, reference, resolution=28)

    # Coverage
    cov_cd = coverage(cd_matrix)
    cov_emd = coverage(emd_matrix)

    # MMD
    mmd_cd = mmd(cd_matrix)
    mmd_emd = mmd(emd_matrix)

    # 1-NNA
    if verbose:
        print("\nComputing 1-NNA with CD...")
    nna_cd = compute_1nna(generated, reference, use_emd=False)
    
    if verbose:
        print("\nComputing 1-NNA with EMD...")
    nna_emd = compute_1nna(generated, reference, use_emd=True, subsample_emd=subsample_emd)

    results = {
        'jsd': jsd,
        'mmd_cd': mmd_cd,
        'mmd_emd': mmd_emd,
        'cov_cd': cov_cd,
        'cov_emd': cov_emd,
        '1nna_cd': nna_cd,
        '1nna_emd': nna_emd,
    }

    if verbose:
        print("\n" + "=" * 70)
        print("EVALUATION RESULTS (PointFlow Paper Metrics)")
        print("=" * 70)
        print(f"{'Metric':<20} {'Value':<15} {'Note'}")
        print("-" * 70)
        print(f"{'JSD (×10²)':<20} {jsd*100:.4f}         (lower=better)")
        print("-" * 70)
        print(f"{'MMD-CD (×10³)':<20} {mmd_cd*1000:.4f}         (lower=better)")
        print(f"{'MMD-EMD (×10²)':<20} {mmd_emd*100:.4f}         (lower=better)")
        print("-" * 70)
        print(f"{'COV-CD (%)':<20} {cov_cd*100:.2f}%          (higher=better)")
        print(f"{'COV-EMD (%)':<20} {cov_emd*100:.2f}%          (higher=better)")
        print("-" * 70)
        print(f"{'1-NNA-CD (%)':<20} {nna_cd*100:.2f}%          (closer to 50%=better)")
        print(f"{'1-NNA-EMD (%)':<20} {nna_emd*100:.2f}%          (closer to 50%=better)")
        print("=" * 70)

    return results
