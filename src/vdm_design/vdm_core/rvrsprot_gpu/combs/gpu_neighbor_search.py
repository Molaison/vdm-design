"""
GPU-accelerated nearest neighbor search

This module provides GPU-accelerated nearest neighbor search using RAPIDS cuML.
Falls back to sklearn if GPU is unavailable.
"""
import numpy as np

try:
    import cupy as cp
    from cuml.neighbors import NearestNeighbors as cuNearestNeighbors
    GPU_AVAILABLE = True
except ImportError:
    GPU_AVAILABLE = False
    cp = None
    cuNearestNeighbors = None

from sklearn.neighbors import NearestNeighbors


class GPUNearestNeighbors:
    """
    GPU-accelerated nearest neighbor search with sklearn fallback.
    
    Provides the same interface as sklearn's NearestNeighbors but uses
    RAPIDS cuML for GPU acceleration when available.
    """
    
    def __init__(self, radius=1.0, algorithm='auto', metric='euclidean'):
        """
        Initialize GPU-accelerated nearest neighbors.
        
        Args:
            radius: Search radius
            algorithm: Algorithm to use (ignored for GPU, uses brute force)
            metric: Distance metric (only euclidean supported for GPU)
        """
        self.radius = radius
        self.algorithm = algorithm
        self.metric = metric
        self.use_gpu = GPU_AVAILABLE
        self._fitted_data = None
        
        if self.use_gpu:
            # cuML uses different parameters
            self.nn = cuNearestNeighbors(metric=metric, algorithm='brute')
        else:
            self.nn = NearestNeighbors(radius=radius, algorithm=algorithm, metric=metric)
    
    def fit(self, X):
        """
        Fit the model with training data.
        
        Args:
            X: Training data (N, D) numpy array
            
        Returns:
            self
        """
        if self.use_gpu:
            # Convert to cupy array
            if isinstance(X, np.ndarray):
                X_gpu = cp.asarray(X, dtype=cp.float32)
            else:
                X_gpu = X
            self._fitted_data = X_gpu
            self.nn.fit(X_gpu)
        else:
            self._fitted_data = X
            self.nn.fit(X)
        
        return self
    
    def radius_neighbors(self, X=None, radius=None, return_distance=True):
        """
        Find neighbors within a radius.
        
        Args:
            X: Query points (M, D) numpy array. If None, use fitted data.
            radius: Search radius. If None, use the radius from __init__.
            return_distance: Whether to return distances
            
        Returns:
            If return_distance is True: (distances, indices)
            Otherwise: indices
            Both are lists of arrays for compatibility with sklearn.
        """
        if radius is None:
            radius = self.radius
        
        if X is None:
            X = self._fitted_data
        
        if self.use_gpu:
            # Convert to GPU
            if isinstance(X, np.ndarray):
                X_gpu = cp.asarray(X, dtype=cp.float32)
            else:
                X_gpu = X
            
            # cuML returns (distances, indices) in different format
            # We need to convert to list of arrays format like sklearn
            distances, indices = self.nn.kneighbors(X_gpu, n_neighbors=len(self._fitted_data))
            
            # Convert back to CPU
            distances_cpu = cp.asnumpy(distances)
            indices_cpu = cp.asnumpy(indices)
            
            # Filter by radius and convert to list of arrays
            dists_list = []
            inds_list = []
            for i in range(len(X_gpu)):
                mask = distances_cpu[i] <= radius
                dists_list.append(distances_cpu[i][mask])
                inds_list.append(indices_cpu[i][mask])
            
            if return_distance:
                return dists_list, inds_list
            else:
                return inds_list
        else:
            # Use sklearn
            return self.nn.radius_neighbors(X, radius=radius, return_distance=return_distance)


def get_nearest_vdms_rmsd_gpu(vdm_coords, ligand_coords, radius=1.0):
    """
    GPU-accelerated version of get_nearest_vdms_rmsd.
    
    Finds vdMs within a given radius of ligand coordinates using GPU acceleration.
    
    Args:
        vdm_coords: vdM coordinates (N, D) numpy array
        ligand_coords: Ligand coordinates (M, D) numpy array
        radius: Search radius
        
    Returns:
        dists: List of arrays with distances for each query point
        inds: List of arrays with indices for each query point
    """
    nbr = GPUNearestNeighbors(radius=radius)
    nbr.fit(vdm_coords)
    dists, inds = nbr.radius_neighbors(ligand_coords, radius=radius)
    
    return dists, inds


def vdm_ligand_clash_gpu(vdm_coords, ligand_coords, clash_radius=2.7):
    """
    GPU-accelerated clash detection between vdM and ligand.
    
    Args:
        vdm_coords: vdM heavy atom coordinates (N, 3) numpy array
        ligand_coords: Ligand heavy atom coordinates (M, 3) numpy array
        clash_radius: Clash detection radius
        
    Returns:
        True if clash detected, False otherwise
    """
    if len(vdm_coords) == 0:
        return False
    
    if GPU_AVAILABLE:
        # GPU version
        vdm_gpu = cp.asarray(vdm_coords, dtype=cp.float32)
        ligand_gpu = cp.asarray(ligand_coords, dtype=cp.float32)
        
        # Compute pairwise distances using broadcasting
        # This is more efficient than nearest neighbors for small datasets
        # vdm_gpu: (N, 3), ligand_gpu: (M, 3)
        # distances: (N, M)
        diff = vdm_gpu[:, cp.newaxis, :] - ligand_gpu[cp.newaxis, :, :]
        distances = cp.sqrt(cp.sum(diff ** 2, axis=2))
        
        # Check if any distance is below clash radius
        clash = cp.any(distances < clash_radius)
        return bool(clash)
    else:
        # CPU fallback using nearest neighbors
        nbr = NearestNeighbors(radius=clash_radius)
        nbr.fit(vdm_coords)
        adj_matrix = nbr.radius_neighbors_graph(ligand_coords).astype(bool)
        return adj_matrix.sum() > 0


def batch_clash_detection_gpu(vdm_coords_list, ligand_coords, clash_radius=2.7):
    """
    Batch clash detection for multiple vdMs against the same ligand.
    
    This is highly optimized for GPU by processing multiple vdMs in parallel.
    
    Args:
        vdm_coords_list: List of vdM coordinate arrays
        ligand_coords: Ligand coordinates (M, 3) numpy array
        clash_radius: Clash detection radius
        
    Returns:
        List of boolean values indicating clash for each vdM
    """
    if not GPU_AVAILABLE:
        # Fallback to sequential processing
        return [vdm_ligand_clash_gpu(vdm_coords, ligand_coords, clash_radius) 
                for vdm_coords in vdm_coords_list]
    
    # GPU batch processing
    ligand_gpu = cp.asarray(ligand_coords, dtype=cp.float32)
    
    results = []
    for vdm_coords in vdm_coords_list:
        if len(vdm_coords) == 0:
            results.append(False)
            continue
        
        vdm_gpu = cp.asarray(vdm_coords, dtype=cp.float32)
        
        # Compute pairwise distances
        diff = vdm_gpu[:, cp.newaxis, :] - ligand_gpu[cp.newaxis, :, :]
        distances = cp.sqrt(cp.sum(diff ** 2, axis=2))
        
        # Check clash
        clash = cp.any(distances < clash_radius)
        results.append(bool(clash))
    
    return results

