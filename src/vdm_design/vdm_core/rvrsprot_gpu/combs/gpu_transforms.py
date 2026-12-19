"""
GPU-accelerated coordinate transformation utilities

This module provides GPU-accelerated versions of coordinate transformations
using CuPy for CUDA operations.
"""
import numpy as np

try:
    import cupy as cp
    GPU_AVAILABLE = True
except ImportError:
    GPU_AVAILABLE = False
    cp = None

import prody as pr


def calc_transformation_matrix_gpu(source_coords, target_coords):
    """
    Calculate transformation matrix from source to target coordinates on GPU.
    
    This implements the same algorithm as ProDy's calcTransformation but on GPU.
    Uses Kabsch algorithm for optimal rotation.
    
    Args:
        source_coords: Source coordinates (N, 3) numpy array
        target_coords: Target coordinates (N, 3) numpy array
        
    Returns:
        4x4 transformation matrix as cupy array (or numpy if GPU unavailable)
    """
    if not GPU_AVAILABLE:
        # Fall back to ProDy
        tf = pr.calcTransformation(source_coords, target_coords)
        return np.array(tf.getMatrix())
    
    # Transfer to GPU
    source = cp.asarray(source_coords, dtype=cp.float32)
    target = cp.asarray(target_coords, dtype=cp.float32)
    
    # Center both coordinate sets
    source_center = cp.mean(source, axis=0)
    target_center = cp.mean(target, axis=0)
    
    source_centered = source - source_center
    target_centered = target - target_center
    
    # Compute covariance matrix
    H = cp.dot(source_centered.T, target_centered)
    
    # SVD to find optimal rotation
    U, S, Vt = cp.linalg.svd(H)
    
    # Calculate rotation matrix
    R = cp.dot(Vt.T, U.T)
    
    # Ensure right-handed coordinate system
    if cp.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = cp.dot(Vt.T, U.T)
    
    # Calculate translation
    t = target_center - cp.dot(R, source_center)
    
    # Build 4x4 transformation matrix
    T = cp.eye(4, dtype=cp.float32)
    T[:3, :3] = R
    T[:3, 3] = t
    
    return T


def apply_transformation_gpu(coords, transform_matrix):
    """
    Apply transformation matrix to coordinates on GPU.
    
    Args:
        coords: Coordinates array (N, 3) numpy or cupy array
        transform_matrix: 4x4 transformation matrix (cupy or numpy array)
        
    Returns:
        Transformed coordinates as cupy array (or numpy if GPU unavailable)
    """
    if not GPU_AVAILABLE:
        # Fallback to CPU
        if isinstance(coords, np.ndarray):
            # Apply transformation manually
            R = transform_matrix[:3, :3]
            t = transform_matrix[:3, 3]
            return np.dot(coords, R.T) + t
        return coords
    
    # Ensure inputs are on GPU
    if isinstance(coords, np.ndarray):
        coords_gpu = cp.asarray(coords, dtype=cp.float32)
    else:
        coords_gpu = coords
        
    if isinstance(transform_matrix, np.ndarray):
        T = cp.asarray(transform_matrix, dtype=cp.float32)
    else:
        T = transform_matrix
    
    # Apply transformation
    # Convert to homogeneous coordinates
    N = coords_gpu.shape[0]
    ones = cp.ones((N, 1), dtype=cp.float32)
    coords_h = cp.hstack([coords_gpu, ones])
    
    # Apply transformation
    transformed_h = cp.dot(coords_h, T.T)
    
    # Convert back to 3D coordinates
    return transformed_h[:, :3]


def batch_transform_vdm_coords(df_vdm, source_coords, target_coords_list):
    """
    Transform vdM coordinates to multiple target positions in batch on GPU.
    
    This is highly optimized for processing multiple residues with the same vdM dataset.
    
    Args:
        df_vdm: DataFrame with vdM coordinates (c_x, c_y, c_z)
        source_coords: Source backbone coordinates (3, 3) - ideal alanine
        target_coords_list: List of target backbone coordinates, each (3, 3)
        
    Returns:
        List of DataFrames with transformed coordinates
    """
    if not GPU_AVAILABLE:
        # Fallback to CPU version
        results = []
        for target_coords in target_coords_list:
            df_copy = df_vdm.copy()
            tf = pr.calcTransformation(source_coords, target_coords)
            coords_to_transform = ["c_x", "c_y", "c_z"]
            transformed_coords = tf.apply(df_copy[coords_to_transform].to_numpy())
            for i, col in enumerate(coords_to_transform):
                df_copy[col] = transformed_coords[:, i]
            results.append(df_copy)
        return results
    
    # GPU version - batch processing
    vdm_coords = cp.asarray(df_vdm[["c_x", "c_y", "c_z"]].to_numpy(), dtype=cp.float32)
    source_gpu = cp.asarray(source_coords, dtype=cp.float32)
    
    results = []
    for target_coords in target_coords_list:
        target_gpu = cp.asarray(target_coords, dtype=cp.float32)
        
        # Calculate transformation matrix
        T = calc_transformation_matrix_gpu(source_gpu, target_gpu)
        
        # Apply transformation
        transformed_coords = apply_transformation_gpu(vdm_coords, T)
        
        # Create copy and update coordinates (transfer back to CPU)
        df_copy = df_vdm.copy()
        transformed_cpu = cp.asnumpy(transformed_coords)
        df_copy["c_x"] = transformed_cpu[:, 0]
        df_copy["c_y"] = transformed_cpu[:, 1]
        df_copy["c_z"] = transformed_cpu[:, 2]
        
        results.append(df_copy)
    
    return results

