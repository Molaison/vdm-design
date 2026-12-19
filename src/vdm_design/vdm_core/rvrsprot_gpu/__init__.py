"""
GPU-Optimized Rvrsprot Package

This package provides GPU-accelerated versions of rvrsprot functions
for high-performance vdM sampling.

Key optimizations:
- CuPy for GPU-accelerated array operations
- RAPIDS cuML for GPU-accelerated nearest neighbor search
- Batched operations to minimize CPU-GPU transfers
"""

__version__ = "1.0.0-gpu"

