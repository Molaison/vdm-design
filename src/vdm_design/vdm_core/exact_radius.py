"""Exact, batched radius queries in ordered contact-atom coordinate space.

The caller owns chemical correspondence and coordinate frames. No alignment,
nearest-k limit, approximate search, chemistry filter, or domain cap occurs here.
"""
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class RadiusHits:
    ids: np.ndarray
    rmsds: np.ndarray


class ExactRadiusIndex:
    """One immutable double-precision descriptor array and its exact index."""

    def __init__(self, descriptors):
        readonly_mmap = (isinstance(descriptors, np.memmap) and not descriptors.flags.writeable
                         and descriptors.dtype == np.float64 and descriptors.flags.c_contiguous)
        values = (descriptors if readonly_mmap else
                  np.array(descriptors, dtype=np.float64, order="C", copy=True))
        if values.ndim != 3 or values.shape[1] == 0 or values.shape[2] != 3:
            raise ValueError("descriptors must have shape (motifs, contact_atoms, 3)")
        if not np.isfinite(values).all():
            raise ValueError("descriptor coordinates must be finite")
        self.atom_count = values.shape[1]
        self.values = values
        values.setflags(write=False)
        self._flat = values.reshape(len(values), self.atom_count * 3)
        self._tree = cKDTree(self._flat, copy_data=False)
        self._max_abs = float(np.max(np.abs(self._flat))) if len(values) else 0.0

    def query(self, queries, rmsd, workers=4):
        """Return every descriptor within RMSD, in increasing motif-ID order.

        Flattened Euclidean radius is sqrt(contact_atom_count) * RMSD. The
        The declared floating-point predicate is the binary64 einsum/sqrt
        distance below. A dimension-, depth-, and coordinate-scale-dependent
        broad envelope covers differing tree distance accumulation orders;
        every broad hit is checked against the same narrow predicate.
        """
        query = np.asarray(queries, dtype=np.float64)
        if query.ndim != 3 or query.shape[1:] != (self.atom_count, 3):
            raise ValueError("query atom schema does not match the index")
        if not np.isfinite(query).all() or not np.isfinite(rmsd) or rmsd < 0:
            raise ValueError("query coordinates and nonnegative RMSD must be finite")
        flat = np.ascontiguousarray(query.reshape(len(query), self.atom_count * 3))
        radius = np.sqrt(self.atom_count) * float(rmsd)
        # Standard gamma_n = n*u/(1-n*u) roundoff envelope. The operation budget
        # exceeds squared-distance arithmetic plus incremental rectangle updates
        # over a balanced tree path. Absolute coordinate scale covers subtraction
        # error even when nearby points share a large global offset. This is
        # deliberately broader than a one-ULP radius tweak.
        dimension = flat.shape[1]
        depth = int(np.ceil(np.log2(max(1, len(self.values))))) + 1
        operations = 16 * (dimension + depth + 1)
        unit_roundoff = np.finfo(np.float64).eps / 2
        gamma = operations * unit_roundoff / (1 - operations * unit_roundoff)
        scale = np.sqrt(dimension) * (self._max_abs + np.max(np.abs(flat), axis=1))
        broad_radius = np.nextafter(radius + gamma * (radius + scale), np.inf)
        neighborhoods = self._tree.query_ball_point(
            flat, broad_radius, eps=0.0,
            workers=workers, return_sorted=True,
        )
        result = []
        for point, neighborhood in zip(flat, neighborhoods):
            ids = np.asarray(neighborhood, dtype=np.int64)
            delta = self._flat[ids] - point
            distances = np.sqrt(np.einsum("ij,ij->i", delta, delta))
            inside = distances <= radius
            result.append(RadiusHits(ids[inside], distances[inside] / np.sqrt(self.atom_count)))
        return result
