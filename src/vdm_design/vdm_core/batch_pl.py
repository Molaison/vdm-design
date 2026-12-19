"""Exact PL queries grouped by descriptor family and probed in source order."""
from collections import defaultdict
from ctypes import c_int64, c_int, c_double, c_void_p
from functools import lru_cache

import numpy as np

from .native_kernels import load_kernel
from .pl_spatial import cell_code


@lru_cache(None)
def _screen():
    fn = load_kernel("descriptor").filter_cells
    fn.argtypes = [c_void_p, c_void_p, c_void_p, c_int64, c_int, c_double, c_int, c_void_p, c_int64]
    fn.restype = c_int64
    return fn


def cell_ranges(cells, centers, delta, spacing):
    """Sorted nonempty cell ranges for every query, with no nearest-neighbor cap."""
    lo = np.floor((centers - delta) / spacing).astype(np.int64)
    hi = np.floor((centers + delta) / spacing).astype(np.int64)
    shape = hi-lo+1
    offsets = np.indices(tuple(shape.max(axis=0))).reshape(3, -1).T
    bins = lo[:, None, :] + offsets[None, :, :]
    query, offset = np.nonzero(np.all(bins <= hi[:, None, :], axis=2))
    codes = cell_code(bins[query, offset])
    keys = np.ascontiguousarray(cells[:, 0])
    found = np.searchsorted(keys, codes)
    take = np.flatnonzero(found < len(keys))
    take = take[keys[found[take]] == codes[take]]
    spans = np.ascontiguousarray(np.column_stack((query[take], cells[found[take], 1:])), dtype=np.int64)
    return spans


def search(index, key, targets, cutoff, workers, typed_tolerances=None):
    """One batch, any number of spatial cells and hits, no candidate truncation."""
    if workers < 1:
        raise ValueError("PL thread count must be positive")
    entry = index.manifest["entries"][key]
    width = entry["width"]
    if width != targets.shape[1] * 3 or not np.isfinite(targets).all() or not np.isfinite(cutoff) or cutoff < 0:
        raise ValueError("Invalid PL batch or descriptor width")
    at = entry["xyz_start"]
    xyz = np.asarray(index.coordinates[at:at+entry["count"]*width]).reshape(-1, width)
    shaped = xyz.reshape(-1, width // 3, 3)
    if typed_tolerances is not None:
        from .typed_geometry import conservative_rmsd, scale_bounds
        if not hasattr(index, "typed_scale_bounds"):
            index.typed_scale_bounds = {}
        if key not in index.typed_scale_bounds:
            index.typed_scale_bounds[key] = scale_bounds(shaped)
        cutoff = conservative_rmsd(targets, typed_tolerances, index.typed_scale_bounds[key])
    radius = np.sqrt(width // 3) * cutoff
    centers = targets.mean(axis=1) if index.centroid else targets[:, 0]
    delta = (cutoff if index.centroid else radius) + 1.e-8
    at = entry["cell_start"]
    cells = np.asarray(index.cells[at:at+entry["cell_count"]])
    spans = cell_ranges(cells, centers, delta, index.cell_size)
    pairs = int((spans[:, 2]-spans[:, 1]).sum())
    index.counters["query_count"] += len(targets)
    index.counters["visited_cells"] += len(spans)
    index.counters["narrow_pairs"] += pairs
    if not pairs:
        return None
    # Explicit contiguous native buffers. The source is the original float32 mmap.
    target_frames = targets
    targets = np.ascontiguousarray(targets.reshape(-1, width), dtype=np.float64)
    if xyz.dtype != np.float32 or not xyz.flags.c_contiguous:
        raise ValueError("Compiled PL kernel requires contiguous float32 source rows")
    fn = _screen()
    args = (xyz.ctypes.data, targets.ctypes.data, spans.ctypes.data, len(spans),
            width, radius, workers if pairs >= 100000 else 1)
    capacity = min(pairs, max(4096, pairs // 64))
    while True:
        hits = np.empty((capacity, 2), dtype=np.int64)
        n = fn(*args, hits.ctypes.data, capacity)
        if n <= capacity:
            break
        capacity = n
    if not n:
        return None
    q, ids = hits[:n].T
    difference = xyz[ids].astype(np.float64) - targets[q]
    distance = np.sqrt(np.einsum("ij,ij->i", difference, difference))
    inside = distance <= radius
    if typed_tolerances is not None:
        from .typed_geometry import accepted
        inside &= accepted(shaped[ids], target_frames[q], typed_tolerances)
    rows = np.asarray(index.rows)[entry["row_start"] + ids[inside]]
    return q[inside], rows["obs"], rows["frame"], distance[inside] / np.sqrt(width // 3)


def matches(index, groups, coordinates, frames, rmsd, frame_rmsd, stats, workers,
            typed_tolerances=None, source_channels="all"):
    """Resolve equivalent probes by minimum distance, frame ID and stable definition order."""
    from .pl_catalog import descriptor_points
    if not frames:
        return {}
    families = defaultdict(list)
    role_stats = stats["typed_contact_frame"]
    for gid, group in enumerate(groups["groups"]):
        signature = "e" + group["chemistry_signature"]
        if signature in index.manifest["entries"]:
            fragment = np.asarray([coordinates[atom] for atom in group["atom_names"]])
            for perm in group["automorphisms"]:
                families[signature].append((gid, perm, fragment[np.asarray(perm, dtype=int)]))
        for spec in group["role_frames"] if source_channels == "all" else ():
            if typed_tolerances is not None:
                spec = dict(spec, matching_tolerances=typed_tolerances)
            signature = "r" + spec["role_signature"]
            if signature in index.manifest["entries"]:
                families[signature].append((gid, spec, descriptor_points(spec, coordinates)))
    part_ids = np.asarray(index.observations)["part"]
    origins = np.stack([origin for origin, _ in frames])
    rotations = np.stack([matrix for _, matrix in frames])
    matched = defaultdict(dict)
    for key, probes in families.items():
        entry = index.manifest["entries"][key]
        is_role = key[0] == "r"
        stats["schemas"] += 1
        stats["queries"] += len(probes) * len(frames)
        if is_role:
            role_stats["schemas"] += 1
            role_stats["source_frames"] += entry["count"]
            role_stats["queries"] += len(probes) * len(frames)
        else:
            stats["source_observations"] += entry["count"]
        points = np.stack([p[2] for p in probes])
        targets = (points[:, None] - origins[None, :, None]) @ rotations
        raw = search(index, key, targets.reshape(-1, points.shape[1], 3), frame_rmsd if is_role else rmsd,
                     workers, typed_tolerances=typed_tolerances if is_role else None)
        if raw is None:
            continue
        q, oid, fid, dist = raw
        if not len(q):
            continue
        probe, rid = np.divmod(q, len(frames))
        gid = np.asarray([p[0] for p in probes])[probe]
        order = np.lexsort((probe, fid, dist, oid, gid, rid))
        cuts = np.flatnonzero(np.r_[True, (np.diff(oid[order]) != 0) | (np.diff(gid[order]) != 0)
                                          | (np.diff(rid[order]) != 0)])
        chosen = order[cuts]
        values = zip(part_ids[oid[chosen]].tolist(), rid[chosen].tolist(), gid[chosen].tolist(),
                     oid[chosen].tolist(), dist[chosen].tolist(), fid[chosen].tolist(), probe[chosen].tolist(),
                     np.diff(np.r_[cuts, len(order)]).tolist())
        for part, site, group, obs, d, frame, definition, count in values:
            matched[part][key, site, group, obs] = (d, frame, probes[definition][1], count)
    return matched
