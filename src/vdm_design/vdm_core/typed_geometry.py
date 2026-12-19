"""Independent physical tolerances for the existing typed contact frames.

Chemical compatibility remains exact equality of the published role signature.
These tests constrain transfer error, not donor--acceptor interaction distances.
The legacy virtual-point RMSD path is unchanged unless a policy is supplied.
"""
from __future__ import annotations

import math
import numpy as np


def validate_tolerances(value):
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) - {"position_A", "axis_deg", "plane_deg"}:
        raise ValueError("typed tolerances require position_A and optional axis_deg/plane_deg")
    result = {"position_A": value.get("position_A"),
              "axis_deg": value.get("axis_deg"), "plane_deg": value.get("plane_deg")}
    for key, limit in (("position_A", math.inf), ("axis_deg", 180.), ("plane_deg", 90.)):
        item = result[key]
        if item is None and key != "position_A":
            continue
        if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item) or not 0 <= item <= limit:
            raise ValueError("invalid typed tolerance " + key)
        result[key] = float(item)
    return result


def metrics(source, target):
    """Vectorized center, directed axis and unsigned plane-normal errors.

    ``target`` may be one frame or one frame per source. Planes are unoriented:
    both signs describe the same physical plane. An axis-only frame deliberately
    imposes no rotation about its axis. Undefined/degenerate angles are NaN.
    """
    source, target = np.asarray(source, dtype=float), np.asarray(target, dtype=float)
    if source.ndim != 3 or source.shape[1] not in (1, 2, 3) or source.shape[-1] != 3:
        raise ValueError("typed frames need one, two or three 3D points")
    if target.shape != source.shape and target.shape != source.shape[1:]:
        raise ValueError("typed frame shape mismatch")
    if target.ndim == 2:
        target = np.broadcast_to(target, source.shape)
    position = np.linalg.norm(source[:, 0] - target[:, 0], axis=-1)
    axis = np.full(len(source), np.nan)
    plane = np.full(len(source), np.nan)
    if source.shape[1] >= 2:
        a, b = source[:, 1] - source[:, 0], target[:, 1] - target[:, 0]
        norms = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        valid = norms > 1.e-12
        # atan2 is exact at an identical non-axis-aligned frame; acos of a
        # rounded normalized dot product can spuriously reject a zero tolerance.
        axis = np.where(valid, np.degrees(np.arctan2(np.linalg.norm(np.cross(a,b),axis=1),
                        np.einsum("ij,ij->i",a,b))), np.nan)
        if source.shape[1] == 3:
            a = np.cross(a, source[:, 2] - source[:, 0])
            b = np.cross(b, target[:, 2] - target[:, 0])
            norms = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
            valid = norms > 1.e-12
            plane = np.where(valid, np.degrees(np.arctan2(np.linalg.norm(np.cross(a,b),axis=1),
                             np.abs(np.einsum("ij,ij->i",a,b)))), np.nan)
    return {"position_A": position, "axis_deg": axis, "plane_deg": plane}


def accepted(source, target, tolerances, *, return_metrics=False):
    source = np.asarray(source)
    values = metrics(source, target)
    mask = np.isfinite(values["position_A"]) & (values["position_A"] <= tolerances["position_A"])
    if source.shape[1] >= 2:
        mask &= np.isfinite(values["axis_deg"])
        if tolerances["axis_deg"] is not None:
            mask &= values["axis_deg"] <= tolerances["axis_deg"]
    if source.shape[1] == 3:
        mask &= np.isfinite(values["plane_deg"])
        if tolerances["plane_deg"] is not None:
            mask &= values["plane_deg"] <= tolerances["plane_deg"]
    return (mask, values) if return_metrics else mask


def scale_bounds(source):
    """Measured source lengths avoid assuming float32 virtual points are exact."""
    result = []
    for i in range(1, source.shape[1]):
        norms = np.linalg.norm(source[:, i].astype(float) - source[:, 0].astype(float), axis=1)
        result.append((float(norms.min()), float(norms.max())))
    return result


def conservative_rmsd(targets, tolerances, source_bounds):
    """A proven outer radius for the old centroid grid and Euclidean kernel.

    If center error <= e and axis angle <= a, the axis-point displacement is
    bounded by e + |r-s| + 2 min(r,s) sin(a/2). The in-plane point is bounded
    by e + r+s, since its sign is physically arbitrary. The RMS of these
    point bounds encloses every accepted frame; the old centroid inequality
    therefore remains valid. Bounds use measured source lengths, not an
    assumed unit length. The plane tolerance refines only the exact test.
    """
    targets = np.asarray(targets, dtype=float)
    if targets.ndim == 2:
        targets = targets[None]
    e = tolerances["position_A"]
    squares = e * e
    if targets.shape[1] >= 2:
        lengths = np.linalg.norm(targets[:, 1] - targets[:, 0], axis=1)
        qmin, qmax = float(lengths.min()), float(lengths.max())
        smin, smax = source_bounds[0]
        angle = 180. if tolerances["axis_deg"] is None else tolerances["axis_deg"]
        displacement = max(abs(smax-qmin), abs(qmax-smin)) + 2*min(smax, qmax)*math.sin(math.radians(angle)/2)
        squares += (e + displacement) ** 2
    if targets.shape[1] == 3:
        qmax = float(np.linalg.norm(targets[:, 2] - targets[:, 0], axis=1).max())
        squares += (e + source_bounds[1][1] + qmax) ** 2
    return float(np.nextafter(math.sqrt(squares / targets.shape[1]), math.inf))


def descriptor_evidence(definition):
    policy = definition.get("matching_tolerances")
    evidence = {}
    if policy is not None:
        evidence.update(chemical_compatibility={"predicate": "exact_role_signature", "passed": True},
                        typed_tolerances=policy, max_frame_rmsd_A=None,
                        distance_metric="virtual_frame_point_RMSD_diagnostic_only",
                        matching_predicate="center_distance_and_directed_axis_and_unsigned_plane_normal")
    return evidence
