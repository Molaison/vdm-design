"""Unified canonical COMBS + PL coordinate frame, taxonomy, and query layer."""
from __future__ import annotations

from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from . import file_sha256 as _sha256_file
from .typed_geometry import validate_tolerances

CELL = 0.5


def cell_code(cells: np.ndarray) -> np.ndarray:
    shifted = cells.astype(np.int64) + 2**20
    if np.any((shifted < 0) | (shifted >= 2**21)):
        raise ValueError("coordinates outside the spatial index domain")
    return (shifted[:, 0] << 42) + (shifted[:, 1] << 21) + shifted[:, 2]


def schema_key(mapping: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(
        [mapping["represent_name"], mapping["correspond_resname"], mapping["correspond_names"]],
        separators=(",", ":"),
    ).encode()).hexdigest()


CANONICAL_COORDS_DECIMALS = 3
IDEAL_ALA_ATOM_ORDER = ("N", "CA", "C")
UNIFIED_CATALOG_FORMAT = "vdm-unified-catalog-v1"
UNIFIED_CATALOG_FORMAT_V2 = "vdm-unified-catalog-v2"
SUPPORTED_UNIFIED_CATALOG_FORMATS = frozenset({
    UNIFIED_CATALOG_FORMAT,
    UNIFIED_CATALOG_FORMAT_V2,
})

SOURCE_TIER_DIRECT = "direct_vdm"
SOURCE_TIER_GOAL = "goal_conformer"

SOURCE_CHANNEL_COMBS = "COMBS"
SOURCE_CHANNEL_PL_EXACT = "PL_exact"
SOURCE_CHANNEL_PL_TYPED = "PL_typed"
SOURCE_CHANNEL_COMBS_GOAL = "COMBS_goal"

DIRECT_CHANNELS = frozenset({
    SOURCE_CHANNEL_COMBS,
    SOURCE_CHANNEL_PL_EXACT,
    SOURCE_CHANNEL_PL_TYPED,
})
GOAL_CHANNELS = frozenset({SOURCE_CHANNEL_COMBS_GOAL})

CHANNEL_CODES = {
    SOURCE_CHANNEL_COMBS: 0,
    SOURCE_CHANNEL_PL_EXACT: 1,
    SOURCE_CHANNEL_PL_TYPED: 2,
}
CODE_TO_CHANNEL = {code: name for name, code in CHANNEL_CODES.items()}

# Canonical ideal-alanine N, CA, C coordinates from COMBS ideal_alanine_bb_only.pkl.
_IDEAL_ALA_FALLBACK = np.array(
    [
        [1.458816, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [-0.551309, -1.419729, 0.0],
    ],
    dtype=np.float64,
)


def quantize_coordinates(
    coords: Any,
    decimals: int = CANONICAL_COORDS_DECIMALS,
) -> np.ndarray:
    """Return float64 shape (-1, 3) rounded to `decimals` with -0.0 normalized to +0.0."""
    if decimals < 0:
        raise ValueError("decimals must be nonnegative")
    raw = np.asarray(coords, dtype=np.float64)
    if raw.size == 0:
        return np.empty((0, 3), dtype=np.float64)
    if raw.ndim == 1:
        if raw.shape[0] % 3 != 0:
            raise ValueError("coordinate array length must be a multiple of 3")
        arr = raw.reshape(-1, 3)
    elif raw.shape[-1] == 3:
        arr = raw.reshape(-1, 3)
    else:
        raise ValueError(f"expected coordinate shape (..., 3), got {raw.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("non-finite coordinates cannot be quantized")
    scale = float(10 ** int(decimals))
    scaled = arr * scale
    rounded = np.rint(scaled) / scale
    # Break binary float ties identically to Python/C "%.{decimals}f" formatting.
    ties = np.abs(scaled - np.floor(scaled) - 0.5) <= np.spacing(np.abs(scaled))
    if np.any(ties):
        fmt = f"%.{int(decimals)}f"
        rounded = rounded.copy()
        rounded[ties] = np.array([float(fmt % float(v)) for v in arr[ties]], dtype=np.float64)
    rounded = np.ascontiguousarray(rounded, dtype=np.float64)
    rounded[rounded == 0.0] = 0.0
    return rounded


def canonical_backbone_frame(
    n_xyz: Sequence[float],
    ca_xyz: Sequence[float],
    c_xyz: Sequence[float],
) -> Tuple[np.ndarray, np.ndarray]:
    """Build explicit CA-origin orthonormal frame from named (N, CA, C) coordinates.

    origin = CA
    x = unit(C - CA)
    y = unit((N - CA) - proj_x(N - CA))
    z = x x y

    World-to-local: local = (world - origin) @ rot
    Local-to-world: world = local @ rot.T + origin
    """
    n_pt = np.asarray(n_xyz, dtype=np.float64)
    ca_pt = np.asarray(ca_xyz, dtype=np.float64)
    c_pt = np.asarray(c_xyz, dtype=np.float64)
    if n_pt.shape != (3,) or ca_pt.shape != (3,) or c_pt.shape != (3,):
        raise ValueError("backbone atom coordinates must each have shape (3,)")
    if not (np.isfinite(n_pt).all() and np.isfinite(ca_pt).all() and np.isfinite(c_pt).all()):
        raise ValueError("backbone atom coordinates must be finite")

    v_c = c_pt - ca_pt
    norm_c = float(np.linalg.norm(v_c))
    if norm_c <= 1e-8:
        raise ValueError("degenerate backbone: CA and C coincide")
    x = v_c / norm_c

    v_n = n_pt - ca_pt
    norm_n = float(np.linalg.norm(v_n))
    if norm_n <= 1e-8:
        raise ValueError("degenerate backbone: CA and N coincide")
    y_raw = v_n - np.dot(v_n, x) * x
    norm_y = float(np.linalg.norm(y_raw))
    if norm_y <= 1e-8 or (norm_y / norm_n) <= 1e-6:
        raise ValueError("degenerate backbone: N, CA, C are collinear")
    y = y_raw / norm_y
    z = np.cross(x, y)
    rot = np.ascontiguousarray(np.column_stack([x, y, z]), dtype=np.float64)
    origin = np.ascontiguousarray(ca_pt, dtype=np.float64)
    return origin, rot


def canonical_backbone_from_dict(
    atom_map: Mapping[str, Sequence[float]],
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract N, CA, C explicitly by atom name and construct the canonical frame."""
    missing = [name for name in IDEAL_ALA_ATOM_ORDER if name not in atom_map]
    if missing:
        raise ValueError(f"incomplete backbone atom map, missing: {missing}")
    return canonical_backbone_frame(atom_map["N"], atom_map["CA"], atom_map["C"])


def ideal_ala_coords_ordered() -> np.ndarray:
    """Return COMBS ideal-alanine (N, CA, C) coordinates in explicit N, CA, C order."""
    try:
        from .pack_conformers import ideal_frame
        coords = np.asarray(ideal_frame(), dtype=np.float64)
        if coords.shape == (3, 3) and np.isfinite(coords).all():
            return coords
    except Exception:
        pass
    return _IDEAL_ALA_FALLBACK.copy()


def ideal_ala_to_canonical_transform() -> Tuple[np.ndarray, np.ndarray]:
    """Return (origin_ideal, rot_ideal) mapping COMBS ideal-Ala local coords to canonical frame.

    p_canonical = (p_combs - origin_ideal) @ rot_ideal
    p_combs = p_canonical @ rot_ideal.T + origin_ideal
    """
    ideal = ideal_ala_coords_ordered()
    return canonical_backbone_frame(ideal[0], ideal[1], ideal[2])


def classify_source_channel(
    cg: Optional[str],
    cg_map_key: Optional[str],
    provenance: Optional[Mapping[str, Any]] = None,
) -> Tuple[str, str]:
    """Classify a placement into (source_tier, source_channel)."""
    if isinstance(provenance, Mapping):
        tier = provenance.get("source_tier")
        channel = provenance.get("source_channel")
        if tier in (SOURCE_TIER_DIRECT, SOURCE_TIER_GOAL) and channel in (DIRECT_CHANNELS | GOAL_CHANNELS):
            return str(tier), str(channel)

        search_channel = provenance.get("search_channel")
        if search_channel == "goal_conformer":
            return SOURCE_TIER_GOAL, SOURCE_CHANNEL_COMBS_GOAL
        if search_channel == "exact_radius2":
            return SOURCE_TIER_DIRECT, SOURCE_CHANNEL_PL_EXACT
        if search_channel == "typed_contact_frame":
            return SOURCE_TIER_DIRECT, SOURCE_CHANNEL_PL_TYPED

        source_type = provenance.get("source_type")
        if source_type == "COMBS_goal":
            return SOURCE_TIER_GOAL, SOURCE_CHANNEL_COMBS_GOAL
        if source_type == "COMBS":
            if provenance.get("score_domain") == "unscored_goal":
                return SOURCE_TIER_GOAL, SOURCE_CHANNEL_COMBS_GOAL
            return SOURCE_TIER_DIRECT, SOURCE_CHANNEL_COMBS
        if source_type == "protein_ligand":
            if provenance.get("role_signature") or "role_" in str(cg_map_key or ""):
                return SOURCE_TIER_DIRECT, SOURCE_CHANNEL_PL_TYPED
            return SOURCE_TIER_DIRECT, SOURCE_CHANNEL_PL_EXACT

    cg_str = str(cg or "")
    key_str = str(cg_map_key or "")
    if key_str == "goal" or key_str.startswith("GOAL_") or cg_str.startswith("goal:"):
        return SOURCE_TIER_GOAL, SOURCE_CHANNEL_COMBS_GOAL
    if cg_str.startswith("PL:") or key_str.startswith("PL_"):
        if "role_" in key_str:
            return SOURCE_TIER_DIRECT, SOURCE_CHANNEL_PL_TYPED
        return SOURCE_TIER_DIRECT, SOURCE_CHANNEL_PL_EXACT
    return SOURCE_TIER_DIRECT, SOURCE_CHANNEL_COMBS


@dataclass
class UnifiedHit:
    """Normalized vdM hit across COMBS, PL_exact, and PL_typed channels."""
    source_tier: str
    source_channel: str
    aa: str
    sidechain_names: Tuple[str, ...]
    world_xyz: np.ndarray
    rmsd: float
    c_score: Optional[float]
    support_count: Optional[int]
    support_unit: Optional[str]
    source_phi: Optional[float]
    source_psi: Optional[float]
    source_dssp: Optional[str]
    provenance: Dict[str, Any]


def normalize_aa(value):
    from Bio.SeqUtils import seq1
    value = str(value).strip().upper()
    aa = seq1(value) if len(value) == 3 else value
    if len(aa) != 1 or aa not in "ACDEFGHIKLMNPQRSTVWY":
        raise ValueError(f"invalid amino acid filter: {value}")
    return aa


def _aa_filter(values):
    if values is None:
        return None
    return {normalize_aa(v) for v in ([values] if isinstance(values, str) else values)}


def _permutations(automorphisms, count):
    identity = list(range(count))
    if automorphisms is None:
        return [identity]
    permutations = []
    for perm in automorphisms:
        values = np.asarray(perm)
        if values.dtype.kind not in "iu" or values.shape != (count,) or sorted(values.tolist()) != identity:
            raise ValueError("each automorphism must be a permutation of all descriptor points")
        permutations.append(values.tolist())
    if not permutations:
        raise ValueError("missing automorphism permutation")
    return permutations


def _deferred_source(catalog, digest, part):
    return dict(deferred_source_catalog=str(catalog), library_sha=digest,
                part_file=part["file"], part_sha256=part["sha256"])


def _coarse_sse(dssp: Optional[str]) -> str:
    val = (dssp or "").strip()
    if val in ("H", "G", "I"):
        return "H"
    if val in ("E", "B"):
        return "E"
    return "L"


def _angle_within(value: Optional[float], target: Optional[float], tol: float) -> bool:
    if target is None:
        return True
    if value is None or not np.isfinite(value):
        return False
    diff = abs((float(value) - float(target) + 180.0) % 360.0 - 180.0)
    return diff <= float(tol)


def _passes_backbone_gate(
    phi: Optional[float],
    psi: Optional[float],
    dssp: Optional[str],
    backbone_gate: Optional[Mapping[str, Any]],
) -> bool:
    if not backbone_gate:
        return True
    if backbone_gate.get("use_dssp", True) and backbone_gate.get("sse") is not None:
        if _coarse_sse(dssp) != str(backbone_gate["sse"]):
            return False
    tol = float(backbone_gate.get("tol_deg", 35.0))
    if not _angle_within(phi, backbone_gate.get("phi"), tol):
        return False
    if not _angle_within(psi, backbone_gate.get("psi"), tol):
        return False
    return True


def _resolve_frame(
    residue_or_frame: Union[Mapping[str, Any], Tuple[np.ndarray, np.ndarray]],
) -> Tuple[np.ndarray, np.ndarray]:
    if isinstance(residue_or_frame, Mapping):
        if "backbone_named" in residue_or_frame:
            return canonical_backbone_from_dict(residue_or_frame["backbone_named"])
        return canonical_backbone_from_dict(residue_or_frame)
    origin, rot = residue_or_frame
    origin = np.asarray(origin, dtype=np.float64)
    rot = np.asarray(rot, dtype=np.float64)
    if origin.shape != (3,) or rot.shape != (3, 3):
        raise ValueError("residue_frame must be (origin[3], rot[3,3])")
    return origin, rot


def _spatial_query_entry(
    cells: np.ndarray,
    descriptors: np.ndarray,
    target_local: np.ndarray,
    cutoff: float,
    cell_size: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact cell-grid radius search returning sorted (local_row_ids, rmsds)."""
    target = np.asarray(target_local, dtype=np.float64).reshape(-1, 3)
    if not np.isfinite(target).all() or not np.isfinite(cutoff) or cutoff < 0.0:
        raise ValueError("invalid query target or cutoff")
    if len(descriptors) == 0 or len(cells) == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    if descriptors.shape[1:] != target.shape:
        raise ValueError("descriptor point count mismatch")
    n_atoms = target.shape[0]
    exact_radius = np.sqrt(float(n_atoms)) * float(cutoff)
    center = target.mean(axis=0)
    delta = float(cutoff) + 1e-8
    lo = np.floor((center - delta) / cell_size).astype(np.int64)
    hi = np.floor((center + delta) / cell_size).astype(np.int64)
    shape = hi - lo + 1
    bins = np.indices(tuple(shape)).reshape(3, -1).T + lo
    codes = cell_code(bins)
    keys = cells[:, 0]
    found = np.searchsorted(keys, codes)
    valid = found < len(keys)
    matched_cells = found[valid][keys[found[valid]] == codes[valid]]
    if len(matched_cells) == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    candidate_slices = [np.arange(int(cells[c, 1]), int(cells[c, 2]), dtype=np.int64) for c in matched_cells]
    ids = np.concatenate(candidate_slices)
    diff = (descriptors[ids].astype(np.float64) - target).reshape(len(ids), -1)
    dists = np.sqrt(np.einsum("ij,ij->i", diff, diff))
    keep = np.flatnonzero(dists <= exact_radius)
    if len(keep) == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    keep = keep[np.argsort(ids[keep])]
    return ids[keep], dists[keep] / np.sqrt(float(n_atoms))


class _PreparedCoordinates(dict):
    """Validated once per parent, including bound external anchors."""


def prepare_coordinates(ligand, cg_mappings, pl_groups, structure_path):
    from .pl_catalog import _query_coordinates
    groups = dict(pl_groups or {})
    names = set(groups.get("atom_names", ()))
    for mapping in (cg_mappings or {}).values():
        names.update(mapping["lgd_sel"])
    for group in groups.get("groups", ()):
        names.update(group["atom_names"])
        for spec in group.get("role_frames", ()):
            names.update(spec[key] for key in ("center_atom", "base_atom", "plane_atom") if spec.get(key))
    groups["atom_names"] = sorted(names.difference(groups.get("external_anchors", {})))
    return _PreparedCoordinates(_query_coordinates(groups, ligand, structure_path))


class _ResidueQueries:
    def query_residue(
        self,
        residue_frame: Union[Mapping[str, Any], Tuple[np.ndarray, np.ndarray]],
        ligand_coords: Mapping[str, Sequence[float]],
        *,
        cg_mappings: Optional[Mapping[Any, Mapping[str, Any]]] = None,
        pl_groups: Optional[Mapping[str, Any]] = None,
        rmsd: float = 0.50,
        frame_rmsd: float = 0.50,
        source_channels: str = "all",
        structure_path=None,
        pl_backbone_gate="none",
        pl_backbone_filter=None,
        residue_id=0,
        backbone_gate: Optional[Mapping[str, Any]] = None,
        aa_filter_by_cg: Optional[Mapping[str, Iterable[str]]] = None,
        hbond_only: bool = False,
        typed_tolerances: Optional[Mapping[str, Any]] = None,
    ) -> List[UnifiedHit]:
        from .pl_catalog import descriptor_points, materialize_pl_source
        if source_channels not in {"all", "combs_exact", "combs"}:
            raise ValueError("invalid source channels")
        if pl_backbone_gate not in {"none", "phi_psi", "phi_psi_ss"}:
            raise ValueError("invalid PL backbone gate")
        if source_channels == "combs":
            pl_groups = None
        if not isinstance(ligand_coords, _PreparedCoordinates):
            ligand_coords = prepare_coordinates(ligand_coords, cg_mappings, pl_groups, structure_path)
        if pl_groups and pl_backbone_gate != "none":
            if pl_backbone_filter is None:
                from .pl_backbone import BackboneFilter
                if structure_path is None or not isinstance(residue_frame, Mapping):
                    raise ValueError("PL backbone gate requires the parent structure and residue identity")
                pl_backbone_filter = BackboneFilter(pl_backbone_gate, structure_path, [residue_frame])
                residue_id = 0
            if pl_backbone_filter.mode != pl_backbone_gate:
                raise ValueError("PL backbone filter mode mismatch")

        decisions = {}

        def accepted(hit):
            if pl_backbone_gate == "none":
                return True
            key = (hit.provenance["part_file"], hit.provenance["observation_id"])
            if key not in decisions:
                source = materialize_pl_source(hit.provenance, strict=True)["source"]
                decisions[key] = pl_backbone_filter.accepts(source, residue_id)
            return decisions[key]

        hits: List[UnifiedHit] = []
        if cg_mappings:
            for cg_id, mapping in sorted(cg_mappings.items(), key=lambda kv: str(kv[0])):
                cg_name = mapping["cg"]
                pts = np.asarray([ligand_coords[atom] for atom in mapping["lgd_sel"]], dtype=np.float64)
                aa_f = aa_filter_by_cg.get(cg_name) if aa_filter_by_cg else None
                for h in self.query_combs(
                    cg_name,
                    mapping,
                    pts,
                    residue_frame,
                    rmsd=rmsd,
                    backbone_gate=backbone_gate,
                    aa_filter=aa_f,
                    hbond_only=hbond_only,
                ):
                    h.provenance["cg_id"] = list(cg_id) if isinstance(cg_id, (list, tuple)) else cg_id
                    h.provenance["ligand_atoms"] = list(mapping["lgd_sel"])
                    hits.append(h)

        if pl_groups:
            for gid, group in enumerate(pl_groups.get("groups", [])):
                pts = np.asarray([ligand_coords[atom] for atom in group["atom_names"]], dtype=np.float64)
                for h in self.query_exact(
                    group["chemistry_signature"],
                    pts,
                    residue_frame,
                    automorphisms=group.get("automorphisms"),
                    rmsd=rmsd,
                ):
                    h.provenance["group_id"] = gid
                    h.provenance["ligand_atoms"] = list(group["atom_names"])
                    if accepted(h):
                        hits.append(h)
                if source_channels == "all":
                    best = {}
                    for spec in group.get("role_frames", []):
                        rpts = descriptor_points(spec, ligand_coords)
                        for h in self.query_typed(
                            spec["role_signature"],
                            rpts,
                            residue_frame,
                            rmsd=frame_rmsd,
                            typed_tolerances=typed_tolerances,
                        ):
                            h.provenance["group_id"] = gid
                            h.provenance["ligand_atoms"] = list(group["atom_names"])
                            oid = h.provenance["observation_id"]
                            if oid not in best or h.rmsd < best[oid].rmsd:
                                h.provenance["query_frame_definition"] = spec
                                best[oid] = h
                    hits.extend(h for h in best.values() if accepted(h))
        return hits


class UnifiedCatalog(_ResidueQueries):
    """Reader and exact query engine for compiled `vdm-unified-catalog-v1` directories."""

    def __init__(self, directory: Union[str, Path], *, validate_checksums: bool = True):
        self.directory = Path(directory).resolve()
        manifest_path = self.directory / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"missing unified catalog manifest: {manifest_path}")
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.manifest_sha256 = _sha256_file(manifest_path)
        fmt = self.manifest.get("format")
        ver = self.manifest.get("version")
        if fmt not in SUPPORTED_UNIFIED_CATALOG_FORMATS:
            raise ValueError(f"unsupported unified catalog format: {fmt!r}")
        if (fmt == UNIFIED_CATALOG_FORMAT and ver not in (None, 1)) or (
            fmt == UNIFIED_CATALOG_FORMAT_V2 and ver != 2
        ):
            raise ValueError(
                f"unsupported unified catalog version {ver!r} for format {fmt!r}"
            )
        self.cell_size = float(self.manifest.get("cell_size_A", CELL))
        self.sidechain_layouts: List[Tuple[str, Tuple[str, ...]]] = [
            (str(aa), tuple(str(n) for n in names))
            for aa, names in self.manifest.get("sidechain_layouts", [])
        ]
        self.entries: Dict[str, Dict[str, Any]] = dict(self.manifest.get("entries", {}))
        self._arrays: Dict[str, np.ndarray] = {}
        self._bytes: Dict[str, np.memmap] = {}
        self._validate_and_map(validate_checksums=validate_checksums)

    def _validate_and_map(self, *, validate_checksums: bool) -> None:
        files = self.manifest.get("files")
        if not isinstance(files, list) or not files:
            raise ValueError("unified catalog manifest missing file inventory")
        for item in files:
            rel = item["file"]
            path = self.directory / rel
            if not path.is_file():
                raise FileNotFoundError(f"unified catalog missing file: {path}")
            stat = path.stat()
            if stat.st_size != item["bytes"]:
                raise ValueError(f"unified catalog file size mismatch for {rel}")
            if (validate_checksums or path.suffix == ".bin") and _sha256_file(path) != item.get("sha256"):
                raise ValueError(f"unified catalog SHA-256 mismatch for {rel}")
            if path.suffix == ".npy":
                arr = np.load(path, mmap_mode="r", allow_pickle=False)
                if list(arr.shape) != item["shape"] or str(arr.dtype) != item["dtype"]:
                    raise ValueError(
                        f"unified catalog array metadata mismatch for {rel}: "
                        f"expected ({item['shape']}, {item['dtype']}), got ({list(arr.shape)}, {arr.dtype})"
                    )
                self._arrays[path.stem] = arr
            elif path.suffix == ".bin":
                self._bytes[path.stem] = (
                    np.memmap(path, mode="r", dtype=np.uint8) if stat.st_size > 0
                    else np.empty(0, dtype=np.uint8)
                )

        required = (
            "descriptor_xyz", "descriptor_obs", "descriptor_frame", "cells",
            "obs_channel", "obs_layout", "obs_sc_offsets", "obs_sc_xyz",
            "obs_aa", "obs_c_score", "obs_support_count",
            "obs_phi", "obs_psi", "obs_dssp", "obs_hbond",
            "obs_id_offsets", "obs_contact_offsets",
        )
        missing = [name for name in required if name not in self._arrays]
        if missing:
            raise ValueError(f"unified catalog missing required arrays: {missing}")

        n_obs = len(self._arrays["obs_channel"])
        length_checked = [
            "obs_layout", "obs_aa", "obs_c_score", "obs_support_count",
            "obs_phi", "obs_psi", "obs_dssp", "obs_hbond",
        ]
        if "obs_pdb_id" in self._arrays:
            length_checked.append("obs_pdb_id")
        for name in length_checked:
            if len(self._arrays[name]) != n_obs:
                raise ValueError(f"unified catalog length mismatch in {name}")
        for name in ("obs_id_bytes", "obs_contact_bytes"):
            if name not in self._bytes:
                raise ValueError(f"unified catalog missing required binary {name}.bin")
        for prefix, values in (("obs_sc", self._arrays["obs_sc_xyz"]),
                               ("obs_id", self._bytes["obs_id_bytes"]),
                               ("obs_contact", self._bytes["obs_contact_bytes"])):
            offsets = self._arrays[prefix + "_offsets"]
            if (offsets.shape != (n_obs + 1,) or offsets.dtype.kind not in "iu" or
                    offsets[0] != 0 or offsets[-1] != len(values) or np.any(offsets[1:] < offsets[:-1])):
                raise ValueError(f"invalid unified catalog offsets for {prefix}")

    def _obs_id(self, oid: int) -> str:
        offsets = self._arrays["obs_id_offsets"]
        lo, hi = int(offsets[oid]), int(offsets[oid + 1])
        return self._bytes["obs_id_bytes"][lo:hi].tobytes().decode("utf-8")

    def _obs_contact(self, oid: int) -> Dict[str, Any]:
        offsets = self._arrays["obs_contact_offsets"]
        lo, hi = int(offsets[oid]), int(offsets[oid + 1])
        if hi <= lo:
            return {}
        return json.loads(self._bytes["obs_contact_bytes"][lo:hi].tobytes().decode("utf-8"))

    def _build_hit(
        self,
        oid: int,
        channel: str,
        rmsd: float,
        origin: np.ndarray,
        rot: np.ndarray,
        entry: Mapping[str, Any],
        extra_provenance: Optional[Dict[str, Any]] = None,
    ) -> UnifiedHit:
        layout_idx = int(self._arrays["obs_layout"][oid])
        aa, sc_names = self.sidechain_layouts[layout_idx]
        lo = int(self._arrays["obs_sc_offsets"][oid])
        hi = int(self._arrays["obs_sc_offsets"][oid + 1])
        local_sc = np.asarray(self._arrays["obs_sc_xyz"][lo:hi], dtype=np.float64).reshape(len(sc_names), 3)
        world_sc = quantize_coordinates(local_sc @ rot.T + origin) if len(sc_names) else np.empty((0, 3), dtype=np.float64)

        raw_score = float(self._arrays["obs_c_score"][oid])
        c_score = raw_score if np.isfinite(raw_score) else None
        raw_phi = float(self._arrays["obs_phi"][oid])
        src_phi = raw_phi if np.isfinite(raw_phi) else None
        raw_psi = float(self._arrays["obs_psi"][oid])
        src_psi = raw_psi if np.isfinite(raw_psi) else None
        src_dssp = str(self._arrays["obs_dssp"][oid]).strip() or None
        pdb_arr = self._arrays.get("obs_pdb_id")
        pdb_id = str(pdb_arr[oid]).strip() or None if pdb_arr is not None else None
        obs_id = self._obs_id(oid)
        contact_info = self._obs_contact(oid)

        support_map = entry.get("support") or {}
        raw_sup = int(self._arrays["obs_support_count"][oid])
        entry_pdb_support = int(support_map[aa]) if aa in support_map else None
        if raw_sup >= 0:
            support_count = raw_sup
        elif entry_pdb_support is not None:
            support_count = entry_pdb_support
        else:
            support_count = None

        if channel == SOURCE_CHANNEL_COMBS:
            support_unit = None
        elif raw_sup >= 0:
            support_unit = "cluster_size_0.5A"
        elif channel == SOURCE_CHANNEL_PL_EXACT:
            support_unit = "distinct_PDB_per_chemistry_and_AA"
        else:
            support_unit = "distinct_PDB_per_role_and_AA"

        prov: Dict[str, Any] = {
            "source_tier": SOURCE_TIER_DIRECT,
            "source_channel": channel,
            "observation_id": obs_id,
            "coordinate_frame": "CA-origin-orthonormal-NCA-C",
            "unified_catalog_sha256": self.manifest_sha256,
        }
        if raw_sup >= 0 and entry_pdb_support is not None:
            prov["entry_pdb_support"] = entry_pdb_support
        if channel != SOURCE_CHANNEL_COMBS and "source_part" in contact_info:
            source = self.manifest["sources"]["pl"]
            part = source["parts"][contact_info["source_part"]]
            prov.update(_deferred_source(source["pl_catalog"], source["build_sha256"], part))
        if pdb_id is not None:
            prov["pdb_id"] = pdb_id
        if contact_info:
            prov["contact_annotation"] = contact_info
        if src_phi is not None:
            prov["source_phi"] = src_phi
        if src_psi is not None:
            prov["source_psi"] = src_psi
        if src_dssp is not None:
            prov["source_dssp"] = src_dssp
        if extra_provenance:
            prov.update(extra_provenance)

        return UnifiedHit(
            source_tier=SOURCE_TIER_DIRECT,
            source_channel=channel,
            aa=aa,
            sidechain_names=sc_names,
            world_xyz=world_sc,
            rmsd=float(rmsd),
            c_score=c_score,
            support_count=support_count,
            support_unit=support_unit,
            source_phi=src_phi,
            source_psi=src_psi,
            source_dssp=src_dssp,
            provenance=prov,
        )

    def _entry_arrays(self, entry: Mapping[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        count = int(entry["count"])
        width = int(entry["width"])
        n_atoms = width // 3
        xyz_start = int(entry["xyz_start"])
        row_start = int(entry["row_start"])
        cell_start = int(entry["cell_start"])
        cell_count = int(entry["cell_count"])
        descs = self._arrays["descriptor_xyz"][xyz_start:xyz_start + count * width].reshape(count, n_atoms, 3)
        obs = self._arrays["descriptor_obs"][row_start:row_start + count]
        frames = self._arrays["descriptor_frame"][row_start:row_start + count]
        cells = self._arrays["cells"][cell_start:cell_start + cell_count]
        return descs, obs, frames, cells

    def query_combs(
        self,
        cg_name: str,
        schema_key_or_mapping: Union[str, Mapping[str, Any]],
        world_points: np.ndarray,
        residue_frame: Union[Mapping[str, Any], Tuple[np.ndarray, np.ndarray]],
        *,
        rmsd: float = 0.50,
        backbone_gate: Optional[Mapping[str, Any]] = None,
        aa_filter: Optional[Iterable[str]] = None,
        hbond_only: bool = False,
    ) -> List[UnifiedHit]:
        if isinstance(schema_key_or_mapping, Mapping):
            if "lgd_sel" in schema_key_or_mapping and len(schema_key_or_mapping["lgd_sel"]) != len(schema_key_or_mapping["correspond_names"]):
                raise ValueError("ligand and library ordered contact atoms differ in length")
            skey = schema_key(schema_key_or_mapping)
        else:
            skey = str(schema_key_or_mapping)
        entry_key = f"{SOURCE_CHANNEL_COMBS}:{cg_name}:{skey}"
        entry = self.entries.get(entry_key)
        if entry is None:
            return []
        origin, rot = _resolve_frame(residue_frame)
        pts = np.asarray(world_points, dtype=np.float64).reshape(-1, 3)
        if pts.size != int(entry["width"]):
            raise ValueError("COMBS query atom count does not match entry schema")
        local_q = (pts - origin) @ rot
        descs, obs_arr, _frames, cells = self._entry_arrays(entry)
        row_ids, rmsds = _spatial_query_entry(cells, descs, local_q, rmsd, self.cell_size)
        allowed_aa = _aa_filter(aa_filter)
        hits: List[UnifiedHit] = []
        for idx, dist in zip(row_ids.tolist(), rmsds.tolist()):
            oid = int(obs_arr[idx])
            aa = str(self._arrays["obs_aa"][oid])
            if allowed_aa is not None and aa not in allowed_aa:
                continue
            if hbond_only and not bool(self._arrays["obs_hbond"][oid]):
                continue
            phi_v = float(self._arrays["obs_phi"][oid])
            psi_v = float(self._arrays["obs_psi"][oid])
            dssp_v = str(self._arrays["obs_dssp"][oid]).strip() or None
            if not _passes_backbone_gate(
                phi_v if np.isfinite(phi_v) else None,
                psi_v if np.isfinite(psi_v) else None,
                dssp_v,
                backbone_gate,
            ):
                continue
            hits.append(
                self._build_hit(
                    oid,
                    SOURCE_CHANNEL_COMBS,
                    dist,
                    origin,
                    rot,
                    entry,
                    extra_provenance={
                        "source_type": "COMBS",
                        "score_domain": "combs_bb_ind",
                        "cg": cg_name,
                        "schema_key": skey,
                    },
                )
            )
        hits.sort(key=lambda h: (h.provenance["observation_id"], h.rmsd))
        return hits

    def query_exact(
        self,
        signature: str,
        world_points: np.ndarray,
        residue_frame: Union[Mapping[str, Any], Tuple[np.ndarray, np.ndarray]],
        *,
        automorphisms: Optional[Sequence[Sequence[int]]] = None,
        rmsd: float = 0.50,
    ) -> List[UnifiedHit]:
        entry_key = f"{SOURCE_CHANNEL_PL_EXACT}:{signature}"
        entry = self.entries.get(entry_key)
        if entry is None:
            return []
        origin, rot = _resolve_frame(residue_frame)
        pts = np.asarray(world_points, dtype=np.float64).reshape(-1, 3)
        if pts.size != int(entry["width"]):
            raise ValueError("PL_exact query atom count does not match entry width")
        local_base = (pts - origin) @ rot
        perms = _permutations(automorphisms, len(pts))
        descs, obs_arr, _frames, cells = self._entry_arrays(entry)

        best: Dict[int, Tuple[float, int, int]] = {}
        for perm_idx, perm in enumerate(perms):
            local_q = local_base[np.asarray(perm, dtype=int)]
            row_ids, rmsds = _spatial_query_entry(cells, descs, local_q, rmsd, self.cell_size)
            for idx, dist in zip(row_ids.tolist(), rmsds.tolist()):
                oid = int(obs_arr[idx])
                if oid not in best:
                    best[oid] = (dist, perm_idx, 1)
                else:
                    prev_d, prev_p, mult = best[oid]
                    if dist < prev_d:
                        best[oid] = (dist, perm_idx, mult + 1)
                    else:
                        best[oid] = (prev_d, prev_p, mult + 1)

        hits: List[UnifiedHit] = []
        for oid, (dist, perm_idx, mult) in best.items():
            hits.append(
                self._build_hit(
                    oid,
                    SOURCE_CHANNEL_PL_EXACT,
                    dist,
                    origin,
                    rot,
                    entry,
                    extra_provenance={
                        "source_type": "protein_ligand",
                        "catalog_source_type": "PL",
                        "score_domain": "unscored_pl",
                        "search_channel": "exact_radius2",
                        "chemistry_signature": signature,
                        "matched_automorphism": list(perms[perm_idx]),
                        "matched_symmetry_count": mult,
                    },
                )
            )
        hits.sort(key=lambda h: (h.provenance["observation_id"], h.rmsd))
        return hits

    def query_typed(
        self,
        role_signature: str,
        world_points: np.ndarray,
        residue_frame: Union[Mapping[str, Any], Tuple[np.ndarray, np.ndarray]],
        *,
        rmsd: float = 0.50,
        typed_tolerances: Optional[Mapping[str, Any]] = None,
    ) -> List[UnifiedHit]:
        typed_tolerances = validate_tolerances(typed_tolerances)
        entry_key = f"{SOURCE_CHANNEL_PL_TYPED}:{role_signature}"
        entry = self.entries.get(entry_key)
        if entry is None:
            return []
        origin, rot = _resolve_frame(residue_frame)
        pts = np.asarray(world_points, dtype=np.float64).reshape(-1, 3)
        if pts.size != int(entry["width"]):
            raise ValueError("PL_typed query point count does not match entry width")
        local_q = (pts - origin) @ rot
        descs, obs_arr, frames_arr, cells = self._entry_arrays(entry)

        cutoff = float(rmsd)
        if typed_tolerances is not None:
            from .typed_geometry import conservative_rmsd, scale_bounds, accepted
            cutoff = float(conservative_rmsd(local_q, typed_tolerances, scale_bounds(descs)))
        row_ids, rmsds = _spatial_query_entry(cells, descs, local_q, cutoff, self.cell_size)
        if typed_tolerances is not None and len(row_ids):
            from .typed_geometry import accepted
            ok = accepted(descs[row_ids], local_q, typed_tolerances)
            row_ids, rmsds = row_ids[ok], rmsds[ok]

        best: Dict[int, Tuple[float, int]] = {}
        for idx, dist in zip(row_ids.tolist(), rmsds.tolist()):
            oid = int(obs_arr[idx])
            fid = int(frames_arr[idx])
            if oid not in best or (dist, fid) < best[oid]:
                best[oid] = (dist, fid)

        hits: List[UnifiedHit] = []
        for oid, (dist, fid) in best.items():
            hits.append(
                self._build_hit(
                    oid,
                    SOURCE_CHANNEL_PL_TYPED,
                    dist,
                    origin,
                    rot,
                    entry,
                    extra_provenance={
                        "source_type": "protein_ligand",
                        "catalog_source_type": "PL",
                        "score_domain": "unscored_pl",
                        "search_channel": "typed_contact_frame",
                        "role_signature": role_signature,
                        "source_frame_id": fid,
                    },
                )
            )
        hits.sort(key=lambda h: (h.provenance["observation_id"], h.rmsd))
        return hits

class UnifiedQueryLayer(_ResidueQueries):
    """Facade transparently wrapping either one UnifiedCatalog or dual COMBS+PL catalogs."""

    def __init__(
        self,
        *,
        unified_catalog: Optional[Union[str, Path, UnifiedCatalog]] = None,
        compiled_catalog: Optional[Any] = None,
        vdm_database: Optional[Union[str, Path]] = None,
        pl_catalog: Optional[Union[str, Path]] = None,
        compiled_pl_catalog: Optional[Union[str, Path]] = None,
        validate_checksums: bool = True,
    ):
        self.unified: Optional[UnifiedCatalog] = None
        self.compiled_combs = None
        self.pl_catalog_dir: Optional[Path] = None
        self.pl_build: Optional[Dict[str, Any]] = None
        self.compiled_pl_dir: Optional[Path] = None
        self._spatial_pl = None
        self._combs_cg_cache: Dict[str, Any] = {}

        if unified_catalog is not None:
            self.unified = (
                unified_catalog
                if isinstance(unified_catalog, UnifiedCatalog)
                else UnifiedCatalog(unified_catalog, validate_checksums=validate_checksums)
            )
            return

        if compiled_catalog is not None:
            from .compiled_catalog import CompiledCatalog
            if isinstance(compiled_catalog, CompiledCatalog):
                self.compiled_combs = compiled_catalog
            else:
                if vdm_database is None:
                    raise ValueError("vdm_database is required when compiled_catalog is passed as a path")
                self.compiled_combs = CompiledCatalog(compiled_catalog, vdm_database)

        if pl_catalog is not None:
            self.pl_catalog_dir = Path(pl_catalog).resolve()
            self.pl_digest = _sha256_file(self.pl_catalog_dir / "build.json")
            self.pl_build = json.loads((self.pl_catalog_dir / "build.json").read_text(encoding="utf-8"))
        if compiled_pl_catalog is not None:
            self.compiled_pl_dir = Path(compiled_pl_catalog).resolve()

    @property
    def is_unified(self) -> bool:
        return self.unified is not None

    def _get_spatial_pl(self):
        if self._spatial_pl is None and self.compiled_pl_dir is not None and self.pl_catalog_dir is not None:
            from .compile_pl_index import FORMAT
            from .pl_spatial import SpatialPL
            self._spatial_pl = SpatialPL(self.compiled_pl_dir, self.pl_catalog_dir, self.pl_build, FORMAT, None)
        return self._spatial_pl

    def _get_compiled_cg(self, cg_name: str):
        if cg_name not in self._combs_cg_cache:
            self._combs_cg_cache[cg_name] = self.compiled_combs.cg(cg_name)
        return self._combs_cg_cache[cg_name]

    def query_combs(
        self,
        cg_name: str,
        schema_key_or_mapping: Union[str, Mapping[str, Any]],
        world_points: np.ndarray,
        residue_frame: Union[Mapping[str, Any], Tuple[np.ndarray, np.ndarray]],
        *,
        rmsd: float = 0.50,
        backbone_gate: Optional[Mapping[str, Any]] = None,
        aa_filter: Optional[Iterable[str]] = None,
        hbond_only: bool = False,
    ) -> List[UnifiedHit]:
        if self.unified is not None:
            return self.unified.query_combs(
                cg_name,
                schema_key_or_mapping,
                world_points,
                residue_frame,
                rmsd=rmsd,
                backbone_gate=backbone_gate,
                aa_filter=aa_filter,
                hbond_only=hbond_only,
            )
        if self.compiled_combs is None or cg_name not in self.compiled_combs.manifest.get("cgs", {}):
            return []

        from Bio.SeqUtils import seq1
        canonical_aa = frozenset("ACDEFGHIKLMNPQRSTVWY")
        mainchain_atoms = {"N", "CA", "C", "O", "OXT"}

        if isinstance(schema_key_or_mapping, Mapping):
            if "lgd_sel" in schema_key_or_mapping and len(schema_key_or_mapping["lgd_sel"]) != len(schema_key_or_mapping["correspond_names"]):
                raise ValueError("ligand and library ordered contact atoms differ in length")
            skey = schema_key(schema_key_or_mapping)
        else:
            skey = str(schema_key_or_mapping)

        cg = self._get_compiled_cg(cg_name)
        if skey not in cg.metadata.get("schemas", {}):
            return []

        origin, rot = _resolve_frame(residue_frame)
        origin_ideal, rot_ideal = ideal_ala_to_canonical_transform()
        pts = np.asarray(world_points, dtype=np.float64).reshape(-1, 3)
        local_canon = (pts - origin) @ rot
        local_combs = local_canon @ rot_ideal.T + origin_ideal

        descs = np.asarray(cg.array(skey + ".descriptors"), dtype=np.float64)
        motif_ids = cg.array(skey + ".motif_ids")
        if pts.shape[0] != descs.shape[1]:
            raise ValueError("COMBS query atom count does not match compiled schema")

        diff = (descs - local_combs[None, :, :]).reshape(len(descs), -1)
        dists = np.sqrt(np.einsum("ij,ij->i", diff, diff))
        exact_radius = np.sqrt(float(pts.shape[0])) * float(rmsd)
        keep = np.flatnonzero(dists <= exact_radius)
        allowed_aa = _aa_filter(aa_filter)

        hits: List[UnifiedHit] = []
        for idx in keep.tolist():
            mid = int(motif_ids[idx])
            dist = float(dists[idx] / np.sqrt(float(pts.shape[0])))
            key = cg.key(mid)
            lo, hi = int(cg.array("offsets")[mid]), int(cg.array("offsets")[mid + 1])
            chains = np.asarray(cg.dictionaries["chain"])[cg.array("chain")[lo:hi]]
            resnums = cg.array("resnum")[lo:hi]
            center_mask = (chains == "X") & (resnums == 10)
            center_idx = np.flatnonzero(center_mask)
            if len(center_idx) == 0:
                continue
            resnames = np.asarray(cg.dictionaries["resname"])[cg.array("resname")[lo:hi]]
            aa_3 = str(resnames[center_idx[0]])
            try:
                aa = seq1(aa_3)
            except Exception:
                continue
            if aa not in canonical_aa:
                continue
            if allowed_aa is not None and aa not in allowed_aa:
                continue
            hbonds = cg.array("hbond")[lo:hi]
            if hbond_only and not bool(np.any(hbonds)):
                continue

            phis = cg.array("phi")[lo:hi][center_idx]
            psis = cg.array("psi")[lo:hi][center_idx]
            dssps = np.asarray(cg.dictionaries["dssp"])[cg.array("dssp")[lo:hi][center_idx]]
            phi_v = float(phis[0]) if len(phis) and np.isfinite(phis[0]) else None
            psi_v = float(psis[0]) if len(psis) and np.isfinite(psis[0]) else None
            dssp_v = str(dssps[0]).strip() or None if len(dssps) else None
            if not _passes_backbone_gate(phi_v, psi_v, dssp_v, backbone_gate):
                continue

            atom_names = np.asarray(cg.dictionaries["name"])[cg.array("name")[lo:hi]]
            coords_all = np.asarray(cg.array("coords")[lo:hi], dtype=np.float64)
            sc_entries = []
            for ci in center_idx.tolist():
                aname = str(atom_names[ci])
                if aname in mainchain_atoms or aname.lstrip("0123456789").startswith(("H", "D")):
                    continue
                sc_entries.append((aname, coords_all[ci]))
            sc_entries.sort(key=lambda item: item[0])
            sc_names = tuple(item[0] for item in sc_entries)
            if sc_entries:
                local_sc_combs = np.stack([item[1] for item in sc_entries])
                local_sc_canon = (local_sc_combs - origin_ideal) @ rot_ideal
                world_sc = quantize_coordinates(local_sc_canon @ rot.T + origin)
            else:
                world_sc = np.empty((0, 3), dtype=np.float64)

            c_score = float(cg.array("score")[mid])
            obs_id = "_".join(str(x) for x in key)
            prov: Dict[str, Any] = {
                "source_tier": SOURCE_TIER_DIRECT,
                "source_channel": SOURCE_CHANNEL_COMBS,
                "observation_id": obs_id,
                "source_type": "COMBS",
                "score_domain": "combs_bb_ind",
                "cg": cg_name,
                "schema_key": skey,
                "coordinate_frame": "CA-origin-orthonormal-NCA-C",
            }
            if phi_v is not None:
                prov["source_phi"] = phi_v
            if psi_v is not None:
                prov["source_psi"] = psi_v
            if dssp_v is not None:
                prov["source_dssp"] = dssp_v

            hits.append(
                UnifiedHit(
                    source_tier=SOURCE_TIER_DIRECT,
                    source_channel=SOURCE_CHANNEL_COMBS,
                    aa=aa,
                    sidechain_names=sc_names,
                    world_xyz=world_sc,
                    rmsd=dist,
                    c_score=c_score if np.isfinite(c_score) else None,
                    support_count=None,
                    support_unit=None,
                    source_phi=phi_v,
                    source_psi=psi_v,
                    source_dssp=dssp_v,
                    provenance=prov,
                )
            )
        hits.sort(key=lambda h: (h.provenance["observation_id"], h.rmsd))
        return hits

    def query_exact(
        self,
        signature: str,
        world_points: np.ndarray,
        residue_frame: Union[Mapping[str, Any], Tuple[np.ndarray, np.ndarray]],
        *,
        automorphisms: Optional[Sequence[Sequence[int]]] = None,
        rmsd: float = 0.50,
    ) -> List[UnifiedHit]:
        if self.unified is not None:
            return self.unified.query_exact(
                signature, world_points, residue_frame, automorphisms=automorphisms, rmsd=rmsd
            )
        if self.pl_catalog_dir is None or self.pl_build is None:
            return []
        origin, rot = _resolve_frame(residue_frame)
        pts = np.asarray(world_points, dtype=np.float64).reshape(-1, 3)
        local_base = (pts - origin) @ rot
        perms = _permutations(automorphisms, len(pts))
        spatial = self._get_spatial_pl()
        if spatial is not None:
            return self._query_spatial_pl_exact(spatial, signature, local_base, perms, origin, rot, rmsd)
        return self._query_raw_pl_exact(signature, local_base, perms, origin, rot, rmsd)

    def _query_spatial_pl_exact(self, spatial, signature, local_base, perms, origin, rot, rmsd):
        key = "e" + signature
        entry = spatial.manifest["entries"].get(key)
        if entry is None:
            return []
        width = int(entry["width"])
        count = int(entry["count"])
        n_atoms = width // 3
        xyz_start = int(entry["xyz_start"])
        row_start = int(entry["row_start"])
        cell_start = int(entry["cell_start"])
        cell_count = int(entry["cell_count"])
        descs = np.asarray(spatial.coordinates[xyz_start:xyz_start + count * width]).reshape(count, n_atoms, 3)
        rows = np.asarray(spatial.rows[row_start:row_start + count])
        cells = np.asarray(spatial.cells[cell_start:cell_start + cell_count])

        best: Dict[int, Tuple[float, int, int]] = {}
        for perm_idx, perm in enumerate(perms):
            local_q = local_base[np.asarray(perm, dtype=int)]
            rids, rmsds = _spatial_query_entry(cells, descs, local_q, rmsd, spatial.cell_size)
            for idx, dist in zip(rids.tolist(), rmsds.tolist()):
                oid = int(rows[idx]["obs"])
                if oid not in best:
                    best[oid] = (dist, perm_idx, 1)
                else:
                    prev_d, prev_p, mult = best[oid]
                    best[oid] = (dist, perm_idx, mult + 1) if dist < prev_d else (prev_d, prev_p, mult + 1)

        hits: List[UnifiedHit] = []
        for oid, (dist, perm_idx, mult) in best.items():
            obs_id = spatial.observations[oid]["key"].tobytes().hex()
            aa, raw_names, local_sc = spatial.sidechain(oid)
            order = np.argsort(raw_names)
            sc_names = tuple(raw_names[i] for i in order)
            world_sc = (
                quantize_coordinates(np.asarray(local_sc, dtype=np.float64)[order] @ rot.T + origin)
                if len(sc_names) else np.empty((0, 3), dtype=np.float64)
            )
            support_count = int(entry["support"][aa]) if aa in entry.get("support", {}) else None
            hits.append(
                UnifiedHit(
                    source_tier=SOURCE_TIER_DIRECT,
                    source_channel=SOURCE_CHANNEL_PL_EXACT,
                    aa=aa,
                    sidechain_names=sc_names,
                    world_xyz=world_sc,
                    rmsd=float(dist),
                    c_score=None,
                    support_count=support_count,
                    support_unit="distinct_PDB_per_chemistry_and_AA",
                    source_phi=None,
                    source_psi=None,
                    source_dssp=None,
                    provenance={
                        "source_tier": SOURCE_TIER_DIRECT,
                        "source_channel": SOURCE_CHANNEL_PL_EXACT,
                        "source_type": "protein_ligand",
                        "catalog_source_type": "PL",
                        "score_domain": "unscored_pl",
                        "search_channel": "exact_radius2",
                        **_deferred_source(self.pl_catalog_dir, self.pl_digest,
                                           self.pl_build["parts"][int(spatial.observations[oid]["part"])]),
                        "observation_id": obs_id,
                        "chemistry_signature": signature,
                        "matched_automorphism": list(perms[perm_idx]),
                        "matched_symmetry_count": mult,
                        "coordinate_frame": "CA-origin-orthonormal-NCA-C",
                    },
                )
            )
        hits.sort(key=lambda h: (h.provenance["observation_id"], h.rmsd))
        return hits

    def _query_raw_pl_exact(self, signature, local_base, perms, origin, rot, rmsd):
        support = defaultdict(set)
        for part in self.pl_build["parts"]:
            with closing(sqlite3.connect((self.pl_catalog_dir / part["file"]).as_uri() + "?mode=ro", uri=True)) as db:
                db.row_factory = sqlite3.Row
                for row in db.execute(
                    "SELECT DISTINCT aa,json_extract(source,'$.pdb_id') AS pdb FROM observations WHERE chemistry_signature=?",
                    (signature,),
                ):
                    support[row["aa"]].add(row["pdb"])

        hits: List[UnifiedHit] = []
        exact_radius = np.sqrt(float(len(local_base))) * float(rmsd)
        for part in self.pl_build["parts"]:
            with closing(sqlite3.connect((self.pl_catalog_dir / part["file"]).as_uri() + "?mode=ro", uri=True)) as db:
                db.row_factory = sqlite3.Row
                rows = db.execute(
                    "SELECT * FROM observations WHERE chemistry_signature=? ORDER BY observation_id",
                    (signature,),
                ).fetchall()
                if not rows:
                    continue
                descs = np.stack([np.frombuffer(r["fragment_xyz"], dtype="<f4").reshape(-1, 3) for r in rows]).astype(np.float64)
                if descs.shape[1:] != local_base.shape:
                    raise ValueError("PL_exact descriptor point count mismatch")
                best: Dict[int, Tuple[float, int, int]] = {}
                for perm_idx, perm in enumerate(perms):
                    local_q = local_base[np.asarray(perm, dtype=int)]
                    diff = (descs - local_q[None, :, :]).reshape(len(descs), -1)
                    dists = np.sqrt(np.einsum("ij,ij->i", diff, diff))
                    for idx in np.flatnonzero(dists <= exact_radius).tolist():
                        dist = float(dists[idx] / np.sqrt(float(len(local_base))))
                        if idx not in best:
                            best[idx] = (dist, perm_idx, 1)
                        else:
                            prev_d, prev_p, mult = best[idx]
                            best[idx] = (dist, perm_idx, mult + 1) if dist < prev_d else (prev_d, prev_p, mult + 1)
                for idx, (dist, perm_idx, mult) in best.items():
                    row = rows[idx]
                    aa = row["aa"]
                    raw_names = json.loads(row["sidechain_names"])
                    order = np.argsort(raw_names)
                    sc_names = tuple(raw_names[i] for i in order)
                    local_sc = np.frombuffer(row["sidechain_xyz"], dtype="<f4").reshape(-1, 3).astype(np.float64)
                    world_sc = (
                        quantize_coordinates(local_sc[order] @ rot.T + origin)
                        if len(sc_names) else np.empty((0, 3), dtype=np.float64)
                    )
                    src = json.loads(row["source"])
                    hits.append(
                        UnifiedHit(
                            source_tier=SOURCE_TIER_DIRECT,
                            source_channel=SOURCE_CHANNEL_PL_EXACT,
                            aa=aa,
                            sidechain_names=sc_names,
                            world_xyz=world_sc,
                            rmsd=dist,
                            c_score=None,
                            support_count=len(support[aa]),
                            support_unit="distinct_PDB_per_chemistry_and_AA",
                            source_phi=None,
                            source_psi=None,
                            source_dssp=None,
                            provenance={
                                "source_tier": SOURCE_TIER_DIRECT,
                                "source_channel": SOURCE_CHANNEL_PL_EXACT,
                                "source_type": "protein_ligand",
                                "catalog_source_type": "PL",
                                "score_domain": "unscored_pl",
                                "search_channel": "exact_radius2",
                                "observation_id": row["observation_id"],
                                **_deferred_source(self.pl_catalog_dir, self.pl_digest, part),
                                "pdb_id": src.get("pdb_id"),
                                "chemistry_signature": signature,
                                "matched_automorphism": list(perms[perm_idx]),
                                "matched_symmetry_count": mult,
                                "coordinate_frame": "CA-origin-orthonormal-NCA-C",
                            },
                        )
                    )
        hits.sort(key=lambda h: (h.provenance["observation_id"], h.rmsd))
        return hits

    def query_typed(
        self,
        role_signature: str,
        world_points: np.ndarray,
        residue_frame: Union[Mapping[str, Any], Tuple[np.ndarray, np.ndarray]],
        *,
        rmsd: float = 0.50,
        typed_tolerances: Optional[Mapping[str, Any]] = None,
    ) -> List[UnifiedHit]:
        if self.unified is not None:
            return self.unified.query_typed(
                role_signature, world_points, residue_frame, rmsd=rmsd, typed_tolerances=typed_tolerances
            )
        if self.pl_catalog_dir is None or self.pl_build is None:
            return []
        origin, rot = _resolve_frame(residue_frame)
        pts = np.asarray(world_points, dtype=np.float64).reshape(-1, 3)
        typed_tolerances = validate_tolerances(typed_tolerances)
        local_q = (pts - origin) @ rot
        spatial = self._get_spatial_pl()
        if spatial is not None:
            return self._query_spatial_pl_typed(spatial, role_signature, local_q, origin, rot, rmsd, typed_tolerances)
        return self._query_raw_pl_typed(role_signature, local_q, origin, rot, rmsd, typed_tolerances)

    def _query_spatial_pl_typed(self, spatial, role_signature, local_q, origin, rot, rmsd, typed_tolerances):
        key = "r" + role_signature
        entry = spatial.manifest["entries"].get(key)
        if entry is None:
            return []
        width = int(entry["width"])
        count = int(entry["count"])
        n_atoms = width // 3
        xyz_start = int(entry["xyz_start"])
        row_start = int(entry["row_start"])
        cell_start = int(entry["cell_start"])
        cell_count = int(entry["cell_count"])
        descs = np.asarray(spatial.coordinates[xyz_start:xyz_start + count * width]).reshape(count, n_atoms, 3)
        rows = np.asarray(spatial.rows[row_start:row_start + count])
        cells = np.asarray(spatial.cells[cell_start:cell_start + cell_count])

        cutoff = float(rmsd)
        if typed_tolerances is not None:
            from .typed_geometry import conservative_rmsd, scale_bounds, accepted
            cutoff = float(conservative_rmsd(local_q, typed_tolerances, scale_bounds(descs)))
        rids, rmsds = _spatial_query_entry(cells, descs, local_q, cutoff, spatial.cell_size)
        if typed_tolerances is not None and len(rids):
            from .typed_geometry import accepted
            ok = accepted(descs[rids], local_q, typed_tolerances)
            rids, rmsds = rids[ok], rmsds[ok]

        best: Dict[int, Tuple[float, int]] = {}
        for idx, dist in zip(rids.tolist(), rmsds.tolist()):
            oid = int(rows[idx]["obs"])
            fid = int(rows[idx]["frame"])
            if oid not in best or (dist, fid) < best[oid]:
                best[oid] = (dist, fid)

        hits: List[UnifiedHit] = []
        for oid, (dist, fid) in best.items():
            obs_id = spatial.observations[oid]["key"].tobytes().hex()
            aa, raw_names, local_sc = spatial.sidechain(oid)
            order = np.argsort(raw_names)
            sc_names = tuple(raw_names[i] for i in order)
            world_sc = (
                quantize_coordinates(np.asarray(local_sc, dtype=np.float64)[order] @ rot.T + origin)
                if len(sc_names) else np.empty((0, 3), dtype=np.float64)
            )
            support_count = int(entry["support"][aa]) if aa in entry.get("support", {}) else None
            hits.append(
                UnifiedHit(
                    source_tier=SOURCE_TIER_DIRECT,
                    source_channel=SOURCE_CHANNEL_PL_TYPED,
                    aa=aa,
                    sidechain_names=sc_names,
                    world_xyz=world_sc,
                    rmsd=float(dist),
                    c_score=None,
                    support_count=support_count,
                    support_unit="distinct_PDB_per_role_and_AA",
                    source_phi=None,
                    source_psi=None,
                    source_dssp=None,
                    provenance={
                        "source_tier": SOURCE_TIER_DIRECT,
                        "source_channel": SOURCE_CHANNEL_PL_TYPED,
                        "source_type": "protein_ligand",
                        "catalog_source_type": "PL",
                        "score_domain": "unscored_pl",
                        "search_channel": "typed_contact_frame",
                        **_deferred_source(self.pl_catalog_dir, self.pl_digest,
                                           self.pl_build["parts"][int(spatial.observations[oid]["part"])]),
                        "observation_id": obs_id,
                        "role_signature": role_signature,
                        "source_frame_id": fid,
                        "coordinate_frame": "CA-origin-orthonormal-NCA-C",
                    },
                )
            )
        hits.sort(key=lambda h: (h.provenance["observation_id"], h.rmsd))
        return hits

    def _query_raw_pl_typed(self, role_signature, local_q, origin, rot, rmsd, typed_tolerances):
        support = defaultdict(set)
        for part in self.pl_build["parts"]:
            with closing(sqlite3.connect((self.pl_catalog_dir / part["file"]).as_uri() + "?mode=ro", uri=True)) as db:
                db.row_factory = sqlite3.Row
                for row in db.execute(
                    "SELECT DISTINCT r.aa,json_extract(o.source,'$.pdb_id') AS pdb "
                    "FROM role_frames r JOIN observations o USING(observation_id) WHERE role_signature=?",
                    (role_signature,),
                ):
                    support[row["aa"]].add(row["pdb"])

        hits: List[UnifiedHit] = []
        for part in self.pl_build["parts"]:
            with closing(sqlite3.connect((self.pl_catalog_dir / part["file"]).as_uri() + "?mode=ro", uri=True)) as db:
                db.row_factory = sqlite3.Row
                rows = db.execute(
                    "SELECT observation_id,frame_id,descriptor_xyz FROM role_frames "
                    "WHERE role_signature=? ORDER BY observation_id,frame_id",
                    (role_signature,),
                ).fetchall()
                if not rows:
                    continue
                descs = np.stack([np.frombuffer(r["descriptor_xyz"], dtype="<f4").reshape(-1, 3) for r in rows]).astype(np.float64)
                cutoff = float(rmsd)
                if typed_tolerances is not None:
                    from .typed_geometry import conservative_rmsd, scale_bounds, accepted
                    cutoff = float(conservative_rmsd(local_q, typed_tolerances, scale_bounds(descs)))
                diff = (descs - local_q[None, :, :]).reshape(len(descs), -1)
                dists = np.sqrt(np.einsum("ij,ij->i", diff, diff))
                inside = dists <= np.sqrt(float(len(local_q))) * cutoff
                if typed_tolerances is not None:
                    from .typed_geometry import accepted
                    inside &= accepted(descs, local_q, typed_tolerances)
                best: Dict[str, Tuple[float, int]] = {}
                for idx in np.flatnonzero(inside).tolist():
                    obs_id = rows[idx]["observation_id"]
                    fid = int(rows[idx]["frame_id"])
                    dist = float(dists[idx] / np.sqrt(float(len(local_q))))
                    if obs_id not in best or (dist, fid) < best[obs_id]:
                        best[obs_id] = (dist, fid)
                for obs_id, (dist, fid) in best.items():
                    row = db.execute("SELECT * FROM observations WHERE observation_id=?", (obs_id,)).fetchone()
                    aa = row["aa"]
                    raw_names = json.loads(row["sidechain_names"])
                    order = np.argsort(raw_names)
                    sc_names = tuple(raw_names[i] for i in order)
                    local_sc = np.frombuffer(row["sidechain_xyz"], dtype="<f4").reshape(-1, 3).astype(np.float64)
                    world_sc = (
                        quantize_coordinates(local_sc[order] @ rot.T + origin)
                        if len(sc_names) else np.empty((0, 3), dtype=np.float64)
                    )
                    src = json.loads(row["source"])
                    hits.append(
                        UnifiedHit(
                            source_tier=SOURCE_TIER_DIRECT,
                            source_channel=SOURCE_CHANNEL_PL_TYPED,
                            aa=aa,
                            sidechain_names=sc_names,
                            world_xyz=world_sc,
                            rmsd=dist,
                            c_score=None,
                            support_count=len(support[aa]),
                            support_unit="distinct_PDB_per_role_and_AA",
                            source_phi=None,
                            source_psi=None,
                            source_dssp=None,
                            provenance={
                                "source_tier": SOURCE_TIER_DIRECT,
                                "source_channel": SOURCE_CHANNEL_PL_TYPED,
                                "source_type": "protein_ligand",
                                "catalog_source_type": "PL",
                                "score_domain": "unscored_pl",
                                "search_channel": "typed_contact_frame",
                                "observation_id": obs_id,
                                **_deferred_source(self.pl_catalog_dir, self.pl_digest, part),
                                "pdb_id": src.get("pdb_id"),
                                "role_signature": role_signature,
                                "source_frame_id": fid,
                                "coordinate_frame": "CA-origin-orthonormal-NCA-C",
                            },
                        )
                    )
        hits.sort(key=lambda h: (h.provenance["observation_id"], h.rmsd))
        return hits
