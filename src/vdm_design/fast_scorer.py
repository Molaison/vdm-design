"""Zero-PyRosetta millisecond physical observer for vdM screening and admission.

Drop-in compatible with ``NativeObserver.request(preview=..., parent=...,
required_states=...)``. Uses pure Python, NumPy, and SciPy to perform:

1. Fixed-heavy-atom mmCIF/PDB parsing (preserving physical chain ordinals).
2. Explicit rigid + coordinate-ascent rotatable polar H placement (fixed heavy
   atoms, fixed HIS/HIS_D tautomers, no HNQ flips).
3. FastPhysical directional explicit-H geometry and compact radial/angular scoring.
4. Atom-typed split Lennard-Jones (``fa_atr`` + ``fa_rep``) with peptide and
   covalent CountPair exclusions and sidechain-to-all partitioning.
5. Full-complex Fibonacci Shrake-Rupley SASA and BUN audit compatible with
   ``diagnostics.compare_audits``.
"""
from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Mapping
from dataclasses import dataclass
from copy import copy, deepcopy
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import time
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from .diagnostics import BACKBONE
from .interaction_contract import AA3, ENERGY_SCHEMA, ENERGY_TOLERANCE_REU, PACKING_SURFACE_GAP_A, TERMINAL_VARIANTS
from .tier1_field import (
    ELEM_FALLBACK_TYPE as _T2_ELEM_FALLBACK_TYPE,
    NONPOLAR_H_TYPES as _T2_H_BEARING_TYPES,
    UA_H_SHELL_DELTA as _T2_UA_H_SHELL_DELTA,
    W_SOL as _T2_W_SOL,
    _LK_NORM as _T2_LK_NORM,
    ligand_rosetta_atom_type as _t2_ligand_rosetta_atom_type,
    lookup_rosetta_params as _t2_lookup_rosetta_params,
)

SCHEMA = "vdm.native_interaction_observation.v1"
FAST_ENERGY_SCHEMA = ENERGY_SCHEMA
FAST_SCOREFUNCTION = "fast_physical_v1"
FAST_SIDECHAIN_METHOD = "fast_physical_v1 sc_to_all"
FAST_HBOND_METHOD = (
    "FastPhysical directional explicit-H v1: -1.60*(1-t^2)^1.5 (t=HA deviation from ideal / "
    "distance to corresponding limit) * normalized DHA cosine * A2AH sine ramp to 125 deg; "
    "DHA>100, A2AD>=85, A2AH>85 deg; DA [2.2,3.9], HA (1.25,2.6), ideal 1.95 A; "
    "either atom S: DA [2.4,4.2], HA (1.5,3.0), ideal 2.35 A; HIS ND1 base mean(CG,CE1); "
    "best H per donor-acceptor, energy < cutoff"
)

FAST_WEIGHTS = {
    "fa_atr": 1.0,
    "fa_rep": 0.55,
    "hbond_sr": 1.0,
}

PAIR_CUTOFF_A = 6.0
LJ_SWITCH_START_A = 4.5
LJ_LINEAR_FRAC = 0.6
PEPTIDE_BOND_MAX_A = 1.85
DISULFIDE_MIN_A = 1.80
DISULFIDE_MAX_A = 2.25
COUNTPAIR_14_WEIGHT = 0.2

HB_MAX_DA_STD = 3.9
HB_MIN_DA_STD = 2.2
HB_MAX_HA_STD = 2.6
HB_IDEAL_HA_STD = 1.95
HB_MIN_HA_STD = 1.25

HB_MAX_DA_S = 4.2
HB_MIN_DA_S = 2.4
HB_MAX_HA_S = 3.0
HB_IDEAL_HA_S = 2.35
HB_MIN_HA_S = 1.50

HB_MIN_ANGLE_DHA_DEG = 100.0
HB_MIN_ANGLE_A2AD_DEG = 85.0
HB_MIN_ANGLE_A2AH_DEG = 85.0
HB_IDEAL_ANGLE_A2AH_DEG = 125.0
HB_WELL_DEPTH_REU = 1.60

HB_DA_REP_SCALE = 0.78
HB_DA_REP_MAX_SIGMA = 2.75
HB_HA_REP_SIGMA = 1.75

_COS_MIN_DHA = math.cos(math.radians(180.0 - HB_MIN_ANGLE_DHA_DEG))
_INV_ONE_MINUS_COS_MIN_DHA = 1.0 / (1.0 - _COS_MIN_DHA)
_RAD_TO_DEG = 180.0 / math.pi
_U_LIN_6 = (1.0 / LJ_LINEAR_FRAC) ** 6
_U_LIN_M1_SQ = (_U_LIN_6 - 1.0) ** 2
_U_LIN_SLOPE_FACTOR = -12.0 * _U_LIN_6 * (_U_LIN_6 - 1.0)

WATER_RESNAMES = frozenset({"HOH", "WAT", "DOD", "SOL"})
CANONICAL_RESNAMES = frozenset(AA3.values())
NON_POLYMER_H_ELEMENTS = frozenset({"H", "D"})

# Rosetta ref2015-like atom-typed LJ radii (r_min / 2, Angstrom) and well depths (kcal/mol).
LJ_PARAMS: dict[str, tuple[float, float]] = {
    "CAbb": (2.00, 0.048),
    "CObb": (1.92, 0.142),
    "OCbb": (1.50, 0.159),
    "Nbb": (1.75, 0.162),
    "Npro": (1.75, 0.162),
    "CH0": (1.98, 0.080),
    "CH1": (2.00, 0.048),
    "CH2": (2.00, 0.092),
    "CH3": (2.01, 0.179),
    "aroC": (2.00, 0.107),
    "CNH2": (1.92, 0.142),
    "COO": (1.92, 0.142),
    "NH2O": (1.75, 0.162),
    "Narg": (1.75, 0.162),
    "Nhis": (1.75, 0.162),
    "Nlys": (1.75, 0.162),
    "NtrR": (1.75, 0.162),
    "Ntrp": (1.75, 0.162),
    "OH": (1.55, 0.159),
    "ONH2": (1.50, 0.159),
    "OOC": (1.49, 0.210),
    "S": (1.96, 0.430),
    "SH1": (1.96, 0.430),
    "P": (2.05, 0.585),
    "F": (1.55, 0.135),
    "CL": (1.85, 0.300),
    "BR": (2.00, 0.380),
    "I": (2.15, 0.450),
    "Hpol": (0.95, 0.015),
}

ELEMENT_DEFAULT_LJ: dict[str, tuple[float, float]] = {
    "C": (1.98, 0.100),
    "N": (1.75, 0.162),
    "O": (1.55, 0.159),
    "S": (1.96, 0.430),
    "P": (2.05, 0.585),
    "F": (1.55, 0.135),
    "CL": (1.85, 0.300),
    "BR": (2.00, 0.380),
    "I": (2.15, 0.450),
    "H": (0.95, 0.015),
}

# Standard Bondi vdW radii used for atomic SASA.
VDW_RADII: dict[str, float] = {
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "S": 1.80,
    "P": 1.80,
    "F": 1.47,
    "CL": 1.75,
    "BR": 1.85,
    "I": 1.98,
    "SE": 1.90,
}

# Canonical 21 protein residue microstates matching native protein-roles.json.
# Each entry maps atom_name -> (element, atom_type, donor, acceptor, backbone).
_BB_STD: dict[str, tuple[str, str, bool, bool, bool]] = {
    "N": ("N", "Nbb", True, False, True),
    "CA": ("C", "CAbb", False, False, True),
    "C": ("C", "CObb", False, False, True),
    "O": ("O", "OCbb", False, True, True),
    "OXT": ("O", "OCbb", False, True, True),
}
_BB_PRO: dict[str, tuple[str, str, bool, bool, bool]] = {
    "N": ("N", "Npro", False, False, True),
    "CA": ("C", "CAbb", False, False, True),
    "C": ("C", "CObb", False, False, True),
    "O": ("O", "OCbb", False, True, True),
    "OXT": ("O", "OCbb", False, True, True),
}

CANONICAL_PROTEIN_STATES: dict[str, dict[str, tuple[str, str, bool, bool, bool]]] = {
    "ALA": {**_BB_STD, "CB": ("C", "CH3", False, False, False)},
    "CYS": {**_BB_STD, "CB": ("C", "CH2", False, False, False), "SG": ("S", "SH1", True, False, False)},
    "ASP": {**_BB_STD, "CB": ("C", "CH2", False, False, False), "CG": ("C", "COO", False, False, False),
            "OD1": ("O", "OOC", False, True, False), "OD2": ("O", "OOC", False, True, False)},
    "GLU": {**_BB_STD, "CB": ("C", "CH2", False, False, False), "CG": ("C", "CH2", False, False, False),
            "CD": ("C", "COO", False, False, False), "OE1": ("O", "OOC", False, True, False),
            "OE2": ("O", "OOC", False, True, False)},
    "PHE": {**_BB_STD, "CB": ("C", "CH2", False, False, False), "CG": ("C", "CH0", False, False, False),
            "CD1": ("C", "aroC", False, False, False), "CD2": ("C", "aroC", False, False, False),
            "CE1": ("C", "aroC", False, False, False), "CE2": ("C", "aroC", False, False, False),
            "CZ": ("C", "aroC", False, False, False)},
    "GLY": {**_BB_STD},
    "HIS": {**_BB_STD, "CB": ("C", "CH2", False, False, False), "CG": ("C", "CH0", False, False, False),
            "ND1": ("N", "Nhis", False, True, False), "CD2": ("C", "aroC", False, False, False),
            "CE1": ("C", "aroC", False, False, False), "NE2": ("N", "Ntrp", True, False, False)},
    "HIS_D": {**_BB_STD, "CB": ("C", "CH2", False, False, False), "CG": ("C", "CH0", False, False, False),
              "ND1": ("N", "Ntrp", True, False, False), "CD2": ("C", "aroC", False, False, False),
              "CE1": ("C", "aroC", False, False, False), "NE2": ("N", "Nhis", False, True, False)},
    "ILE": {**_BB_STD, "CB": ("C", "CH1", False, False, False), "CG1": ("C", "CH2", False, False, False),
            "CG2": ("C", "CH3", False, False, False), "CD1": ("C", "CH3", False, False, False)},
    "LYS": {**_BB_STD, "CB": ("C", "CH2", False, False, False), "CG": ("C", "CH2", False, False, False),
            "CD": ("C", "CH2", False, False, False), "CE": ("C", "CH2", False, False, False),
            "NZ": ("N", "Nlys", True, False, False)},
    "LEU": {**_BB_STD, "CB": ("C", "CH2", False, False, False), "CG": ("C", "CH1", False, False, False),
            "CD1": ("C", "CH3", False, False, False), "CD2": ("C", "CH3", False, False, False)},
    "MET": {**_BB_STD, "CB": ("C", "CH2", False, False, False), "CG": ("C", "CH2", False, False, False),
            "SD": ("S", "S", False, False, False), "CE": ("C", "CH3", False, False, False)},
    "ASN": {**_BB_STD, "CB": ("C", "CH2", False, False, False), "CG": ("C", "CNH2", False, False, False),
            "OD1": ("O", "ONH2", False, True, False), "ND2": ("N", "NH2O", True, False, False)},
    "PRO": {**_BB_PRO, "CB": ("C", "CH2", False, False, False), "CG": ("C", "CH2", False, False, False),
            "CD": ("C", "CH2", False, False, False)},
    "GLN": {**_BB_STD, "CB": ("C", "CH2", False, False, False), "CG": ("C", "CH2", False, False, False),
            "CD": ("C", "CNH2", False, False, False), "OE1": ("O", "ONH2", False, True, False),
            "NE2": ("N", "NH2O", True, False, False)},
    "ARG": {**_BB_STD, "CB": ("C", "CH2", False, False, False), "CG": ("C", "CH2", False, False, False),
            "CD": ("C", "CH2", False, False, False), "NE": ("N", "NtrR", True, False, False),
            "CZ": ("C", "aroC", False, False, False), "NH1": ("N", "Narg", True, False, False),
            "NH2": ("N", "Narg", True, False, False)},
    "SER": {**_BB_STD, "CB": ("C", "CH2", False, False, False), "OG": ("O", "OH", True, True, False)},
    "THR": {**_BB_STD, "CB": ("C", "CH1", False, False, False), "OG1": ("O", "OH", True, True, False),
            "CG2": ("C", "CH3", False, False, False)},
    "VAL": {**_BB_STD, "CB": ("C", "CH1", False, False, False), "CG1": ("C", "CH3", False, False, False),
            "CG2": ("C", "CH3", False, False, False)},
    "TRP": {**_BB_STD, "CB": ("C", "CH2", False, False, False), "CG": ("C", "CH0", False, False, False),
            "CD1": ("C", "aroC", False, False, False), "CD2": ("C", "CH0", False, False, False),
            "NE1": ("N", "Ntrp", True, False, False), "CE2": ("C", "CH0", False, False, False),
            "CE3": ("C", "aroC", False, False, False), "CZ2": ("C", "aroC", False, False, False),
            "CZ3": ("C", "aroC", False, False, False), "CH2": ("C", "aroC", False, False, False)},
    "TYR": {**_BB_STD, "CB": ("C", "CH2", False, False, False), "CG": ("C", "CH0", False, False, False),
            "CD1": ("C", "aroC", False, False, False), "CD2": ("C", "aroC", False, False, False),
            "CE1": ("C", "aroC", False, False, False), "CE2": ("C", "aroC", False, False, False),
            "CZ": ("C", "CH0", False, False, False), "OH": ("O", "OH", True, True, False)},
}


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def _file_identity(value: str | Path) -> dict[str, str]:
    path = Path(value).resolve(strict=True)
    if not path.is_file():
        raise ValueError(f"Expected a regular file: {path}")
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


FAST_WEIGHTS_SHA256 = _digest(FAST_WEIGHTS)
FAST_SCORER_POLICY = {
    "schema": "vdm.native_pair_energy_policy.v1",
    "scorefunction": FAST_SCOREFUNCTION,
    "pair_energy_scope": "weighted short-range 6.0 A pair graph (fa_atr + fa_rep + hbond_sr)",
    "numeric_tolerance_REU": ENERGY_TOLERANCE_REU,
    "polar_claim": "qualifying FastPhysical explicit-H directional H-bond edge and negative residue-pair energy",
    "donor_policy": "explicit H after heavy-bond substitution; internal gap amide H in N-CA-C plane",
    "disulfide_inference": "exclusive free SG pairs, 1.80-2.25 A, observed CB-SG-SG angles 80-135 deg",
    "new_repulsion": "reject pair above max(parent, 0) with increased weighted fa_rep",
    "packing_sidechain_terms": ["fa_atr", "fa_rep"],
    "packing_sidechain_partition": "fast_physical_v1 sidechain-to-all, including attached polar hydrogens",
    "packing_requires_negative_and_improved_sidechain_lj": True,
    "packing_requires_negative_residue_pair": True,
    "packing_requires_positive_joint_voxel_gain": True,
    "packing_heavy_contact_max_surface_gap_A": PACKING_SURFACE_GAP_A,
    "packing_contact_count_pair": "fast_physical_v1 CountPair eligible heavy-atom pairs",
    "packing_scope": "declared anchor; joint goals need at least one participating edited sidechain",
    "observed_pl_contact_scope": "actual ligand-chain contact, not original source atom-pair reproduction",
}
FAST_SCORER_POLICY_SHA256 = _digest(FAST_SCORER_POLICY)


def _fibonacci_sphere(count: int = 162) -> np.ndarray:
    idx = np.arange(count, dtype=float)
    theta = (np.pi * (3.0 - math.sqrt(5.0))) * idx
    z = 1.0 - (2.0 * idx + 1.0) / count
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    return np.column_stack((r * np.cos(theta), r * np.sin(theta), z))


_SASA_DIRECTIONS = _fibonacci_sphere(162)

# Fast pure-Python 3-tuple vector helpers (avoids NumPy dispatch overhead on 3-vectors).
Vec3 = tuple[float, float, float]


def _dist3(a: Vec3, b: Vec3) -> float:
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    dz = a[2] - b[2]
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def _sub3(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _mid3(a: Vec3, b: Vec3) -> Vec3:
    return (0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.5 * (a[2] + b[2]))


def _unit3(v: Vec3) -> Vec3 | None:
    n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if n < 1e-12:
        return None
    inv = 1.0 / n
    return (v[0] * inv, v[1] * inv, v[2] * inv)


def _dot3(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross3(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _angle_deg3(v1: Vec3, v2: Vec3) -> float:
    n1 = math.sqrt(v1[0] * v1[0] + v1[1] * v1[1] + v1[2] * v1[2])
    n2 = math.sqrt(v2[0] * v2[0] + v2[1] * v2[1] + v2[2] * v2[2])
    if n1 < 1e-12 or n2 < 1e-12:
        return 0.0
    c = (v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2]) / (n1 * n2)
    if c > 1.0:
        c = 1.0
    elif c < -1.0:
        c = -1.0
    return math.acos(c) * _RAD_TO_DEG


@dataclass
class _ResidueRecord:
    chain: str
    position: int  # 1-based physical chain ordinal
    resname: str
    residue_type: str
    seq_id: int
    ins_code: str
    is_polymer: bool
    atoms: dict[str, Vec3]
    elements: dict[str, str]
    atom_order: list[str]
    auth_chain: str = ""
    segment: int = 0
    hetero: bool = False
    n_terminal: bool = False

    @property
    def key(self) -> str:
        return f"{self.chain}:{self.position}"


@dataclass
class _ParsedStructure:
    residues: list[_ResidueRecord]
    by_key: dict[str, _ResidueRecord]
    index_by_key: dict[str, int]
    chains: list[str]
    chain_author_ids: dict[str, list[str]]
    source_bonds: list[tuple[tuple[str, int, str], tuple[str, int, str]]]
    heavy_atom_count: int


@dataclass
class _RotatableSite:
    res_idx: int
    donor_atom: str
    donor_xyz: Vec3
    axis: Vec3
    e1: Vec3
    e2: Vec3
    bond_len: float
    cos_t: float
    sin_t: float
    h_names: tuple[str, ...]
    multiplicity: int
    is_hydroxyl_acceptor: bool
    a2_heavy_xyz: Vec3 | None
    is_tyr_oh: bool
    current_phi: float = 0.0


@dataclass
class _CachedParent:
    structure: _ParsedStructure
    observation: dict[str, Any]
    sasa_by_site: dict[tuple[str, int, str], float]
    rotatable_phi_by_site: dict[tuple[int, str], float]
    rotatable_initial_shift: dict[tuple[int, str], float]
    hbonds_by_pair: dict[tuple[int, int], list[dict[str, Any]]]
    energy_row_by_pair: dict[tuple[int, int], dict[str, Any]]
    energy_base_row_by_pair: dict[tuple[int, int], dict[str, Any]]
    res_fingerprints: list[tuple]
    topology: tuple
    pair_weights: dict
    donor_to_h: list[dict[str, list[str]]]
    max_radius: float
    intra_adj: list[dict[str, list[str]]]
    donor_flags: list[dict[str, bool]]
    acceptor_flags: list[dict[str, bool]]
    is_bb_flags: list[dict[str, bool]]
    lj_params_by_res: list[dict[str, tuple[float, float]]]
    atom_types_by_res: list[dict[str, str]]
    sol_by_pair: dict[tuple[int, int], float]
    ua_rep_by_pair: dict[tuple[int, int], float]
    heavy_rep_by_pair: dict[tuple[int, int], float]


def _read_text(path: Path) -> str:
    if path.suffix.lower() == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            return handle.read()
    return path.read_text(encoding="utf-8")


def _clean_element(raw: str, atom_name: str) -> str:
    cleaned = "".join(ch for ch in raw.strip().upper() if ch.isalpha())
    if cleaned in VDW_RADII or cleaned in NON_POLYMER_H_ELEMENTS:
        return cleaned
    if cleaned:
        return cleaned
    name = "".join(ch for ch in atom_name.strip().upper() if ch.isalpha())
    if name.startswith(("CL", "BR", "SE")):
        return name[:2]
    return name[:1] or "C"


def _tokenize_cif_line(line: str) -> list[str]:
    if "'" not in line and '"' not in line:
        return line.split()
    tokens: list[str] = []
    n = len(line)
    i = 0
    while i < n:
        while i < n and line[i].isspace():
            i += 1
        if i >= n:
            break
        ch = line[i]
        if ch in ("'", '"'):
            quote = ch
            i += 1
            start = i
            while i < n and not (line[i] == quote and (i + 1 == n or line[i + 1].isspace())):
                i += 1
            tokens.append(line[start:i])
            i += 1
        else:
            start = i
            while i < n and not line[i].isspace():
                i += 1
            tokens.append(line[start:i])
    return tokens


def _parse_cif_loops(text: str) -> dict[str, tuple[list[str], list[list[str]]]]:
    """Fast extraction of ``_atom_site`` and ``_struct_conn`` mmCIF loops."""
    lines = text.splitlines()
    n = len(lines)
    i = 0
    loops: dict[str, tuple[list[str], list[list[str]]]] = {}
    wanted = ("_atom_site.", "_struct_conn.")
    while i < n:
        stripped = lines[i].strip()
        if stripped.startswith(wanted):
            # Single-row categories may be serialized as scalar tags.
            tokens = _tokenize_cif_line(stripped)
            if len(tokens) == 1:
                i += 1
                while i < n and (not lines[i].strip() or lines[i].lstrip().startswith("#")):
                    i += 1
                if i < n:
                    tokens.extend(_tokenize_cif_line(lines[i]))
            if len(tokens) < 2 or tokens[1].startswith("_"):
                raise ValueError(f"Missing mmCIF value for {tokens[0]}")
            prefix = tokens[0].split(".")[0] + "."
            cols, rows = loops.setdefault(prefix, ([], [[]]))
            cols.append(tokens[0])
            rows[0].append(tokens[1])
            i += 1
        elif stripped == "loop_":
            j = i + 1
            cols: list[str] = []
            while j < n:
                s = lines[j].strip()
                if s.startswith("_"):
                    cols.append(s)
                    j += 1
                elif not s or s.startswith("#"):
                    j += 1
                else:
                    break
            prefix = next((p for p in wanted if cols and cols[0].startswith(p)), None)
            if prefix is None:
                i = j
                continue
            ncols = len(cols)
            rows: list[list[str]] = []
            buf: list[str] = []
            while j < n:
                ln = lines[j]
                if not ln:
                    j += 1
                    continue
                first = ln[0]
                if first == "#":
                    break
                if first == ";":
                    parts = [ln[1:]]
                    j += 1
                    while j < n and not lines[j].startswith(";"):
                        parts.append(lines[j])
                        j += 1
                    buf.append("\n".join(parts))
                    j += 1
                    while len(buf) >= ncols:
                        rows.append(buf[:ncols])
                        buf = buf[ncols:]
                    continue
                if first in ("_", "l", "d", "s") and ln.lstrip().startswith(("_", "loop_", "data_", "save_", "stop_")):
                    break
                toks = ln.split() if ("'" not in ln and '"' not in ln) else _tokenize_cif_line(ln)
                if not buf and len(toks) == ncols:
                    rows.append(toks)
                else:
                    buf.extend(toks)
                    while len(buf) >= ncols:
                        rows.append(buf[:ncols])
                        buf = buf[ncols:]
                j += 1
            loops[prefix] = (cols, rows)
            i = j
        else:
            i += 1
    return loops


class _Model:
    """Collect model-one heavy atoms, then choose one conformer per residue."""

    def __init__(self):
        self.records = {}
        self.conformers = {}
        self.selected = {}

    def add(self, uid, chain, author, seq, ins, comp, hetero, segment,
            atom, elem, xyz, alt, occupancy, source):
        if not all(map(math.isfinite, xyz)) or not math.isfinite(occupancy):
            raise ValueError(f"Non-finite coordinate or occupancy at {uid}:{atom}")
        rec = self.records.get(uid)
        if rec is None:
            rec = _ResidueRecord(chain, 0, comp, comp, seq, ins,
                                 not hetero and comp in CANONICAL_RESNAMES,
                                 {}, {}, [], author, segment, hetero)
            self.records[uid] = rec
            self.conformers[uid] = {}
        elif rec.resname != comp:
            raise ValueError(f"Ambiguous residue identities at {uid}")
        group = self.conformers[uid].setdefault(alt, {})
        if atom in group:
            raise ValueError(f"Duplicate atom at {uid}:{atom} altloc {alt!r}")
        group[atom] = (elem, xyz, occupancy, source)

    def finish(self):
        chains = {}
        for uid, rec in self.records.items():
            variants = self.conformers[uid]
            shared = variants.pop("", {})
            if variants:
                # Blank-only atoms are common to all conformers. Blank copies
                # of alternate atoms compete as their own conformer.
                varying = set().union(*variants.values())
                blank = {a: shared.pop(a) for a in sorted(varying & shared.keys())}
                if blank:
                    variants[""] = blank
                if any(group.keys() != varying for group in variants.values()):
                    raise ValueError(f"Inconsistent altloc atom inventory at {uid}")
                def rank(alt):
                    return (-math.fsum(v[2] for v in variants[alt].values()), alt != "", alt != "A", alt)
                shared.update(variants[min(variants, key=rank)])
            for name, (elem, xyz, _, source) in shared.items():
                rec.atoms[name] = xyz
                rec.elements[name] = elem
                rec.atom_order.append(name)
                self.selected[source] = (rec, name)
            if not rec.is_polymer:
                # Keep donor optimization and pair summation independent of file order.
                rec.atom_order.sort()
            chains.setdefault(rec.chain, []).append(rec)
        residues = []
        for records in chains.values():
            # geometry._model_sequences counts canonical identities, skipping
            # waters and noncanonical hetero residues. Number the latter last.
            records.sort(key=lambda r: r.resname not in CANONICAL_RESNAMES)
            for ordinal, rec in enumerate(records, 1):
                rec.position = ordinal
                residues.append(rec)
        return _ParsedStructure(
            residues, {r.key: r for r in residues}, {r.key: i for i, r in enumerate(residues)},
            list(chains), {c: sorted({r.auth_chain for r in rs}) for c, rs in chains.items()},
            [], sum(len(r.atoms) for r in residues),
        )


def _unique_endpoint(matches, description):
    if len(matches) != 1:
        raise ValueError(f"Unresolved or ambiguous covalent endpoint: {description}")
    rec, atom = matches[0]
    return rec.chain, rec.position, atom


def _parse_mmcif(text: str) -> _ParsedStructure:
    loops = _parse_cif_loops(text)
    if "_atom_site." not in loops:
        raise ValueError("mmCIF file has no _atom_site loop")
    cols, rows = loops["_atom_site."]
    col_idx = {c: idx for idx, c in enumerate(cols)}

    def _col(*names: str) -> int | None:
        for name in names:
            if name in col_idx:
                return col_idx[name]
        return None

    c_group = _col("_atom_site.group_PDB")
    c_chain = _col("_atom_site.label_asym_id", "_atom_site.auth_asym_id")
    c_auth_chain = _col("_atom_site.auth_asym_id", "_atom_site.label_asym_id")
    c_seq = _col("_atom_site.label_seq_id", "_atom_site.auth_seq_id")
    c_auth_seq = _col("_atom_site.auth_seq_id", "_atom_site.label_seq_id")
    c_ins = _col("_atom_site.pdbx_PDB_ins_code")
    c_comp = _col("_atom_site.label_comp_id", "_atom_site.auth_comp_id")
    c_atom = _col("_atom_site.label_atom_id", "_atom_site.auth_atom_id")
    c_elem = _col("_atom_site.type_symbol")
    c_x = _col("_atom_site.Cartn_x")
    c_y = _col("_atom_site.Cartn_y")
    c_z = _col("_atom_site.Cartn_z")
    c_model = _col("_atom_site.pdbx_PDB_model_num")

    if any(c is None for c in (c_chain, c_comp, c_atom, c_x, c_y, c_z)):
        raise ValueError("mmCIF _atom_site loop is missing required columns")
    assert c_chain is not None and c_comp is not None and c_atom is not None
    assert c_x is not None and c_y is not None and c_z is not None

    c_alt = _col("_atom_site.label_alt_id", "_atom_site.auth_alt_id")
    c_occ = _col("_atom_site.occupancy")
    first_model = rows[0][c_model] if rows and c_model is not None else None
    model = _Model()
    for i, row in enumerate(rows):
        if c_model is not None and row[c_model] != first_model:
            continue
        comp, name = row[c_comp].upper(), row[c_atom]
        if comp in WATER_RESNAMES:
            continue
        raw = row[c_elem] if c_elem is not None else ""
        elem = raw if raw in VDW_RADII else _clean_element(raw, name)
        if elem in NON_POLYMER_H_ELEMENTS:
            continue
        chain = row[c_chain]
        author = row[c_auth_chain] if c_auth_chain is not None else chain
        label = row[c_seq] if c_seq is not None else "."
        auth = row[c_auth_seq] if c_auth_seq is not None else label
        ins = row[c_ins] if c_ins is not None and row[c_ins] not in (".", "?") else ""
        hetero = c_group is not None and row[c_group] == "HETATM"
        uid = chain, label, author, auth, ins, hetero
        seq = int(auth if auth not in ("?", ".") else label if label not in ("?", ".") else 1)
        alt = row[c_alt] if c_alt is not None and row[c_alt] not in (".", "?") else ""
        occ = float(row[c_occ]) if c_occ is not None and row[c_occ] not in (".", "?") else 1.0
        model.add(uid, chain, author, seq, ins, comp, hetero, 0, name, elem,
                  (float(row[c_x]), float(row[c_y]), float(row[c_z])), alt, occ, i)
    structure = model.finish()
    sc_cols, connections = loops.get("_struct_conn.", ([], []))
    for values in connections:
        conn = dict(zip(sc_cols, values))
        kind = conn.get("_struct_conn.conn_type_id", "").lower()
        if not kind.startswith(("covale", "disulf")):
            continue
        ends = []
        for p in (1, 2):
            criteria = []
            for namespace in ("label", "auth"):
                for field in ("asym_id", "seq_id", "comp_id", "atom_id"):
                    tag = f"{namespace}_{field}"
                    val = conn.get(f"_struct_conn.ptnr{p}_{tag}")
                    if val in (None, "?", "."):
                        continue
                    column = col_idx.get("_atom_site." + tag)
                    if column is None:
                        column = _col("_atom_site.label_" + field, "_atom_site.auth_" + field)
                    if column is None:
                        raise ValueError(f"Unresolved covalent endpoint field {tag}")
                    criteria.append((column, val))
            ins = conn.get(f"_struct_conn.pdbx_ptnr{p}_PDB_ins_code")
            alt = conn.get(f"_struct_conn.pdbx_ptnr{p}_label_alt_id")
            matches = [(rec, name) for i, (rec, name) in model.selected.items()
                       if (ins in (None, "?", ".") or rec.ins_code == ins)
                       and (alt in (None, "?", ".") or (c_alt is not None and rows[i][c_alt] == alt))
                       and all(rows[i][col] == val for col, val in criteria)]
            ends.append(_unique_endpoint(matches, criteria))
        structure.source_bonds.append(tuple(ends))
    return structure


def _parse_pdb(text: str) -> _ParsedStructure:
    model = _Model()
    links, conects = [], []
    skipped = set()
    segments = {}
    last_chain = ""
    finished = False
    for line in text.splitlines():
        kind = line[:6].strip()
        if kind == "ENDMDL":
            finished = True
        elif kind == "TER" and not finished:
            chain = line[21:22].strip() if len(line) > 21 and line[21].strip() else last_chain
            segments[chain] = segments.get(chain, 0) + 1
        elif kind in ("ATOM", "HETATM") and not finished:
            comp = line[17:20].strip().upper()
            name = line[12:16].strip()
            elem = _clean_element(line[76:78], name)
            serial = int(line[6:11]) if line[6:11].strip() else -(len(skipped) + 1)
            if comp in WATER_RESNAMES or elem in NON_POLYMER_H_ELEMENTS:
                skipped.add(serial)
                continue
            chain = last_chain = line[21:22].strip()
            seq, ins = int(line[22:26]), line[26:27].strip()
            segment = segments.get(chain, 0)
            hetero = kind == "HETATM"
            uid = chain, segment, seq, ins, hetero
            xyz = float(line[30:38]), float(line[38:46]), float(line[46:54])
            model.add(uid, chain, chain, seq, ins, comp, hetero, segment, name, elem, xyz,
                      line[16].strip(), float(line[54:60].strip() or 1), serial)
        elif kind == "LINK":
            links.append([(line[j+21:j+22].strip(), int(line[j+22:j+26]), line[j+26:j+27].strip(),
                           line[j+17:j+20].strip(), line[j+12:j+16].strip()) for j in (0, 30)])
        elif kind == "SSBOND":
            links.append([(line[j+15:j+16].strip(), int(line[j+17:j+21]), line[j+21:j+22].strip(),
                           "CYS", "SG") for j in (0, 14)])
        elif kind == "CONECT":
            ids = [int(line[j:j+5]) for j in range(6, 31, 5) if line[j:j+5].strip()]
            conects.extend((ids[0], other) for other in ids[1:])

    structure = model.finish()
    for link in links:
        ends = []
        for chain, seq, ins, comp, atom in link:
            matches = [(r, atom) for r in structure.residues if
                       (r.chain, r.seq_id, r.ins_code, r.resname) == (chain, seq, ins, comp) and atom in r.atoms]
            ends.append(_unique_endpoint(matches, link))
        structure.source_bonds.append(tuple(ends))
    for u, v in conects:
        if u in skipped or v in skipped:
            continue  # Water and source H are outside the rebuilt heavy model.
        if u not in model.selected or v not in model.selected:
            raise ValueError(f"Unresolved CONECT covalent endpoint: {u}, {v}")
        structure.source_bonds.append(tuple((r.chain, r.position, a) for r, a in
                                            (model.selected[u], model.selected[v])))
    return structure


def parse_structure(path: str | Path) -> _ParsedStructure:
    p = Path(path)
    text = _read_text(p)
    name_lower = p.name.lower()
    if name_lower.endswith((".cif", ".mmcif", ".cif.gz", ".mmcif.gz")):
        return _parse_mmcif(text)
    if name_lower.endswith((".pdb", ".ent", ".pdb.gz", ".ent.gz")):
        return _parse_pdb(text)
    if "_atom_site." in text:
        return _parse_mmcif(text)
    return _parse_pdb(text)


def _normalize_required_states(value: Mapping[str, str] | None) -> dict[str, str]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError("required_states must map physical CHAIN:ORDINAL to residue type")
    result: dict[str, str] = {}
    for key, state in value.items():
        if not isinstance(key, str) or not re.fullmatch(r"[^:\s]+:[1-9][0-9]*", key):
            raise ValueError(f"Invalid physical residue reference: {key!r}")
        if not isinstance(state, str) or not re.fullmatch(r"[A-Za-z0-9_]+(?::[A-Za-z0-9_]+)*", state):
            raise ValueError(f"Invalid residue type: {state!r}")
        parts = state.split(":")
        normalized = ":".join([parts[0]] + sorted(p for p in parts[1:] if p not in TERMINAL_VARIANTS))
        result[key] = normalized
    return result


def _load_protein_roles(
    protein_roles: str | Path | Mapping[str, Any] | None,
) -> tuple[dict[str, dict[str, tuple[str, str, bool, bool, bool]]], str]:
    if protein_roles is None:
        return CANONICAL_PROTEIN_STATES, _digest(CANONICAL_PROTEIN_STATES)
    if isinstance(protein_roles, (str, Path)):
        ident = _file_identity(protein_roles)
        raw = json.loads(Path(ident["path"]).read_text(encoding="utf-8"))
        sha = ident["sha256"]
    elif isinstance(protein_roles, Mapping):
        raw = dict(protein_roles)
        sha = _digest(raw)
    else:
        raise ValueError("protein_roles must be None, a path, or a mapping")

    table: dict[str, dict[str, tuple[str, str, bool, bool, bool]]] = {
        k: dict(v) for k, v in CANONICAL_PROTEIN_STATES.items()
    }
    for state in raw.get("states", ()):
        rtype = str(state["residue_type"])
        atoms = dict(table.get(rtype, {}))
        for atom in state.get("atoms", ()):
            atoms[str(atom["name"])] = (
                str(atom["element"]).upper(),
                str(atom.get("atom_type", atom["element"])),
                bool(atom["donor"]),
                bool(atom["acceptor"]),
                bool(atom.get("backbone", atom["name"] in BACKBONE)),
            )
        atoms.setdefault("OXT", ("O", "OCbb", False, True, True))
        table[rtype] = atoms
    return table, sha


def _extract_ligand_chemistry(raw: Mapping[str, Any]) -> dict[str, Any]:
    component = str(raw.get("component", "")).upper()
    atom_types = deepcopy(dict(raw.get("atom_types", {})))
    if not atom_types or set(atom_types) != set(raw.get("atom_names", atom_types)):
        raise ValueError(f"Incomplete ligand atom typing for {component}")
    for name, info in atom_types.items():
        if not isinstance(info, dict) or not info.get("element"):
            raise ValueError(f"Missing ligand chemistry for {component}:{name}")
        info["element"] = info["element"].upper()
        if info["element"] in {"N", "O", "S"} and not all(isinstance(info.get(k), bool) for k in ("donor", "acceptor")):
            raise ValueError(f"Missing ligand polar roles for {component}:{name}")
        for field in ("hydrogens", "heavy_degree"):
            if field in info and (type(info[field]) is not int or info[field] < 0):
                raise ValueError(f"Invalid ligand {field} at {component}:{name}")
        if "hybridization" in info:
            hybrid = info["hybridization"]
            if not isinstance(hybrid, str) or hybrid.upper() not in {"SP", "SP2", "SP3", "PLANAR", "AROMATIC"}:
                raise ValueError(f"Unsupported ligand hybridization at {component}:{name}")
            info["hybridization"] = hybrid.upper() if hybrid.upper() in {"SP", "SP3"} else "SP2"
        if info.get("donor") and (not info.get("hybridization") or not info.get("hydrogens")):
            raise ValueError(f"Missing ligand hydrogen geometry for {component}:{name}")
    adj: dict[str, set[str]] = {name: set() for name in raw.get("atom_names", atom_types.keys())}
    # Overlapping query groups may describe the same multiple bond repeatedly.
    multiple_bonds = {}
    for group in raw.get("groups", ()):
        names = group.get("atom_names", ())
        for bond in group.get("bonds", ()):
            u, v = int(bond[0]), int(bond[1])
            if not (0 <= u < len(names) and 0 <= v < len(names)):
                raise ValueError(f"Invalid ligand bond in {component}")
            a, b = str(names[u]), str(names[v])
            if a in adj and b in adj:
                adj.setdefault(a, set()).add(b)
                adj.setdefault(b, set()).add(a)
                if len(bond) > 2:
                    order = bond[2].get("order") if isinstance(bond[2], Mapping) else bond[2]
                    token = str(order).strip().upper()
                    try:
                        order = float(token)
                    except ValueError:
                        order = {"DOUBLE": 2, "TRIPLE": 3}.get(token)
                    extra = {2: 1, 3: 2}.get(order, 0)
                    if extra:
                        multiple_bonds[tuple(sorted((a, b)))] = extra
    extra_order = dict.fromkeys(atom_types, 0)
    for (a, b), extra in multiple_bonds.items():
        extra_order[a] += extra
        extra_order[b] += extra
    # Live goals bind each parent to its own structure and audit receipt.
    # Keep that provenance on the input, outside the trajectory chemistry hash.
    bound = deepcopy(raw.get("bound_connection"))
    if bound is not None:
        for key in ("structure_sha256", "connection_reference", "native_audit", "source",
                    "structure_path", "parent_path", "parent_structure", "parent_reference"):
            bound.pop(key, None)
    return {
        "component": component,
        "atom_types": atom_types,
        "bound_connection": bound,
        "extra_order": extra_order,
        "adjacency": {k: sorted(v) for k, v in adj.items()},
    }


def _validate_ligand_environment(rec, name, info, degree, extra_order):
    if info.get("heavy_degree", degree) != degree:
        raise ValueError(f"Ligand heavy_degree mismatch at {rec.key}:{name}, observed {degree}")
    if not info.get("donor"):
        return
    element = info["element"]
    hybrid = info["hybridization"]
    coordination = degree + info["hydrogens"]
    # Without a charge annotation permit ammonium for tetrahedral N.
    ammonium = info.get("charge") == 1 or ("charge" not in info and hybrid == "SP3")
    valence = {"O": 2, "S": 2, "N": 4 if ammonium else 3}.get(element, 0)
    if (degree == 0 or coordination > {"SP": 2, "SP2": 3, "SP3": 4}[hybrid]
            or coordination + extra_order > valence
            or (element in {"O", "S"} and hybrid == "SP")
            or (element == "N" and hybrid == "SP3" and coordination < 3)):
        raise ValueError(f"Invalid ligand donor valence at {rec.key}:{name}")


def _load_ligand_query_groups(
    ligand_query_groups: str | Path | Mapping[str, Any] | list[Any] | tuple[Any, ...] | None,
) -> tuple[dict[str, dict[str, Any]], str]:
    if ligand_query_groups is None:
        return {}, _digest({})
    items: list[Any]
    if isinstance(ligand_query_groups, (str, Path)):
        items = [ligand_query_groups]
    elif isinstance(ligand_query_groups, Mapping):
        if "atom_types" in ligand_query_groups or "groups" in ligand_query_groups:
            items = [ligand_query_groups]
        else:
            items = list(ligand_query_groups.values())
    elif isinstance(ligand_query_groups, (list, tuple)):
        items = list(ligand_query_groups)
    else:
        raise ValueError("ligand_query_groups must be None, a path, a mapping, or a sequence")

    by_comp: dict[str, dict[str, Any]] = {}
    for item in items:
        if isinstance(item, (str, Path)):
            ident = _file_identity(item)
            raw = json.loads(Path(ident["path"]).read_text(encoding="utf-8"))
        elif isinstance(item, Mapping):
            raw = dict(item)
        else:
            raise ValueError("Each ligand_query_groups entry must be a path or mapping")
        chem = _extract_ligand_chemistry(raw)
        key = chem["component"] or "__DEFAULT__"
        if key in by_comp and by_comp[key] != chem:
            raise ValueError(f"Conflicting ligand definitions for {key}")
        by_comp[key] = chem
    return by_comp, _digest(by_comp)


def _orthonormal_frame3(axis: Vec3, ref_vec: Vec3 | None) -> tuple[Vec3, Vec3]:
    e1 = None
    if ref_vec is not None:
        d = _dot3(ref_vec, axis)
        e1 = _unit3((ref_vec[0] - d * axis[0], ref_vec[1] - d * axis[1], ref_vec[2] - d * axis[2]))
    if e1 is None:
        trial = (1.0, 0.0, 0.0) if abs(axis[0]) < 0.8 else (0.0, 1.0, 0.0)
        d = _dot3(trial, axis)
        e1 = _unit3((trial[0] - d * axis[0], trial[1] - d * axis[1], trial[2] - d * axis[2]))
    assert e1 is not None
    e2 = _unit3(_cross3(axis, e1))
    assert e2 is not None
    return e1, e2


# Each path names consecutive covalent bonds. Missing atoms never create a
# shortcut and distorted coordinates never change canonical ring membership.
_SIDE_PATHS = {
    "GLY": "", "ALA": "CB", "CYS": "CB-SG", "SER": "CB-OG", "THR": "CB-OG1 CB-CG2",
    "VAL": "CB-CG1 CB-CG2", "ILE": "CB-CG1-CD1 CB-CG2", "LEU": "CB-CG-CD1 CG-CD2",
    "MET": "CB-CG-SD-CE", "PRO": "CB-CG-CD-N", "LYS": "CB-CG-CD-CE-NZ",
    "GLU": "CB-CG-CD-OE1 CD-OE2", "GLN": "CB-CG-CD-OE1 CD-NE2",
    "ASP": "CB-CG-OD1 CG-OD2", "ASN": "CB-CG-OD1 CG-ND2",
    "ARG": "CB-CG-CD-NE-CZ-NH1 CZ-NH2", "HIS": "CB-CG-ND1-CE1-NE2-CD2-CG",
    "PHE": "CB-CG-CD1-CE1-CZ-CE2-CD2-CG", "TYR": "CB-CG-CD1-CE1-CZ-CE2-CD2-CG CZ-OH",
    "TRP": "CB-CG-CD1-NE1-CE2-CD2-CG CD2-CE3-CZ3-CH2-CZ2-CE2",
}


# Canonical H names and the reference atom for one-heavy-neighbor sites.
# Each additional heavy neighbor replaces one H, including across residues.
_SIDE_DONORS = {
    "SER": {"OG": (("HG",), "CA")},
    "THR": {"OG1": (("HG1",), "CA")},
    "TYR": {"OH": (("HH",), "CE1")},
    "CYS": {"SG": (("HG",), "CA")},
    "LYS": {"NZ": (("HZ1", "HZ2", "HZ3"), "CD")},
    "ASN": {"ND2": (("HD21", "HD22"), "OD1")},
    "GLN": {"NE2": (("HE21", "HE22"), "OE1")},
    "ARG": {"NE": (("HE",), None), "NH1": (("HH11", "HH12"), "NE"), "NH2": (("HH21", "HH22"), "NE")},
    "HIS": {"NE2": (("HE2",), None)},
    "HIS_D": {"ND1": (("HD1",), None)},
    "TRP": {"NE1": (("HE1",), None)},
}


def _ligand_h_name(parent, index):
    # The final separator makes the encoding injective even for parents ending in digits.
    return f"H__{parent}_{index}"


def _infer_heavy_adjacency(rec, known_adj=None, extra_bonds=()):
    adj = {name: set() for name in rec.atom_order}

    def connect(a, b):
        if a in adj and b in adj and a != b:
            adj[a].add(b)
            adj[b].add(a)

    for a, b in extra_bonds:
        connect(a, b)
    if rec.is_polymer:
        paths = "N-CA-C-O C-OXT " + ("CA-" + _SIDE_PATHS[rec.resname] if rec.resname != "GLY" else "")
        for path in paths.split():
            names = path.split("-")
            for a, b in zip(names, names[1:]):
                connect(a, b)
    else:
        for a, neighbors in (known_adj or {}).items():
            for b in neighbors:
                connect(a, b)
        # Query groups can cover disjoint parts of a molecule. Complete all
        # plausible missing bonds, including ring closures between typed atoms.
        radii = {"C": .76, "N": .71, "O": .66, "F": .57, "S": 1.05, "P": 1.07,
                 "CL": 1.02, "BR": 1.20, "I": 1.39, "SE": 1.20}
        for i, a in enumerate(rec.atom_order):
            for b in rec.atom_order[:i]:
                limit = radii.get(rec.elements[a], .76) + radii.get(rec.elements[b], .76) + .30
                if .7 <= _dist3(rec.atoms[a], rec.atoms[b]) <= limit:
                    connect(a, b)
        if known_adj and adj:
            todo, seen = [rec.atom_order[0]], set()
            while todo:
                node = todo.pop()
                seen.add(node)
                todo.extend(adj[node] - seen)
            if seen != adj.keys():
                raise ValueError(f"Disconnected ligand chemistry at {rec.key}")
    return {k: sorted(v) for k, v in adj.items()}


def _ligand_lj_type(atom_info: Mapping[str, Any] | None, elem: str) -> tuple[float, float]:
    if atom_info is None:
        return ELEMENT_DEFAULT_LJ.get(elem, (1.90, 0.100))
    el = str(atom_info.get("element", elem)).upper()
    hyb = str(atom_info.get("hybridization", "")).upper()
    aro = bool(atom_info.get("aromatic", False))
    donor = bool(atom_info.get("donor", False))
    acceptor = bool(atom_info.get("acceptor", False))
    if el == "C":
        if aro:
            return LJ_PARAMS["aroC"]
        if hyb == "SP2":
            return LJ_PARAMS["CObb"]
        hcount = int(atom_info.get("hydrogens", 1))
        if hcount >= 3:
            return LJ_PARAMS["CH3"]
        if hcount == 2:
            return LJ_PARAMS["CH2"]
        if hcount == 1:
            return LJ_PARAMS["CH1"]
        return LJ_PARAMS["CH0"]
    if el == "N":
        if donor:
            return LJ_PARAMS["Ntrp"]
        if acceptor:
            return LJ_PARAMS["Nhis"]
        return LJ_PARAMS["Nbb"]
    if el == "O":
        if donor:
            return LJ_PARAMS["OH"]
        if hyb == "SP2":
            return LJ_PARAMS["OCbb"]
        return LJ_PARAMS["OH"]
    return ELEMENT_DEFAULT_LJ.get(el, (1.90, 0.100))


def _canonical_endpoint(endpoint):
    """Request sequences use zero-based positions. Strings use physical ordinals."""
    if isinstance(endpoint, str) and endpoint.count(":") == 2:
        chain, pos, atom = endpoint.split(":")
        ordinal = int(pos)
    elif isinstance(endpoint, (list, tuple)) and len(endpoint) == 3:
        chain, pos, atom = endpoint
        if type(pos) is not int:
            raise ValueError(f"Invalid covalent position: {pos!r}")
        ordinal = pos + 1
    else:
        raise ValueError(f"Invalid covalent endpoint: {endpoint!r}")
    if ordinal < 1 or not atom:
        raise ValueError(f"Invalid covalent endpoint: {endpoint!r}")
    return chain, ordinal, atom


def _resolve_covalent_endpoint(endpoint, structure, *, normalized=False):
    chain, pos, atom = endpoint if normalized else _canonical_endpoint(endpoint)
    idx = structure.index_by_key.get(f"{chain}:{pos}")
    if idx is None or atom not in structure.residues[idx].atoms:
        raise ValueError(f"Unresolved covalent endpoint: {endpoint!r}")
    return idx, atom


def _countpair_weights(intra_adj, inter, donor_to_h, parent=None):
    """Bounded BFS on one undirected graph including every generated polar H."""
    # With identical inter-residue links, a changed path must use at
    # least one local edge in a changed residue. Its lower-index endpoint
    # is therefore at most two inter-residue hops away.
    neighbors = {}
    for a, b in inter:
        neighbors.setdefault(a[0], set()).add(b[0])
        neighbors.setdefault(b[0], set()).add(a[0])

    def expand(indices, steps):
        result = set(indices)
        for _ in range(steps):
            result |= {j for i in result for j in neighbors.get(i, ())}
        return result

    if parent is None:
        starts = nodes = range(len(intra_adj))
        weights = {}
    else:
        edited = {i for i, adj in enumerate(intra_adj)
                  if adj != parent.intra_adj[i] or donor_to_h[i] != parent.donor_to_h[i]}
        if not edited:
            return parent.pair_weights
        starts = expand(edited, 2)
        nodes = expand(starts, 3)
        weights = {k: v for k, v in parent.pair_weights.items() if k[0] not in starts}
    graph = {}
    for i in nodes:
        adj = intra_adj[i]
        for name, nbs in adj.items():
            graph[i, name] = [(i, nb) for nb in nbs]
        for donor, hydrogens in donor_to_h[i].items():
            for h in hydrogens:
                graph[i, donor].append((i, h))
                graph[i, h] = [(i, donor)]
    for a, b in inter:
        if a in graph and b in graph:
            graph[a].append(b)
            graph[b].append(a)
    for start in graph:
        i, atom = start
        if i not in starts:
            continue
        seen = {start}
        frontier = [start]
        for weight in (0.0, 0.0, COUNTPAIR_14_WEIGHT):
            following = []
            for u in frontier:
                for v in graph[u]:
                    if v in seen:
                        continue
                    seen.add(v)
                    following.append(v)
                    if v[0] > i:
                        weights.setdefault((i, v[0]), {})[atom, v[1]] = weight
            frontier = following
    return weights


def _smoothstep(x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    return x*x*(3 - 2*x)


def _softening(hb, sulfur, cutoff):
    """C1-continuous gates. Keep full LJ below either physical minimum."""
    da, ha = hb["distance_DA_A"], hb["distance_HA_A"]
    lo_da, lo_ha = (2.95, 1.95) if sulfur else (2.55, 1.65)
    hi_da, hi_ha = (HB_MAX_DA_S, HB_MAX_HA_S) if sulfur else (HB_MAX_DA_STD, HB_MAX_HA_STD)
    return (_smoothstep((da-lo_da)/.25) * _smoothstep((ha-lo_ha)/.18)
            * _smoothstep((hi_da-da)/.15) * _smoothstep((hi_ha-ha)/.15)
            * _smoothstep((hb["angle_A2AD_deg"]-HB_MIN_ANGLE_A2AD_DEG)/10)
            * _smoothstep((cutoff-hb["energy"])/.15))


def _hb_energy_scalar(
    d_da: float,
    d_ha: float,
    angle_dha: float,
    angle_a2ad: float,
    angle_a2ah: float,
    is_sulfur: bool,
) -> float:
    if is_sulfur:
        d_da_min, d_da_max = HB_MIN_DA_S, HB_MAX_DA_S
        d_ha_min, d_ha_ideal, d_ha_max = HB_MIN_HA_S, HB_IDEAL_HA_S, HB_MAX_HA_S
    else:
        d_da_min, d_da_max = HB_MIN_DA_STD, HB_MAX_DA_STD
        d_ha_min, d_ha_ideal, d_ha_max = HB_MIN_HA_STD, HB_IDEAL_HA_STD, HB_MAX_HA_STD

    if d_da < d_da_min or d_da > d_da_max or d_ha <= d_ha_min or d_ha >= d_ha_max:
        return 0.0
    if angle_dha <= HB_MIN_ANGLE_DHA_DEG or angle_a2ad < HB_MIN_ANGLE_A2AD_DEG or angle_a2ah <= HB_MIN_ANGLE_A2AH_DEG:
        return 0.0

    if d_ha >= d_ha_ideal:
        t_r = (d_ha - d_ha_ideal) / (d_ha_max - d_ha_ideal)
    else:
        t_r = (d_ha_ideal - d_ha) / (d_ha_ideal - d_ha_min)
    if t_r >= 1.0:
        return 0.0
    f_r = (1.0 - t_r * t_r) ** 1.5

    cos_dev = math.cos((180.0 - angle_dha) / _RAD_TO_DEG)
    f_dha = (cos_dev - _COS_MIN_DHA) * _INV_ONE_MINUS_COS_MIN_DHA
    if f_dha <= 0.0:
        return 0.0

    if angle_a2ah >= HB_IDEAL_ANGLE_A2AH_DEG:
        f_bah = 1.0
    else:
        u = (angle_a2ah - HB_MIN_ANGLE_A2AH_DEG) / (HB_IDEAL_ANGLE_A2AH_DEG - HB_MIN_ANGLE_A2AH_DEG)
        f_bah = math.sin(0.5 * math.pi * u)

    return -HB_WELL_DEPTH_REU * f_r * f_dha * f_bah


def _place_h_at_phi(site: _RotatableSite, phi: float) -> list[Vec3]:
    dx, dy, dz = site.donor_xyz
    ax, ay, az = site.axis
    e1x, e1y, e1z = site.e1
    e2x, e2y, e2z = site.e2
    bl = site.bond_len
    ct = site.cos_t
    st = site.sin_t
    m = site.multiplicity
    if m == 1:
        cp, sp = math.cos(phi), math.sin(phi)
        return [(
            dx + bl * (ct * ax + st * (cp * e1x + sp * e2x)),
            dy + bl * (ct * ay + st * (cp * e1y + sp * e2y)),
            dz + bl * (ct * az + st * (cp * e1z + sp * e2z)),
        )]
    # For NH2 solve cos(HNH) = cos²(theta) + sin²(theta) cos(delta).
    step = math.acos((ct - ct * ct) / (st * st)) if m == 2 else 2.0 * math.pi / m
    out: list[Vec3] = []
    for k in range(m):
        ang = phi + k * step
        cp, sp = math.cos(ang), math.sin(ang)
        out.append((
            dx + bl * (ct * ax + st * (cp * e1x + sp * e2x)),
            dy + bl * (ct * ay + st * (cp * e1y + sp * e2y)),
            dz + bl * (ct * az + st * (cp * e1z + sp * e2z)),
        ))
    return out


def _fa_rep_scalar(d: float, sigma: float, eps: float) -> float:
    if d >= sigma:
        return 0.0
    d_lin = LJ_LINEAR_FRAC * sigma
    if d >= d_lin:
        u = (sigma / d) ** 6
        return eps * (u - 1.0) * (u - 1.0)
    val_lin = eps * _U_LIN_M1_SQ
    slope = eps * _U_LIN_SLOPE_FACTOR / d_lin
    return val_lin + slope * (d - d_lin)


def _vectorized_lj(
    d: np.ndarray,
    sigma: np.ndarray,
    sigma_rep: np.ndarray,
    eps: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Smooth Rosetta-like split Lennard-Jones (fa_atr, fa_rep)."""
    fa_atr = np.zeros_like(d)
    mask_well = d <= sigma
    fa_atr[mask_well] = -eps[mask_well]

    mask_tail = (~mask_well) & (d < PAIR_CUTOFF_A)
    if np.any(mask_tail):
        dt = d[mask_tail]
        st = sigma[mask_tail]
        et = eps[mask_tail]
        u = (st / dt) ** 6
        val = et * (u * u - 2.0 * u)
        sw_mask = dt > LJ_SWITCH_START_A
        if np.any(sw_mask):
            t = (dt[sw_mask] - LJ_SWITCH_START_A) / (PAIR_CUTOFF_A - LJ_SWITCH_START_A)
            sw = 1.0 - 3.0 * t * t + 2.0 * t * t * t
            val[sw_mask] *= sw
        fa_atr[mask_tail] = val

    fa_rep = np.zeros_like(d)
    mask_rep = d < sigma_rep
    if np.any(mask_rep):
        dr = d[mask_rep]
        sr = sigma_rep[mask_rep]
        er = eps[mask_rep]
        d_lin = LJ_LINEAR_FRAC * sr
        rep_vals = np.empty_like(dr)
        mid = dr >= d_lin
        if np.any(mid):
            u = (sr[mid] / dr[mid]) ** 6
            rep_vals[mid] = er[mid] * (u - 1.0) ** 2
        low = ~mid
        if np.any(low):
            val_lin = er[low] * _U_LIN_M1_SQ
            slope = er[low] * _U_LIN_SLOPE_FACTOR / d_lin[low]
            rep_vals[low] = val_lin + slope * (dr[low] - d_lin[low])
        fa_rep[mask_rep] = rep_vals

    return fa_atr, fa_rep


def _compute_single_sasa(
    center: np.ndarray,
    r_i: float,
    heavy_xyz: np.ndarray,
    heavy_r: np.ndarray,
    neighbor_ids: list[int],
    self_idx: int,
) -> float:
    if len(neighbor_ids) <= 1:
        return float(4.0 * math.pi * r_i * r_i)
    nb_arr = np.asarray([nb for nb in neighbor_ids if nb != self_idx], dtype=np.int64)
    if len(nb_arr) == 0:
        return float(4.0 * math.pi * r_i * r_i)
    nb_xyz = heavy_xyz[nb_arr]
    nb_r = heavy_r[nb_arr]
    dc = nb_xyz - center
    d2_c = np.einsum("ij,ij->i", dc, dc)
    r_sum = r_i + nb_r
    keep = d2_c < (r_sum * r_sum)
    if not np.any(keep):
        return float(4.0 * math.pi * r_i * r_i)

    nb_rel = dc[keep]  # relative to center: (M, 3)
    nb_r2 = nb_r[keep] ** 2  # (M,)
    nb_norm2 = d2_c[keep]  # ||nb_rel||^2: (M,)
    # pts_rel = _SASA_DIRECTIONS * r_i has ||pts_rel||^2 == r_i^2
    # ||pts_rel - nb_rel||^2 = r_i^2 + nb_norm2 - 2 * r_i * (dirs @ nb_rel.T)
    rhs = (r_i * r_i + nb_norm2 - nb_r2) / (2.0 * r_i)
    # Occluded iff ||pts_rel - nb_rel||^2 <= nb_r2  <=>  dirs @ nb_rel.T >= rhs
    proj = _SASA_DIRECTIONS @ nb_rel.T
    occluded = np.any(proj >= rhs[None, :], axis=1)
    alive_count = len(_SASA_DIRECTIONS) - int(np.count_nonzero(occluded))
    return float(4.0 * math.pi * r_i * r_i * (alive_count / len(_SASA_DIRECTIONS)))


def _detach_observation(obs):
    """Detach public records. Copy the large, fixed-schema lists directly."""
    result = deepcopy({k: v for k, v in obs.items() if k not in ("energy_pairs", "hbonds", "polar_atoms", "residue_types")})
    result["residue_types"] = [r.copy() for r in obs["residue_types"]]
    result["polar_atoms"] = [dict(p, atom=p["atom"].copy(), xyz=p["xyz"].copy()) for p in obs["polar_atoms"]]
    result["hbonds"] = [dict(h, donor=h["donor"].copy(), acceptor=h["acceptor"].copy(),
                             hydrogen=h["hydrogen"].copy(), donor_xyz=h["donor_xyz"].copy(),
                             acceptor_xyz=h["acceptor_xyz"].copy(), hydrogen_xyz=h["hydrogen_xyz"].copy())
                        for h in obs["hbonds"]]
    ep = obs["energy_pairs"]
    pairs = []
    for row in ep["pairs"]:
        item = row.copy()
        item["residue_a"] = row["residue_a"].copy()
        item["residue_b"] = row["residue_b"].copy()
        item["weighted_terms"] = row["weighted_terms"].copy()
        for side in ("sidechain_a", "sidechain_b"):
            if side in row:
                part = row[side].copy()
                part["weighted_terms"] = part["weighted_terms"].copy()
                if part["nearest_contact"]:
                    part["nearest_contact"] = part["nearest_contact"].copy()
                item[side] = part
        pairs.append(item)
    result["energy_pairs"] = dict(ep, pairs=pairs, sidechain_partition_validation=deepcopy(ep["sidechain_partition_validation"]))
    return result


def _validation(pairs, cached_ids):
    evaluated = cached = examined = excluded = reused = 0
    for row in pairs:
        if "sidechain_a" not in row and "sidechain_b" not in row:
            continue
        hit = id(row) in cached_ids
        cached += hit
        evaluated += not hit
        for side in ("sidechain_a", "sidechain_b"):
            if side in row:
                part = row[side]
                examined += part["examined_heavy_atom_pairs"]
                excluded += part["excluded_by_countpair"]
                if hit:
                    reused += part["examined_heavy_atom_pairs"]
    return {
        "method": FAST_SIDECHAIN_METHOD,
        "pair_count": evaluated + cached,
        "evaluated_pair_count": evaluated,
        "cached_pair_count": cached,
        "contact_geometry": "minimum CountPair-eligible heavy-atom LJ surface gap in sidechain-to-all",
        "contact_count_pair_method": "whole-complex 1-2/1-3 exclusion and 1-4 scaling",
        "contact_count_pair_counts": {
            "examined_heavy_atom_pairs": examined,
            "evaluated_heavy_atom_pairs": examined - reused,
            "cached_heavy_atom_pairs": reused,
            "excluded_by_countpair": excluded,
        },
    }


def _shallow_copy_pair_row(row: dict[str, Any], focus_keys: set[str] | None) -> dict[str, Any]:
    out = {
        "residue_a": row["residue_a"],
        "residue_b": row["residue_b"],
        "weighted_total": row["weighted_total"],
        "weighted_terms": dict(row["weighted_terms"]),
    }
    for side in ("a", "b"):
        key_name = "sidechain_" + side
        sc = row.get(key_name)
        if sc is None:
            continue
        res = row["residue_" + side]
        if focus_keys is None or f"{res['chain']}:{res['position']}" in focus_keys:
            out[key_name] = sc
    return out


class FastPhysicalObserver:
    """Zero-PyRosetta millisecond physical observer drop-in compatible with NativeObserver."""

    def __init__(
        self,
        *,
        binder_chains: list[str] | tuple[str, ...],
        target_chains: list[str] | tuple[str, ...],
        ligand_query_groups: str | Path | Mapping[str, Any] | list[Any] | None = None,
        protein_roles: str | Path | Mapping[str, Any] | None = None,
        covalent_bonds: tuple[Any, ...] | list[Any] = (),
        hbond_energy_cutoff: float = 0.0,
        interface_distance: float = 5.0,
        buried_sasa_cutoff: float = 1.0,
        sasa_probe_radius: float = 1.4,
        parent_cache_maxsize: int = 16,
        allow_heuristic_ligand_typing: bool = False,
    ):
        self.binder_chains = self._validate_chains("binder_chains", binder_chains)
        self.target_chains = self._validate_chains("target_chains", target_chains)
        if set(self.binder_chains) & set(self.target_chains):
            raise ValueError("Binder and target chains must be disjoint")

        for name, val in (
            ("hbond_energy_cutoff", hbond_energy_cutoff),
            ("interface_distance", interface_distance),
            ("buried_sasa_cutoff", buried_sasa_cutoff),
            ("sasa_probe_radius", sasa_probe_radius),
        ):
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError(f"{name} must be finite")
        if hbond_energy_cutoff > 0.0:
            raise ValueError("hbond_energy_cutoff cannot be positive")
        if interface_distance <= 0.0 or buried_sasa_cutoff < 0.0 or sasa_probe_radius <= 0.0:
            raise ValueError("Invalid distance/SASA parameters")

        self.hbond_energy_cutoff = float(hbond_energy_cutoff)
        self.interface_distance = float(interface_distance)
        self.buried_sasa_cutoff = float(buried_sasa_cutoff)
        self.sasa_probe_radius = float(sasa_probe_radius)
        if type(allow_heuristic_ligand_typing) is not bool:
            raise ValueError("allow_heuristic_ligand_typing must be boolean")
        self.allow_heuristic_ligand_typing = allow_heuristic_ligand_typing
        bonds = set()
        for bond in covalent_bonds:
            if len(bond) != 2:
                raise ValueError(f"Invalid covalent bond: {bond}")
            bonds.add(tuple(sorted(map(_canonical_endpoint, bond))))
        self.covalent_bonds = tuple(sorted(bonds))
        self.parent_cache_maxsize = max(1, int(parent_cache_maxsize))

        self.protein_states, self.protein_roles_sha256 = _load_protein_roles(protein_roles)
        self.ligand_chemistry, self.ligand_chemistry_sha256 = _load_ligand_query_groups(ligand_query_groups)
        self._last_preview = None
        self.parent_cache: OrderedDict[str, _CachedParent] = OrderedDict()

        self.identity_payload = {
            "scorer": FAST_SCOREFUNCTION,
            "schema": SCHEMA,
            "energy_schema": FAST_ENERGY_SCHEMA,
            "energy_policy_sha256": FAST_SCORER_POLICY_SHA256,
            "weights": FAST_WEIGHTS,
            "weights_sha256": FAST_WEIGHTS_SHA256,
            "protein_roles_sha256": self.protein_roles_sha256,
            "ligand_chemistry_sha256": self.ligand_chemistry_sha256,
        }
        self.native_identity_sha256 = _digest(self.identity_payload)
        self.protocol_payload = {
            "binder_chains": self.binder_chains,
            "target_chains": self.target_chains,
            "hbond_energy_cutoff": self.hbond_energy_cutoff,
            "interface_distance": self.interface_distance,
            "buried_sasa_cutoff": self.buried_sasa_cutoff,
            "sasa_probe_radius": self.sasa_probe_radius,
            "covalent_bonds": self.covalent_bonds,
            "source_bonds_sha256": _digest([]),
            "allow_heuristic_ligand_typing": allow_heuristic_ligand_typing,
            "energy_policy_sha256": FAST_SCORER_POLICY_SHA256,
            "weights_sha256": FAST_WEIGHTS_SHA256,
            "protein_roles_sha256": self.protein_roles_sha256,
            "ligand_chemistry_sha256": self.ligand_chemistry_sha256,
        }
        self.protocol_sha256 = _digest(self.protocol_payload)

    @staticmethod
    def _validate_chains(name: str, chains: Any) -> list[str]:
        if not isinstance(chains, (list, tuple)) or not chains or any(not isinstance(c, str) or not c for c in chains):
            raise ValueError(f"{name} must be a nonempty sequence of physical chain IDs")
        result = list(chains)
        if len(set(result)) != len(result):
            raise ValueError(f"Duplicate chain in {name}")
        return result

    def close(self) -> None:
        return None

    def _apply_required_states(
        self,
        structure: _ParsedStructure,
        states: dict[str, str],
        partners: dict[tuple[int, str], list[tuple[int, str]]],
    ) -> list[dict[str, str]]:
        conjugated = set()
        for (i, atom), neighbors in partners.items():
            rec = structure.residues[i]
            if not rec.is_polymer or atom in BACKBONE:
                continue
            for j, other in neighbors:
                partner = structure.residues[j]
                if (rec.resname == partner.resname == "CYS" and partner.is_polymer
                        and atom == other == "SG"):
                    continue
                conjugated.add(rec.key)

        changes: list[dict[str, str]] = []
        for key in sorted(states.keys() | conjugated):
            rec = structure.by_key.get(key)
            if rec is None:
                raise ValueError(f"Required residue is absent: {key}")
            suffix = ":SidechainConjugation" if key in conjugated else ""
            requested = states.get(key, rec.residue_type + suffix)
            base_req = requested.split(":", 1)[0]
            if requested != base_req + suffix:
                raise ValueError(f"Inconsistent requested microstate at {key}: {requested} conflicts with connectivity")
            if requested == rec.residue_type:
                continue
            if base_req != rec.resname and {base_req, rec.resname} != {"HIS", "HIS_D"}:
                raise ValueError(
                    f"Inconsistent requested microstate at {key}: parsed {rec.resname} vs requested {requested}"
                )
            before = rec.residue_type
            rec.residue_type = requested
            changes.append({"residue": key, "before": before, "after": rec.residue_type})
        return changes

    def _collect_bonded_graph(self, structure):
        residues = structure.residues
        inter, intra, partners = set(), {}, {}
        prev = {}

        def link(u, v):
            inter.add((u, v))
            partners.setdefault(u, []).append(v)
            partners.setdefault(v, []).append(u)

        sulfurs = {(i, "SG") for i, rec in enumerate(residues)
                   if rec.is_polymer and rec.resname == "CYS" and "SG" in rec.atoms}
        occupied_sulfurs = set()
        for bond in (*structure.source_bonds, *self.covalent_bonds):
            u, v = sorted(_resolve_covalent_endpoint(e, structure, normalized=True) for e in bond)
            if u == v:
                raise ValueError(f"Self covalent bond: {bond}")
            if u[0] == v[0]:
                edges = intra.setdefault(u[0], set())
                if (u[1], v[1]) in edges:
                    continue
                edges.add((u[1], v[1]))
                if (u[1], v[1]) == ("CB", "SG"):
                    continue  # Canonical cysteine bond leaves one free sulfur valence.
            else:
                if (u, v) in inter:
                    continue
                link(u, v)
                for a, b in ((u, v), (v, u)):
                    if a[1] == "N" and residues[a[0]].is_polymer and b[1] == "C":
                        prev[a[0]] = b[0]
            for endpoint in (u, v):
                if endpoint in sulfurs:
                    if endpoint in occupied_sulfurs:
                        raise ValueError("Conflicting covalent partners for cysteine SG")
                    occupied_sulfurs.add(endpoint)

        # Only the first polymer in each explicit segment is a free terminus.
        # Missing internal predecessors do not imply protonated termini.
        last = {}
        for i, rec in enumerate(residues):
            if not rec.is_polymer:
                continue
            segment = rec.chain, rec.segment
            j = last.get(segment)
            last[segment] = i
            if (i, "N") in partners:
                continue
            if j is None:
                rec.n_terminal = True
            elif "C" in residues[j].atoms and "N" in rec.atoms:
                if _dist3(residues[j].atoms["C"], rec.atoms["N"]) <= PEPTIDE_BOND_MAX_A:
                    inter.add(((j, "C"), (i, "N")))
                    prev[i] = j

        # Re-evaluate inference on each structure, ranking competing matches
        # by deviation from 2.04 A, then by physical order.
        def plausible_cb_geometry(i, other_sg):
            atoms = residues[i].atoms
            if "CB" not in atoms or not 1.50 <= _dist3(atoms["CB"], atoms["SG"]) <= 2.15:
                return False
            angle = _angle_deg3(_sub3(atoms["CB"], atoms["SG"]), _sub3(other_sg, atoms["SG"]))
            return 80.0 <= angle <= 135.0

        free = sorted(sulfurs - occupied_sulfurs)
        options = []
        for k, u in enumerate(free):
            for v in free[k+1:]:
                left, right = residues[u[0]].atoms["SG"], residues[v[0]].atoms["SG"]
                d = _dist3(left, right)
                if (DISULFIDE_MIN_A <= d <= DISULFIDE_MAX_A
                        and plausible_cb_geometry(u[0], right) and plausible_cb_geometry(v[0], left)):
                    options.append((abs(d - 2.04), u, v))
        for _, u, v in sorted(options):
            if u not in partners and v not in partners:
                link(u, v)
        for neighbors in partners.values():
            neighbors.sort()
        return intra, inter, partners, prev

    def _atom_role_and_lj(
        self,
        rec: _ResidueRecord,
        atom_name: str,
        lig_chem: Mapping[str, Any] | None,
    ) -> tuple[bool, bool, bool, float, float]:
        elem = rec.elements[atom_name]
        if rec.is_polymer:
            state_table = self.protein_states.get(rec.residue_type)
            if state_table is None:
                state_table = self.protein_states.get(rec.residue_type.split(":")[0], {})
            info = state_table.get(atom_name)
            if info is not None:
                _, atype, donor, acceptor, is_bb = info
                if atom_name == "N" and rec.n_terminal and rec.resname == "PRO":
                    donor = True
                lj_r, lj_eps = LJ_PARAMS.get(atype, ELEMENT_DEFAULT_LJ.get(elem, (1.90, 0.100)))
                return donor, acceptor, is_bb, lj_r, lj_eps
            is_bb = atom_name in BACKBONE
            lj_r, lj_eps = ELEMENT_DEFAULT_LJ.get(elem, (1.90, 0.100))
            return False, False, is_bb, lj_r, lj_eps

        if lig_chem is not None and atom_name in lig_chem["atom_types"]:
            at = lig_chem["atom_types"][atom_name]
            donor = bool(at.get("donor", False))
            acceptor = bool(at.get("acceptor", False))
            lj_r, lj_eps = _ligand_lj_type(at, elem)
            return donor, acceptor, False, lj_r, lj_eps

        lj_r, lj_eps = ELEMENT_DEFAULT_LJ.get(elem, (1.90, 0.100))
        if elem in {"N", "O"}:
            return True, True, False, lj_r, lj_eps
        return False, False, False, lj_r, lj_eps

    def _atom_rosetta_type(
        self,
        rec: _ResidueRecord,
        atom_name: str,
        lig_chem: Mapping[str, Any] | None,
    ) -> str:
        elem = rec.elements[atom_name]
        if rec.is_polymer:
            state_table = self.protein_states.get(rec.residue_type)
            if state_table is None:
                state_table = self.protein_states.get(rec.residue_type.split(":")[0], {})
            info = state_table.get(atom_name)
            if info is not None:
                return str(info[1])
            return _T2_ELEM_FALLBACK_TYPE.get(elem, "CH2")
        at = lig_chem["atom_types"].get(atom_name) if (lig_chem is not None and "atom_types" in lig_chem) else None
        return _t2_ligand_rosetta_atom_type(at, elem)

    def _acceptor_base_a2(
        self,
        rec: _ResidueRecord,
        atom_name: str,
        h_map: Mapping[str, Vec3],
        intra_adj: Mapping[str, list[str]],
    ) -> Vec3 | None:
        atoms = rec.atoms
        if rec.is_polymer:
            if atom_name in {"O", "OXT"}:
                return atoms.get("C")
            if rec.resname in {"ASN", "ASP"} and atom_name in {"OD1", "OD2"}:
                return atoms.get("CG")
            if rec.resname in {"GLN", "GLU"} and atom_name in {"OE1", "OE2"}:
                return atoms.get("CD")
            if rec.resname == "MET" and atom_name == "SD":
                ce, cg = atoms.get("CE"), atoms.get("CG")
                if ce is not None and cg is not None:
                    return _mid3(ce, cg)
            if rec.resname == "SER" and atom_name == "OG":
                cb, hg = atoms.get("CB"), h_map.get("HG")
                return _mid3(hg, cb) if (cb is not None and hg is not None) else cb
            if rec.resname == "THR" and atom_name == "OG1":
                cb, hg1 = atoms.get("CB"), h_map.get("HG1")
                return _mid3(hg1, cb) if (cb is not None and hg1 is not None) else cb
            if rec.resname == "TYR" and atom_name == "OH":
                cz, hh = atoms.get("CZ"), h_map.get("HH")
                return _mid3(hh, cz) if (cz is not None and hh is not None) else cz
            if rec.resname == "CYS" and atom_name == "SG":
                cb, hg = atoms.get("CB"), h_map.get("HG")
                return _mid3(hg, cb) if (cb is not None and hg is not None) else cb
            if rec.resname == "HIS":
                if atom_name == "ND1":
                    cg, ce1 = atoms.get("CG"), atoms.get("CE1")
                    if cg is not None and ce1 is not None:
                        return _mid3(cg, ce1)
                elif atom_name == "NE2":
                    cd2, ce1 = atoms.get("CD2"), atoms.get("CE1")
                    if cd2 is not None and ce1 is not None:
                        return _mid3(cd2, ce1)

        nbs = [atoms[nb] for nb in intra_adj.get(atom_name, ()) if nb in atoms]
        if not nbs:
            return None
        if len(nbs) == 1:
            h = h_map.get(_ligand_h_name(atom_name, 1))
            return _mid3(h, nbs[0]) if h is not None and rec.elements[atom_name] in {"O", "S"} else nbs[0]
        inv = 1.0 / len(nbs)
        return (
            sum(p[0] for p in nbs) * inv,
            sum(p[1] for p in nbs) * inv,
            sum(p[2] for p in nbs) * inv,
        )

    def _build_polar_hydrogens(
        self,
        structure: _ParsedStructure,
        intra_adj: list[dict[str, list[str]]],
        prev_peptide: dict[int, int],
        partners: dict[tuple[int, str], list[tuple[int, str]]],
        donor_flags: list[dict[str, bool]],
        acceptor_flags: list[dict[str, bool]],
        res_lig_chem: list[dict[str, Any] | None],
    ) -> tuple[list[dict[str, Vec3]], list[dict[str, list[str]]], list[_RotatableSite]]:
        residues = structure.residues
        h_coords: list[dict[str, Vec3]] = [{} for _ in residues]
        donor_to_h: list[dict[str, list[str]]] = [{} for _ in residues]
        rotatable: list[_RotatableSite] = []

        def _add_h(res_idx: int, d_name: str, h_name: str, xyz: Vec3) -> None:
            if h_name in h_coords[res_idx] or h_name in residues[res_idx].atoms:
                raise ValueError(f"Duplicate generated hydrogen at {residues[res_idx].key}:{h_name}")
            h_coords[res_idx][h_name] = xyz
            donor_to_h[res_idx].setdefault(d_name, []).append(h_name)

        def _place_bisector(res_idx: int, d_name: str, h_name: str, nb1: Vec3, nb2: Vec3, blen: float = 1.01) -> None:
            d_xyz = residues[res_idx].atoms[d_name]
            u1 = _unit3(_sub3(nb1, d_xyz))
            u2 = _unit3(_sub3(nb2, d_xyz))
            if u1 is None or u2 is None:
                return
            direction = _unit3((-(u1[0] + u2[0]), -(u1[1] + u2[1]), -(u1[2] + u2[2])))
            if direction is not None:
                _add_h(res_idx, d_name, h_name, (
                    d_xyz[0] + blen * direction[0],
                    d_xyz[1] + blen * direction[1],
                    d_xyz[2] + blen * direction[2],
                ))

        def _pyramidal(i, donor, names, first, second, length=1.01):
            center = residues[i].atoms[donor]
            u, v = _unit3(_sub3(first, center)), _unit3(_sub3(second, center))
            if not u or not v:
                raise ValueError("Degenerate amine geometry")
            axis = _unit3(tuple(-x-y for x, y in zip(u, v)))
            normal = _unit3(_cross3(u, v))
            if not axis or not normal:
                raise ValueError("Collinear amine neighbors")
            # Secondary ammonium fixes H-N-H. For one H, solve for equal
            # 109.5 degree angles to both observed heavy neighbors.
            c = math.cos(math.radians(54.75)) if len(names) == 2 else (
                math.cos(math.radians(109.5)) / _dot3(axis, u))
            if c > 1:
                raise ValueError("Incompatible tetrahedral amine geometry")
            for name, sign in zip(names, (1, -1)):
                s = sign * math.sqrt(1 - c*c)
                _add_h(i, donor, name, tuple(x + length*(c*a + s*b) for x, a, b in zip(center, axis, normal)))

        def _planar(i, donor, names, parent, ref, length=1.01):
            center = residues[i].atoms[donor]
            axis = _unit3(_sub3(center, parent))
            if axis is None:
                return
            ortho, _ = _orthonormal_frame3(axis, _sub3(ref, parent) if ref else None)
            # Preserve the canonical protein NH2 naming convention. A single
            # H points away from the reference in the local plane.
            signs = (1, -1) if residues[i].is_polymer and len(names) == 2 else (-1, 1)
            for name, sign in zip(names, signs):
                direction = (0.5*u + sign*math.sqrt(.75)*v for u, v in zip(axis, ortho))
                _add_h(i, donor, name, tuple(x + length*d for x, d in zip(center, direction)))

        def _tetrahedral_h(i, donor, name, neighbors):
            center = residues[i].atoms[donor]
            vectors = [_unit3(_sub3(xyz, center)) for xyz in neighbors]
            if None not in vectors:
                direction = _unit3(tuple(-sum(values) for values in zip(*vectors)))
                if direction is not None:
                    _add_h(i, donor, name, tuple(x + 1.01*d for x, d in zip(center, direction)))

        def _add_rotatable(
            res_idx: int,
            d_name: str,
            parent_xyz: Vec3,
            ref_xyz: Vec3 | None,
            blen: float,
            angle_deg: float,
            h_names: tuple[str, ...],
            *,
            is_hydroxyl_acceptor: bool = False,
            a2_heavy_xyz: Vec3 | None = None,
            is_tyr_oh: bool = False,
        ) -> None:
            d_xyz = residues[res_idx].atoms[d_name]
            axis = _unit3(_sub3(parent_xyz, d_xyz))
            if axis is None:
                return
            ref_vec = None if ref_xyz is None else _sub3(ref_xyz, parent_xyz)
            e1, e2 = _orthonormal_frame3(axis, ref_vec)
            rad = math.radians(angle_deg)
            site = _RotatableSite(
                res_idx=res_idx,
                donor_atom=d_name,
                donor_xyz=d_xyz,
                axis=axis,
                e1=e1,
                e2=e2,
                bond_len=blen,
                cos_t=math.cos(rad),
                sin_t=math.sin(rad),
                h_names=h_names,
                multiplicity=len(h_names),
                is_hydroxyl_acceptor=is_hydroxyl_acceptor,
                a2_heavy_xyz=a2_heavy_xyz,
                is_tyr_oh=is_tyr_oh,
                current_phi=0.0,
            )
            rotatable.append(site)
            for hn, hx in zip(h_names, _place_h_at_phi(site, 0.0)):
                _add_h(res_idx, d_name, hn, hx)

        for idx, rec in enumerate(residues):
            atoms = rec.atoms
            adj = intra_adj[idx]
            if rec.is_polymer:
                # Inferred peptide bonds appear only in prev_peptide, explicit ones in both.
                n_partners = set(partners.get((idx, "N"), ()))
                if idx in prev_peptide:
                    n_partners.add((prev_peptide[idx], "C"))
                if (donor_flags[idx].get("N", False) and "N" in atoms and "CA" in atoms
                        and len(adj["N"]) + len(n_partners) < 3):
                    if idx in prev_peptide:
                        c_prev = residues[prev_peptide[idx]].atoms["C"]
                        _place_bisector(idx, "N", "H", c_prev, atoms["CA"], 1.01)
                    elif rec.n_terminal and rec.resname == "PRO":
                        if "CD" in atoms:
                            _pyramidal(idx, "N", ("H2", "H3"), atoms["CA"], atoms["CD"])
                    elif rec.n_terminal:
                        _add_rotatable(idx, "N", atoms["CA"], atoms.get("C"), 1.01, 109.5, ("H1", "H2", "H3"))
                    elif (idx, "N") not in partners:
                        # An unresolved internal peptide gap does not imply a free NH3+.
                        # Approximate a single amide H at CA-N-H = 120 degrees in
                        # the local N-CA-C plane (fixed perpendicular if C is absent).
                        _planar(idx, "N", ("H",), atoms["CA"], atoms.get("C"))

            lig_chem = res_lig_chem[idx]
            rtype = rec.residue_type.split(":")[0]
            side_donors = _SIDE_DONORS.get(rtype, {})
            for donor in side_donors if rec.is_polymer else rec.atom_order:
                if not donor_flags[idx].get(donor):
                    continue
                neighbors = [atoms[n] for n in adj[donor]]
                neighbors.extend(residues[j].atoms[n] for j, n in partners.get((idx, donor), ()))
                degree = len(neighbors)
                elem = rec.elements[donor]
                if rec.is_polymer:
                    canonical, ref_name = side_donors[donor]
                    # Planar ring/guanidinium NH already has two heavy neighbors.
                    # Do not invent a proton to compensate for missing template atoms.
                    expected = 2 if ref_name is None else 1
                    if len(adj[donor]) < expected:
                        continue
                    count = len(canonical) - (degree - expected)
                    if count <= 0:
                        continue
                    names = canonical[:count]
                    hybrid = "SP3" if elem in {"O", "S"} or rtype == "LYS" else "SP2"
                    ref = atoms.get(ref_name)
                else:
                    if lig_chem:
                        info = lig_chem["atom_types"][donor]
                        count, hybrid = info["hydrogens"], info["hybridization"]
                    else:
                        count = (3 if elem == "N" else 2) - degree
                        if degree == 0 or count <= 0:
                            continue
                        hybrid = "SP2" if elem == "N" else "SP3"
                    names = tuple(_ligand_h_name(donor, k+1) for k in range(count))
                    ref = None

                length = {"O": .96, "S": 1.33}.get(elem, 1.01)
                if degree == 1:
                    parent = neighbors[0]
                    if ref is None and adj[donor]:
                        ref = next((atoms[n] for n in adj[adj[donor][0]] if n != donor), None)
                    if hybrid == "SP":
                        axis = _unit3(_sub3(atoms[donor], parent))
                        if axis is not None:
                            _add_h(idx, donor, names[0], tuple(x + length*u for x, u in zip(atoms[donor], axis)))
                    elif hybrid == "SP2":
                        _planar(idx, donor, names, parent, ref, length)
                    else:
                        _add_rotatable(idx, donor, parent, ref, length, 96.0 if elem == "S" else 109.5, names,
                                       is_hydroxyl_acceptor=acceptor_flags[idx][donor] and elem in {"O", "S"},
                                       a2_heavy_xyz=parent, is_tyr_oh=rec.is_polymer and rtype == "TYR")
                elif degree == 2:
                    if hybrid == "SP3":
                        _pyramidal(idx, donor, names, *neighbors, length)
                    else:
                        _place_bisector(idx, donor, names[0], *neighbors, length)
                elif degree == 3:
                    _tetrahedral_h(idx, donor, names[0], neighbors)

                if lig_chem and len(donor_to_h[idx].get(donor, ())) != count:
                    raise ValueError(f"Unsupported ligand hydrogen geometry at {rec.key}:{donor}")

        return h_coords, donor_to_h, rotatable

    def _optimize_rotatable_hydrogens(
        self,
        structure: _ParsedStructure,
        rotatable: list[_RotatableSite],
        h_coords: list[dict[str, Vec3]],
        donor_to_h: list[dict[str, list[str]]],
        intra_adj: list[dict[str, list[str]]],
        acceptor_flags: list[dict[str, bool]],
        donor_flags: list[dict[str, bool]],
        pair_weights: dict[tuple[int, int], dict[tuple[str, str], float]],
        heavy_xyz: np.ndarray,
        heavy_res_idx: np.ndarray,
        heavy_lj_r: np.ndarray,
        heavy_lj_eps: np.ndarray,
        heavy_tree: cKDTree,
        *,
        parent_ref: _CachedParent | None,
        changed_heavy_tree: cKDTree | None,
        changed_res: set[int],
    ) -> tuple[dict[str, Any], dict[tuple[int, str], float], dict[tuple[int, str], float], set[int]]:
        """Deterministic 2-sweep coordinate-ascent optimization with exact connected-component reuse."""
        t0 = time.perf_counter()
        if not rotatable:
            return (
                {"seconds": 0.0, "rotatable_sites": 0, "changed_sites": 0, "max_h_shift_A": 0.0},
                {},
                {},
                set(),
            )

        residues = structure.residues
        n_rot = len(rotatable)
        rot_xyz = np.asarray([s.donor_xyz for s in rotatable], dtype=np.float64)

        # Identify which rotatable sites can possibly differ from cached parent (exact graph invariant).
        active_indices: list[int]
        reused_shifts: dict[tuple[int, str], float] = {}
        phi_out: dict[tuple[int, str], float] = {}
        dirty_rot_res: set[int] = set()

        if parent_ref is not None and len(parent_ref.structure.residues) == len(residues):
            rot_tree = cKDTree(rot_xyz)
            dirty_set: set[int] = set()
            if changed_heavy_tree is not None:
                dists_to_chg = changed_heavy_tree.query(rot_xyz)[0]
                for s_idx, site in enumerate(rotatable):
                    if (
                        site.res_idx in changed_res
                        or dists_to_chg[s_idx] <= 4.35
                        or (site.res_idx, site.donor_atom) not in parent_ref.rotatable_phi_by_site
                    ):
                        dirty_set.add(s_idx)
            else:
                for s_idx, site in enumerate(rotatable):
                    if (site.res_idx, site.donor_atom) not in parent_ref.rotatable_phi_by_site:
                        dirty_set.add(s_idx)

            # Flood-fill dirty set across rotatable sites within 4.35 A (exact H-bond interaction cutoff).
            q_rot = deque(dirty_set)
            while q_rot:
                u = q_rot.popleft()
                for v in rot_tree.query_ball_point(rot_xyz[u], 4.35):
                    if v not in dirty_set:
                        dirty_set.add(v)
                        q_rot.append(v)

            # Apply cached phi immediately to all unaffected rotatable sites.
            for s_idx, site in enumerate(rotatable):
                skey = (site.res_idx, site.donor_atom)
                if s_idx not in dirty_set:
                    cached_phi = parent_ref.rotatable_phi_by_site[skey]
                    site.current_phi = cached_phi
                    for hn, hx in zip(site.h_names, _place_h_at_phi(site, cached_phi)):
                        h_coords[site.res_idx][hn] = hx
                    phi_out[skey] = cached_phi
                    reused_shifts[skey] = parent_ref.rotatable_initial_shift[skey]
            active_indices = sorted(dirty_set)
            for s_idx in active_indices:
                dirty_rot_res.add(rotatable[s_idx].res_idx)
        else:
            active_indices = list(range(n_rot))
            dirty_rot_res = {s.res_idx for s in rotatable}

        if not active_indices:
            changed_cnt = sum(1 for sh in reused_shifts.values() if sh > 1e-9)
            max_sh = max(reused_shifts.values(), default=0.0)
            return (
                {
                    "seconds": time.perf_counter() - t0,
                    "rotatable_sites": n_rot,
                    "changed_sites": changed_cnt,
                    "max_h_shift_A": max_sh,
                },
                phi_out,
                reused_shifts,
                dirty_rot_res,
            )

        # Build acceptor & donor spatial indices only when there are active rotatable sites.
        acc_meta: list[tuple[int, str, Vec3, bool]] = []
        acc_xyz_list: list[Vec3] = []
        don_meta: list[tuple[int, str, Vec3]] = []
        don_xyz_list: list[Vec3] = []
        for r_idx, rec in enumerate(residues):
            for aname, is_acc in acceptor_flags[r_idx].items():
                if is_acc:
                    xyz = rec.atoms[aname]
                    acc_meta.append((r_idx, aname, xyz, rec.elements[aname] == "S"))
                    acc_xyz_list.append(xyz)
            for dname, is_don in donor_flags[r_idx].items():
                if is_don and donor_to_h[r_idx].get(dname):
                    xyz = rec.atoms[dname]
                    don_meta.append((r_idx, dname, xyz))
                    don_xyz_list.append(xyz)

        acc_tree = cKDTree(np.asarray(acc_xyz_list, dtype=np.float64)) if acc_xyz_list else None
        don_tree = cKDTree(np.asarray(don_xyz_list, dtype=np.float64)) if don_xyz_list else None

        def _excluded(r1: int, a1: str, r2: int, a2: str) -> bool:
            if r1 == r2:
                return True
            key = (r1, r2) if r1 < r2 else (r2, r1)
            bucket = pair_weights.get(key)
            if bucket is None:
                return False
            pair = (a1, a2) if r1 < r2 else (a2, a1)
            return bucket.get(pair, 1.0) == 0.0

        active_xyz = rot_xyz[active_indices]
        acc_balls = acc_tree.query_ball_point(active_xyz, 4.3) if acc_tree is not None else [[] for _ in active_indices]
        don_balls = don_tree.query_ball_point(active_xyz, 4.3) if don_tree is not None else [[] for _ in active_indices]
        heavy_balls = heavy_tree.query_ball_point(active_xyz, 3.6)

        r_h, eps_h = LJ_PARAMS["Hpol"]
        site_acc_nbs: dict[int, list[tuple[int, str, Vec3, bool, float]]] = {}
        site_don_nbs: dict[int, list[tuple[int, str, Vec3, float]]] = {}
        site_steric_nbs: dict[int, list[tuple[float, float, float, float, float]]] = {}
        initial_h: dict[int, Vec3] = {}

        for local_i, s_idx in enumerate(active_indices):
            site = rotatable[s_idx]
            initial_h[s_idx] = h_coords[site.res_idx][site.h_names[0]]
            a_list: list[tuple[int, str, Vec3, bool, float]] = []
            for k in acc_balls[local_i]:
                a_res, a_name, a_xyz, is_s = acc_meta[k]
                if not _excluded(site.res_idx, site.donor_atom, a_res, a_name):
                    is_s = is_s or residues[site.res_idx].elements[site.donor_atom] == "S"
                    a_list.append((a_res, a_name, a_xyz, is_s, _dist3(a_xyz, site.donor_xyz)))
            site_acc_nbs[s_idx] = a_list

            d_list: list[tuple[int, str, Vec3, float]] = []
            if site.is_hydroxyl_acceptor:
                for k in don_balls[local_i]:
                    d_res, d_name, d_xyz = don_meta[k]
                    if not _excluded(site.res_idx, site.donor_atom, d_res, d_name):
                        d_list.append((d_res, d_name, d_xyz, _dist3(site.donor_xyz, d_xyz)))
            site_don_nbs[s_idx] = d_list

            st_list: list[tuple[float, float, float, float, float]] = []
            for k in heavy_balls[local_i]:
                if int(heavy_res_idx[k]) != site.res_idx:
                    sm = float(heavy_lj_r[k]) + r_h
                    st_list.append((
                        float(heavy_xyz[k, 0]),
                        float(heavy_xyz[k, 1]),
                        float(heavy_xyz[k, 2]),
                        min(sm, 2.2),
                        math.sqrt(float(heavy_lj_eps[k]) * eps_h),
                    ))
            site_steric_nbs[s_idx] = st_list

        def _eval_site_prepared(
            site: _RotatableSite,
            prep_acc: list[tuple[Vec3, Vec3, bool, float, float]],
            d_nbs: list[tuple[int, str, Vec3, float]],
            st_nbs: list[tuple[float, float, float, float, float]],
            phi: float,
        ) -> float:
            cand_hs = _place_h_at_phi(site, phi)
            score = 0.0

            if prep_acc:
                d_xyz = site.donor_xyz
                for a_xyz, v_a2, is_s, d_da, ang_a2ad in prep_acc:
                    best_e = 0.0
                    for h_xyz in cand_hs:
                        d_ha = _dist3(a_xyz, h_xyz)
                        if d_ha >= (HB_MAX_HA_S if is_s else HB_MAX_HA_STD):
                            continue
                        ang_dha = _angle_deg3(_sub3(d_xyz, h_xyz), _sub3(a_xyz, h_xyz))
                        if ang_dha <= HB_MIN_ANGLE_DHA_DEG:
                            continue
                        ang_a2ah = _angle_deg3(v_a2, _sub3(h_xyz, a_xyz))
                        e = _hb_energy_scalar(d_da, d_ha, ang_dha, ang_a2ad, ang_a2ah, is_s)
                        if e < best_e:
                            best_e = e
                    score += best_e

            if d_nbs and site.a2_heavy_xyz is not None:
                h0 = cand_hs[0]
                a2_cand = self._acceptor_base_a2(
                    residues[site.res_idx], site.donor_atom, dict(zip(site.h_names, cand_hs)), intra_adj[site.res_idx]
                )
                assert a2_cand is not None
                s_xyz = site.donor_xyz
                v_a2 = _sub3(a2_cand, s_xyz)
                sulfur_acceptor = residues[site.res_idx].elements[site.donor_atom] == "S"
                for d_res, d_name, d_xyz, d_da in d_nbs:
                    is_s = sulfur_acceptor or residues[d_res].elements[d_name] == "S"
                    ang_a2ad = _angle_deg3(v_a2, _sub3(d_xyz, s_xyz))
                    best_e = 0.0
                    for h_in_name in donor_to_h[d_res].get(d_name, ()):
                        h_in = h_coords[d_res][h_in_name]
                        if ang_a2ad >= HB_MIN_ANGLE_A2AD_DEG:
                            d_ha = _dist3(s_xyz, h_in)
                            if d_ha < (HB_MAX_HA_S if is_s else HB_MAX_HA_STD):
                                ang_dha = _angle_deg3(_sub3(d_xyz, h_in), _sub3(s_xyz, h_in))
                                if ang_dha > HB_MIN_ANGLE_DHA_DEG:
                                    ang_a2ah = _angle_deg3(v_a2, _sub3(h_in, s_xyz))
                                    e = _hb_energy_scalar(d_da, d_ha, ang_dha, ang_a2ad, ang_a2ah, is_s)
                                    if e < best_e:
                                        best_e = e
                        d_hh = _dist3(h0, h_in)
                        if d_hh < 1.8:
                            score += 0.55 * _fa_rep_scalar(d_hh, 1.8, 0.02)
                    score += best_e

            if st_nbs:
                for hx, hy, hz in cand_hs:
                    for nx, ny, nz, sm, em in st_nbs:
                        dx = nx - hx
                        dy = ny - hy
                        dz = nz - hz
                        d2 = dx * dx + dy * dy + dz * dz
                        if d2 < sm * sm:
                            score += 0.30 * _fa_rep_scalar(math.sqrt(d2), sm, em)

            if site.is_tyr_oh:
                cp = math.cos(phi)
                score -= 0.02 * cp * cp

            return score

        step_rad = math.radians(3.0)
        for sweep in range(2):
            for s_idx in active_indices:
                site = rotatable[s_idx]
                a_nbs = site_acc_nbs[s_idx]
                d_nbs = site_don_nbs[s_idx]
                st_nbs = site_steric_nbs[s_idx]
                if not a_nbs and not d_nbs and not st_nbs:
                    continue
                prep_acc: list[tuple[Vec3, Vec3, bool, float, float]] = []
                if a_nbs:
                    d_xyz = site.donor_xyz
                    for a_res, a_name, a_xyz, is_s, d_da in a_nbs:
                        if d_da > (HB_MAX_DA_S if is_s else HB_MAX_DA_STD):
                            continue
                        a2 = self._acceptor_base_a2(residues[a_res], a_name, h_coords[a_res], intra_adj[a_res])
                        if a2 is None:
                            continue
                        v_a2 = _sub3(a2, a_xyz)
                        ang_a2ad = _angle_deg3(v_a2, _sub3(d_xyz, a_xyz))
                        if ang_a2ad >= HB_MIN_ANGLE_A2AD_DEG:
                            prep_acc.append((a_xyz, v_a2, is_s, d_da, ang_a2ad))
                if not prep_acc and not d_nbs and not st_nbs:
                    continue
                period = 2.0 * math.pi / (3 if site.multiplicity == 3 else 1)
                n_coarse = 18 if site.multiplicity == 1 else 12
                best_phi = site.current_phi
                best_score = _eval_site_prepared(site, prep_acc, d_nbs, st_nbs, best_phi)
                for k in range(n_coarse):
                    phi = period * k / n_coarse
                    sc = _eval_site_prepared(site, prep_acc, d_nbs, st_nbs, phi)
                    if sc < best_score - 1e-12:
                        best_score = sc
                        best_phi = phi
                for delta in (-3, -2, -1, 1, 2, 3):
                    phi = (best_phi + delta * step_rad) % period
                    sc = _eval_site_prepared(site, prep_acc, d_nbs, st_nbs, phi)
                    if sc < best_score - 1e-12:
                        best_score = sc
                        best_phi = phi
                site.current_phi = best_phi
                for hn, hx in zip(site.h_names, _place_h_at_phi(site, best_phi)):
                    h_coords[site.res_idx][hn] = hx

        for s_idx in active_indices:
            site = rotatable[s_idx]
            skey = (site.res_idx, site.donor_atom)
            phi_out[skey] = site.current_phi
            reused_shifts[skey] = _dist3(h_coords[site.res_idx][site.h_names[0]], initial_h[s_idx])

        changed_cnt = sum(1 for sh in reused_shifts.values() if sh > 1e-9)
        max_sh = max(reused_shifts.values(), default=0.0)
        return (
            {
                "seconds": time.perf_counter() - t0,
                "rotatable_sites": n_rot,
                "changed_sites": changed_cnt,
                "max_h_shift_A": max_sh,
            },
            phi_out,
            reused_shifts,
            dirty_rot_res,
        )

    def _detect_hbonds(
        self,
        structure: _ParsedStructure,
        h_coords: list[dict[str, Vec3]],
        donor_to_h: list[dict[str, list[str]]],
        intra_adj: list[dict[str, list[str]]],
        donor_flags: list[dict[str, bool]],
        acceptor_flags: list[dict[str, bool]],
        pair_weights: dict[tuple[int, int], dict[tuple[str, str], float]],
        prev_peptide: dict[int, int],
        *,
        parent_ref: _CachedParent | None,
        dirty_res: set[int] | None,
    ) -> tuple[
        list[dict[str, Any]],
        dict[tuple[int, int], list[dict[str, Any]]],
        set[tuple[str, int, str]],
        dict[tuple[int, int], float],
        dict[tuple[int, str, int, str], float],
    ]:
        residues = structure.residues
        binder_set = set(self.binder_chains)
        target_set = set(self.target_chains)

        hbonds_by_pair: dict[tuple[int, int], list[dict[str, Any]]] = {}
        incremental = parent_ref is not None and dirty_res is not None
        if incremental:
            assert parent_ref is not None and dirty_res is not None
            for pkey, plist in parent_ref.hbonds_by_pair.items():
                if pkey[0] not in dirty_res and pkey[1] not in dirty_res:
                    hbonds_by_pair[pkey] = plist

        donors: list[tuple[int, str, Vec3]] = []
        acceptors: list[tuple[int, str, Vec3, Vec3, bool]] = []
        for idx, rec in enumerate(residues):
            for dname, is_d in donor_flags[idx].items():
                if is_d and donor_to_h[idx].get(dname):
                    donors.append((idx, dname, rec.atoms[dname]))
            for aname, is_a in acceptor_flags[idx].items():
                if is_a:
                    a2 = self._acceptor_base_a2(rec, aname, h_coords[idx], intra_adj[idx])
                    if a2 is not None:
                        acceptors.append((idx, aname, rec.atoms[aname], a2, rec.elements[aname] == "S"))

        if donors and acceptors:
            d_xyz_arr = np.asarray([d[2] for d in donors], dtype=np.float64)
            a_xyz_arr = np.asarray([a[2] for a in acceptors], dtype=np.float64)
            if incremental:
                assert dirty_res is not None
                # Query only pairs involving at least one dirty residue.
                dirty_d_idx = [i for i, d in enumerate(donors) if d[0] in dirty_res]
                dirty_a_idx = [j for j, a in enumerate(acceptors) if a[0] in dirty_res]
                candidate_edge_set: set[tuple[int, int]] = set()
                if dirty_d_idx:
                    a_tree = cKDTree(a_xyz_arr)
                    for loc, d_i in enumerate(dirty_d_idx):
                        for a_i in a_tree.query_ball_point(d_xyz_arr[d_i], HB_MAX_DA_S):
                            candidate_edge_set.add((d_i, a_i))
                if dirty_a_idx:
                    d_tree = cKDTree(d_xyz_arr)
                    for loc, a_i in enumerate(dirty_a_idx):
                        for d_i in d_tree.query_ball_point(a_xyz_arr[a_i], HB_MAX_DA_S):
                            candidate_edge_set.add((d_i, a_i))
                iter_pairs = sorted(candidate_edge_set)
            else:
                d_tree = cKDTree(d_xyz_arr)
                a_tree = cKDTree(a_xyz_arr)
                balls = d_tree.query_ball_tree(a_tree, r=HB_MAX_DA_S)
                iter_pairs = [(d_i, a_i) for d_i, a_list in enumerate(balls) for a_i in a_list]

            for d_i, a_i in iter_pairs:
                d_res, d_name, d_xyz = donors[d_i]
                a_res, a_name, a_xyz, a2_xyz, is_s = acceptors[a_i]
                is_s = is_s or residues[d_res].elements[d_name] == "S"
                if d_res == a_res:
                    continue
                if (prev_peptide.get(d_res) == a_res or prev_peptide.get(a_res) == d_res) and (
                    d_name in BACKBONE and a_name in BACKBONE
                ):
                    continue
                key = (d_res, a_res) if d_res < a_res else (a_res, d_res)
                bucket = pair_weights.get(key)
                if bucket is not None:
                    apair = (d_name, a_name) if d_res < a_res else (a_name, d_name)
                    if bucket.get(apair, 1.0) == 0.0:
                        continue

                d_da = _dist3(a_xyz, d_xyz)
                if d_da > (HB_MAX_DA_S if is_s else HB_MAX_DA_STD):
                    continue
                v_a2 = _sub3(a2_xyz, a_xyz)
                ang_a2ad = _angle_deg3(v_a2, _sub3(d_xyz, a_xyz))
                if ang_a2ad < HB_MIN_ANGLE_A2AD_DEG:
                    continue

                best: tuple[float, str, Vec3, float, float, float] | None = None
                for hn in donor_to_h[d_res][d_name]:
                    h_xyz = h_coords[d_res][hn]
                    d_ha = _dist3(a_xyz, h_xyz)
                    ang_dha = _angle_deg3(_sub3(d_xyz, h_xyz), _sub3(a_xyz, h_xyz))
                    ang_a2ah = _angle_deg3(v_a2, _sub3(h_xyz, a_xyz))
                    e = _hb_energy_scalar(d_da, d_ha, ang_dha, ang_a2ad, ang_a2ah, is_s)
                    if e < 0.0 and (best is None or e < best[0]):
                        best = (e, hn, h_xyz, d_ha, ang_dha, ang_a2ah)

                if best is None:
                    continue
                energy, best_hn, best_h_xyz, best_d_ha, best_ang_dha, best_ang_a2ah = best
                qualifying = bool(energy < self.hbond_energy_cutoff)
                rec_d, rec_a = residues[d_res], residues[a_res]
                crossgroup = (
                    (rec_d.chain in binder_set and rec_a.chain in target_set)
                    or (rec_d.chain in target_set and rec_a.chain in binder_set)
                )
                hb_row = {
                    "donor": {"chain": rec_d.chain, "position": rec_d.position, "atom": d_name},
                    "acceptor": {"chain": rec_a.chain, "position": rec_a.position, "atom": a_name},
                    "hydrogen": {"chain": rec_d.chain, "position": rec_d.position, "atom": best_hn},
                    "donor_xyz": [d_xyz[0], d_xyz[1], d_xyz[2]],
                    "acceptor_xyz": [a_xyz[0], a_xyz[1], a_xyz[2]],
                    "hydrogen_xyz": [best_h_xyz[0], best_h_xyz[1], best_h_xyz[2]],
                    "energy": float(energy),
                    "weight": 1.0,
                    "qualifying": qualifying,
                    "interchain": rec_d.chain != rec_a.chain,
                    "crossgroup": crossgroup,
                    "distance_DA_A": float(d_da),
                    "distance_HA_A": float(best_d_ha),
                    "angle_DHA_deg": float(best_ang_dha),
                    "angle_A2AH_deg": float(best_ang_a2ah),
                    "angle_A2AD_deg": float(ang_a2ad),
                }
                hbonds_by_pair.setdefault(key, []).append(hb_row)

        hbonds: list[dict[str, Any]] = []
        satisfied_sites: set[tuple[str, int, str]] = set()
        res_pair_hb_energy: dict[tuple[int, int], float] = {}
        qualifying_atom_pairs = {}

        for pkey, plist in hbonds_by_pair.items():
            for hb in plist:
                hbonds.append(hb)
                if hb["qualifying"]:
                    d = hb["donor"]
                    a = hb["acceptor"]
                    h = hb["hydrogen"]
                    satisfied_sites.add((d["chain"], d["position"], d["atom"]))
                    satisfied_sites.add((a["chain"], a["position"], a["atom"]))
                    res_pair_hb_energy[pkey] = res_pair_hb_energy.get(pkey, 0.0) + float(hb["energy"])
                    d_idx = structure.index_by_key[f"{d['chain']}:{d['position']}"]
                    a_idx = structure.index_by_key[f"{a['chain']}:{a['position']}"]
                    sulfur = residues[d_idx].elements[d["atom"]] == "S" or residues[a_idx].elements[a["atom"]] == "S"
                    strength = _softening(hb, sulfur, self.hbond_energy_cutoff)
                    for atom in (d["atom"], h["atom"]):
                        key = ((d_idx, atom, a_idx, a["atom"]) if d_idx < a_idx else
                               (a_idx, a["atom"], d_idx, atom))
                        qualifying_atom_pairs[key] = max(qualifying_atom_pairs.get(key, 0.0), strength)

        hbonds.sort(key=lambda r: (
            r["donor"]["chain"], r["donor"]["position"], r["donor"]["atom"],
            r["acceptor"]["chain"], r["acceptor"]["position"], r["acceptor"]["atom"],
        ))
        return hbonds, hbonds_by_pair, satisfied_sites, res_pair_hb_energy, qualifying_atom_pairs

    def _compute_energy_pairs(
        self,
        structure: _ParsedStructure,
        structure_sha256: str,
        h_coords: list[dict[str, Vec3]],
        donor_to_h: list[dict[str, list[str]]],
        is_bb_flags: list[dict[str, bool]],
        lj_params_by_res: list[dict[str, tuple[float, float]]],
        atom_types_by_res: list[dict[str, str]],
        pair_weights: dict[tuple[int, int], dict[tuple[str, str], float]],
        res_pair_hb_energy: dict[tuple[int, int], float],
        qualifying_atom_pairs: dict[tuple[int, str, int, str], float],
        focus_indices: set[int],
        *,
        parent_ref: _CachedParent | None,
        dirty_res: set[int] | None,
    ) -> tuple[
        dict[str, Any],
        dict[tuple[int, int], dict[str, Any]],
        dict[tuple[int, int], dict[str, Any]],
        dict[tuple[int, int], float],
        dict[tuple[int, int], float],
    ]:
        """Vectorized 6.0 A pair-energy graph with exact incremental unchanged-pair reuse."""
        residues = structure.residues
        n_res = len(residues)
        incremental = parent_ref is not None and dirty_res is not None
        focus_keys = {residues[i].key for i in focus_indices} if len(focus_indices) < n_res else None

        all_xyz_list: list[Vec3] = []
        all_res: list[int] = []
        all_names: list[str] = []
        all_is_heavy: list[bool] = []
        all_is_sc: list[bool] = []
        all_r: list[float] = []
        all_eps: list[float] = []
        all_lk_r: list[float] = []
        all_lk_dg: list[float] = []
        all_lk_inv_lam: list[float] = []
        all_lk_vol: list[float] = []
        all_ua_r: list[float] = []
        has_sc_heavy = [False] * n_res

        h_r, h_eps = LJ_PARAMS["Hpol"]
        for r_idx, rec in enumerate(residues):
            bb_map = is_bb_flags[r_idx]
            lj_map = lj_params_by_res[r_idx]
            atype_map = atom_types_by_res[r_idx]
            for aname in rec.atom_order:
                is_sc = not bb_map[aname]
                if is_sc:
                    has_sc_heavy[r_idx] = True
                all_xyz_list.append(rec.atoms[aname])
                all_res.append(r_idx)
                all_names.append(aname)
                all_is_heavy.append(True)
                all_is_sc.append(is_sc)
                r_val, eps_val = lj_map[aname]
                all_r.append(r_val)
                all_eps.append(eps_val)
                atype = atype_map[aname]
                t_r, _, t_dg, t_lam, t_vol = _t2_lookup_rosetta_params(atype, rec.elements[aname])
                all_lk_r.append(t_r)
                all_lk_dg.append(t_dg)
                all_lk_inv_lam.append(1.0 / t_lam)
                all_lk_vol.append(t_vol)
                all_ua_r.append(r_val + (_T2_UA_H_SHELL_DELTA if atype in _T2_H_BEARING_TYPES else 0.0))
            for dname, hnames in donor_to_h[r_idx].items():
                is_sc = not bb_map.get(dname, False)
                for hn in hnames:
                    all_xyz_list.append(h_coords[r_idx][hn])
                    all_res.append(r_idx)
                    all_names.append(hn)
                    all_is_heavy.append(False)
                    all_is_sc.append(is_sc)
                    all_r.append(h_r)
                    all_eps.append(h_eps)
                    all_lk_r.append(h_r)
                    all_lk_dg.append(0.0)
                    all_lk_inv_lam.append(1.0 / 3.5)
                    all_lk_vol.append(0.0)
                    all_ua_r.append(h_r)

        all_xyz = np.asarray(all_xyz_list, dtype=np.float64)
        res_arr = np.asarray(all_res, dtype=np.int64)
        heavy_arr = np.asarray(all_is_heavy, dtype=bool)
        sc_arr = np.asarray(all_is_sc, dtype=bool)
        r_arr = np.asarray(all_r, dtype=np.float64)
        eps_arr = np.asarray(all_eps, dtype=np.float64)
        lk_r_arr = np.asarray(all_lk_r, dtype=np.float64)
        lk_dg_arr = np.asarray(all_lk_dg, dtype=np.float64)
        lk_inv_lam_arr = np.asarray(all_lk_inv_lam, dtype=np.float64)
        lk_vol_arr = np.asarray(all_lk_vol, dtype=np.float64)
        ua_r_arr = np.asarray(all_ua_r, dtype=np.float64)

        tree = cKDTree(all_xyz)

        if incremental:
            assert dirty_res is not None
            dirty_atom_mask = np.isin(res_arr, list(dirty_res))
            dirty_atom_ids = np.flatnonzero(dirty_atom_mask)
            if len(dirty_atom_ids):
                balls = tree.query_ball_point(all_xyz[dirty_atom_ids], r=PAIR_CUTOFF_A)
                pair_i_list: list[int] = []
                pair_j_list: list[int] = []
                for loc, ai in enumerate(dirty_atom_ids):
                    ri = int(res_arr[ai])
                    ai_int = int(ai)
                    for aj in balls[loc]:
                        rj = int(res_arr[aj])
                        if ri == rj:
                            continue
                        if ri < rj:
                            pair_i_list.append(ai_int)
                            pair_j_list.append(aj)
                        elif not dirty_atom_mask[aj]:
                            pair_i_list.append(aj)
                            pair_j_list.append(ai_int)
                idx_i = np.asarray(pair_i_list, dtype=np.int64)
                idx_j = np.asarray(pair_j_list, dtype=np.int64)
                ra = res_arr[idx_i]
                rb = res_arr[idx_j]
            else:
                idx_i = idx_j = ra = rb = np.empty(0, dtype=np.int64)
        else:
            raw_pairs = tree.query_pairs(r=PAIR_CUTOFF_A, output_type="ndarray")
            if len(raw_pairs):
                idx_i = raw_pairs[:, 0]
                idx_j = raw_pairs[:, 1]
                ra = res_arr[idx_i]
                rb = res_arr[idx_j]
                inter = ra != rb
                idx_i = idx_i[inter]
                idx_j = idx_j[inter]
                ra = ra[inter]
                rb = rb[inter]
                swap = ra > rb
                if np.any(swap):
                    ti = idx_i[swap].copy()
                    idx_i[swap] = idx_j[swap]
                    idx_j[swap] = ti
                    tr = ra[swap].copy()
                    ra[swap] = rb[swap]
                    rb[swap] = tr
            else:
                idx_i = idx_j = ra = rb = np.empty(0, dtype=np.int64)

        w_atr = FAST_WEIGHTS["fa_atr"]
        w_rep = FAST_WEIGHTS["fa_rep"]
        w_hb = FAST_WEIGHTS["hbond_sr"]

        if len(idx_i):
            diff = all_xyz[idx_i] - all_xyz[idx_j]
            dists = np.sqrt(np.einsum("ij,ij->i", diff, diff))
            sigma = r_arr[idx_i] + r_arr[idx_j]
            eps = np.sqrt(eps_arr[idx_i] * eps_arr[idx_j])
            sigma_rep = sigma.copy()
            cp_weights = np.ones(len(idx_i), dtype=np.float64)

            pair_codes = ra * n_res + rb
            if pair_weights:
                bonded_codes = np.fromiter((u * n_res + v for u, v in pair_weights), dtype=np.int64, count=len(pair_weights))
                bonded_mask = np.isin(pair_codes, bonded_codes)
                for p in np.flatnonzero(bonded_mask):
                    key = (int(ra[p]), int(rb[p]))
                    cp_weights[p] = pair_weights[key].get((all_names[idx_i[p]], all_names[idx_j[p]]), 1.0)

            if qualifying_atom_pairs:
                hb_codes = np.fromiter((u * n_res + v for u, v in res_pair_hb_energy), dtype=np.int64, count=len(res_pair_hb_energy))
                hb_mask = np.isin(pair_codes, hb_codes)
                for p in np.flatnonzero(hb_mask):
                    ai, aj = int(idx_i[p]), int(idx_j[p])
                    strength = qualifying_atom_pairs.get((int(ra[p]), all_names[ai], int(rb[p]), all_names[aj]))
                    if strength:
                        softened = (min(sigma[p] * HB_DA_REP_SCALE, HB_DA_REP_MAX_SIGMA)
                                    if heavy_arr[ai] and heavy_arr[aj] else min(sigma[p], HB_HA_REP_SIGMA))
                        sigma_rep[p] += strength * (softened - sigma[p])

            fa_atr_raw, fa_rep_raw = _vectorized_lj(dists, sigma, sigma_rep, eps)
            fa_atr_w = w_atr * cp_weights * fa_atr_raw
            fa_rep_w = w_rep * cp_weights * fa_rep_raw

            # Tier-2 vectorized Lazaridis-Karplus desolvation (fa_sol) + united-atom soft steric clash (ua_fa_rep)
            sol_w = np.zeros(len(idx_i), dtype=np.float64)
            ua_rep_w = np.zeros(len(idx_i), dtype=np.float64)
            heavy_rep_w = np.zeros(len(idx_i), dtype=np.float64)
            heavy_pair = heavy_arr[idx_i] & heavy_arr[idx_j]
            if np.any(heavy_pair):
                hi = idx_i[heavy_pair]
                hj = idx_j[heavy_pair]
                hd = dists[heavy_pair]
                hsig = sigma[heavy_pair]
                hcp = cp_weights[heavy_pair]
                hsw = np.ones_like(hd)
                hsw_m = hd > LJ_SWITCH_START_A
                if np.any(hsw_m):
                    ht = (hd[hsw_m] - LJ_SWITCH_START_A) / (PAIR_CUTOFF_A - LJ_SWITCH_START_A)
                    hsw[hsw_m] = 1.0 - ht * ht * (3.0 - 2.0 * ht)
                d_sol = np.maximum(hd, 0.89 * hsig)
                ri = lk_r_arr[hi]
                rj = lk_r_arr[hj]
                ilam_i = lk_inv_lam_arr[hi]
                ilam_j = lk_inv_lam_arr[hj]
                xi = (d_sol - ri) * ilam_i
                xj = (d_sol - rj) * ilam_j
                sol_w[heavy_pair] = (
                    -_T2_W_SOL * _T2_LK_NORM * hcp * hsw / (d_sol * d_sol)
                    * (
                        lk_dg_arr[hi] * ilam_i * np.exp(-xi * xi) * lk_vol_arr[hj]
                        + lk_dg_arr[hj] * ilam_j * np.exp(-xj * xj) * lk_vol_arr[hi]
                    )
                )
                sigma_ua = ua_r_arr[hi] + ua_r_arr[hj]
                h_rep_soft = sigma_rep[heavy_pair]
                sigma_ua = np.where(h_rep_soft < hsig, h_rep_soft, sigma_ua)
                _, ua_rep_raw = _vectorized_lj(hd, hsig, sigma_ua, eps[heavy_pair])
                ua_rep_w[heavy_pair] = w_rep * hcp * ua_rep_raw
                heavy_rep_w[heavy_pair] = fa_rep_w[heavy_pair]

            order = np.lexsort((idx_j, idx_i, pair_codes))
            sorted_codes = pair_codes[order]
            uniq_codes, starts = np.unique(sorted_codes, return_index=True)

            tot_atr = np.add.reduceat(fa_atr_w[order], starts)
            tot_rep = np.add.reduceat(fa_rep_w[order], starts)
            tot_sol = np.add.reduceat(sol_w[order], starts)
            tot_ua_rep = np.add.reduceat(ua_rep_w[order], starts)
            tot_heavy_rep = np.add.reduceat(heavy_rep_w[order], starts)

            sc_i = sc_arr[idx_i[order]]
            sc_j = sc_arr[idx_j[order]]
            sca_atr = np.add.reduceat(np.where(sc_i, fa_atr_w[order], 0.0), starts)
            sca_rep = np.add.reduceat(np.where(sc_i, fa_rep_w[order], 0.0), starts)
            scb_atr = np.add.reduceat(np.where(sc_j, fa_atr_w[order], 0.0), starts)
            scb_rep = np.add.reduceat(np.where(sc_j, fa_rep_w[order], 0.0), starts)

            ends = np.empty_like(starts)
            ends[:-1] = starts[1:]
            ends[-1] = len(order)
            code_to_group = {int(c): g for g, c in enumerate(uniq_codes)}
        else:
            order = starts = ends = np.empty(0, dtype=np.int64)
            dists = sigma = cp_weights = np.empty(0, dtype=np.float64)
            tot_atr = tot_rep = tot_sol = tot_ua_rep = tot_heavy_rep = sca_atr = sca_rep = scb_atr = scb_rep = np.empty(0, dtype=np.float64)
            code_to_group = {}

        row_by_pair: dict[tuple[int, int], dict[str, Any]] = {}
        base_row_by_pair: dict[tuple[int, int], dict[str, Any]] = {}
        sol_by_pair: dict[tuple[int, int], float] = {}
        ua_rep_by_pair: dict[tuple[int, int], float] = {}
        heavy_rep_by_pair: dict[tuple[int, int], float] = {}
        if incremental:
            assert parent_ref is not None and dirty_res is not None
            p_full = parent_ref.energy_row_by_pair
            p_base = parent_ref.energy_base_row_by_pair
            p_sol = parent_ref.sol_by_pair
            p_ua = parent_ref.ua_rep_by_pair
            p_heavy = parent_ref.heavy_rep_by_pair
            for pkey, prow in p_full.items():
                u, v = pkey
                if u not in dirty_res and v not in dirty_res:
                    base_row_by_pair[pkey] = p_base[pkey]
                    if focus_keys is None:
                        row_by_pair[pkey] = prow
                    elif u in focus_indices or v in focus_indices:
                        row_by_pair[pkey] = _shallow_copy_pair_row(prow, focus_keys)
                    else:
                        row_by_pair[pkey] = p_base[pkey]
            for pkey, sval in p_sol.items():
                u, v = pkey
                if u not in dirty_res and v not in dirty_res:
                    sol_by_pair[pkey] = sval
            for pkey, uval in p_ua.items():
                u, v = pkey
                if u not in dirty_res and v not in dirty_res:
                    ua_rep_by_pair[pkey] = uval
            for pkey, hval in p_heavy.items():
                u, v = pkey
                if u not in dirty_res and v not in dirty_res:
                    heavy_rep_by_pair[pkey] = hval
            dirty_hb_keys = {k for k in res_pair_hb_energy if k[0] in dirty_res or k[1] in dirty_res}
            eval_pair_keys = sorted({(c // n_res, c % n_res) for c in code_to_group} | dirty_hb_keys)
        else:
            eval_pair_keys = sorted({(c // n_res, c % n_res) for c in code_to_group} | set(res_pair_hb_energy.keys()))

        cached_ids = {id(r) for r in row_by_pair.values() if "sidechain_a" in r or "sidechain_b" in r}
        for u, v in eval_pair_keys:
            code = u * n_res + v
            g = code_to_group.get(code)
            atr_val = float(tot_atr[g]) if g is not None else 0.0
            rep_val = float(tot_rep[g]) if g is not None else 0.0
            sol_val = float(tot_sol[g]) if g is not None else 0.0
            ua_rep_val = float(tot_ua_rep[g]) if g is not None else 0.0
            heavy_rep_val = float(tot_heavy_rep[g]) if g is not None else 0.0
            hb_val = w_hb * float(res_pair_hb_energy.get((u, v), 0.0))

            if sol_val != 0.0:
                sol_by_pair[(u, v)] = sol_val
            if ua_rep_val != 0.0:
                ua_rep_by_pair[(u, v)] = ua_rep_val
            if heavy_rep_val != 0.0:
                heavy_rep_by_pair[(u, v)] = heavy_rep_val

            terms: dict[str, float] = {"fa_rep": rep_val}
            if atr_val != 0.0:
                terms["fa_atr"] = atr_val
            if hb_val != 0.0:
                terms["hbond_sr"] = hb_val

            if atr_val == 0.0 and rep_val == 0.0 and hb_val == 0.0:
                continue

            rec_u, rec_v = residues[u], residues[v]
            base_row: dict[str, Any] = {
                "residue_a": {"chain": rec_u.chain, "position": rec_u.position},
                "residue_b": {"chain": rec_v.chain, "position": rec_v.position},
                "weighted_total": math.fsum(terms.values()),
                "weighted_terms": terms,
            }
            base_row_by_pair[(u, v)] = base_row
            row = base_row

            if u in focus_indices or v in focus_indices:
                row = dict(base_row)
                slice_indices = order[starts[g]:ends[g]] if g is not None else ()
                for side, r_idx, s_atr, s_rep in (
                    ("a", u, float(sca_atr[g]) if g is not None else 0.0, float(sca_rep[g]) if g is not None else 0.0),
                    ("b", v, float(scb_atr[g]) if g is not None else 0.0, float(scb_rep[g]) if g is not None else 0.0),
                ):
                    if r_idx not in focus_indices:
                        continue
                    examined_heavy = excluded_cp = 0
                    best_contact: tuple[tuple[float, float, str, str], dict[str, Any]] | None = None
                    if has_sc_heavy[r_idx] and len(slice_indices):
                        for p in slice_indices:
                            ai, aj = int(idx_i[p]), int(idx_j[p])
                            if not (heavy_arr[ai] and heavy_arr[aj]):
                                continue
                            if (side == "a" and not sc_arr[ai]) or (side == "b" and not sc_arr[aj]):
                                continue
                            examined_heavy += 1
                            if cp_weights[p] <= 0.0:
                                excluded_cp += 1
                                continue
                            d_val = float(dists[p])
                            rad_sum = float(sigma[p])
                            gap = d_val - rad_sum
                            na, nb = all_names[ai], all_names[aj]
                            ckey = (gap, d_val, na, nb)
                            if best_contact is None or ckey < best_contact[0]:
                                best_contact = (ckey, {
                                    "atom_a": na,
                                    "atom_b": nb,
                                    "distance_A": d_val,
                                    "lj_radius_sum_A": rad_sum,
                                    "surface_gap_A": gap,
                                    "countpair_eligible": True,
                                })
                    sc_terms = {"fa_atr": s_atr, "fa_rep": s_rep}
                    row["sidechain_" + side] = {
                        "partition": "sidechain_to_all",
                        "examined_heavy_atom_pairs": examined_heavy,
                        "excluded_by_countpair": excluded_cp,
                        "method": FAST_SIDECHAIN_METHOD,
                        "weighted_terms": sc_terms,
                        "weighted_lj": math.fsum((s_atr, s_rep)),
                        "nearest_contact": best_contact[1] if best_contact is not None else None,
                    }

            row_by_pair[(u, v)] = row

        pairs_out = [row_by_pair[k] for k in sorted(row_by_pair)]
        envelope = {
            "schema": FAST_ENERGY_SCHEMA,
            "structure_sha256": structure_sha256,
            "scorefunction": FAST_SCOREFUNCTION,
            "weights_sha256": FAST_WEIGHTS_SHA256,
            "energy_policy_sha256": FAST_SCORER_POLICY_SHA256,
            "decompose_bb_hb_into_pair_energies": True,
            "complete": True,
            "scope": "all short-range 6.0 A pair edges",
            "pairs": pairs_out,
            "sidechain_partition_validation": _validation(pairs_out, cached_ids),
        }
        return envelope, row_by_pair, base_row_by_pair, sol_by_pair, ua_rep_by_pair, heavy_rep_by_pair

    def _compute_polar_sasa(
        self,
        structure: _ParsedStructure,
        heavy_xyz: np.ndarray,
        heavy_r: np.ndarray,
        heavy_tree: cKDTree,
        polar_entries: list[tuple[int, int, str, str]],
        parent_ref: _CachedParent | None,
        changed_heavy_tree: cKDTree | None,
        can_reuse_parent: bool,
    ) -> dict[tuple[str, int, str], float]:
        if not polar_entries:
            return {}

        max_r = float(heavy_r.max()) if len(heavy_r) else (2.0 + self.sasa_probe_radius)
        dirty_radius = max_r + max(max_r, parent_ref.max_radius if parent_ref else 0.0) + 1e-6

        sasa_by_site: dict[tuple[str, int, str], float] = {}
        recompute_indices: list[int] = []

        if can_reuse_parent and parent_ref is not None:
            if changed_heavy_tree is None:
                for entry_idx, (h_idx, r_idx, aname, _) in enumerate(polar_entries):
                    rec = structure.residues[r_idx]
                    site = (rec.chain, rec.position, aname)
                    cached = parent_ref.sasa_by_site.get(site)
                    if cached is not None:
                        sasa_by_site[site] = cached
                    else:
                        recompute_indices.append(entry_idx)
            else:
                polar_h_ids = np.fromiter((e[0] for e in polar_entries), dtype=np.int64, count=len(polar_entries))
                dists = changed_heavy_tree.query(heavy_xyz[polar_h_ids])[0]
                for entry_idx, (h_idx, r_idx, aname, _) in enumerate(polar_entries):
                    rec = structure.residues[r_idx]
                    site = (rec.chain, rec.position, aname)
                    cached = parent_ref.sasa_by_site.get(site)
                    if cached is not None and dists[entry_idx] > dirty_radius:
                        sasa_by_site[site] = cached
                    else:
                        recompute_indices.append(entry_idx)
        else:
            recompute_indices = list(range(len(polar_entries)))

        if recompute_indices:
            query_ids = np.fromiter((polar_entries[e][0] for e in recompute_indices), dtype=np.int64, count=len(recompute_indices))
            query_xyz = heavy_xyz[query_ids]
            search_r = float(heavy_r[query_ids].max()) + max_r
            ball_lists = heavy_tree.query_ball_point(query_xyz, r=search_r)
            for local_i, entry_idx in enumerate(recompute_indices):
                h_idx, r_idx, aname, _ = polar_entries[entry_idx]
                rec = structure.residues[r_idx]
                site = (rec.chain, rec.position, aname)
                sasa_by_site[site] = _compute_single_sasa(
                    heavy_xyz[h_idx],
                    float(heavy_r[h_idx]),
                    heavy_xyz,
                    heavy_r,
                    ball_lists[local_i],
                    h_idx,
                )

        return sasa_by_site

    def observe(self, structure_path, required_states=None, *, energy_focus=None, _parent_ref=None):
        observation, cache = self._evaluate(structure_path, required_states, energy_focus=energy_focus,
                                            _parent_ref=_parent_ref)
        return _detach_observation(observation), deepcopy(cache) if _parent_ref else cache

    def _evaluate(
        self,
        structure_path: str | Path,
        required_states: Mapping[str, str] | None = None,
        *,
        energy_focus: set[str] | None = None,
        _parent_ref: _CachedParent | None = None,
    ) -> tuple[dict[str, Any], _CachedParent]:
        started = time.perf_counter()
        structure_id = _file_identity(structure_path)
        states = _normalize_required_states(required_states)
        # Keep one immutable heavy model for repeated previews. Only residue
        # state/terminal flags vary across calls. Public observe() detaches
        # the returned cache, including any shared coordinate inventories.
        if _parent_ref is not None:
            if self._last_preview is None or self._last_preview[0] != structure_id:
                self._last_preview = structure_id, parse_structure(structure_id["path"])
            structure = copy(self._last_preview[1])
            structure.residues = [copy(r) for r in structure.residues]
            structure.by_key = {r.key: r for r in structure.residues}
        else:
            structure = parse_structure(structure_id["path"])
        missing = (set(self.binder_chains) | set(self.target_chains)) - set(structure.chains)
        if missing:
            raise ValueError(f"Missing configured chains: {sorted(missing)}")
        residues = structure.residues
        intra, inter, partners, prev_peptide = self._collect_bonded_graph(structure)
        microstate_changes = self._apply_required_states(structure, states, partners)
        topology = (intra, inter, partners, prev_peptide)
        # Bind declarations by physical endpoint, independent of order, duplicates
        # and file format. Configured bonds already belong to protocol_payload, so
        # only unconfigured file declarations change source_bonds_sha256.
        protocol, protocol_sha256 = self.protocol_payload, self.protocol_sha256
        if structure.source_bonds:
            extra = sorted({tuple(sorted(bond)) for bond in structure.source_bonds} - set(self.covalent_bonds))
            if extra:
                protocol = {**protocol, "source_bonds_sha256": _digest(extra)}
                protocol_sha256 = _digest(protocol)
        res_fingerprints = [
            (r.chain, r.position, r.resname, r.residue_type, r.is_polymer, r.hetero, r.segment,
             r.n_terminal, tuple(r.atom_order), tuple(r.elements.values()), tuple(r.atoms.values()))
            for r in residues
        ]
        can_reuse_parent = (
            _parent_ref is not None and _parent_ref.topology == topology
            and _parent_ref.observation["protocol_sha256"] == protocol_sha256
            and _parent_ref.structure.index_by_key == structure.index_by_key
        )
        changed_res = set()
        if can_reuse_parent:
            changed_res = {i for i, fp in enumerate(res_fingerprints) if fp != _parent_ref.res_fingerprints[i]}
            # A moved carbon changes its successor's rigid H and, in turn,
            # nearby rotatable acceptors. Include both old and new neighborhoods.
            changed_res.update(i for i, j in prev_peptide.items()
                               if residues[j].atoms.get("C") != _parent_ref.structure.residues[j].atoms.get("C"))
            # Substituted donor geometry also depends on external bonded atoms.
            changed_res.update(i for (i, _), neighbors in partners.items() for j, name in neighbors
                               if residues[j].atoms[name] != _parent_ref.structure.residues[j].atoms[name])
            if len(changed_res) > max(16, len(residues) // 4):
                can_reuse_parent = False

        res_lig_chem = []
        intra_adj = []
        for idx, rec in enumerate(residues):
            chem = None
            if not rec.is_polymer:
                chem = self.ligand_chemistry.get(rec.resname) or self.ligand_chemistry.get("__DEFAULT__")
                if chem is None:
                    if self.ligand_chemistry or not self.allow_heuristic_ligand_typing:
                        raise ValueError(f"Missing ligand chemistry for {rec.resname} at {rec.key}")
                else:
                    types = chem["atom_types"]
                    if types.keys() != rec.atoms.keys():
                        raise ValueError(f"Missing ligand atoms or types at {rec.key}: {sorted(types.keys() ^ rec.atoms.keys())}")
                    for name, info in types.items():
                        if info["element"] != rec.elements[name]:
                            raise ValueError(f"Ligand element mismatch at {rec.key}:{name}")
                    bound = chem["bound_connection"]
                    if bound:
                        protein, ligand = (_resolve_covalent_endpoint(bound[k], structure, normalized=True)
                                           for k in ("protein", "ligand"))
                        if ligand[0] != idx or tuple(sorted((protein, ligand))) not in inter:
                            raise ValueError(f"Missing expected bound connection at {rec.key}")
                        variant = bound.get("cys_variant")
                        if variant and (protein[1] != "SG" or residues[protein[0]].residue_type != variant):
                            raise ValueError(f"Missing expected bound variant {variant} at {rec.key}")
            res_lig_chem.append(chem)
            if can_reuse_parent and idx not in changed_res:
                intra_adj.append(_parent_ref.intra_adj[idx])
            else:
                intra_adj.append(_infer_heavy_adjacency(rec, chem["adjacency"] if chem else None, intra.get(idx, ())))
            if chem:
                for name, info in chem["atom_types"].items():
                    degree = len(intra_adj[idx][name]) + len(partners.get((idx, name), ()))
                    _validate_ligand_environment(rec, name, info, degree, chem["extra_order"][name])

        donor_flags: list[dict[str, bool]] = []
        acceptor_flags: list[dict[str, bool]] = []
        is_bb_flags: list[dict[str, bool]] = []
        lj_params_by_res: list[dict[str, tuple[float, float]]] = []
        atom_types_by_res: list[dict[str, str]] = []

        heavy_xyz_list: list[Vec3] = []
        heavy_vdw_probe: list[float] = []
        heavy_lj_r_list: list[float] = []
        heavy_lj_eps_list: list[float] = []
        heavy_res_idx_list: list[int] = []
        heavy_chain_list: list[str] = []
        for r_idx, rec in enumerate(residues):
            if can_reuse_parent and r_idx not in changed_res:
                assert _parent_ref is not None
                df = _parent_ref.donor_flags[r_idx].copy()
                af = _parent_ref.acceptor_flags[r_idx]
                bf = _parent_ref.is_bb_flags[r_idx]
                lf = _parent_ref.lj_params_by_res[r_idx]
                tf = _parent_ref.atom_types_by_res[r_idx]
            else:
                df, af, bf, lf, tf = {}, {}, {}, {}, {}
                for aname in rec.atom_order:
                    donor, acceptor, is_bb, lj_r, lj_eps = self._atom_role_and_lj(rec, aname, res_lig_chem[r_idx])
                    df[aname] = donor
                    af[aname] = acceptor
                    bf[aname] = is_bb
                    lf[aname] = (lj_r, lj_eps)
                    tf[aname] = self._atom_rosetta_type(rec, aname, res_lig_chem[r_idx])
            for aname in rec.atom_order:
                lj_r, lj_eps = lf[aname]
                heavy_xyz_list.append(rec.atoms[aname])
                heavy_vdw_probe.append(VDW_RADII.get(rec.elements[aname], 1.70) + self.sasa_probe_radius)
                heavy_lj_r_list.append(lj_r)
                heavy_lj_eps_list.append(lj_eps)
                heavy_res_idx_list.append(r_idx)
                heavy_chain_list.append(rec.chain)
            donor_flags.append(df)
            acceptor_flags.append(af)
            is_bb_flags.append(bf)
            lj_params_by_res.append(lf)
            atom_types_by_res.append(tf)

        heavy_xyz = np.asarray(heavy_xyz_list, dtype=np.float64) if heavy_xyz_list else np.empty((0, 3))
        heavy_r = np.asarray(heavy_vdw_probe, dtype=np.float64)
        heavy_lj_r = np.asarray(heavy_lj_r_list, dtype=np.float64)
        heavy_lj_eps = np.asarray(heavy_lj_eps_list, dtype=np.float64)
        heavy_res_idx = np.asarray(heavy_res_idx_list, dtype=np.int64)
        heavy_tree = cKDTree(heavy_xyz) if len(heavy_xyz) else None

        h_coords, donor_to_h, rotatable = self._build_polar_hydrogens(
            structure, intra_adj, prev_peptide, partners, donor_flags, acceptor_flags, res_lig_chem
        )
        # Only a placed hydrogen confers donor status. This covers fully
        # substituted donors and incomplete protein fragments lacking a frame.
        polar_entries = []
        offset = 0
        for i, rec in enumerate(residues):
            for local_idx, name in enumerate(rec.atom_order):
                donor = name in donor_to_h[i]
                donor_flags[i][name] = donor
                acceptor = acceptor_flags[i][name]
                if donor or acceptor:
                    role = "BOTH" if donor and acceptor else ("DONOR" if donor else "ACCEPTOR")
                    polar_entries.append((offset + local_idx, i, name, role))
            offset += len(rec.atom_order)
        pair_weights = _countpair_weights(intra_adj, inter, donor_to_h, _parent_ref if can_reuse_parent else None)
        changed_heavy_tree = None
        if can_reuse_parent:
            # An intra-residue edit may alter a shortest path between two
            # otherwise unchanged residues. Compare all effective exclusions.
            old_weights = _parent_ref.pair_weights
            for key in pair_weights.keys() | old_weights.keys():
                if pair_weights.get(key) != old_weights.get(key) and changed_res.isdisjoint(key):
                    changed_res.update(key)
            if changed_res:
                changed_pts = [xyz for i in changed_res for model in (structure, _parent_ref.structure)
                               for xyz in model.residues[i].atoms.values()]
                changed_heavy_tree = cKDTree(changed_pts)
        if heavy_tree is not None:
            hopt_info, rot_phis, rot_shifts, dirty_rot_res = self._optimize_rotatable_hydrogens(
                structure, rotatable, h_coords, donor_to_h, intra_adj,
                acceptor_flags, donor_flags, pair_weights,
                heavy_xyz, heavy_res_idx, heavy_lj_r, heavy_lj_eps, heavy_tree,
                parent_ref=_parent_ref if can_reuse_parent else None,
                changed_heavy_tree=changed_heavy_tree,
                changed_res=changed_res,
            )
        else:
            hopt_info = {"seconds": 0.0, "rotatable_sites": 0, "changed_sites": 0, "max_h_shift_A": 0.0}
            rot_phis, rot_shifts, dirty_rot_res = {}, {}, set()

        dirty_res = (changed_res | dirty_rot_res) if can_reuse_parent else None

        hbonds, hbonds_by_pair, satisfied_sites, res_pair_hb_energy, qualifying_atom_pairs = self._detect_hbonds(
            structure, h_coords, donor_to_h, intra_adj, donor_flags, acceptor_flags, pair_weights, prev_peptide,
            parent_ref=_parent_ref if can_reuse_parent else None,
            dirty_res=dirty_res,
        )

        if energy_focus is None:
            focus_indices = set(range(len(residues)))
        else:
            focus_indices = {structure.index_by_key[k] for k in energy_focus if k in structure.index_by_key}

        energy_pairs, energy_row_by_pair, energy_base_row_by_pair, sol_by_pair, ua_rep_by_pair, heavy_rep_by_pair = (
            self._compute_energy_pairs(
                structure, structure_id["sha256"], h_coords, donor_to_h, is_bb_flags,
                lj_params_by_res, atom_types_by_res, pair_weights, res_pair_hb_energy,
                qualifying_atom_pairs, focus_indices,
                parent_ref=_parent_ref if can_reuse_parent else None,
                dirty_res=dirty_res,
            )
        )

        binder_set = set(self.binder_chains)
        target_set = set(self.target_chains)
        binder_mask = np.asarray([c in binder_set for c in heavy_chain_list], dtype=bool)
        target_mask = np.asarray([c in target_set for c in heavy_chain_list], dtype=bool)

        nearest_other = np.full(len(heavy_xyz), math.inf, dtype=np.float64)
        nearest_crossgroup = math.inf
        if np.any(binder_mask) and np.any(target_mask):
            b_tree = cKDTree(heavy_xyz[binder_mask])
            t_tree = cKDTree(heavy_xyz[target_mask])
            b_to_t = t_tree.query(heavy_xyz[binder_mask])[0]
            t_to_b = b_tree.query(heavy_xyz[target_mask])[0]
            nearest_other[binder_mask] = b_to_t
            nearest_other[target_mask] = t_to_b
            nearest_crossgroup = float(min(b_to_t.min(), t_to_b.min()))
        interface_empty = not (nearest_crossgroup <= self.interface_distance)

        sasa_by_site = (
            self._compute_polar_sasa(
                structure, heavy_xyz, heavy_r, heavy_tree, polar_entries,
                _parent_ref, changed_heavy_tree, can_reuse_parent,
            )
            if heavy_tree is not None
            else {}
        )

        polar_atoms: list[dict[str, Any]] = []
        interface_polar_count = 0
        satisfied_interface_polar = 0
        complex_buns = 0
        interface_buns = 0

        for h_idx, r_idx, aname, role in polar_entries:
            rec = residues[r_idx]
            site = (rec.chain, rec.position, aname)
            sasa = float(sasa_by_site.get(site, 0.0))
            buried = bool(sasa <= self.buried_sasa_cutoff)
            satisfied = site in satisfied_sites
            is_iface = bool(nearest_other[h_idx] <= self.interface_distance)
            if is_iface:
                interface_polar_count += 1
                if satisfied:
                    satisfied_interface_polar += 1
            if buried and not satisfied:
                complex_buns += 1
                if is_iface:
                    interface_buns += 1
            coord = rec.atoms[aname]
            polar_atoms.append({
                "atom": {"chain": rec.chain, "position": rec.position, "atom": aname},
                "xyz": [coord[0], coord[1], coord[2]],
                "role": role,
                "source_present": True,
                "residue_name": rec.resname,
                "residue_type": rec.residue_type,
                "buried": buried,
                "satisfied": satisfied,
                "interface": is_iface,
                "sasa_A2": sasa,
            })

        interfacial_hb_count = sum(1 for hb in hbonds if hb["qualifying"] and hb["crossgroup"])
        interface_pair_energy = math.fsum(
            row["weighted_total"]
            for row in energy_pairs["pairs"]
            if (
                (row["residue_a"]["chain"] in binder_set and row["residue_b"]["chain"] in target_set)
                or (row["residue_a"]["chain"] in target_set and row["residue_b"]["chain"] in binder_set)
            )
        )
        total_pair_energy = math.fsum(row["weighted_total"] for row in energy_pairs["pairs"])
        total_raw_fa_rep = math.fsum(
            row["weighted_terms"].get("fa_rep", 0.0) for row in energy_pairs["pairs"]
        )
        interface_raw_fa_rep = math.fsum(
            row["weighted_terms"].get("fa_rep", 0.0)
            for row in energy_pairs["pairs"]
            if (
                (row["residue_a"]["chain"] in binder_set and row["residue_b"]["chain"] in target_set)
                or (row["residue_a"]["chain"] in target_set and row["residue_b"]["chain"] in binder_set)
            )
        )
        total_fa_sol = math.fsum(sol_by_pair.values())
        interface_fa_sol = math.fsum(
            val
            for (u, v), val in sol_by_pair.items()
            if (
                (residues[u].chain in binder_set and residues[v].chain in target_set)
                or (residues[u].chain in target_set and residues[v].chain in binder_set)
            )
        )
        total_ua_fa_rep = math.fsum(ua_rep_by_pair.values())
        interface_ua_fa_rep = math.fsum(
            val
            for (u, v), val in ua_rep_by_pair.items()
            if (
                (residues[u].chain in binder_set and residues[v].chain in target_set)
                or (residues[u].chain in target_set and residues[v].chain in binder_set)
            )
        )
        total_heavy_fa_rep = math.fsum(heavy_rep_by_pair.values())
        interface_heavy_fa_rep = math.fsum(
            val
            for (u, v), val in heavy_rep_by_pair.items()
            if (
                (residues[u].chain in binder_set and residues[v].chain in target_set)
                or (residues[u].chain in target_set and residues[v].chain in binder_set)
            )
        )
        tier2_physics = {
            "total_pair_energy": float(total_pair_energy),
            "interface_pair_energy": float(interface_pair_energy),
            "total_raw_fa_rep": float(total_raw_fa_rep),
            "interface_raw_fa_rep": float(interface_raw_fa_rep),
            "total_heavy_fa_rep": float(total_heavy_fa_rep),
            "interface_heavy_fa_rep": float(interface_heavy_fa_rep),
            "total_fa_sol": float(total_fa_sol),
            "interface_fa_sol": float(interface_fa_sol),
            "total_ua_fa_rep": float(total_ua_fa_rep),
            "interface_ua_fa_rep": float(interface_ua_fa_rep),
            "total_energy_with_sol_ua": float(
                total_pair_energy - total_heavy_fa_rep + total_ua_fa_rep + total_fa_sol
            ),
            "interface_energy_with_sol_ua": float(
                interface_pair_energy - interface_heavy_fa_rep + interface_ua_fa_rep + interface_fa_sol
            ),
        }

        metrics = {
            "interface_polar_count": interface_polar_count,
            "satisfied_interface_polar_count": satisfied_interface_polar,
            "interface_polar_satisfaction": (
                satisfied_interface_polar / interface_polar_count if interface_polar_count else None
            ),
            "interfacial_hbond_count": interfacial_hb_count,
            "short_range_interface_pair_energy": float(interface_pair_energy),
            "complex_buns": complex_buns,
            "interface_buns": interface_buns,
        }

        residue_types = [
            {"chain": rec.chain, "position": rec.position, "residue_type": rec.residue_type}
            for rec in residues
        ]

        provenance = {
            "structure_sha256": structure_id["sha256"],
            "burial_definition": "bound-complex atomic SASA <= buried_sasa_cutoff; not interface-induced delta SASA",
            "buried_sasa_cutoff": str(self.buried_sasa_cutoff),
            "hbond_energy_cutoff": str(self.hbond_energy_cutoff),
            "hbond_method": FAST_HBOND_METHOD,
            "interface_definition": "nearest other-group heavy atom distance <= interface_distance; not HB definition",
            "interface_distance": str(self.interface_distance),
            "nearest_crossgroup_heavy_atom_distance": (
                str(nearest_crossgroup) if math.isfinite(nearest_crossgroup) else "inf"
            ),
            "pair_energy_method": "direct weighted 6.0 A short-range pair graph (fa_atr + fa_rep + hbond_sr); CountPair excluded",
            "physical_chain_author_ids": canonical_json(structure.chain_author_ids),
            "polar_role_definition": ("protein microstate roles + ligand typing; BOTH=donor and acceptor; "
                                      f"heuristic diagnostics={self.allow_heuristic_ligand_typing}"),
            "residue_identity": "1-based physical chain ordinal (CHAIN:ORDINAL)",
            "sasa_method": "Fibonacci 162-point Shrake-Rupley atomic SASA over all heavy atoms",
            "sasa_probe_radius": str(self.sasa_probe_radius),
            "satisfaction_definition": "atom participates in at least one qualifying directional H-bond in the same pose",
            "scorefunction": FAST_SCOREFUNCTION,
            "source_chain_namespace": "physical mmCIF label_asym_id / PDB chain",
            "extra_residue_params": canonical_json(protocol),
            "pyrosetta_version": "none (fast_physical_v1 zero-pyrosetta)",
            "decompose_bb_hb_into_pair_energies": "true",
            "shape_method": "none (pair energy + SASA/BUN audit only)",
        }

        hydrogen_optimization = {
            "performed": True,
            "method": "fast_physical_v1 rigid + 2-sweep coordinate-ascent rotatable polar H",
            "scorefunction": FAST_SCOREFUNCTION,
            "seconds": float(hopt_info["seconds"]),
            "all_histidine_tautomers_fixed": True,
            "flip_HNQ": False,
            "microstate_changes": microstate_changes,
            "heavy_max_displacement_A": 0.0,
            "heavy_coordinate_equality": "exact",
            "heavy_atom_count": structure.heavy_atom_count,
            "rotatable_sites": hopt_info["rotatable_sites"],
            "changed_rotatable_sites": hopt_info["changed_sites"],
            "max_hydrogen_shift_A": float(hopt_info["max_h_shift_A"]),
        }

        observation = {
            "schema": SCHEMA,
            "structure": structure_id,
            "binder_chains": list(self.binder_chains),
            "target_chains": list(self.target_chains),
            "hbonds": hbonds,
            "polar_atoms": polar_atoms,
            "residue_types": residue_types,
            "energy_pairs": energy_pairs,
            "tier2_physics": tier2_physics,
            "provenance": provenance,
            "metrics": metrics,
            "interface_empty": interface_empty,
            "heavy_atoms_unchanged": True,
            "hydrogen_optimization": hydrogen_optimization,
            "required_states": states,
            "native_identity_sha256": self.native_identity_sha256,
            "protocol_sha256": protocol_sha256,
            "audit_seconds": time.perf_counter() - started,
        }

        cached = _CachedParent(
            structure=structure,
            observation=observation,
            sasa_by_site=sasa_by_site,
            rotatable_phi_by_site=rot_phis,
            rotatable_initial_shift=rot_shifts,
            hbonds_by_pair=hbonds_by_pair,
            energy_row_by_pair=energy_row_by_pair,
            energy_base_row_by_pair=energy_base_row_by_pair,
            res_fingerprints=res_fingerprints,
            topology=topology,
            pair_weights=pair_weights,
            donor_to_h=donor_to_h,
            max_radius=float(heavy_r.max()),
            intra_adj=intra_adj,
            donor_flags=donor_flags,
            acceptor_flags=acceptor_flags,
            is_bb_flags=is_bb_flags,
            lj_params_by_res=lj_params_by_res,
            atom_types_by_res=atom_types_by_res,
            sol_by_pair=sol_by_pair,
            ua_rep_by_pair=ua_rep_by_pair,
            heavy_rep_by_pair=heavy_rep_by_pair,
        )
        return observation, cached

    def _get_or_observe_parent(
        self,
        parent: str | Path,
        parent_required_states: Mapping[str, str] | None,
    ) -> tuple[_CachedParent, bool]:
        parent_id = _file_identity(parent)
        p_states = _normalize_required_states(parent_required_states)
        cache_key = _digest({
            "parent_sha256": parent_id["sha256"],
            "states": p_states,
            "protocol_sha256": self.protocol_sha256,
        })
        hit = cache_key in self.parent_cache
        if not hit:
            _, cached = self._evaluate(parent_id["path"], p_states, energy_focus=None)
            self.parent_cache[cache_key] = cached
            while len(self.parent_cache) > self.parent_cache_maxsize:
                self.parent_cache.popitem(last=False)
        self.parent_cache.move_to_end(cache_key)
        return self.parent_cache[cache_key], hit

    def request(
        self,
        *,
        preview: str | Path,
        parent: str | Path | None = None,
        required_states: Mapping[str, str] | None = None,
        parent_required_states: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        """Observe preview (and optional cached parent) with NativeObserver-compatible response."""
        states = _normalize_required_states(required_states)
        parent_cached: _CachedParent | None = None
        parent_hit = False
        if parent is not None:
            parent_cached, parent_hit = self._get_or_observe_parent(parent, parent_required_states)

        focus = set(states) if states else None
        observation, _ = self._evaluate(preview, states, energy_focus=focus, _parent_ref=parent_cached)

        result: dict[str, Any] = {
            "status": "ok",
            "observation": _detach_observation(observation),
            "receipt": {
                "scorer": FAST_SCOREFUNCTION,
                "native_identity": deepcopy(self.identity_payload),
                "energy_policy": deepcopy(FAST_SCORER_POLICY),
                "energy_policy_sha256": FAST_SCORER_POLICY_SHA256,
                "weights_sha256": FAST_WEIGHTS_SHA256,
                "protocol_sha256": observation["protocol_sha256"],
            },
        }
        if parent_cached is not None:
            p_orig = parent_cached.observation
            p_ep = p_orig["energy_pairs"]
            if focus is None:
                parent_pairs = list(p_ep["pairs"])
            else:
                focus_idx = {
                    parent_cached.structure.index_by_key[k]
                    for k in focus
                    if k in parent_cached.structure.index_by_key
                }
                p_full = parent_cached.energy_row_by_pair
                p_base = parent_cached.energy_base_row_by_pair
                parent_pairs = [
                    _shallow_copy_pair_row(p_full[k], focus) if (k[0] in focus_idx or k[1] in focus_idx) else p_base[k]
                    for k in sorted(p_full)
                ]
            parent_obs = {
                **p_orig,
                "energy_pairs": {
                    **p_ep,
                    "pairs": parent_pairs,
                    "sidechain_partition_validation": _validation(
                        parent_pairs, {id(row) for row in parent_pairs} if parent_hit else set()),
                },
            }
            result["parent_observation"] = _detach_observation(parent_obs)
            result["receipt"]["parent_cache_hit"] = parent_hit
        else:
            result["parent_observation"] = None
        return result
