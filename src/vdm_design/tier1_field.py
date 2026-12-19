"""Tier-1 vectorized one-body physical environment field for single-site vdM pre-screening.

Pure NumPy (zero PyRosetta dependency). Precomputes a per-parent fixed protein +
ligand environment field once per parent structure and batch-scores thousands of
single-site sidechain placements in a single vectorized float32 pass (~50-70 us
per placement):

- Rosetta ``ref2015`` ``fa_standard`` split Lennard-Jones (``fa_atr``, ``fa_rep``)
- United-atom implicit-H steric shell (``+0.20 A`` on H-bearing heavy atoms, with
  one-sided implicit-H excess when subtracting WT so cavity deletions never
  receive artificial WT-shell relief)
- Symmetric Lazaridis-Karplus desolvation (``fa_sol``)
- Directional heavy-atom hydrogen-bond term (``hbond``)
- Vectorized ``chi1``/``chi2`` Dunbrack-like rotamer prior (``rot``)
- Rosetta ``ref2015`` amino-acid reference energy delta (``d_ref``)

Supports non-covalent ligands, multi-chain protein complexes (AB, ABC, ...),
and covalent receptor-ligand bonds (e.g. CYS:SG-ZBV:CAB) with exact backbone
and peptide-predecessor covalent exclusions.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
from typing import Any

from Bio.PDB import MMCIFParser, PDBParser
from Bio.SeqUtils import seq1, seq3
import numpy as np

from .geometry import CLASH_SCALE, MAINCHAIN, RADII


def _canonical_protein_states() -> Mapping[str, Mapping[str, tuple[str, str, bool, bool, bool]]]:
    """Lazily fetch canonical protein microstate atom tables without circular imports."""
    from . import interaction_contract as _ic  # noqa: F401 - ensure contract loads before fast_scorer
    from .fast_scorer import CANONICAL_PROTEIN_STATES
    return CANONICAL_PROTEIN_STATES

# Exact Rosetta ref2015 fa_standard atom parameters:
# atom_type -> (lj_radius [A], lj_wdepth [kcal/mol], lk_dgfree [kcal/mol], lk_lambda [A], lk_volume [A^3])
ROSETTA_ATOM_PARAMS: dict[str, tuple[float, float, float, float, float]] = {
    "CAbb": (2.0118, 0.0626,  2.5338, 3.5, 12.1370),
    "CObb": (1.9167, 0.1418,  3.1042, 3.5, 13.2210),
    "OCbb": (1.5406, 0.1424, -8.0068, 3.5, 12.1960),
    "Nbb":  (1.8025, 0.1617, -9.9695, 3.5, 15.9920),
    "Npro": (1.8025, 0.1617, -0.9846, 3.5,  3.7181),
    "CH0":  (2.0118, 0.0626,  1.4093, 3.5,  8.9980),
    "CH1":  (2.0118, 0.0626, -3.5384, 3.5, 10.6860),
    "CH2":  (2.0118, 0.0626, -1.8547, 3.5, 18.3310),
    "CH3":  (2.0118, 0.0626,  7.2929, 3.5, 25.8550),
    "aroC": (2.0164, 0.0688,  1.7979, 3.5, 16.7040),
    "CNH2": (1.9683, 0.0946,  3.0770, 3.5, 13.5000),
    "COO":  (1.9167, 0.1418, -3.3326, 3.5, 14.6530),
    "NH2O": (1.8025, 0.1617, -8.1016, 3.5, 15.6890),
    "Narg": (1.8025, 0.1617, -8.9684, 3.5, 15.7170),
    "Nhis": (1.8025, 0.1617, -9.7396, 3.5,  9.3177),
    "Nlys": (1.8025, 0.1617, -20.8646, 3.5, 16.5140),
    "NtrR": (1.8025, 0.1617, -5.1581, 3.5,  9.7792),
    "Ntrp": (1.8025, 0.1617, -8.4131, 3.5,  9.5221),
    "OH":   (1.5427, 0.1619, -8.1335, 3.5, 10.7220),
    "ONH2": (1.5487, 0.1829, -6.5916, 3.5, 10.1020),
    "OOC":  (1.4929, 0.0999, -9.2398, 3.5,  9.9956),
    "S":    (1.9760, 0.4560, -1.7072, 3.5, 17.6400),
    "SH1":  (1.9760, 0.4560,  3.2916, 3.5, 23.2400),
    "Phos": (2.1500, 0.5850, -24.0000, 3.5, 34.8000),
    "F":    (1.7100, 0.0750, -6.0000, 3.5, 11.5000),
    "Cl":   (2.0700, 0.2400, -5.0000, 3.5, 24.4000),
    "Br":   (2.2200, 0.3200, -4.0000, 3.5, 35.5000),
    "I":    (2.3600, 0.4240, -3.0000, 3.5, 44.6000),
    "Oaro": (1.5500, 0.1591, -4.0000, 3.5, 10.8000),
    "Oet2": (1.5500, 0.1591, -5.8500, 3.5, 10.8000),
    "Oet3": (1.5500, 0.1591, -6.7000, 3.5, 10.8000),
}

ELEM_FALLBACK_TYPE: dict[str, str] = {
    "C": "CH2",
    "N": "Nhis",
    "O": "OH",
    "S": "S",
    "P": "Phos",
    "F": "F",
    "CL": "Cl",
    "BR": "Br",
    "I": "I",
}

# Rosetta ref2015 AA reference energies (kcal/mol)
REF2015_REF: dict[str, float] = {
    "A": 1.32468, "C": 3.25479, "D": -2.14574, "E": -2.72453, "F": 1.21829,
    "G": 0.79816, "H": -0.30065, "I": 2.30374, "K": -0.71458, "L": 1.66147,
    "M": 1.65735, "N": -1.34026, "P": -1.64321, "Q": -1.45095, "R": -0.09474,
    "S": -0.28969, "T": 1.15175, "V": 2.64269, "W": 2.26099, "Y": 0.58223,
}

# Sidechain heavy-atom parent bond for directional heavy-atom H-bond base vector
SC_POLAR_BASE: dict[tuple[str, str], str] = {
    ("C", "SG"): "CB",
    ("D", "OD1"): "CG", ("D", "OD2"): "CG",
    ("E", "OE1"): "CD", ("E", "OE2"): "CD",
    ("H", "ND1"): "CG", ("H", "NE2"): "CD2",
    ("K", "NZ"): "CE",
    ("N", "OD1"): "CG", ("N", "ND2"): "CG",
    ("Q", "OE1"): "CD", ("Q", "NE2"): "CD",
    ("R", "NE"): "CZ", ("R", "NH1"): "CZ", ("R", "NH2"): "CZ",
    ("S", "OG"): "CB",
    ("T", "OG1"): "CB",
    ("W", "NE1"): "CD1",
    ("Y", "OH"): "CZ",
}

CHI1_ATOM: dict[str, str] = {
    "C": "SG", "D": "CG", "E": "CG", "F": "CG", "H": "CG", "I": "CG1",
    "K": "CG", "L": "CG", "M": "CG", "N": "CG", "P": "CG", "Q": "CG",
    "R": "CG", "S": "OG", "T": "OG1", "V": "CG1", "W": "CG", "Y": "CG",
}

CHI2_ATOMS: dict[str, tuple[str, str]] = {
    "D": ("CG", "OD1"), "E": ("CG", "CD"), "F": ("CG", "CD1"), "H": ("CG", "ND1"),
    "I": ("CG1", "CD1"), "K": ("CG", "CD"), "L": ("CG", "CD1"), "M": ("CG", "SD"),
    "N": ("CG", "OD1"), "Q": ("CG", "CD"), "R": ("CG", "CD"), "W": ("CG", "CD1"),
    "Y": ("CG", "CD1"),
}
CHI2_SP3 = frozenset({"E", "I", "K", "L", "M", "Q", "R"})
CHI2_SYM_RING = frozenset({"F", "Y"})

# LJ & LK constants matching Rosetta ref2015
PAIR_CUTOFF_A = 6.0
PAIR_CUTOFF_SQ = PAIR_CUTOFF_A * PAIR_CUTOFF_A
LJ_SWITCH_START = 4.5
LJ_LINEAR_FRAC = 0.6
_U_LIN_6 = (1.0 / LJ_LINEAR_FRAC) ** 6
_U_LIN_M1_SQ = (_U_LIN_6 - 1.0) ** 2
_U_LIN_SLOPE_FACTOR = -12.0 * _U_LIN_6 * (_U_LIN_6 - 1.0)
_LK_NORM = 1.0 / (2.0 * (math.pi ** 1.5))

# Heavy-atom types that carry >=1 covalently bonded hydrogen (united-atom H-shell).
H_BEARING_TYPES = frozenset({
    "CAbb", "Nbb", "CH1", "CH2", "CH3", "aroC",
    "NH2O", "Narg", "Nhis", "Nlys", "NtrR", "Ntrp", "OH", "SH1",
})
# Nonpolar H-bearing carbons only (for Tier-2 FastPhysicalObserver, which
# already places explicit polar hydrogens on all N/O/S donors).
NONPOLAR_H_TYPES = frozenset({"CAbb", "CH1", "CH2", "CH3", "aroC"})
UA_H_SHELL_DELTA = 0.20  # Effective implicit-H steric inflation (A) on H-bearing heavy atoms
HB_WELL_DEPTH = -0.65    # Calibrated heavy-atom H-bond well depth (REU)
W_ATR = 1.0
W_REP = 0.55
W_SOL = 1.0
W_HB = 1.1
W_ROT = 0.7

# Combined ranking blend balancing ligand interface energy and whole-pose stability
W_RANK_IFACE = 0.50
W_RANK_TOTAL = 0.50

# Covalent exclusion bitmasks for site's own backbone
_MASK_N = 1
_MASK_CA = 2
_MASK_C = 4
_MASK_C_PREV = 8


def lookup_rosetta_params(atype: str, elem: str) -> tuple[float, float, float, float, float]:
    """Return ``(lj_radius, lj_wdepth, lk_dgfree, lk_lambda, lk_volume)``."""
    params = ROSETTA_ATOM_PARAMS.get(atype)
    if params is not None:
        return params
    fb = ELEM_FALLBACK_TYPE.get(elem.upper(), "CH2")
    return ROSETTA_ATOM_PARAMS[fb]


def ligand_rosetta_atom_type(atom_info: Mapping[str, Any] | None, elem: str) -> str:
    """Map ligand query-group ``atom_types`` metadata to a Rosetta ``fa_standard`` atom type."""
    el = str((atom_info or {}).get("element", elem)).strip().upper()
    if atom_info is None:
        return ELEM_FALLBACK_TYPE.get(el, "CH2")
    hyb = str(atom_info.get("hybridization", "")).upper()
    aro = bool(atom_info.get("aromatic", False))
    donor = bool(atom_info.get("donor", False))
    acceptor = bool(atom_info.get("acceptor", False))
    charge = int(atom_info.get("charge", 0) or 0)
    hcount = int(atom_info.get("hydrogens", 0) or 0)

    if el == "C":
        if aro:
            return "aroC"
        if hcount >= 3:
            return "CH3"
        if hcount == 2:
            return "CH2"
        if hcount == 1:
            return "CH1"
        if hyb == "SP2":
            return "CObb"
        return "CH0"
    if el == "N":
        if charge > 0 and hcount >= 2:
            return "Nlys"
        if donor and hcount >= 2:
            return "NH2O"
        if donor:
            return "Ntrp"
        if acceptor:
            return "Nhis"
        if hcount == 0:
            return "Npro"
        return "Nbb"
    if el == "O":
        if charge < 0:
            return "OOC"
        if donor:
            return "OH"
        if aro:
            return "Oaro"
        if hyb == "SP2":
            return "OCbb"
        return "Oet2"
    if el == "S":
        return "SH1" if hcount >= 1 else "S"
    return ELEM_FALLBACK_TYPE.get(el, "CH2")


def _parse_params_atom_types(params_path: Path | None) -> tuple[dict[str, str], dict[str, list[str]]]:
    """Parse optional Rosetta ``.params`` ATOM types and heavy-atom BOND adjacency."""
    atypes: dict[str, str] = {}
    bonds: dict[str, list[str]] = defaultdict(list)
    if not params_path or not Path(params_path).is_file():
        return atypes, bonds
    heavy: set[str] = set()
    for line in Path(params_path).read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "ATOM" and len(parts) >= 3:
            aname, atype = parts[1].strip(), parts[2].strip()
            if not atype.startswith("H") and not atype.startswith("V"):
                atypes[aname] = atype
                heavy.add(aname)
        elif parts[0] in ("BOND", "BOND_TYPE") and len(parts) >= 3:
            a, b = parts[1].strip(), parts[2].strip()
            bonds[a].append(b)
            bonds[b].append(a)
    heavy_bonds = {a: [b for b in nbs if b in heavy] for a, nbs in bonds.items() if a in heavy}
    return atypes, heavy_bonds


def _parse_ligand_metadata(
    ligand_query_groups: Mapping[str, Any] | None = None,
    ligand_query_groups_path: Path | str | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, tuple[bool, bool]]]:
    """Extract per-atom typing info and ``(donor, acceptor)`` roles from ligand query groups."""
    data: Mapping[str, Any] | None = ligand_query_groups
    if data is None and ligand_query_groups_path:
        path = Path(ligand_query_groups_path)
        if path.is_file():
            data = json.loads(path.read_text())
    atom_infos: dict[str, dict[str, Any]] = {}
    roles: dict[str, tuple[bool, bool]] = {}
    if not isinstance(data, Mapping):
        return atom_infos, roles
    for aname, info in (data.get("atom_types") or {}).items():
        if isinstance(info, Mapping):
            key = str(aname)
            atom_infos[key] = dict(info)
            roles[key] = (bool(info.get("donor")), bool(info.get("acceptor")))
    return atom_infos, roles


def _infer_heavy_bonds(res_atoms: Mapping[str, tuple[np.ndarray, str]]) -> dict[str, list[str]]:
    """Infer heavy-atom covalent bonds by distance for directional ligand H-bond base vectors."""
    names = list(res_atoms.keys())
    bonds: dict[str, list[str]] = {n: [] for n in names}
    n = len(names)
    if n < 2:
        return bonds
    coords = np.array([res_atoms[k][0] for k in names], dtype=np.float64)
    elems = [res_atoms[k][1] for k in names]
    diff = coords[:, None, :] - coords[None, :, :]
    d2 = np.sum(diff * diff, axis=-1)
    for i in range(n):
        ei = elems[i]
        for j in range(i + 1, n):
            ej = elems[j]
            cutoff = 2.25 if (ei in {"S", "P", "CL", "BR", "I"} or ej in {"S", "P", "CL", "BR", "I"}) else 1.95
            if 0.4 * 0.4 < d2[i, j] <= cutoff * cutoff:
                bonds[names[i]].append(names[j])
                bonds[names[j]].append(names[i])
    return bonds


def _dihedral_deg_batch(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> np.ndarray:
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    b1_u = b1 / np.maximum(np.linalg.norm(b1, axis=-1, keepdims=True), 1e-12)
    v = b0 - np.sum(b0 * b1_u, axis=-1, keepdims=True) * b1_u
    w = b2 - np.sum(b2 * b1_u, axis=-1, keepdims=True) * b1_u
    x = np.sum(v * w, axis=-1)
    y = np.sum(np.cross(b1_u, v) * w, axis=-1)
    return np.degrees(np.arctan2(y, x))


def _rotamer_energy_vec(
    aa: str,
    n_xyz: np.ndarray,
    ca_xyz: np.ndarray,
    sc_xyz: np.ndarray,
    atom_names: tuple[str, ...],
) -> np.ndarray:
    """Vectorized Dunbrack-like 1-body rotamer strain energy (REU) for M placements of one AA."""
    m = len(sc_xyz)
    e = np.zeros(m, dtype=np.float64)
    if m == 0 or aa in ("G", "A") or aa not in CHI1_ATOM:
        return e
    nmap = {nm: i for i, nm in enumerate(atom_names)}
    ga = CHI1_ATOM[aa]
    if "CB" not in nmap or ga not in nmap:
        return e
    cb = sc_xyz[:, nmap["CB"], :]
    cg = sc_xyz[:, nmap[ga], :]
    chi1 = _dihedral_deg_batch(n_xyz, ca_xyz, cb, cg)
    if aa == "P":
        wells1 = np.array([-25.0, 25.0])
        sigma1 = 15.0
    else:
        wells1 = np.array([-60.0, 60.0, 180.0])
        sigma1 = 16.0
    diff1 = np.min(np.abs((chi1[:, None] - wells1[None, :] + 180.0) % 360.0 - 180.0), axis=1)
    e += 0.5 * (diff1 / sigma1) ** 2

    if aa in CHI2_ATOMS:
        a1, a2 = CHI2_ATOMS[aa]
        if a1 in nmap and a2 in nmap:
            chi2 = _dihedral_deg_batch(ca_xyz, cb, sc_xyz[:, nmap[a1], :], sc_xyz[:, nmap[a2], :])
            if aa in CHI2_SP3:
                wells2 = np.array([-60.0, 60.0, 180.0])
                diff2 = np.min(np.abs((chi2[:, None] - wells2[None, :] + 180.0) % 360.0 - 180.0), axis=1)
                e += 0.35 * (diff2 / 18.0) ** 2
            elif aa in CHI2_SYM_RING:
                wells2 = np.array([-90.0, 90.0])
                diff2 = np.min(np.abs((chi2[:, None] - wells2[None, :] + 180.0) % 360.0 - 180.0), axis=1)
                e += 0.25 * (diff2 / 25.0) ** 2
    return e


@dataclass(frozen=True)
class Tier1Scores:
    """Vectorized Tier-1 energy breakdown for a batch of single-site placements."""

    lig_atr: np.ndarray
    lig_rep: np.ndarray
    lig_sol: np.ndarray
    lig_hb: np.ndarray
    prot_atr: np.ndarray
    prot_rep: np.ndarray
    prot_sol: np.ndarray
    prot_hb: np.ndarray
    rot: np.ndarray
    d_ref: np.ndarray
    e_iface: np.ndarray
    e_total_noref: np.ndarray
    e_total: np.ndarray
    e_rank: np.ndarray
    hard_clash: np.ndarray

    def __len__(self) -> int:
        return int(len(self.e_total))

    def __getitem__(self, key: str) -> np.ndarray:
        return getattr(self, key)

    def as_dict(self) -> dict[str, np.ndarray]:
        return {
            "lig_atr": self.lig_atr,
            "lig_rep": self.lig_rep,
            "lig_sol": self.lig_sol,
            "lig_hb": self.lig_hb,
            "prot_atr": self.prot_atr,
            "prot_rep": self.prot_rep,
            "prot_sol": self.prot_sol,
            "prot_hb": self.prot_hb,
            "rot": self.rot,
            "d_ref": self.d_ref,
            "e_iface": self.e_iface,
            "e_total_noref": self.e_total_noref,
            "e_total": self.e_total,
            "e_rank": self.e_rank,
            "hard_clash": self.hard_clash,
        }


@dataclass
class LocalSiteEnv:
    """Precomputed local fixed environment slice around one mutable pocket site."""

    pos: int
    wt_aa: str
    origin: np.ndarray         # (3,) float64 local coordinate origin (CA)
    xyz: np.ndarray            # (M, 3) float32 (shifted by origin)
    xyz_T: np.ndarray          # (3, M) float32 contiguous (shifted by origin)
    xyz_sq: np.ndarray         # (M,) float32 (squared norm of shifted xyz)
    is_lig: np.ndarray         # (M,) bool
    lj_r: np.ndarray           # (M,) float32
    lj_r_rep: np.ndarray       # (M,) float32 (united-atom H-shell steric radius)
    lj_eps: np.ndarray         # (M,) float32
    lk_dg: np.ndarray          # (M,) float32
    lk_inv_lam: np.ndarray     # (M,) float32
    lk_vol: np.ndarray         # (M,) float32
    donor: np.ndarray          # (M,) bool
    acceptor: np.ndarray       # (M,) bool
    base_xyz: np.ndarray       # (M, 3) float32
    bondi_r: np.ndarray        # (M,) float32
    bb_excl_mask: np.ndarray   # (M,) uint8 bitmask: bit0=N, bit1=CA, bit2=C, bit3=C_prev
    covalent_excl: dict[str, frozenset[int]]
    wt_names: tuple[str, ...]
    wt_sc_xyz: np.ndarray      # (K_wt, 3) float64
    bb_n: np.ndarray           # (3,) float64
    bb_ca: np.ndarray          # (3,) float64
    bb_c: np.ndarray           # (3,) float64


def _normalize_covalent_bonds(covalent_bonds: Sequence[Any] | None) -> dict[tuple[str, int, str], set[tuple[str, int, str]]]:
    """Build symmetric atom-level covalent adjacency from ``((ch, pos, atom), (ch, pos, atom))`` declarations."""
    adj: dict[tuple[str, int, str], set[tuple[str, int, str]]] = defaultdict(set)
    if not covalent_bonds:
        return adj
    for bond in covalent_bonds:
        if not isinstance(bond, (list, tuple)) or len(bond) != 2:
            continue
        a, b = bond
        if not (isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == 3 and len(b) == 3):
            continue
        ka = (str(a[0]), int(a[1]), str(a[2]).strip())
        kb = (str(b[0]), int(b[1]), str(b[2]).strip())
        adj[ka].add(kb)
        adj[kb].add(ka)
    return adj


def _atom_meta_for_aa(aa: str, names: tuple[str, ...]) -> dict[str, Any]:
    """Static per-AA atom typing arrays (computed once per ``(aa, names)`` tuple)."""
    res3 = seq3(aa).upper()
    smap = _canonical_protein_states().get(res3, {})
    k = len(names)
    lj_r = np.empty(k, dtype=np.float32)
    lj_r_rep = np.empty(k, dtype=np.float32)
    lj_eps = np.empty(k, dtype=np.float32)
    lk_dg = np.empty(k, dtype=np.float32)
    lk_inv_lam = np.empty(k, dtype=np.float32)
    lk_vol = np.empty(k, dtype=np.float32)
    donor = np.zeros(k, dtype=bool)
    acceptor = np.zeros(k, dtype=bool)
    excl_mask = np.zeros(k, dtype=np.uint8)
    bondi_r = np.empty(k, dtype=np.float32)
    base_idx = np.full(k, -1, dtype=np.int32)
    nmap = {nm: i for i, nm in enumerate(names)}
    for i, nm in enumerate(names):
        entry = smap.get(nm)
        if entry is not None:
            elem, atype, d, a, _ = entry
        else:
            elem = "".join(ch for ch in nm.upper() if ch.isalpha())[:1] or "C"
            atype = ELEM_FALLBACK_TYPE.get(elem, "CH2")
            d, a = False, False
        if atype == "SH1":
            # Free thiol SH1 is not a standard N/O H-bond donor in Rosetta ref2015.
            d, a = False, False
        r, ep, dg, lam, vol = lookup_rosetta_params(atype, elem)
        lj_r[i] = r
        lj_r_rep[i] = r + (UA_H_SHELL_DELTA if atype in H_BEARING_TYPES else 0.0)
        lj_eps[i] = ep
        lk_dg[i] = dg
        lk_inv_lam[i] = 1.0 / lam
        lk_vol[i] = vol
        donor[i] = d
        acceptor[i] = a
        bondi_r[i] = RADII.get(elem, 1.70)
        if nm == "CB":
            excl_mask[i] = _MASK_N | _MASK_CA | _MASK_C
        elif aa == "P" and nm == "CD":
            excl_mask[i] = _MASK_N | _MASK_CA | _MASK_C_PREV
        elif aa == "P" and nm == "CG":
            excl_mask[i] = _MASK_N | _MASK_CA
        elif nm in {"CG", "CG1", "CG2", "OG", "OG1", "SG"}:
            excl_mask[i] = _MASK_CA
        bn = SC_POLAR_BASE.get((aa, nm))
        if bn and bn in nmap:
            base_idx[i] = nmap[bn]
    return {
        "lj_r": lj_r,
        "lj_r_rep": lj_r_rep,
        "lj_eps": lj_eps,
        "lk_dg": lk_dg,
        "lk_inv_lam": lk_inv_lam,
        "lk_vol": lk_vol,
        "donor": donor,
        "acceptor": acceptor,
        "excl_mask": excl_mask,
        "bondi_r": bondi_r,
        "base_idx": base_idx,
    }


_META_CACHE: dict[tuple[str, tuple[str, ...]], dict[str, Any]] = {}


def _get_atom_meta(aa: str, names: tuple[str, ...]) -> dict[str, Any]:
    key = (aa, names)
    meta = _META_CACHE.get(key)
    if meta is None:
        meta = _atom_meta_for_aa(aa, names)
        _META_CACHE[key] = meta
    return meta


class ParentField:
    """Precomputed fixed protein + ligand one-body environment field for a parent structure."""

    def __init__(
        self,
        *,
        model: Any,
        receptor_chain: str,
        ligand_chain: str,
        mutable_positions: Sequence[int],
        residue_positions: Mapping[int, int] | None = None,
        peptide_predecessors: set[int] | frozenset[int] | None = None,
        covalent_bonds: Sequence[Any] = (),
        ligand_query_groups: Mapping[str, Any] | None = None,
        ligand_query_groups_path: Path | str | None = None,
        params_path: Path | str | None = None,
    ) -> None:
        t0 = time.perf_counter()
        self.model = model
        self.receptor_chain = str(receptor_chain)
        self.ligand_chain = str(ligand_chain)
        self.mutable_positions = sorted({int(p) for p in mutable_positions})

        lig_params_atypes, lig_params_bonds = _parse_params_atom_types(
            Path(params_path) if params_path else None
        )
        lig_atom_infos, lig_roles = _parse_ligand_metadata(
            ligand_query_groups=ligand_query_groups,
            ligand_query_groups_path=ligand_query_groups_path,
        )
        cov_adj = _normalize_covalent_bonds(covalent_bonds)

        env_xyz: list[np.ndarray] = []
        env_pos: list[int] = []
        env_chain: list[str] = []
        env_is_lig: list[bool] = []
        env_is_bb: list[bool] = []
        env_lj_r: list[float] = []
        env_lj_r_rep: list[float] = []
        env_lj_eps: list[float] = []
        env_lk_dg: list[float] = []
        env_lk_inv_lam: list[float] = []
        env_lk_vol: list[float] = []
        env_donor: list[bool] = []
        env_acceptor: list[bool] = []
        env_base_xyz: list[np.ndarray] = []
        env_bondi_r: list[float] = []
        env_aname: list[str] = []
        env_atype: list[str] = []
        env_res_ord: list[int] = []

        self.bb_by_pos: dict[int, dict[str, np.ndarray]] = {}
        self.wt_aa_by_pos: dict[int, str] = {}
        self.wt_sc_by_pos: dict[int, tuple[tuple[str, ...], np.ndarray]] = {}
        self.resnum_by_pos: dict[int, int] = {}

        for chain in model:
            ch = chain.id
            rec_idx = 0
            chain_ord = 0
            for res in chain.get_unpacked_list():
                resname = res.resname.strip().upper()
                if res.id[0] == "W" or resname in {"HOH", "WAT"}:
                    continue
                is_lig = ch == self.ligand_chain
                is_rec = ch == self.receptor_chain and not is_lig
                aa1 = "" if is_lig else seq1(resname)
                if is_rec:
                    if residue_positions is not None:
                        pos = residue_positions.get(res.id[1], -1)
                    else:
                        pos = rec_idx
                    rec_idx += 1
                    if pos >= 0:
                        self.wt_aa_by_pos[pos] = aa1
                        self.resnum_by_pos[pos] = int(res.id[1])
                else:
                    pos = -1

                res_ord = pos if (is_rec and pos >= 0) else chain_ord
                chain_ord += 1

                res_atoms: dict[str, tuple[np.ndarray, str]] = {}
                for atom in res.get_unpacked_list():
                    elem = (atom.element or atom.name[0]).strip().upper()
                    if elem in {"H", "D"}:
                        continue
                    res_atoms[atom.name.strip()] = (np.asarray(atom.coord, dtype=np.float64), elem)

                if is_rec and pos >= 0:
                    self.bb_by_pos[pos] = {k: res_atoms[k][0] for k in ("N", "CA", "C", "O") if k in res_atoms}
                    sc_names = tuple(sorted(k for k in res_atoms if k not in MAINCHAIN))
                    sc_coords = (
                        np.array([res_atoms[k][0] for k in sc_names], dtype=np.float64).reshape(-1, 3)
                        if sc_names
                        else np.empty((0, 3), dtype=np.float64)
                    )
                    self.wt_sc_by_pos[pos] = (sc_names, sc_coords)

                lig_bonds = lig_params_bonds if (is_lig and lig_params_bonds) else (_infer_heavy_bonds(res_atoms) if is_lig else {})
                protein_states = _canonical_protein_states()
                state_map = protein_states.get(resname) if not is_lig else None

                for aname, (coord, elem) in res_atoms.items():
                    if is_lig:
                        if aname in lig_params_atypes:
                            atype = lig_params_atypes[aname]
                        else:
                            atype = ligand_rosetta_atom_type(lig_atom_infos.get(aname), elem)
                        donor, acceptor = lig_roles.get(aname, (False, False))
                        if aname not in lig_roles:
                            if atype in ("Ntrp", "NtrR", "Nlys", "Narg", "NH2O", "OH"):
                                donor = True
                            if atype in ("OOC", "ONH2", "OCbb", "OH", "Nhis", "Oaro", "Oet2", "Oet3"):
                                acceptor = True
                        is_bb = False
                        nbs = lig_bonds.get(aname, [])
                        nb_pts = [res_atoms[b][0] for b in nbs if b in res_atoms]
                        base = np.mean(nb_pts, axis=0) if nb_pts else coord
                    else:
                        if state_map and aname in state_map:
                            _, atype, donor, acceptor, is_bb = state_map[aname]
                        else:
                            atype = ELEM_FALLBACK_TYPE.get(elem, "CH2")
                            donor, acceptor, is_bb = False, False, (aname in MAINCHAIN)
                        if resname == "CYS" and aname == "SG" and (ch, res_ord, "SG") in cov_adj:
                            # Covalently bonded CYS:SG (e.g. thioether to ligand) is not a free thiol:
                            # retype SH1 -> S (non-H-bond-donor, non-H-bearing sulfur).
                            atype = "S"
                            donor = False
                            acceptor = False
                        elif atype == "SH1":
                            # Free thiol SH1 is not a standard N/O H-bond donor in Rosetta ref2015.
                            donor = False
                            acceptor = False
                        if aname == "N" and "CA" in res_atoms:
                            base = res_atoms["CA"][0]
                        elif aname == "O" and "C" in res_atoms:
                            base = res_atoms["C"][0]
                        elif (aa1, aname) in SC_POLAR_BASE:
                            bn = SC_POLAR_BASE[(aa1, aname)]
                            base = res_atoms[bn][0] if bn in res_atoms else coord
                        else:
                            base = coord

                    lj_r, lj_eps, lk_dg, lk_lam, lk_vol = lookup_rosetta_params(atype, elem)
                    lj_r_rep = lj_r + (UA_H_SHELL_DELTA if atype in H_BEARING_TYPES else 0.0)
                    env_xyz.append(coord)
                    env_pos.append(pos)
                    env_chain.append(ch)
                    env_is_lig.append(is_lig)
                    env_is_bb.append(is_bb)
                    env_lj_r.append(lj_r)
                    env_lj_r_rep.append(lj_r_rep)
                    env_lj_eps.append(lj_eps)
                    env_lk_dg.append(lk_dg)
                    env_lk_inv_lam.append(1.0 / lk_lam)
                    env_lk_vol.append(lk_vol)
                    env_donor.append(donor)
                    env_acceptor.append(acceptor)
                    env_base_xyz.append(base)
                    env_bondi_r.append(RADII.get(elem, 1.70))
                    env_aname.append(aname)
                    env_atype.append(atype)
                    env_res_ord.append(res_ord)

        self.env_xyz = np.asarray(env_xyz, dtype=np.float64).reshape(-1, 3)
        self.env_pos = np.asarray(env_pos, dtype=np.int32)
        self.env_chain = env_chain
        self.env_is_lig = np.asarray(env_is_lig, dtype=bool)
        self.env_is_bb = np.asarray(env_is_bb, dtype=bool)
        self.env_lj_r = np.asarray(env_lj_r, dtype=np.float32)
        self.env_lj_r_rep = np.asarray(env_lj_r_rep, dtype=np.float32)
        self.env_lj_eps = np.asarray(env_lj_eps, dtype=np.float32)
        self.env_lk_dg = np.asarray(env_lk_dg, dtype=np.float32)
        self.env_lk_inv_lam = np.asarray(env_lk_inv_lam, dtype=np.float32)
        self.env_lk_vol = np.asarray(env_lk_vol, dtype=np.float32)
        self.env_donor = np.asarray(env_donor, dtype=bool)
        self.env_acceptor = np.asarray(env_acceptor, dtype=bool)
        self.env_base_xyz = np.asarray(env_base_xyz, dtype=np.float64).reshape(-1, 3)
        self.env_bondi_r = np.asarray(env_bondi_r, dtype=np.float32)
        self.env_aname = env_aname
        self.env_atype = env_atype
        self.env_res_ord = env_res_ord

        if peptide_predecessors is None:
            inferred_preds: set[int] = set()
            for p, bb in self.bb_by_pos.items():
                prev_bb = self.bb_by_pos.get(p - 1)
                if prev_bb and "N" in bb and "C" in prev_bb:
                    d_cn = float(np.linalg.norm(bb["N"] - prev_bb["C"]))
                    if 0.0 < d_cn <= 1.8:
                        inferred_preds.add(p)
            self.peptide_predecessors = frozenset(inferred_preds)
        else:
            self.peptide_predecessors = frozenset(int(p) for p in peptide_predecessors)

        # Precompute per-site local environment slices (within 13.5 A of CA[pos], excluding pos's own sidechain)
        self.site_envs: dict[int, LocalSiteEnv] = {}
        for pos in self.mutable_positions:
            bb = self.bb_by_pos.get(pos)
            if not bb or "CA" not in bb or "N" not in bb or "C" not in bb:
                continue
            origin = np.asarray(bb["CA"], dtype=np.float64).reshape(3)
            diff64 = self.env_xyz - origin[None, :]
            d2 = np.sum(diff64 * diff64, axis=1)
            keep = (d2 <= 13.5 * 13.5) & ~((self.env_pos == pos) & (~self.env_is_bb))
            idx = np.flatnonzero(keep)
            bb_mask = np.zeros(len(idx), dtype=np.uint8)
            has_pred = pos in self.peptide_predecessors
            cov_excl_sets: dict[str, set[int]] = defaultdict(set)
            for k, gi in enumerate(idx):
                epos = int(self.env_pos[gi])
                nm = self.env_aname[gi]
                if epos == pos:
                    if nm == "N":
                        bb_mask[k] = _MASK_N
                    elif nm == "CA":
                        bb_mask[k] = _MASK_CA
                    elif nm == "C":
                        bb_mask[k] = _MASK_C
                elif has_pred and epos == pos - 1 and nm == "C":
                    bb_mask[k] = _MASK_C_PREV
                if cov_adj:
                    other_key = (self.env_chain[gi], self.env_res_ord[gi], nm)
                    for partner in cov_adj.get(other_key, ()):
                        if partner[0] == self.receptor_chain and partner[1] == pos:
                            cov_excl_sets[partner[2]].add(k)
            wt_names, wt_sc = self.wt_sc_by_pos[pos]
            local_xyz = np.ascontiguousarray(diff64[idx], dtype=np.float32)
            local_base_xyz = np.ascontiguousarray(self.env_base_xyz[idx] - origin[None, :], dtype=np.float32)
            self.site_envs[pos] = LocalSiteEnv(
                pos=pos,
                wt_aa=self.wt_aa_by_pos[pos],
                origin=origin,
                xyz=local_xyz,
                xyz_T=np.ascontiguousarray(local_xyz.T),
                xyz_sq=np.ascontiguousarray(np.sum(local_xyz * local_xyz, axis=1)),
                is_lig=np.ascontiguousarray(self.env_is_lig[idx]),
                lj_r=np.ascontiguousarray(self.env_lj_r[idx]),
                lj_r_rep=np.ascontiguousarray(self.env_lj_r_rep[idx]),
                lj_eps=np.ascontiguousarray(self.env_lj_eps[idx]),
                lk_dg=np.ascontiguousarray(self.env_lk_dg[idx]),
                lk_inv_lam=np.ascontiguousarray(self.env_lk_inv_lam[idx]),
                lk_vol=np.ascontiguousarray(self.env_lk_vol[idx]),
                donor=np.ascontiguousarray(self.env_donor[idx]),
                acceptor=np.ascontiguousarray(self.env_acceptor[idx]),
                base_xyz=local_base_xyz,
                bondi_r=np.ascontiguousarray(self.env_bondi_r[idx]),
                bb_excl_mask=bb_mask,
                covalent_excl={a: frozenset(s) for a, s in cov_excl_sets.items()},
                wt_names=wt_names,
                wt_sc_xyz=wt_sc,
                bb_n=bb["N"],
                bb_ca=bb["CA"],
                bb_c=bb["C"],
            )

        # Precompute WT one-body baseline for each mutable site (UA and raw modes)
        wt_batch = self._pack_wt_batch()
        self.wt_scores_by_mode: dict[bool, dict[int, dict[str, float]]] = {}
        for mode in (True, False):
            wt_res = self.score_batch(wt_batch, subtract_wt=False, use_ua_rep=mode)
            wt_dict = wt_res.as_dict()
            self.wt_scores_by_mode[mode] = {
                pos: {k: float(v[i]) for k, v in wt_dict.items()}
                for i, pos in enumerate(wt_batch["site_order"])
            }
        self.wt_scores = self.wt_scores_by_mode[True]
        self.precompute_seconds = time.perf_counter() - t0

    @classmethod
    def from_parent(
        cls,
        pool: Any,
        features: Mapping[str, Any],
        *,
        ligand_query_groups: Mapping[str, Any] | None = None,
        ligand_query_groups_path: Path | str | None = None,
        params_path: Path | str | None = None,
    ) -> ParentField:
        """Construct a ``ParentField`` directly from an in-memory ``_LigandPool`` and ``features``."""
        if pool.model is None:
            raise ValueError("ParentField.from_parent requires a parsed pool.model")
        residue_positions = features.get("residue_positions")
        positions_map = features.get("positions")
        if isinstance(positions_map, Mapping) and positions_map:
            mutable = sorted({int(p) for p in positions_map.values()})
        elif isinstance(residue_positions, Mapping) and residue_positions:
            mutable = sorted({int(p) for p in residue_positions.values()})
        else:
            mutable = []
        if ligand_query_groups is None and ligand_query_groups_path is None:
            live = getattr(pool, "live_goals", None)
            if isinstance(live, Mapping):
                qg = live.get("ligand_query_groups")
                if isinstance(qg, Mapping) and qg.get("path"):
                    ligand_query_groups_path = qg["path"]
                elif isinstance(qg, (str, Path)):
                    ligand_query_groups_path = qg
        return cls(
            model=pool.model,
            receptor_chain=features["receptor_chain"],
            ligand_chain=features["ligand_chain"],
            mutable_positions=mutable,
            residue_positions=residue_positions,
            peptide_predecessors=getattr(pool, "peptide_predecessors", None),
            covalent_bonds=features.get("covalent_bonds") or (),
            ligand_query_groups=ligand_query_groups,
            ligand_query_groups_path=ligand_query_groups_path,
            params_path=params_path,
        )

    @classmethod
    def from_structure_path(
        cls,
        structure_path: Path | str,
        receptor_chain: str,
        ligand_chain: str,
        mutable_positions: Sequence[int],
        *,
        params_path: Path | str | None = None,
        ligand_query_groups: Mapping[str, Any] | None = None,
        ligand_query_groups_path: Path | str | None = None,
        covalent_bonds: Sequence[Any] = (),
    ) -> ParentField:
        """Load a structure file from disk and construct a ``ParentField``."""
        path = Path(structure_path)
        parser = (
            MMCIFParser(QUIET=True)
            if path.suffix.lower() in {".cif", ".mmcif"}
            else PDBParser(QUIET=True)
        )
        model = parser.get_structure("parent", str(path))[0]
        return cls(
            model=model,
            receptor_chain=receptor_chain,
            ligand_chain=ligand_chain,
            mutable_positions=mutable_positions,
            covalent_bonds=covalent_bonds,
            ligand_query_groups=ligand_query_groups,
            ligand_query_groups_path=ligand_query_groups_path,
            params_path=params_path,
        )

    def _pack_wt_batch(self) -> dict[str, Any]:
        sites = sorted(self.site_envs.keys())
        rows = []
        for idx, pos in enumerate(sites):
            se = self.site_envs[pos]
            rows.append((idx, pos, se.wt_aa, se.wt_names, se.wt_sc_xyz))
        batch = pack_placements_for_tier1(rows, self)
        batch["site_order"] = sites
        return batch

    def score_rows(
        self,
        rows: Sequence[tuple[Any, ...]],
        *,
        subtract_wt: bool = True,
        use_ua_rep: bool = True,
        timings: dict[str, float] | None = None,
    ) -> Tier1Scores:
        """Pack and score a sequence of placements in one vectorized pass."""
        return score_placements_batch(
            self, rows, subtract_wt=subtract_wt, use_ua_rep=use_ua_rep, timings=timings
        )

    def score_batch(
        self,
        batch: Mapping[str, Any],
        *,
        subtract_wt: bool = True,
        use_ua_rep: bool = True,
        timings: dict[str, float] | None = None,
    ) -> Tier1Scores:
        """Score ALL N single-site placements in ONE vectorized float32 NumPy pass."""
        n_pl = int(batch["n_placements"])
        lig_atr = np.zeros(n_pl, dtype=np.float64)
        lig_rep = np.zeros(n_pl, dtype=np.float64)
        lig_sol = np.zeros(n_pl, dtype=np.float64)
        lig_hb = np.zeros(n_pl, dtype=np.float64)
        prot_atr = np.zeros(n_pl, dtype=np.float64)
        prot_rep = np.zeros(n_pl, dtype=np.float64)
        prot_sol = np.zeros(n_pl, dtype=np.float64)
        prot_hb = np.zeros(n_pl, dtype=np.float64)
        hard_clash = np.zeros(n_pl, dtype=np.int32)
        track_raw_rep = bool(use_ua_rep and subtract_wt)
        lig_rep_raw = np.zeros(n_pl, dtype=np.float64) if track_raw_rep else None
        prot_rep_raw = np.zeros(n_pl, dtype=np.float64) if track_raw_rep else None

        t_dist = t_lj = t_sol = t_hb = t_rot = 0.0
        chunk = 2048
        f32 = np.float32
        c_sw_start = f32(LJ_SWITCH_START)
        c_inv_sw = f32(1.0 / (PAIR_CUTOFF_A - LJ_SWITCH_START))
        c_lin_frac = f32(LJ_LINEAR_FRAC)
        c_u_m1 = f32(_U_LIN_M1_SQ)
        c_u_slope = f32(_U_LIN_SLOPE_FACTOR)
        c_lk_norm = f32(-_LK_NORM)
        hb_depth = f32(HB_WELL_DEPTH if use_ua_rep else -1.45)

        for pos, g in batch["by_pos"].items():
            se = self.site_envs.get(pos)
            if se is None or len(se.xyz) == 0:
                continue
            a_xyz = g["xyz"]
            a_base = g["base_xyz"]
            if not g.get("shifted"):
                origin = se.origin[None, :]
                a_xyz = np.ascontiguousarray(np.asarray(a_xyz, dtype=np.float64) - origin, dtype=np.float32)
                a_base = np.ascontiguousarray(np.asarray(a_base, dtype=np.float64) - origin, dtype=np.float32)
            a_pl = g["pl_idx"]
            a_lj_r = g["lj_r"]
            a_lj_r_rep = g["lj_r_rep"] if use_ua_rep else g["lj_r"]
            a_lj_eps = g["lj_eps"]
            a_lk_dg = g["lk_dg"]
            a_lk_inv_lam = g["lk_inv_lam"]
            a_lk_vol = g["lk_vol"]
            a_donor = g["donor"]
            a_acc = g["acceptor"]
            a_excl = g["excl_mask"]
            a_bondi = g["bondi_r"]
            a_names = g.get("atom_names")

            e_xyz = se.xyz
            e_xyz_T = se.xyz_T
            e_xyz_sq = se.xyz_sq
            e_is_lig = se.is_lig
            e_lj_r = se.lj_r
            e_lj_r_rep = se.lj_r_rep if use_ua_rep else se.lj_r
            e_lj_eps = se.lj_eps
            e_lk_dg = se.lk_dg
            e_lk_inv_lam = se.lk_inv_lam
            e_lk_vol = se.lk_vol
            e_donor = se.donor
            e_acc = se.acceptor
            e_base = se.base_xyz
            e_bb_excl = se.bb_excl_mask
            e_bondi = se.bondi_r
            cov_excl = se.covalent_excl

            n_atoms = len(a_xyz)
            for s0 in range(0, n_atoms, chunk):
                s1 = min(s0 + chunk, n_atoms)
                c_xyz = a_xyz[s0:s1]

                t0 = time.perf_counter()
                c_sq = np.einsum("ij,ij->i", c_xyz, c_xyz)
                d2 = c_sq[:, None] + e_xyz_sq[None, :] - f32(2.0) * (c_xyz @ e_xyz_T)
                ii, jj = np.nonzero(d2 < f32(PAIR_CUTOFF_SQ))
                if len(ii) == 0:
                    t_dist += time.perf_counter() - t0
                    continue
                ii_g = ii + s0
                excl = (a_excl[ii_g] & e_bb_excl[jj]) != 0
                if cov_excl and a_names is not None:
                    for p_idx in range(len(ii_g)):
                        if not excl[p_idx]:
                            ex_set = cov_excl.get(a_names[ii_g[p_idx]])
                            if ex_set and int(jj[p_idx]) in ex_set:
                                excl[p_idx] = True
                if np.any(excl):
                    keep = ~excl
                    ii = ii[keep]
                    ii_g = ii_g[keep]
                    jj = jj[keep]
                if len(ii) == 0:
                    t_dist += time.perf_counter() - t0
                    continue
                d = np.sqrt(np.maximum(d2[ii, jj], f32(1e-8)))
                pl_id = a_pl[ii_g]
                is_lig_p = e_is_lig[jj]
                t_dist += time.perf_counter() - t0

                is_clash = d < (f32(CLASH_SCALE) * (a_bondi[ii_g] + e_bondi[jj]))
                if np.any(is_clash):
                    hard_clash += np.bincount(pl_id[is_clash], minlength=n_pl).astype(np.int32)

                # --- 1. Vectorized Split-LJ (fa_atr, fa_rep) ---
                t1 = time.perf_counter()
                sigma = a_lj_r[ii_g] + e_lj_r[jj]
                sigma_r = a_lj_r_rep[ii_g] + e_lj_r_rep[jj]
                eps = np.sqrt(a_lj_eps[ii_g] * e_lj_eps[jj])
                hb_compat = (a_donor[ii_g] & e_acc[jj]) | (a_acc[ii_g] & e_donor[jj])
                sigma_rep = np.where(hb_compat, np.minimum(f32(0.78) * sigma, f32(2.75)), sigma_r)

                sw = np.ones_like(d)
                sw_m = d > c_sw_start
                if np.any(sw_m):
                    t = (d[sw_m] - c_sw_start) * c_inv_sw
                    sw[sw_m] = f32(1.0) - t * t * (f32(3.0) - f32(2.0) * t)

                fa_atr = -eps
                tail = d > sigma
                if np.any(tail):
                    u = sigma[tail] / d[tail]
                    u2 = u * u
                    u6 = u2 * u2 * u2
                    fa_atr[tail] = eps[tail] * (u6 * u6 - f32(2.0) * u6) * sw[tail]

                fa_rep = np.zeros_like(d)
                rep_m = d < sigma_rep
                if np.any(rep_m):
                    dr = d[rep_m]
                    sr = sigma_rep[rep_m]
                    er = eps[rep_m]
                    d_lin = c_lin_frac * sr
                    rv = np.empty_like(dr)
                    mid = dr >= d_lin
                    if np.any(mid):
                        u = sr[mid] / dr[mid]
                        u2 = u * u
                        u6 = u2 * u2 * u2
                        um1 = u6 - f32(1.0)
                        rv[mid] = er[mid] * (um1 * um1)
                    low = ~mid
                    if np.any(low):
                        rv[low] = er[low] * (c_u_m1 + (c_u_slope / d_lin[low]) * (dr[low] - d_lin[low]))
                    fa_rep[rep_m] = rv

                lig_m = is_lig_p
                prot_m = ~is_lig_p
                if np.any(lig_m):
                    lig_atr += np.bincount(pl_id[lig_m], weights=fa_atr[lig_m], minlength=n_pl)
                    lig_rep += np.bincount(pl_id[lig_m], weights=fa_rep[lig_m], minlength=n_pl)
                if np.any(prot_m):
                    prot_atr += np.bincount(pl_id[prot_m], weights=fa_atr[prot_m], minlength=n_pl)
                    prot_rep += np.bincount(pl_id[prot_m], weights=fa_rep[prot_m], minlength=n_pl)
                if track_raw_rep:
                    sigma_rep_raw = np.where(hb_compat, np.minimum(f32(0.78) * sigma, f32(2.75)), sigma)
                    fa_rep_raw = np.zeros_like(d)
                    raw_m = d < sigma_rep_raw
                    if np.any(raw_m):
                        dr = d[raw_m]
                        sr = sigma_rep_raw[raw_m]
                        er = eps[raw_m]
                        d_lin = c_lin_frac * sr
                        rv = np.empty_like(dr)
                        mid = dr >= d_lin
                        if np.any(mid):
                            u = sr[mid] / dr[mid]
                            u2 = u * u
                            u6 = u2 * u2 * u2
                            um1 = u6 - f32(1.0)
                            rv[mid] = er[mid] * (um1 * um1)
                        low = ~mid
                        if np.any(low):
                            rv[low] = er[low] * (c_u_m1 + (c_u_slope / d_lin[low]) * (dr[low] - d_lin[low]))
                        fa_rep_raw[raw_m] = rv
                    if np.any(lig_m):
                        lig_rep_raw += np.bincount(pl_id[lig_m], weights=fa_rep_raw[lig_m], minlength=n_pl)
                    if np.any(prot_m):
                        prot_rep_raw += np.bincount(pl_id[prot_m], weights=fa_rep_raw[prot_m], minlength=n_pl)
                t_lj += time.perf_counter() - t1

                # --- 2. Vectorized Symmetric Lazaridis-Karplus Desolvation (fa_sol) ---
                t2 = time.perf_counter()
                d_sol = np.maximum(d, f32(0.89) * sigma)
                inv_d2 = f32(1.0) / (d_sol * d_sol)
                ri = a_lj_r[ii_g]
                rj = e_lj_r[jj]
                ilam_i = a_lk_inv_lam[ii_g]
                ilam_j = e_lk_inv_lam[jj]
                xi = (d_sol - ri) * ilam_i
                xj = (d_sol - rj) * ilam_j
                sol_ij = c_lk_norm * inv_d2 * sw * (
                    a_lk_dg[ii_g] * ilam_i * np.exp(-xi * xi) * e_lk_vol[jj]
                    + e_lk_dg[jj] * ilam_j * np.exp(-xj * xj) * a_lk_vol[ii_g]
                )
                if np.any(lig_m):
                    lig_sol += np.bincount(pl_id[lig_m], weights=sol_ij[lig_m], minlength=n_pl)
                if np.any(prot_m):
                    prot_sol += np.bincount(pl_id[prot_m], weights=sol_ij[prot_m], minlength=n_pl)
                t_sol += time.perf_counter() - t2

                # --- 3. Vectorized Heavy-Atom Directional H-Bond ---
                t3 = time.perf_counter()
                hb_m = hb_compat & (d >= f32(2.3)) & (d <= f32(3.6))
                if np.any(hb_m):
                    h_i = ii_g[hb_m]
                    h_j = jj[hb_m]
                    hd = d[hb_m]
                    t_r = np.where(hd >= f32(2.85), (hd - f32(2.85)) / f32(0.75), (f32(2.85) - hd) / f32(0.55))
                    f_r = np.power(np.maximum(f32(0.0), f32(1.0) - t_r * t_r), f32(1.5))
                    vi = a_xyz[h_i]
                    vj = e_xyz[h_j]
                    u_ij = (vj - vi) / hd[:, None]
                    bi = a_base[h_i] - vi
                    bn_i = np.linalg.norm(bi, axis=1, keepdims=True)
                    cos_i = np.where(
                        bn_i[:, 0] > f32(0.3),
                        np.sum((bi / np.maximum(bn_i, f32(1e-6))) * u_ij, axis=1),
                        f32(-0.5),
                    )
                    f_ai = np.clip((f32(0.17) - cos_i) / f32(0.59), f32(0.0), f32(1.0))

                    bj = e_base[h_j] - vj
                    bn_j = np.linalg.norm(bj, axis=1, keepdims=True)
                    cos_j = np.where(
                        bn_j[:, 0] > f32(0.3),
                        np.sum((bj / np.maximum(bn_j, f32(1e-6))) * (-u_ij), axis=1),
                        f32(-0.5),
                    )
                    f_aj = np.clip((f32(0.17) - cos_j) / f32(0.59), f32(0.0), f32(1.0))

                    e_hb = hb_depth * f_r * np.sqrt(f_ai * f_aj)
                    h_pl = pl_id[hb_m]
                    h_lig = is_lig_p[hb_m]
                    if np.any(h_lig):
                        lig_hb += np.bincount(h_pl[h_lig], weights=e_hb[h_lig], minlength=n_pl)
                    if np.any(~h_lig):
                        prot_hb += np.bincount(h_pl[~h_lig], weights=e_hb[~h_lig], minlength=n_pl)
                t_hb += time.perf_counter() - t3

        # --- 4. Vectorized 1-Body Rotamer Prior (chi1/chi2) ---
        t4 = time.perf_counter()
        rot_e = np.zeros(n_pl, dtype=np.float64)
        for (aa, _names), rg in batch["by_aa_rot"].items():
            rot_e[rg["pl_idx"]] = _rotamer_energy_vec(
                aa, rg["bb_n"], rg["bb_ca"], rg["sc_xyz"], rg["names"]
            )
        t_rot += time.perf_counter() - t4

        if subtract_wt and n_pl > 0:
            wt_map = self.wt_scores_by_mode[use_ua_rep]
            pl_pos = batch["pl_pos"]
            zero_wt = {
                "lig_atr": 0.0, "lig_rep": 0.0, "lig_sol": 0.0, "lig_hb": 0.0,
                "prot_atr": 0.0, "prot_rep": 0.0, "prot_sol": 0.0, "prot_hb": 0.0, "rot": 0.0,
            }
            wt_rows = [wt_map.get(int(p), zero_wt) for p in pl_pos]
            lig_atr -= np.fromiter((w["lig_atr"] for w in wt_rows), dtype=np.float64, count=n_pl)
            if track_raw_rep:
                wt_raw_map = self.wt_scores_by_mode[False]
                wt_raw_rows = [wt_raw_map.get(int(p), zero_wt) for p in pl_pos]
                wt_lig_ua = np.fromiter((w["lig_rep"] for w in wt_rows), dtype=np.float64, count=n_pl)
                wt_prot_ua = np.fromiter((w["prot_rep"] for w in wt_rows), dtype=np.float64, count=n_pl)
                wt_lig_raw = np.fromiter((w["lig_rep"] for w in wt_raw_rows), dtype=np.float64, count=n_pl)
                wt_prot_raw = np.fromiter((w["prot_rep"] for w in wt_raw_rows), dtype=np.float64, count=n_pl)
                # One-sided implicit-H excess: penalize new mutant H clashes at full
                # +0.20 A strength without rewarding deletion of packed WT pi-stacks/cores.
                lig_ua_excess_d = np.maximum(0.0, (lig_rep - lig_rep_raw) - (wt_lig_ua - wt_lig_raw))
                prot_ua_excess_d = np.maximum(0.0, (prot_rep - prot_rep_raw) - (wt_prot_ua - wt_prot_raw))
                lig_rep = (lig_rep_raw - wt_lig_raw) + lig_ua_excess_d
                prot_rep = (prot_rep_raw - wt_prot_raw) + prot_ua_excess_d
            else:
                lig_rep -= np.fromiter((w["lig_rep"] for w in wt_rows), dtype=np.float64, count=n_pl)
                prot_rep -= np.fromiter((w["prot_rep"] for w in wt_rows), dtype=np.float64, count=n_pl)
            lig_sol -= np.fromiter((w["lig_sol"] for w in wt_rows), dtype=np.float64, count=n_pl)
            lig_hb -= np.fromiter((w["lig_hb"] for w in wt_rows), dtype=np.float64, count=n_pl)
            prot_atr -= np.fromiter((w["prot_atr"] for w in wt_rows), dtype=np.float64, count=n_pl)
            prot_sol -= np.fromiter((w["prot_sol"] for w in wt_rows), dtype=np.float64, count=n_pl)
            prot_hb -= np.fromiter((w["prot_hb"] for w in wt_rows), dtype=np.float64, count=n_pl)
            rot_e -= np.fromiter((w["rot"] for w in wt_rows), dtype=np.float64, count=n_pl)

        e_iface = W_ATR * lig_atr + W_REP * lig_rep + W_SOL * lig_sol + W_HB * lig_hb
        e_total_noref = (
            e_iface
            + W_ATR * prot_atr
            + W_REP * prot_rep
            + W_SOL * prot_sol
            + W_HB * prot_hb
            + W_ROT * rot_e
        )
        if subtract_wt and n_pl > 0:
            d_ref = np.fromiter(
                (
                    REF2015_REF.get(aa, 0.0) - REF2015_REF.get(self.wt_aa_by_pos.get(int(pos), "A"), 0.0)
                    for pos, aa in zip(batch["pl_pos"], batch["pl_aa"])
                ),
                dtype=np.float64,
                count=n_pl,
            )
            cys_iface_ref_comp = np.fromiter(
                (
                    W_RANK_IFACE * REF2015_REF["C"]
                    if aa == "C" and self.wt_aa_by_pos.get(int(pos), "A") != "C"
                    else 0.0
                    for pos, aa in zip(batch["pl_pos"], batch["pl_aa"])
                ),
                dtype=np.float64,
                count=n_pl,
            )
        else:
            d_ref = np.zeros(n_pl, dtype=np.float64)
            cys_iface_ref_comp = np.zeros(n_pl, dtype=np.float64)
        e_total = e_total_noref + d_ref
        e_rank = W_RANK_IFACE * e_iface + W_RANK_TOTAL * e_total + cys_iface_ref_comp

        if timings is not None:
            timings["dist"] = t_dist
            timings["lj"] = t_lj
            timings["sol"] = t_sol
            timings["hb"] = t_hb
            timings["rot"] = t_rot

        return Tier1Scores(
            lig_atr=lig_atr,
            lig_rep=lig_rep,
            lig_sol=lig_sol,
            lig_hb=lig_hb,
            prot_atr=prot_atr,
            prot_rep=prot_rep,
            prot_sol=prot_sol,
            prot_hb=prot_hb,
            rot=rot_e,
            d_ref=d_ref,
            e_iface=e_iface,
            e_total_noref=e_total_noref,
            e_total=e_total,
            e_rank=e_rank,
            hard_clash=hard_clash,
        )


def pack_placements_for_tier1(
    rows: Sequence[tuple[Any, ...]],
    field: ParentField,
) -> dict[str, Any]:
    """Pack N placements into contiguous per-site float32 arrays.

    Accepts either 5-tuples ``(pl_idx, pos, aa, names, xyz)`` or 4-tuples
    ``(pos, aa, names, xyz)`` (auto-indexed ``0..N-1``).
    """
    n_pl = len(rows)
    pl_pos = np.empty(n_pl, dtype=np.int32)
    pl_aa = [""] * n_pl
    by_pos_lists: dict[int, list[tuple[int, str, tuple[str, ...], np.ndarray]]] = defaultdict(list)
    by_aa_rot_lists: dict[tuple[str, tuple[str, ...]], list[tuple[int, int, np.ndarray]]] = defaultdict(list)

    for seq_i, item in enumerate(rows):
        if len(item) == 5:
            pl_idx, pos, aa, names, xyz = item
        elif len(item) == 4:
            pl_idx = seq_i
            pos, aa, names, xyz = item
        else:
            raise ValueError(f"Expected 4-tuple or 5-tuple placement row, got length {len(item)}")
        pl_idx = int(pl_idx)
        pos = int(pos)
        aa = str(aa)
        names_t = tuple(names)
        pl_pos[pl_idx] = pos
        pl_aa[pl_idx] = aa
        if len(names_t) > 0:
            by_pos_lists[pos].append((pl_idx, aa, names_t, xyz))
        if (
            aa in CHI1_ATOM
            and len(names_t) > 0
            and pos in field.bb_by_pos
            and "N" in field.bb_by_pos[pos]
            and "CA" in field.bb_by_pos[pos]
        ):
            by_aa_rot_lists[(aa, names_t)].append((pl_idx, pos, xyz))

    by_pos: dict[int, dict[str, Any]] = {}
    for pos, items in by_pos_lists.items():
        se = field.site_envs.get(pos)
        need_names = bool(se is not None and se.covalent_excl)
        tot_a = sum(len(names) for _, _, names, _ in items)
        xyz = np.empty((tot_a, 3), dtype=np.float32)
        base_xyz = np.empty((tot_a, 3), dtype=np.float32)
        pl_idx_arr = np.empty(tot_a, dtype=np.int32)
        lj_r = np.empty(tot_a, dtype=np.float32)
        lj_r_rep = np.empty(tot_a, dtype=np.float32)
        lj_eps = np.empty(tot_a, dtype=np.float32)
        lk_dg = np.empty(tot_a, dtype=np.float32)
        lk_inv_lam = np.empty(tot_a, dtype=np.float32)
        lk_vol = np.empty(tot_a, dtype=np.float32)
        donor = np.empty(tot_a, dtype=bool)
        acceptor = np.empty(tot_a, dtype=bool)
        excl_mask = np.empty(tot_a, dtype=np.uint8)
        bondi_r = np.empty(tot_a, dtype=np.float32)
        atom_names_list: list[str] | None = [] if need_names else None
        origin = se.origin[None, :] if se is not None else None
        cur = 0
        for pl_idx, aa, names, coords in items:
            meta = _get_atom_meta(aa, names)
            k = len(names)
            sl = slice(cur, cur + k)
            c64 = np.asarray(coords, dtype=np.float64).reshape(k, 3)
            if origin is not None:
                c32 = np.ascontiguousarray(c64 - origin, dtype=np.float32)
            else:
                c32 = np.ascontiguousarray(c64, dtype=np.float32)
            xyz[sl] = c32
            b_idx = meta["base_idx"]
            b_out = c32.copy()
            has_b = b_idx >= 0
            if np.any(has_b):
                b_out[has_b] = c32[b_idx[has_b]]
            base_xyz[sl] = b_out
            pl_idx_arr[sl] = pl_idx
            lj_r[sl] = meta["lj_r"]
            lj_r_rep[sl] = meta["lj_r_rep"]
            lj_eps[sl] = meta["lj_eps"]
            lk_dg[sl] = meta["lk_dg"]
            lk_inv_lam[sl] = meta["lk_inv_lam"]
            lk_vol[sl] = meta["lk_vol"]
            donor[sl] = meta["donor"]
            acceptor[sl] = meta["acceptor"]
            excl_mask[sl] = meta["excl_mask"]
            bondi_r[sl] = meta["bondi_r"]
            if atom_names_list is not None:
                atom_names_list.extend(names)
            cur += k
        entry: dict[str, Any] = {
            "xyz": xyz,
            "base_xyz": base_xyz,
            "shifted": origin is not None,
            "pl_idx": pl_idx_arr,
            "lj_r": lj_r,
            "lj_r_rep": lj_r_rep,
            "lj_eps": lj_eps,
            "lk_dg": lk_dg,
            "lk_inv_lam": lk_inv_lam,
            "lk_vol": lk_vol,
            "donor": donor,
            "acceptor": acceptor,
            "excl_mask": excl_mask,
            "bondi_r": bondi_r,
        }
        if atom_names_list is not None:
            entry["atom_names"] = atom_names_list
        by_pos[pos] = entry

    by_aa_rot: dict[tuple[str, tuple[str, ...]], dict[str, Any]] = {}
    for (aa, names_t), items in by_aa_rot_lists.items():
        by_aa_rot[(aa, names_t)] = {
            "names": names_t,
            "pl_idx": np.array([it[0] for it in items], dtype=np.int32),
            "bb_n": np.array([field.bb_by_pos[it[1]]["N"] for it in items], dtype=np.float64),
            "bb_ca": np.array([field.bb_by_pos[it[1]]["CA"] for it in items], dtype=np.float64),
            "sc_xyz": np.array([it[2] for it in items], dtype=np.float64),
        }

    return {
        "n_placements": n_pl,
        "pl_pos": pl_pos,
        "pl_aa": pl_aa,
        "by_pos": by_pos,
        "by_aa_rot": by_aa_rot,
    }


def score_placements_batch(
    field: ParentField,
    rows: Sequence[tuple[Any, ...]],
    *,
    subtract_wt: bool = True,
    use_ua_rep: bool = True,
    timings: dict[str, float] | None = None,
) -> Tier1Scores:
    """Batch-score single-site placements against a precomputed ``ParentField``."""
    batch = pack_placements_for_tier1(rows, field)
    return field.score_batch(
        batch, subtract_wt=subtract_wt, use_ua_rep=use_ua_rep, timings=timings
    )
