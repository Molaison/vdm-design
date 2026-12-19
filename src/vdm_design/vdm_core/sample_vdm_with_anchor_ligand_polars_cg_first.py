#!/usr/bin/env python3
"""Exact full-domain CG-space search with one batched radius index per schema.

The original ligand/backbone transforms, residue domain, distance threshold,
rounding, and optional PDB output are preserved. Direct PlacementBank output
avoids a per-hit PDB write/parse cycle for the assembled-sidechain sampler.
"""

import os
import sys
import time
import logging
import argparse
import json
from contextlib import ExitStack
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
from collections import defaultdict

# Limit CPU usage for numpy/scipy/polars to prevent oversubscription
# These settings MUST be before importing numpy/polars
os.environ["OMP_NUM_THREADS"] = "4"  # OpenMP threads
os.environ["OPENBLAS_NUM_THREADS"] = "4"  # OpenBLAS threads
os.environ["MKL_NUM_THREADS"] = "4"  # Intel MKL threads
os.environ["VECLIB_MAXIMUM_THREADS"] = "4"  # Apple Accelerate threads
os.environ["NUMEXPR_NUM_THREADS"] = "4"  # NumExpr threads
os.environ["POLARS_MAX_THREADS"] = "4"  # Polars threads (NEW!)

import polars as pl
import numpy as np
import prody as pr

# Direct isolated execution by DesignEngine, including Python 3.9 workers.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "vdm_core"

from .fast_vdm_loader_polars import load_vdm_data_polars
from .indexed_cg import search_cg_group
from .placement_bank import PlacementBankSink, input_provenance, selected_cg_entries
from .compiled_catalog import CompiledCatalog
from .unified_catalog import IDEAL_ALA_ATOM_ORDER, UnifiedCatalog, UnifiedQueryLayer, normalize_aa, prepare_coordinates

from .sampler_config import VdMSamplerConfig, make_ligpro_interface
from .pack_conformers import ideal_frame

# Memory management
import gc

# Profiling decorator (no-op if line_profiler not available)
try:
    profile  # type: ignore
except NameError:
    def profile(func):
        return func

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

def get_memory_usage_mb():
    """Get current memory usage in MB (returns None if psutil not available)"""
    try:
        import psutil
        process = psutil.Process()
        return process.memory_info().rss / 1024**2
    except ImportError:
        return None


def _dihedral_deg(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    """Compute dihedral angle in degrees in (-180, 180]."""
    b0 = -1.0 * (p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2

    # Normalize b1 so that it does not influence magnitude of vector rejections.
    b1_norm = np.linalg.norm(b1)
    if b1_norm == 0:
        return float("nan")
    b1 = b1 / b1_norm

    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1

    x = np.dot(v, w)
    y = np.dot(np.cross(b1, v), w)
    ang = np.degrees(np.arctan2(y, x))
    # Map to (-180, 180]
    if ang <= -180.0:
        ang += 360.0
    elif ang > 180.0:
        ang -= 360.0
    return float(ang)


def _backbone_index(target):
    """Index ProDy coordinates once, preserving source atom order for the ideal-Ala fit."""
    names = target.getNames()
    coords = target.getCoords()
    chains, numbers, residues = target.getChids(), target.getResnums(), target.getResnames()
    backbone = defaultdict(dict)
    labels = {}
    invalid = set()
    for i in np.flatnonzero(np.isin(names, ["N", "CA", "C"])):
        site = chains[i], int(numbers[i])
        atom = names[i]
        if atom in backbone[site]:
            invalid.add(site)
        else:
            backbone[site][atom] = coords[i]
            labels.setdefault(site, residues[i])
    return backbone, labels, invalid


PEPTIDE_BOND_MAX_A = 1.85


def _phi_psi_for_residue(target, chain, resnum, backbone=None):
    if backbone is None:
        backbone = _backbone_index(target)[0]
    center = backbone.get((chain, resnum), {})
    if len(center) != 3:
        return None, None
    n, ca, c = (center[k] for k in ("N", "CA", "C"))
    prev = backbone.get((chain, resnum - 1), {}).get("C")
    after = backbone.get((chain, resnum + 1), {}).get("N")
    if prev is not None:
        d_prev = float(np.linalg.norm(n - prev))
        phi = _dihedral_deg(prev, n, ca, c) if (0.0 < d_prev <= PEPTIDE_BOND_MAX_A) else np.nan
    else:
        phi = np.nan
    if after is not None:
        d_after = float(np.linalg.norm(after - c))
        psi = _dihedral_deg(n, ca, c, after) if (0.0 < d_after <= PEPTIDE_BOND_MAX_A) else np.nan
    else:
        psi = np.nan
    return (phi if np.isfinite(phi) else None), (psi if np.isfinite(psi) else None)


def _coarse_sse_from_phi_psi(phi: Optional[float], psi: Optional[float]) -> str:
    """Coarse SSE class from phi/psi: 'H' helix-like, 'E' strand-like, else 'L'."""
    if phi is None or psi is None:
        return "L"
    # Very simple Ramachandran windows.
    if (-100.0 <= phi <= -30.0) and (-80.0 <= psi <= -10.0):
        return "H"
    if (-180.0 <= phi <= -90.0) and ((90.0 <= psi <= 180.0) or (-180.0 <= psi <= -150.0)):
        return "E"
    return "L"


def _angular_diff_expr(col: str, target_deg: float) -> pl.Expr:
    # Minimal circular angular difference in degrees for [-180, 180] angles.
    return (pl.col(col) - pl.lit(float(target_deg)) + pl.lit(180.0)).mod(360.0) - pl.lit(180.0)


def _apply_backbone_gating(
    df_vdm: pl.DataFrame,
    phi: Optional[float],
    psi: Optional[float],
    sse: str,
    cfg: VdMSamplerConfig,
) -> pl.DataFrame:
    """Filter vdM DataFrame by template backbone state, keeping full vdM groups."""
    if df_vdm.is_empty():
        return df_vdm

    keys = ["CG", "rota", "probe_name"]
    conds: List[pl.Expr] = []

    if getattr(cfg, "backbone_use_dssp", True) and "dssp" in df_vdm.columns:
        dssp = pl.col("dssp").cast(pl.Utf8).fill_null("")
        vdm_sse = (
            pl.when(dssp.is_in(["H", "G", "I"])).then(pl.lit("H"))
            .when(dssp.is_in(["E", "B"])).then(pl.lit("E"))
            .otherwise(pl.lit("L"))
        )
        conds.append(vdm_sse == pl.lit(str(sse)))

    tol = float(getattr(cfg, "backbone_phi_psi_tol_deg", 35.0))
    if phi is not None and "phi" in df_vdm.columns:
        conds.append(pl.col("phi").is_not_null() & (_angular_diff_expr("phi", phi).abs() <= pl.lit(tol)))
    if psi is not None and "psi" in df_vdm.columns:
        conds.append(pl.col("psi").is_not_null() & (_angular_diff_expr("psi", psi).abs() <= pl.lit(tol)))

    if not conds:
        return df_vdm

    row_ok = pl.all_horizontal(conds)
    row_ok = pl.coalesce([row_ok, pl.lit(False)])

    # Keep full groups where ANY row passes the backbone condition.
    return df_vdm.filter(row_ok.any().over(keys))




def _build_atom_kdtree(atomgroup):
    """Build a KDTree over all atoms for fast occlusion checks."""
    coords = atomgroup.getCoords()
    meta = []
    for atom in atomgroup.iterAtoms():
        meta.append((atom.getChid(), atom.getResnum(), atom.getIndex()))
    tree = None
    try:
        from scipy.spatial import cKDTree

        tree = cKDTree(coords)
    except Exception as e:
        logger.warning(f"cKDTree unavailable, occlusion checks disabled: {e}")
    return tree, coords, meta


def _segment_clear(
    p0,
    p1,
    tree,
    coords,
    meta,
    target_residue,
    clearance=1.2,
    step=0.6,
    ignore_atom_idx=None,
):
    """Check if the line segment p0->p1 is free of occlusion (except target residue)."""
    if tree is None:
        # If KDTree not available, fall back to assuming clear (conservative keep)
        return True

    from math import ceil

    vec = p1 - p0
    dist = np.linalg.norm(vec)
    if dist < 1e-6:
        return False
    direction = vec / dist
    n_steps = max(1, ceil(dist / step))

    # Skip endpoints to avoid hitting source/target atoms
    for i in range(1, n_steps):
        point = p0 + direction * (dist * i / n_steps)
        idxs = tree.query_ball_point(point, clearance)
        for idx in idxs:
            chain, resnum, _ = meta[idx]
            if ignore_atom_idx is not None and idx == ignore_atom_idx:
                continue
            if (chain, resnum) == target_residue:
                continue  # ignore destination residue atoms
            # any other atom blocks the path (including ligand atoms)
            return False
    return True


def find_accessible_residues(target, ligand_expr, protein_expr, distance_max=7.5, clearance=1.2):
    """Distance + occlusion-based residue selection.

    Rule: a residue is eligible if any ligand atom can reach the residue
    reference atom (CB/CA) within distance_max and the segment is not
    intersected by any other atom (including ligand atoms).
    """
    ligand_sel = target.select(ligand_expr)
    protein_sel = target.select(protein_expr)
    if ligand_sel is None or protein_sel is None:
        return []

    # build residue reference points (CB else CA)
    ref_coords = []
    ref_meta = []
    for res in protein_sel.getHierView().iterResidues():
        ca = res.select("name CA")
        cb = res.select("name CB")
        ref = cb if cb is not None else ca
        if ref is None:
            continue
        ref_coords.append(ref.getCoords()[0])
        ref_meta.append((res.getChid(), res.getResnum()))
    if not ref_coords:
        return []

    # KDTree on residue reference points
    try:
        from scipy.spatial import cKDTree

        ref_tree = cKDTree(np.array(ref_coords))
    except Exception as e:
        logger.warning(f"cKDTree unavailable for residue refs: {e}")
        return []

    atom_tree, atom_coords, atom_meta = _build_atom_kdtree(target)
    eligible = set()

    ligand_atoms = list(ligand_sel.iterAtoms())
    for atom in ligand_atoms:
        p0 = atom.getCoords()
        idxs = ref_tree.query_ball_point(p0, distance_max)
        for ridx in idxs:
            chain, resnum = ref_meta[ridx]
            p1 = ref_coords[ridx]
            if _segment_clear(
                p0,
                p1,
                atom_tree,
                atom_coords,
                atom_meta,
                (chain, resnum),
                clearance,
                ignore_atom_idx=atom.getIndex(),
            ):
                eligible.add((chain, resnum))

    logger.info(f"Accessible residues (distance ≤ {distance_max}Å, clear line-of-sight): {len(eligible)}")
    return list(eligible)


def find_accessible_residues_by_ligand_atom(
    target,
    ligand_expr,
    protein_expr,
    distance_max=7.5,
    clearance=1.2,
):
    """Return per-ligand-atom accessible residues."""
    ligand_sel = target.select(ligand_expr)
    protein_sel = target.select(protein_expr)
    if ligand_sel is None or protein_sel is None:
        return {}

    # build residue reference points (CB else CA)
    ref_coords = []
    ref_meta = []
    for res in protein_sel.getHierView().iterResidues():
        ca = res.select("name CA")
        cb = res.select("name CB")
        ref = cb if cb is not None else ca
        if ref is None:
            continue
        ref_coords.append(ref.getCoords()[0])
        ref_meta.append((res.getChid(), res.getResnum()))
    if not ref_coords:
        return {}

    try:
        from scipy.spatial import cKDTree

        ref_tree = cKDTree(np.array(ref_coords))
    except Exception as e:
        logger.warning(f"cKDTree unavailable for residue refs: {e}")
        return {}

    atom_tree, atom_coords, atom_meta = _build_atom_kdtree(target)

    mapping = {}
    ligand_atoms = list(ligand_sel.iterAtoms())
    for atom in ligand_atoms:
        lig_key = (atom.getChid(), atom.getResnum(), atom.getName().strip())
        p0 = atom.getCoords()
        idxs = ref_tree.query_ball_point(p0, distance_max)

        accessible = []
        for ridx in idxs:
            chain, resnum = ref_meta[ridx]
            p1 = ref_coords[ridx]
            if _segment_clear(
                p0,
                p1,
                atom_tree,
                atom_coords,
                atom_meta,
                (chain, resnum),
                clearance,
                ignore_atom_idx=atom.getIndex(),
            ):
                accessible.append((chain, resnum))

        mapping[lig_key] = sorted(set(accessible))

    return mapping


def find_residues_within_distance_by_ligand_atom(
    target,
    ligand_expr,
    protein_expr,
    distance_max=7.5,
    restrict_residues: Optional[set] = None,
):
    """Return per-ligand-atom residues within distance_max.

    Pure-distance version (no line-of-sight / occlusion).

    Args:
        target: ProDy AtomGroup
        ligand_expr: ProDy selection string for ligand atoms
        protein_expr: ProDy selection string for protein atoms
        distance_max: cutoff in Å
        restrict_residues: optional set of (chain, resnum) to restrict candidate residues
    """
    ligand_sel = target.select(ligand_expr)
    protein_sel = target.select(protein_expr)
    if ligand_sel is None or protein_sel is None:
        return {}

    ref_coords = []
    ref_meta = []
    for res in protein_sel.getHierView().iterResidues():
        chain = res.getChid()
        resnum = res.getResnum()
        if restrict_residues is not None and (chain, resnum) not in restrict_residues:
            continue

        ca = res.select("name CA")
        cb = res.select("name CB")
        ref = cb if cb is not None else ca
        if ref is None:
            continue
        ref_coords.append(ref.getCoords()[0])
        ref_meta.append((chain, resnum))

    if not ref_coords:
        return {}

    try:
        from scipy.spatial import cKDTree

        ref_tree = cKDTree(np.array(ref_coords))
    except Exception as e:
        logger.warning(f"cKDTree unavailable for residue refs: {e}")
        return {}

    mapping = {}
    ligand_atoms = list(ligand_sel.iterAtoms())
    for atom in ligand_atoms:
        lig_key = (atom.getChid(), atom.getResnum(), atom.getName().strip())
        p0 = atom.getCoords()
        idxs = ref_tree.query_ball_point(p0, distance_max)
        residues = [ref_meta[i] for i in idxs]
        mapping[lig_key] = sorted(set(residues))

    return mapping


def write_accessibility_pymol_session_script(
    pdb_path: str,
    output_pml: str,
    output_pse: str,
    ligand_chain: str = "C",
    protein_expr: str = "protein",
    distance_max: float = 7.5,
    clearance: float = 1.2,
    object_name: str = "complex",
):
    """Generate a PyMOL .pml script that creates per-ligand-atom residue selections.

    NOTE: Despite the historical name, this currently writes **distance-only**
    selections (no line-of-sight / occlusion). The `clearance` argument is kept
    for backwards compatibility but is ignored.
    """
    Path(output_pml).parent.mkdir(parents=True, exist_ok=True)
    Path(output_pse).parent.mkdir(parents=True, exist_ok=True)
    pdb_abs = str(Path(pdb_path).resolve())
    pse_abs = str(Path(output_pse).resolve())

    def _sanitize(name: str) -> str:
        out = []
        for ch in name:
            if ch.isalnum() or ch == "_":
                out.append(ch)
            else:
                out.append("_")
        s = "".join(out)
        while "__" in s:
            s = s.replace("__", "_")
        return s.strip("_")

    def _residue_expr(residues: List[Tuple[str, int]]) -> str:
        if not residues:
            return "none"
        by_chain: Dict[str, List[int]] = {}
        for chain, resnum in residues:
            by_chain.setdefault(str(chain), []).append(int(resnum))
        parts = []
        for chain in sorted(by_chain.keys()):
            resnums = "+".join(str(r) for r in sorted(set(by_chain[chain])))
            parts.append(f"(chain {chain} and resi {resnums})")
        return " or ".join(parts)

    target = pr.parsePDB(pdb_path)
    if target is None:
        raise ValueError(f"Failed to parse PDB: {pdb_path}")

    # Heavy-atom selections only (avoid exploding selections for ligand hydrogens).
    ligand_expr = f"chain {ligand_chain} and not hydrogen"
    mapping = find_residues_within_distance_by_ligand_atom(
        target,
        ligand_expr=ligand_expr,
        protein_expr=protein_expr,
        distance_max=distance_max,
    )

    all_residues = []
    for residues in mapping.values():
        all_residues.extend(residues)
    all_residues = sorted(set(all_residues))

    lines = []
    lines.append("reinitialize")
    lines.append(f"load {pdb_abs}, {object_name}")
    lines.append("hide everything")
    lines.append(f"show cartoon, {object_name} and polymer")
    lines.append(f"show sticks, {object_name} and chain {ligand_chain}")

    lines.append(f"select acc_all, ({object_name} and ({_residue_expr(all_residues)}))")

    for (lig_ch, lig_resnum, lig_atom_name), residues in sorted(mapping.items()):
        atom_key = f"{lig_ch}{lig_resnum}_{lig_atom_name}"
        atom_sel = _sanitize(f"lig_atom_{atom_key}")
        acc_sel = _sanitize(f"acc_{atom_key}")

        lig_atom_name_clean = lig_atom_name.strip()
        lines.append(
            f"select {atom_sel}, ({object_name} and chain {lig_ch} and resi {int(lig_resnum)} and name {lig_atom_name_clean})"
        )
        lines.append(f"select {acc_sel}, ({object_name} and ({_residue_expr(residues)}))")

    lines.append("group lig_atoms, lig_atom_*")
    lines.append("group acc_by_atom, acc_*")
    lines.append("show sticks, acc_all")
    lines.append(f"save {pse_abs}")
    lines.append("quit")

    with open(output_pml, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    logger.info(f"Wrote PyMOL script: {output_pml}")
    logger.info(f"PyMOL will save session to: {output_pse}")

@profile
def process_structure_cg_first_polars(
    structure_path: str,
    output_dir: str,
    vdm_database: str,
    config: VdMSamplerConfig,
    max_cgs: Optional[int] = None,
) -> Dict[str, Any]:
    """Process structure with CG-first strategy using Polars.

    Residue preselection: distance-only (interface cutoff), per user preference.

    Optional:
        If `config.max_runtime_s` is set, stop early when that walltime is exceeded.
    """
    start_time = time.time()
    logger.info(f"Processing {structure_path} with Polars + CG-first strategy")

    direct_only = bool(getattr(config, "direct_only", False))
    goal_context = None
    if getattr(config, "goal_context_path", None):
        from .goal_domains import GoalDomainQuery, load_goal_context
        goal_context = load_goal_context(config.goal_context_path, structure_path, direct_only=direct_only)

    def score_goals(residues):
        query = GoalDomainQuery(goal_context, config.compiled_catalog, residues, config.placement_bank_sink, config)
        return query.run(direct_only=direct_only)

    reuse_direct_bank = getattr(config, "reuse_direct_bank", None)
    indexed_metrics = {}
    indexed_audit = {}

    def copy_direct():
        sink = getattr(config, "placement_bank_sink", None)
        if sink is None:
            raise ValueError("--reuse_direct_bank requires --placement_bank")
        copy_stats = sink.copy_direct_from(reuse_direct_bank)
        indexed_metrics["reused_direct_bank"] = copy_stats
        logger.info("Reused %d direct placements from %s", copy_stats["copied_placements"], reuse_direct_bank)
        return copy_stats["copied_placements"]

    def finish_queries(residues):
        if goal_context is not None:
            indexed_metrics["goal_domains"] = score_goals(residues)
        elif direct_only:
            sink = getattr(config, "placement_bank_sink", None)
            if sink is not None and sink.compact:
                sink.finish_direct(None)
            indexed_metrics["goal_domains"] = dict(queries=0, schemas=0, native_hits=0, skipped="no_goal_context")
        (Path(output_dir) / "indexed_query_audit.json").write_text(json.dumps(indexed_audit, allow_nan=False))
        (Path(output_dir) / "indexed_metrics.json").write_text(json.dumps(indexed_metrics, indent=2, allow_nan=False))
        return indexed_metrics.get("goal_domains", {}).get("native_hits", 0)

    def empty_domain(status):
        if goal_context is None:
            return dict(status=status, processing_time=time.time() - start_time)
        total = copy_direct() if reuse_direct_bank else 0
        total += finish_queries([])
        return dict(status="completed", processing_time=time.time() - start_time,
                    total_vdms_found=total, indexed_metrics=indexed_metrics)

    max_runtime_s = getattr(config, "max_runtime_s", None)

    p = Path(structure_path)
    if p.suffix.lower() in {".cif", ".mmcif"}:
        try:
            target = pr.parseMMCIF(str(p))
        except Exception as e:
            raise ValueError(f"Failed to load mmCIF structure: {structure_path}: {e}")
    else:
        target = pr.parsePDB(structure_path)
    if target is None:
        raise ValueError(f"Failed to load structure: {structure_path}")

    # Residue preselection: pure distance interface residues (no line-of-sight).
    seg_chain_ids = make_ligpro_interface(
        target,
        protein_expr=config.protein_expr,
        ligand_expr=config.ligand_expr,
        distance=config.interface_distance,
    )
    legacy_sites = set(seg_chain_ids)
    if goal_context is not None:
        sink = config.placement_bank_sink
        seg_chain_ids = sorted(legacy_sites | {(sink.chain, int(number))
                                              for number in sink.context["allowed_residue_numbers"]})

    if not seg_chain_ids:
        logger.warning("No interface residues found (distance-only)")
        return empty_domain("no_interface_residues")

    logger.info(
        f"Interface residues selected (distance ≤ {config.interface_distance}Å): {len(legacy_sites)}"
    )

    # Optional: tighter per-CG residue filtering based on which ligand atoms define each CG.
    # This is a simple but effective way to cut runtime: each CG only considers residues
    # that are within distance of any ligand atom in its `lgd_sel`.
    restrict = legacy_sites
    within_by_atom = find_residues_within_distance_by_ligand_atom(
        target,
        ligand_expr=config.ligand_expr,
        protein_expr=config.protein_expr,
        distance_max=config.interface_distance,
        restrict_residues=restrict,
    )
    atomname_to_residues: Dict[str, set] = defaultdict(set)
    for (_lig_chain, _lig_resnum, lig_atom_name), residues in within_by_atom.items():
        atomname_to_residues[str(lig_atom_name)].update(residues)

    eligible_per_cg: Dict[Any, List[Dict[str, int]]] = {}
    for cg_id, cg_info in getattr(config, "vdm_cg_aa_atommap_dict_MTX", {}).items():
        residues = set()
        for atom_name in cg_info.get("lgd_sel", []):
            residues.update(atomname_to_residues.get(atom_name, set()))
        if residues:
            eligible_per_cg[cg_id] = [
                {"chain": chain, "pdb_num": int(resnum)} for chain, resnum in sorted(residues)
            ]

    if eligible_per_cg:
        config.eligible_residues_per_cg = eligible_per_cg

    if config.debug_mode:
        original_count = len(seg_chain_ids)
        seg_chain_ids = seg_chain_ids[: config.debug_max_residues]
        selected_residues = ", ".join([f"{chain}:{resnum}" for chain, resnum in seg_chain_ids])

        logger.warning("=" * 80)
        logger.warning("DEBUG MODE - POLARS + CG-FIRST PROCESSING")
        logger.warning(f"Total residues found: {original_count}")
        logger.warning(f"Processing only {len(seg_chain_ids)} residue(s)")
        logger.warning(f"Selected residues: {selected_residues}")
        logger.warning("=" * 80)

    ligand_sel = target.select(config.ligand_expr)
    if ligand_sel is None:
        raise ValueError("No ligands found in structure")

    ligands = [ligand_sel]

    # Prepare residue data.
    residue_data = []
    ideal_ala_coords = ideal_frame()
    backbone, labels, invalid = _backbone_index(target)
    for chain, resnum in seg_chain_ids:
        try:
            site = chain, resnum
            if site in invalid or len(backbone[site]) != 3:
                logger.warning(f"Incomplete backbone for {chain}:{resnum}")
                continue
            target_coords = np.stack([backbone[site][atom] for atom in IDEAL_ALA_ATOM_ORDER])
            chain_dir = os.path.join(output_dir, f"chain_{chain}")
            res_name = labels[site]
            outdir = os.path.join(chain_dir, f"res_{resnum:03d}_{res_name}")
            if not getattr(config, "placement_bank_sink", None):
                os.makedirs(outdir, exist_ok=True)

            phi, psi = _phi_psi_for_residue(target, chain, resnum, backbone)
            sse = _coarse_sse_from_phi_psi(phi, psi)

            tf = pr.calcTransformation(ideal_ala_coords, target_coords)
            tf_to_canonical = pr.calcTransformation(target_coords, ideal_ala_coords)

            template_clash_coords = None
            if getattr(config, "filter_template_clash", False) and not getattr(config, "defer_clashes", False):
                template_sel = target.select(
                    f"({config.protein_expr}) and not (chain {chain} and resnum {resnum}) and not hydrogen"
                )
                if template_sel is not None:
                    template_clash_coords = tf_to_canonical.apply(template_sel.getCoords())

            residue_data.append(
                {
                    "chain": chain,
                    "resnum": resnum,
                    "resname": res_name,
                    "coords": target_coords,
                    "backbone_named": backbone[site],
                    "outdir": outdir,
                    "phi": phi,
                    "psi": psi,
                    "sse": sse,
                    "tf": tf,
                    "tf_to_canonical": tf_to_canonical,
                    "template_clash_coords": template_clash_coords,
                }
            )
        except Exception as e:
            logger.error(f"Error preparing {chain}:{resnum}: {e}")

    if not residue_data:
        logger.warning("No valid residues after preparation")
        return empty_domain("no_valid_residues")

    logger.info(f"Prepared {len(residue_data)} valid residues")
    all_residue_data = residue_data
    residue_data = [row for row in all_residue_data if (row["chain"], row["resnum"]) in legacy_sites]

    total_vdms = 0
    processing_stats = {
        "cgs_processed": 0,
        "residues_processed": 0,
        "total_vdms": 0,
        "cg_times": {},
    }

    start_memory = get_memory_usage_mb()
    if start_memory:
        logger.info(f"Initial memory usage: {start_memory:.1f} MB")

    # NOTE: Multiple cg_id entries can share the same cg_name (e.g., ring symmetry variants).
    # Loading the vdM table is expensive and memory-heavy (10M+ rows for some CGs).
    # Group by cg_name and reuse the loaded table across all cg_id variants to prevent OOM.
    selected_cgs = dict(selected_cg_entries(config.vdm_cg_aa_atommap_dict_MTX, max_cgs))
    cg_groups: Dict[str, List[Any]] = {}
    for cg_id, mapping in selected_cgs.items():
        cg_groups.setdefault(mapping["cg"], []).append(cg_id)

    timed_out = False
    cg_total = len(selected_cgs)
    cg_seen = 0

    unified_catalog = getattr(config, "unified_catalog", None)

    if reuse_direct_bank:
        total_vdms += copy_direct()
    elif unified_catalog is not None:
        sink = getattr(config, "placement_bank_sink", None)
        if sink is None:
            raise ValueError("--unified_catalog requires --placement_bank")
        query_layer = UnifiedQueryLayer(unified_catalog=unified_catalog)
        pl_groups_payload = (
            json.loads(Path(config.pl_query_groups).read_text(encoding="utf-8"))
            if getattr(config, "pl_query_groups", None)
            else None
        )
        if config.source_channels == "combs":
            pl_groups_payload = None
        lig_coords = prepare_coordinates(ligand_sel, selected_cgs, pl_groups_payload, structure_path)
        pl_filter = None
        if pl_groups_payload and config.pl_backbone_gate != "none":
            from .pl_backbone import BackboneFilter
            pl_filter = BackboneFilter(config.pl_backbone_gate, structure_path, all_residue_data,
                                       config.pl_backbone_cache)
        pl_residues = residue_data
        if goal_context is not None:
            allowed = set(sink.context["allowed_residue_numbers"])
            pl_residues = [row for row in all_residue_data
                           if row["chain"] == sink.chain and row["resnum"] in allowed]
        pl_residue_set = {(r["chain"], r["resnum"]) for r in pl_residues}
        combs_residue_set = {(r["chain"], r["resnum"]) for r in residue_data}
        eligible_per_cg_map = getattr(config, "eligible_residues_per_cg", None)
        threshold = getattr(config, "cg_rmsd_threshold", None)
        cg_rmsd = 0.50 if threshold is None else float(threshold)
        unified_started = time.perf_counter()
        unified_hits = 0
        unified_queries = 0
        for residue_id, row in enumerate(all_residue_data):
            site_key = (row["chain"], row["resnum"])
            cg_subset = None
            if site_key in combs_residue_set:
                cg_subset = {}
                for cg_id, mapping in selected_cgs.items():
                    if eligible_per_cg_map is not None and cg_id in eligible_per_cg_map:
                        allowed_cg = {(r["chain"], r["pdb_num"]) for r in eligible_per_cg_map[cg_id]}
                        if site_key not in allowed_cg:
                            continue
                    cg_subset[cg_id] = mapping
            bb_gate = None
            if getattr(config, "backbone_gating", False):
                bb_gate = {
                    "phi": row["phi"],
                    "psi": row["psi"],
                    "sse": row["sse"],
                    "tol_deg": float(getattr(config, "backbone_phi_psi_tol_deg", 35.0)),
                    "use_dssp": bool(getattr(config, "backbone_use_dssp", True)),
                }
            res_pl_groups = pl_groups_payload if site_key in pl_residue_set else None
            if not cg_subset and not res_pl_groups:
                continue
            unified_queries += 1
            hits = query_layer.query_residue(
                row,
                lig_coords,
                cg_mappings=cg_subset or None,
                pl_groups=res_pl_groups,
                rmsd=cg_rmsd,
                frame_rmsd=float(getattr(config, "pl_frame_rmsd", 0.50)),
                source_channels=getattr(config, "source_channels", "all"),
                backbone_gate=bb_gate,
                pl_backbone_gate=config.pl_backbone_gate,
                pl_backbone_filter=pl_filter,
                residue_id=residue_id,
                aa_filter_by_cg=getattr(config, "allowed_aa_types", None),
                hbond_only=bool(getattr(config, "use_hbond_only", False)),
                typed_tolerances=getattr(config, "pl_typed_tolerances", None),
            )
            for hit in hits:
                if sink.add_unified_hit(row, hit) is not None:
                    unified_hits += 1
        indexed_metrics["unified_catalog"] = {
            "queries": unified_queries,
            "schemas": len(unified_catalog.entries),
            "native_hits": unified_hits,
            "seconds": time.perf_counter() - unified_started,
        }
        if pl_filter is not None:
            indexed_metrics["unified_catalog"]["backbone_conditioning"] = pl_filter.report()
        total_vdms += unified_hits
        logger.info("Unified catalog source: %d native placements across %d residue queries",
                    unified_hits, unified_queries)
    else:
        extract = None
        if config.compiled_catalog is None or not getattr(config, "placement_bank_sink", None):
            from .rvrsprot_gpu.combs import __search_cg_vdms_polars as search_cg_vdms_polars
            extract = search_cg_vdms_polars.get_vdm_labels_coords_polars
        pl_enabled = bool(getattr(config, "pl_catalog", None)) and getattr(config, "source_channels", "all") != "combs"
        if pl_enabled:
            from .pl_catalog import query_catalog
            pl_residues = residue_data
            if goal_context is not None:
                # Retain the original traversal order and full source support.
                # Only mutable sites can seed or join a fixed-pose proposal.
                sink = config.placement_bank_sink
                allowed = set(sink.context["allowed_residue_numbers"])
                pl_residues = [row for row in all_residue_data
                               if row["chain"] == sink.chain and row["resnum"] in allowed]
            # PL probing is read-only. Publish on the caller after COMBS so
            # geometry winners, negative source IDs and SQLite ownership are unchanged.
            def probe(ligand, destination, workers):
                return query_catalog(config.pl_catalog, config.pl_query_groups, pl_residues, ligand, destination,
                                     workers=workers, frame_rmsd=config.pl_frame_rmsd,
                                     compiled_pl_catalog=getattr(config, "compiled_pl_catalog", None),
                                     structure_path=structure_path,
                                     source_channels=getattr(config, "source_channels", "all"),
                                     typed_tolerances=getattr(config, "pl_typed_tolerances", None),
                                     pl_backbone_gate=getattr(config, "pl_backbone_gate", "none"),
                                     backbone_cache=getattr(config, "pl_backbone_cache", None))

        with ExitStack() as queries:
            pending = None
            if (pl_enabled and goal_context is not None and getattr(config, "compiled_pl_catalog", None)
                    and config.indexed_workers > 1):
                from concurrent.futures import ThreadPoolExecutor
                pool = queries.enter_context(ThreadPoolExecutor(max_workers=1))
                ligand_atoms = defaultdict(list)
                for name, xyz in zip(ligand_sel.getNames(), ligand_sel.getCoords()):
                    ligand_atoms[name].append(xyz)
                pending = pool.submit(probe, ligand_atoms, None, config.indexed_workers - 1)
            for cg_name in sorted(cg_groups.keys()):
                if timed_out:
                    break

                aa_filter = config.allowed_aa_types.get(cg_name) if config.allowed_aa_types else None
                if getattr(config, "compiled_catalog", None) is not None:
                    df_vdm = config.compiled_catalog.cg(cg_name)
                    row_count = df_vdm.metadata["rows"]
                else:
                    df_vdm = load_vdm_data_polars(
                        vdm_database, cg_name, aa_filter, use_columns_only=True, use_lazy=True,
                        hbond_only=getattr(config, "use_hbond_only", False),
                    )
                    row_count = len(df_vdm)
                if not row_count:
                    # Still advance counters to keep logs consistent.
                    cg_seen += len(cg_groups[cg_name])
                    logger.info(f"  No vdM data for {cg_name}, skipping {len(cg_groups[cg_name])} CG instance(s)")
                    continue

                logger.info(f"  Source domain has {row_count} vdM atom rows for {cg_name}")

                def write_pdb(query, accepted):
                    residue = query["residue"]
                    cg_id = query["cg_id"]
                    ligand = ligands[query["ligand_id"]]
                    original = ligand.getCoords().copy()
                    try:
                        ligand.setCoords(residue["tf_to_canonical"].apply(original))
                        labels = pl.concat([motif.select(["CG", "rota", "probe_name"]).head(1)
                                            for _, _, motif in accepted])
                        motifs = pl.concat([motif for _, _, motif in accepted])
                        distances = np.asarray([rmsd for _, rmsd, _ in accepted]) * np.sqrt(
                            len(config.vdm_cg_aa_atommap_dict_MTX[cg_id]["lgd_sel"]))
                        written = search_cg_vdms_polars.construct_vdm_write_polars(
                            residue["outdir"] + "/", [ligand], {cg_id: labels},
                            config.vdm_cg_aa_atommap_dict_MTX, {cg_id: motifs},
                            {cg_id: ([distances], [np.arange(len(accepted))])},
                            clash_radius=config.clash_radius, gpu_available=False,
                            post_transform=residue["tf"],
                            template_clash_coords=residue.get("template_clash_coords"),
                            template_clash_radius=getattr(config, "template_clash_radius", config.clash_radius),
                            filter_ligand_clash=not getattr(config, "defer_clashes", False),
                        )
                        return sum(len(values) for info in written.values() for values in info.vdm_cgs.values())
                    finally:
                        ligand.setCoords(original)

                group_result = search_cg_group(
                    df_vdm, cg_groups[cg_name], config.vdm_cg_aa_atommap_dict_MTX,
                    residue_data, ligands, config,
                    extract, write_pdb,
                    bank_sink=getattr(config, "placement_bank_sink", None),
                    gate_mode=getattr(config, "indexed_backbone_gate", "legacy"),
                )
                cg_seen += len(cg_groups[cg_name])
                total_vdms += group_result["total_vdms"]
                processing_stats["cgs_processed"] += len(cg_groups[cg_name])
                processing_stats["cg_times"][cg_name] = group_result["phases"]["total_cg"]
                indexed_audit[cg_name] = group_result.pop("query_audit")
                indexed_metrics[cg_name] = group_result
                logger.info("  Finished %s: %d vdMs from %d exact queries; %d immutable schemas in %.3fs",
                            cg_name, group_result["total_vdms"], group_result["queries"],
                            group_result["schemas"], group_result["phases"]["total_cg"])

                del df_vdm
                if config.compiled_catalog is None:
                    gc.collect()

        if pl_enabled:
            pl_result = (pending.result()(config.placement_bank_sink) if pending is not None else
                         probe(ligand_sel, config.placement_bank_sink, config.indexed_workers))
            indexed_metrics["protein_ligand"] = pl_result
            total_vdms += pl_result["native_hits"]
            logger.info("PL source: %d exact typed observations reached, %d native placements",
                        pl_result["source_observations"], pl_result["native_hits"])

    total_vdms += finish_queries(all_residue_data)
    processing_stats["residues_processed"] = len(all_residue_data)
    processing_stats["total_vdms"] = total_vdms

    total_time = time.time() - start_time

    logger.info("=" * 80)
    logger.info("POLARS + CG-FIRST PROCESSING COMPLETE")
    logger.info("=" * 80)
    logger.info(f"Total vdMs found: {total_vdms}")
    logger.info(f"Total time: {total_time:.2f}s")
    logger.info(f"Average time per residue: {total_time/len(all_residue_data):.2f}s")

    if config.compiled_catalog is None:
        gc.collect()

    end_memory = get_memory_usage_mb()
    if start_memory and end_memory:
        memory_delta = end_memory - start_memory
        logger.info(f"Final memory usage: {end_memory:.1f} MB (Δ {memory_delta:+.1f} MB)")

    return {
        "status": "timeout" if timed_out else "completed",
        "total_vdms_found": total_vdms,
        "processing_time": total_time,
        "processing_stats": processing_stats,
        "indexed_metrics": indexed_metrics,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Exact batched CG-space vdM sampling"
    )
    parser.add_argument("--input_dir", required=True, help="Input PDB/CIF file or directory")
    parser.add_argument("--output_dir", required=True, help="Output directory")
    parser.add_argument("--vdm_database", required=False, default=None, help="Path to vdM database")
    parser.add_argument("--cg_atommap", type=str, default=None,
                       help="Path to auto-generated CG atom mapping .py file (overrides default)")
    parser.add_argument("--ligand_chain", type=str, default="C", 
                       help="Ligand chain ID (default: C)")
    parser.add_argument("--protein_chains", type=str, default=None,
                       help="Protein chain IDs, comma-separated (default: auto-detect)")
    parser.add_argument("--interface_distance", type=float, default=8.0,
                       help="Interface distance cutoff in Angstroms (default: 8.0)")
    parser.add_argument("--filter_saturated_groups", action="store_true",
                       help="Skip VDM sampling for ligand groups with satisfied H-bonds")
    parser.add_argument("--hbond_distance_min", type=float, default=4.5,
                       help="Minimum distance for VDM sampling (Å, default: 4.5)")
    parser.add_argument("--hbond_distance_max", type=float, default=7.0,
                       help="Maximum distance for VDM sampling (Å, default: 7.0)")
    parser.add_argument("--use_angle_filter", action="store_true",
                       help="Enable angle-based residue filtering")
    parser.add_argument("--angle_thresholds", type=str, default=None,
                       help="Path to angle thresholds JSON file (from analyze_vdm_angles_01.py)")
    parser.add_argument("--n_threads", type=int, default=4,
                       help="Number of threads for numpy/polars operations (default: 4)")
    parser.add_argument("--debug", action="store_true", help="Enable debug mode")
    parser.add_argument("--debug_max_residues", type=int, default=5, help="Max residues in debug mode")
    parser.add_argument("--debug_max_cgs", type=int, default=None, help="Max CGs to process")
    parser.add_argument("--single_aa_per_cg", type=str, default=None, 
                       help="Load only one AA type per CG (e.g., 'ALA' or 'GLY')")
    parser.add_argument("--use_hbond_only", action="store_true", help="Use H-bond only mode")
    parser.add_argument("--defer_clashes", action="store_true",
                        help="Write placements before ligand/template clash filtering. "
                             "The caller must check the assembled sidechain combination.")
    parser.add_argument("--placement_bank", help="Write a PlacementBank SQLite database directly")
    parser.add_argument("--placement_context", help="Astrolabe placement context JSON")
    parser.add_argument("--compiled_catalog", help="Immutable compiled COMBS catalog")
    parser.add_argument("--unified_catalog", help="Immutable compiled vdm-unified-catalog-v1 directory")
    parser.add_argument("--pl_catalog", help="Compiled protein-ligand contact catalog")
    parser.add_argument("--compiled_pl_catalog", help="Immutable spatial index bound to --pl_catalog")
    parser.add_argument("--pl_query_groups", help="Explicit CCD typed query-group JSON")
    parser.add_argument("--goal_context", help="Parent-bound atomic goals and full conformer catalog references")
    parser.add_argument("--direct_only", action="store_true",
                        help="Retrieve and optionally score Stage-0 COMBS/PL placements without conformer expansion")
    parser.add_argument("--reuse_direct_bank", help="Reuse Stage-0 direct placements from a cached compact bank")
    parser.add_argument("--pl_frame_rmsd", type=float, default=0.50,
                        help="Maximum virtual contact-frame point RMSD in Angstroms")
    parser.add_argument("--source_channels", choices=["all", "combs", "combs_exact"], default="all",
                        help="Controlled source ablation; all preserves the original candidate domain")
    parser.add_argument("--pl_typed_tolerances", type=str, default=None,
                        help="Experimental JSON position_A, axis_deg, plane_deg tolerances; absent uses legacy RMSD")
    parser.add_argument("--pl_backbone_gate", choices=["none", "phi_psi", "phi_psi_ss"], default="none",
                        help="Experimental native-source backbone conditioning; missing measurements pass and are counted")
    parser.add_argument("--indexed_backbone_gate", choices=["legacy", "query_any", "exact"], default="exact",
                        help="exact uses query phi/psi and source X10; legacy/query_any are diagnostic domains")
    args = parser.parse_args(argv)
    if not args.vdm_database and (args.compiled_catalog or (args.goal_context and not args.direct_only)):
        parser.error("--vdm_database is required with --compiled_catalog or full goal expansion")
    if not args.vdm_database and not args.unified_catalog and not args.reuse_direct_bank:
        parser.error("--vdm_database is required unless --unified_catalog or --reuse_direct_bank is supplied")
    if bool(args.placement_bank) != bool(args.placement_context):
        parser.error("--placement_bank and --placement_context must be supplied together")
    if args.placement_bank and not args.defer_clashes:
        parser.error("direct PlacementBank output requires --defer_clashes")
    if bool(args.pl_catalog) != bool(args.pl_query_groups) and not args.unified_catalog:
        parser.error("--pl_catalog and --pl_query_groups must be supplied together")
    if args.compiled_pl_catalog and not args.pl_catalog:
        parser.error("--compiled_pl_catalog requires its original --pl_catalog and --pl_query_groups")
    if (args.pl_catalog or args.unified_catalog or args.reuse_direct_bank or args.goal_context) and not args.placement_bank:
        parser.error("PL, unified catalog, goal scoring and direct-bank reuse require --placement_bank output")
    if args.goal_context and not args.direct_only and (
            not args.placement_bank or not args.compiled_catalog or
            args.indexed_backbone_gate != "exact" or args.debug or args.debug_max_cgs):
        parser.error("goal domains require a complete compiled catalog, direct bank, exact BB gate, and no debug caps")

    # Update thread limits if specified (must be done early)
    if args.n_threads != 4:
        thread_count = str(args.n_threads)
        os.environ["OMP_NUM_THREADS"] = thread_count
        os.environ["OPENBLAS_NUM_THREADS"] = thread_count
        os.environ["MKL_NUM_THREADS"] = thread_count
        os.environ["VECLIB_MAXIMUM_THREADS"] = thread_count
        os.environ["NUMEXPR_NUM_THREADS"] = thread_count
        os.environ["POLARS_MAX_THREADS"] = thread_count
        logger.info(f"Thread limit set to: {args.n_threads}")

    # Create config
    config = VdMSamplerConfig()
    config.debug_mode = args.debug
    config.debug_max_residues = args.debug_max_residues
    config.defer_clashes = args.defer_clashes
    config.indexed_workers = args.n_threads
    config.indexed_backbone_gate = args.indexed_backbone_gate
    config.compiled_catalog = (CompiledCatalog(args.compiled_catalog, args.vdm_database)
                               if args.compiled_catalog else None)
    config.unified_catalog = UnifiedCatalog(args.unified_catalog) if args.unified_catalog else None
    config.direct_only = bool(args.direct_only)
    config.reuse_direct_bank = args.reuse_direct_bank
    config.pl_catalog, config.pl_query_groups = args.pl_catalog, args.pl_query_groups
    config.compiled_pl_catalog = args.compiled_pl_catalog
    config.pl_frame_rmsd = args.pl_frame_rmsd
    config.source_channels = args.source_channels
    from .typed_geometry import validate_tolerances
    import json
    config.pl_typed_tolerances = validate_tolerances(json.loads(args.pl_typed_tolerances)) if args.pl_typed_tolerances else None
    config.pl_backbone_gate = args.pl_backbone_gate
    config.pl_backbone_cache = str(Path(args.output_dir) / "pl_backbone_cache")
    config.goal_context_path = args.goal_context
    if config.defer_clashes:
        logger.info("Deferring ligand and template clash checks to combination assembly")
    
    # Load custom CG atom mapping if provided
    if args.cg_atommap:
        logger.info(f"Loading custom CG atom mapping from: {args.cg_atommap}")
        cg_atommap_path = Path(args.cg_atommap)
        if cg_atommap_path.suffix.lower() == ".json":
            import json

            raw = json.loads(cg_atommap_path.read_text(encoding="utf-8"))
            loaded = {}
            for k, v in raw.items():
                # JSON format from bin/generate_cg_atommap: "cgIdx_aaIdx"
                parts = str(k).split("_")
                if len(parts) != 2:
                    continue
                loaded[(int(parts[0]), int(parts[1]))] = v

            if not loaded:
                raise ValueError(f"No valid mapping entries found in JSON: {args.cg_atommap}")

            config.vdm_cg_aa_atommap_dict_MTX = loaded
            logger.info(f"Loaded {len(loaded)} CG mapping entries from {args.cg_atommap}")
        else:
            # Execute the mapping file to get the dictionary (python output format)
            mapping_globals = {}
            with open(args.cg_atommap, "r", encoding="utf-8") as f:
                exec(f.read(), mapping_globals)

            # Find the mapping dict (should be named vdm_cg_aa_atommap_dict)
            for key, value in mapping_globals.items():
                if key.startswith("vdm_cg_aa_atommap") and isinstance(value, dict):
                    config.vdm_cg_aa_atommap_dict_MTX = value
                    logger.info(f"Loaded {len(value)} CG mapping entries from {args.cg_atommap}")
                    break
            else:
                raise ValueError(f"No vdm_cg_aa_atommap_dict found in {args.cg_atommap}")
    
    # Update ligand/protein expressions if specified
    if args.ligand_chain:
        config.ligand_expr = f"chain {args.ligand_chain}"
        logger.info(f"Ligand chain: {args.ligand_chain}")
    
    if args.protein_chains:
        chains = args.protein_chains.replace(',', ' ')
        config.protein_expr = f"chain {chains}"
        logger.info(f"Protein chains: {chains}")
    
    if args.interface_distance:
        config.interface_distance = args.interface_distance
        logger.info(f"Interface distance: {args.interface_distance} Å")
    
    # Single AA mode
    if args.single_aa_per_cg:
        from Bio.SeqUtils import seq3
        aa_type = seq3(normalize_aa(args.single_aa_per_cg)).upper()
        logger.info(f"Single AA mode: Only loading {aa_type} for each CG")
        config.allowed_aa_types = {}
        for cg_name in config.vdm_cg_aa_atommap_dict_MTX.values():
            config.allowed_aa_types[cg_name['cg']] = [aa_type]
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if args.use_hbond_only:
        config.use_hbond_only = True
        logger.info("Using H-bond only mode")
    else:
        config.use_hbond_only = False
        logger.info("Using all vdMs mode")
    # Apply H-bond saturation filter if requested
    if args.filter_saturated_groups:
        logger.info("\n" + "=" * 80)
        logger.info("应用氢键饱和度过滤")
        logger.info("=" * 80)
        
        # Need to load the pose for filtering
        import pyrosetta
        from .ligand_hbond_filter import filter_vdm_sampling_targets
        
        # Initialize PyRosetta (always call init to be safe)
        try:
            pyrosetta.init("-mute all")
            logger.info("PyRosetta initialized for H-bond analysis")
        except RuntimeError as e:
            # Already initialized
            logger.info("PyRosetta already initialized")
        
        # Load structure
        input_path = Path(args.input_dir)
        if input_path.is_file():
            pdb_file = str(input_path)
        else:
            pdb_files = list(input_path.glob("*.pdb"))
            if not pdb_files:
                raise ValueError(f"No PDB files found in {input_path}")
            pdb_file = str(pdb_files[0])
        
        logger.info(f"Loading structure for H-bond analysis: {pdb_file}")
        pose = pyrosetta.pose_from_pdb(pdb_file)
        
        # Apply filter
        filtered_cg_dict, eligible_residues_dict = filter_vdm_sampling_targets(
            pose=pose,
            vdm_cg_aa_atommap_dict=config.vdm_cg_aa_atommap_dict_MTX,
            ligand_chain=args.ligand_chain,
            distance_min=args.hbond_distance_min,
            distance_max=args.hbond_distance_max,
            use_angle_filter=args.use_angle_filter,
            angle_thresholds_file=args.angle_thresholds,
            verbose=True
        )
        
        # Update config with filtered CGs
        original_count = len(config.vdm_cg_aa_atommap_dict_MTX)
        config.vdm_cg_aa_atommap_dict_MTX = filtered_cg_dict
        logger.info(f"过滤: {original_count} → {len(filtered_cg_dict)} CGs")
        
        # Store eligible residues for later use (optional)
        config.eligible_residues_per_cg = eligible_residues_dict
    
    logger.info("=" * 80)
    logger.info("CG-first vdM sampling")
    logger.info("=" * 80)
    logger.info(f"Input: {args.input_dir}")
    logger.info(f"Output: {args.output_dir}")
    logger.info(f"vdM Database: {args.vdm_database}")
    logger.info("Exact indexed CG queries on CPU")
    logger.info("No approximate neighbors or per-query candidate truncation")
    if args.single_aa_per_cg:
        logger.info(f"Single AA Mode: {args.single_aa_per_cg.upper()} only")
    if args.filter_saturated_groups:
        logger.info(f"H-bond Filter: ON (distance {args.hbond_distance_min}-{args.hbond_distance_max} Å)")
        if args.use_angle_filter:
            if args.angle_thresholds:
                logger.info(f"Angle Filter: ON (config: {args.angle_thresholds})")
            else:
                logger.warning("Angle Filter: ON but no thresholds file specified!")
    logger.info("=" * 80)
    
    # Process structure
    with ExitStack() as stack:
        if args.placement_bank:
            config.placement_bank_sink = stack.enter_context(PlacementBankSink(
                args.placement_bank, args.placement_context, output_dir,
                input_provenance(args.input_dir, args.vdm_database, config.vdm_cg_aa_atommap_dict_MTX,
                                 config.compiled_catalog, config.unified_catalog,
                                 config, args.debug_max_cgs),
                compact=bool(args.goal_context or args.direct_only or args.reuse_direct_bank or args.unified_catalog),
            ))
        result = process_structure_cg_first_polars(
            args.input_dir, str(output_dir), args.vdm_database, config,
            max_cgs=args.debug_max_cgs,
        )
        if args.placement_bank:
            metrics = result.get("indexed_metrics", {})
            config.placement_bank_sink.scan_statistics = {
                "query_count": sum(item.get("queries", 0) for item in metrics.values()),
                "native_hits": result.get("total_vdms_found", 0),
                "schema_count": sum(item.get("schemas", 0) for item in metrics.values()),
                "cg_metrics": metrics,
            }
    
    logger.info("\n" + "=" * 80)
    logger.info("FINAL RESULTS")
    logger.info("=" * 80)
    logger.info(f"Status: {result['status']}")
    logger.info(f"Total vdMs found: {result.get('total_vdms_found', 0)}")
    logger.info(f"Processing time: {result['processing_time']:.2f}s")
    
    if 'cache_stats' in result:
        cache = result['cache_stats']
        logger.info(f"Cache hit rate: {cache['hit_rate']:.1f}%")
        if cache['hit_rate'] >= 90:
            logger.info("Cache efficiency: Excellent!")
        else:
            logger.info("Cache efficiency: Needs improvement")
    
    return 0


if __name__ == "__main__":
    if sys.argv[1:] == ["--resident"]:
        from .resident import serve
        serve(main)
    else:
        sys.exit(main())
