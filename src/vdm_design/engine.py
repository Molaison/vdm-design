"""Sample receptor sidechains against ligand groups with vdM Designer."""

from __future__ import annotations

import hashlib
import json
import logging
import weakref
import math
import os
import random
import re
import subprocess
import time
import uuid
from collections import Counter, OrderedDict
from contextlib import ExitStack, closing
from dataclasses import dataclass, field
from io import StringIO
from itertools import combinations
from pathlib import Path

import numpy as np
from Bio.PDB import MMCIFParser, PDBParser
from Bio.PDB.ic_data import residue_atom_bond_state
from Bio.SeqUtils import seq1
from scipy.spatial import cKDTree

from .state import ScientificState, file_reference, validate_reference
from .assets import installed_index, eligible_installation, source_digest, load_index
from .live import DesignerSession, prepare_live_goals
from .bank import PlacementBank, WeightedSites
from .constraints import CompatibleSites
from .eligibility import EligibleSites
from .interaction_client import NativeObserver, configuration as interaction_configuration
from .admission import InteractionAdmission
from .interaction_contract import ENERGY_POLICY_SHA256
from .preview import write_ligand_preview
from .geometry import CANONICAL_AA, CLASH_SCALE, MAINCHAIN, RADII, _model_sequences
from .request import DesignRequest, Proposal, ProposalInfeasible

CANDIDATES_EXHAUSTED = "vdm_candidates_exhausted"
logger = logging.getLogger(__name__)
SAMPLER = "vdm_core.sample_vdm_with_anchor_ligand_polars_cg_first"
MOTIF = re.compile(r"Lig-0_key_(\d+)-(\d+)_rmsd_([^_]+)_([^_]+)__(.+)\.pdb")
TARGET = re.compile(r"res_(-?\d+)_([A-Z]{3})")

HYDROGEN_ELEMENTS = {"H", "D"}


def _has_current_energy_certificate(validation):
    requirements = validation.get("requirements") or {}
    energy = validation.get("native_pair_energy")
    return (isinstance(energy, dict)
            and validation.get("energy_policy_sha256") == ENERGY_POLICY_SHA256
            and requirements.get("energy_policy_sha256") == ENERGY_POLICY_SHA256
            and energy.get("energy_policy_sha256") == ENERGY_POLICY_SHA256
            and energy.get("candidate_and_parent_complete") is True
            and energy.get("new_unfavorable_repulsive_pairs") == []
            and bool(validation.get("candidate_structure_sha256"))
            and bool(validation.get("parent_structure_sha256"))
            and energy.get("candidate_structure_sha256") == validation["candidate_structure_sha256"]
            and energy.get("parent_structure_sha256") == validation["parent_structure_sha256"])


def _sidechain_elements(aa):
    if aa == "G":
        return {}
    return {"CB": "C", **{name: state[0] for name, state in
                         residue_atom_bond_state.get(aa, {}).items()}}


def _read_parent_model(path):
    # Biopython guesses an element from the name when a source field is
    # missing. That is not safe for arbitrary ligand/parent atom names.
    if path.suffix.lower() in {".cif", ".mmcif"}:
        parser = MMCIFParser(QUIET=True)
        structure = parser.get_structure("parent", str(path))
        columns = parser._mmcif_dict
        if columns["_atom_site.auth_asym_id"] != columns["_atom_site.label_asym_id"]:
            raise ValueError("Ligand vdM sampling requires matching mmCIF label and author chain IDs.")
        elements = columns.get("_atom_site.type_symbol", [])
        if len(elements) != len(columns["_atom_site.id"]):
            raise ValueError(f"vdm_ligand missing parent atom element fields: {path}")
    else:
        text = path.read_text()
        elements = [line[76:78] for line in text.splitlines()
                    if line.startswith(("ATOM  ", "HETATM"))]
        structure = PDBParser(QUIET=True, PERMISSIVE=False).get_structure("parent", StringIO(text))
    unsupported = {element.strip().upper() for element in elements} - RADII.keys() - HYDROGEN_ELEMENTS
    if not elements or unsupported:
        raise ValueError(f"vdm_ligand missing or unsupported parent atom elements {sorted(unsupported)!r}: {path}")
    if len(structure) != 1:
        raise ValueError("vdm_ligand requires exactly one structure model.")
    model = structure[0]
    if path.suffix.lower() in {".cif", ".mmcif"}:
        model.xtra["vdm_columns"] = columns
    return model


def _bonded_backbone_atoms(aa, atom):
    """Local 1–2 and 1–3 heavy-atom pairs at the sidechain attachment."""
    if atom == "CB":
        return {"N", "CA", "C"}
    if aa == "P" and atom in {"CD", "CG"}:
        return {"N", "CA"}
    if atom in {"CG", "CG1", "CG2", "OG", "OG1", "SG"}:
        return {"CA"}
    return set()


@dataclass
class _LigandPool:
    identity: tuple
    source: Path
    model: object
    placements: PlacementBank | None
    environment: list
    tree: cKDTree
    peptide_predecessors: set
    seen: set = field(default_factory=set)
    bank_reference: dict = field(default_factory=dict)
    expanded_banks: dict = field(default_factory=dict)
    past_edits: set = field(default_factory=set)
    live_goals: dict = field(default_factory=dict)
    goal_cache: dict = field(default_factory=dict)
    build_seconds: float = 0.

    @classmethod
    def build(cls, identity, features, model=None):
        path = features["structure"]
        if model is None:
            model = _read_parent_model(path)
        receptor = features["receptor_chain"]
        residue_positions = features["residue_positions"]
        atom_rows = []
        backbone = {}
        for chain in model:
            for residue in chain.get_unpacked_list():
                aa = seq1(residue.resname)
                pos = (residue_positions.get(residue.id[1])
                       if chain.id == receptor and aa in CANONICAL_AA
                       else None)
                if pos is not None:
                    required = {"N": "N", "CA": "C", "C": "C", "O": "O", **_sidechain_elements(aa)}
                    if required.keys() - residue.child_dict.keys() or any(
                        atom.name in required and atom.element != required[atom.name]
                        for atom in residue.get_unpacked_list()
                    ):
                        raise ValueError(f"vdm_ligand incomplete or mistyped parent residue {chain.id}:{residue.id[1]}")
                for atom in residue.get_unpacked_list():
                    if atom.element in HYDROGEN_ELEMENTS:
                        continue
                    coord = np.asarray(atom.coord, dtype=float)
                    if atom.element not in RADII or coord.shape != (3,) or not np.isfinite(coord).all():
                        raise ValueError(f"vdm_ligand invalid parent heavy atom {chain.id}:{residue.id[1]}:{atom.name}")
                    atom_rows.append((pos, atom.name, chain.id, coord, RADII[atom.element]))
                    if pos is not None and atom.name in {"N", "C"}:
                        backbone.setdefault((pos, atom.name), []).append(coord)
        if features["covalent_receptor_atoms"] - {
            (pos, name) for pos, name, _, _, _ in atom_rows
        }:
            raise ValueError(f"vdm_ligand missing declared receptor covalent endpoint: {path}")
        # Only exempt a preceding carbonyl from Pro CD (CD–N–Cprev) when
        # the parent actually has a peptide bond across that sequence step.
        predecessors = {
            pos for pos in residue_positions.values()
            if (pos, "N") in backbone and (pos - 1, "C") in backbone
            and all(0 < np.linalg.norm(n - c) <= 1.8
                   for n in backbone.get((pos, "N"), ())
                   for c in backbone.get((pos - 1, "C"), ()))
        }
        return cls(identity, path, model, None, atom_rows,
                   cKDTree([row[3] for row in atom_rows]), predecessors)

    def _environment_contacts(self, row, radius_scale):
        """Share covalent exclusions between hard clashes and soft ordering."""
        placement, names, coords, radii = row
        pos, aa = placement["position"], placement["to"]
        neighbors_by_atom = self.tree.query_ball_point(coords, radius_scale * (radii + max(RADII.values())))
        for name, coord, radius, neighbors in zip(names, coords, radii, neighbors_by_atom):
            bonded = _bonded_backbone_atoms(aa, name)
            for index in neighbors:
                other_pos, atom, chain, other_coord, other_radius = self.environment[index]
                distance = np.linalg.norm(coord - other_coord)
                radius_sum = radius + other_radius
                if distance >= radius_scale * radius_sum:
                    continue
                if other_pos == pos and atom in bonded:
                    continue
                if (aa == "P" and name == "CD" and other_pos == pos - 1 and atom == "C"
                        and pos in self.peptide_predecessors):
                    continue
                yield other_pos, atom, chain, distance, radius_sum

    def compression_risk(self, selected, *, vacated_positions=()):
        """Soft heavy-atom overlap, accounting for joint sidechain replacement.

        Element radii are only an ordering proxy. Native typed energies control
        admission; this metric does not remove any placement from the domain.
        """
        targets = {row[0]["position"] for row in selected} | set(vacated_positions)
        overlap = 0.
        for row in selected:
            for pos, atom, _, distance, radius_sum in self._environment_contacts(row, 1.):
                if pos in targets and atom not in MAINCHAIN:
                    continue
                overlap = max(overlap, radius_sum - distance)
        for (_, _, xyz, radii), (_, _, other, other_radii) in combinations(selected, 2):
            delta = radii[:, None] + other_radii - np.linalg.norm(xyz[:, None] - other, axis=-1)
            if delta.size:
                overlap = max(overlap, float(delta.max()))
        return float(overlap)

    def clash(self, selected, ligand_chain, *, vacated_positions=()):
        targets = {placement["position"] for placement, _, _, _ in selected} | set(vacated_positions)
        displaced = set()
        for row in selected:
            pos = row[0]["position"]
            for other_pos, atom, chain, _, _ in self._environment_contacts(row, CLASH_SCALE):
                if other_pos in targets and atom not in MAINCHAIN:
                    if other_pos != pos:
                        displaced.add((pos, other_pos))
                    continue
                return ("ligand_clash" if chain == ligand_chain else
                        "backbone_clash" if other_pos is not None and atom in MAINCHAIN else
                        "retained_atom_clash"), []
        for (_, _, coords, radii), (_, _, other, other_radii) in combinations(selected, 2):
            thresholds = CLASH_SCALE * (radii[:, None] + other_radii)
            if np.any(np.linalg.norm(coords[:, None] - other, axis=-1) < thresholds):
                return "new_sidechain_clash", []
        return None, sorted(displaced)

    def immutable_clash_contract(self, allowed_positions):
        """Share the native fixed-context predicate with the external producer."""
        allowed = set(allowed_positions)
        return {
            "schema": "astrolabe.vdm_immutable_clash.v1",
            "clash_radius_scale": CLASH_SCALE,
            "mainchain": sorted(MAINCHAIN),
            "radii": RADII,
            "own_bonded_backbone_exemptions": {
                aa: {atom: sorted(_bonded_backbone_atoms(aa, atom))
                     for atom in _sidechain_elements(aa)} for aa in sorted(CANONICAL_AA)
            },
            "proline_peptide_predecessors": sorted(self.peptide_predecessors),
            "environment": [
                {"pos": pos, "atom": atom, "chain": chain, "xyz": xyz.tolist(), "radius": radius}
                for pos, atom, chain, xyz, radius in self.environment
                if pos not in allowed or atom in MAINCHAIN
            ],
        }


class DesignEngine:
    """Own the resident Designer, current parent bank and dispatched sequences."""

    infeasible = ProposalInfeasible
    state_type = ScientificState

    def __init__(self, *, python_bin, repo_path, database_path, cg_atommap,
                 output_dir, asset_root=None, require_index=False, multi_site=True,
                 binder_chain=None, ligand_chain=None, scan_workers=None,
                 compiled_catalog=None, pl_catalog=None, pl_query_groups=None,
                 indexed_backbone_gate="exact", goal_context=None, compiled_pl_catalog=None,
                 rotamer_policy="random", source_channels="all", pl_backbone_gate="none",
                 typed_tolerances=None, interaction_validation=None):
        if type(multi_site) is not bool:
            raise ValueError("vdm_ligand.multi_site must be a boolean.")
        if rotamer_policy not in {"random", "representatives_first"}:
            raise ValueError("rotamer_policy must be random or representatives_first")
        if source_channels not in {"all", "combs", "combs_exact"}:
            raise ValueError("source_channels must be all, combs or combs_exact")
        if pl_backbone_gate not in {"none", "phi_psi", "phi_psi_ss"}:
            raise ValueError("pl_backbone_gate must be none, phi_psi or phi_psi_ss")
        if typed_tolerances is not None:
            limits = {"position_A": float("inf"), "axis_deg": 180., "plane_deg": 90.}
            if (not isinstance(typed_tolerances, dict) or "position_A" not in typed_tolerances
                    or set(typed_tolerances) - limits.keys()):
                raise ValueError("typed_tolerances requires position_A and optional axis_deg/plane_deg")
            typed_tolerances = {name: typed_tolerances.get(name) for name in limits}
            for name, limit in limits.items():
                value = typed_tolerances[name]
                if value is None and name != "position_A":
                    continue
                if (type(value) not in (int, float) or not math.isfinite(value)
                        or not 0 <= value <= limit):
                    raise ValueError(f"Invalid typed_tolerances.{name}")
                typed_tolerances[name] = float(value)
        self.rotamer_policy = rotamer_policy
        self.source_channels = source_channels
        self.pl_backbone_gate = pl_backbone_gate
        self.typed_tolerances = typed_tolerances
        self.python_bin = Path(python_bin).expanduser().absolute()
        if not self.python_bin.is_file():
            raise ValueError("vdm_ligand python_bin must identify the Designer interpreter")
        self.repo_path = Path(repo_path).expanduser().resolve(strict=True)
        self.database_path = Path(database_path).expanduser().resolve(strict=True)
        self.cg_atommap = Path(cg_atommap).expanduser().resolve(strict=True)
        self.index = None
        self._session = None
        self._native_observer = None
        self._validation_native_identity = None
        self._validation_native_protocol = None
        self.validation_stats = Counter()
        self._parsed = None
        self.library_references = {}
        self.backend_source_sha256 = None
        if asset_root is not None and eligible_installation(multi_site, compiled_catalog, pl_catalog, compiled_pl_catalog,
                                 pl_query_groups, goal_context):
            self.index, ref = installed_index(self.database_path, self.cg_atommap, self.repo_path, asset_root, required=require_index)
            if self.index:
                self.backend_source_sha256 = source_digest(self.index["backend"])
                self.library_references["installation"] = ref
                self.library_references["protein_roles"] = file_reference(self.index["protein_roles"])
                self.library_references["conformers"] = file_reference(
                    Path(self.index["conformers"]) / "conformers.json")
                compiled_catalog = self.index["compiled_catalog"]
                pl_catalog, pl_query_groups = self.index["pl_catalog"], self.index["pl_query_groups"]
                compiled_pl_catalog = self.index["compiled_pl_catalog"]
                logger.info("vdm_ligand installed index %s backend=%s", ref, self.index["backend"])
        if interaction_validation is None and self.index:
            interaction_validation = self.index.get("interaction_validation")
        if interaction_validation is None and os.environ.get("VDM_DESIGN_INTERACTION_VALIDATION"):
            interaction_validation = json.loads(Path(os.environ["VDM_DESIGN_INTERACTION_VALIDATION"]).read_text())
        self.interaction_validation = interaction_configuration(interaction_validation)
        self.compiled_catalog = None if compiled_catalog is None else Path(compiled_catalog).expanduser().resolve(strict=True)
        self.pl_catalog = None if pl_catalog is None else Path(pl_catalog).expanduser().resolve(strict=True)
        self.compiled_pl_catalog = (None if compiled_pl_catalog is None else
                                    Path(compiled_pl_catalog).expanduser().resolve(strict=True))
        if self.compiled_pl_catalog is not None and self.pl_catalog is None:
            raise ValueError("vdm_ligand compiled_pl_catalog requires its source pl_catalog")
        self.pl_query_groups = None if pl_query_groups is None else Path(pl_query_groups).expanduser().resolve(strict=True)
        self.goal_context = None if goal_context is None else Path(goal_context).expanduser().resolve(strict=True)
        if (self.pl_catalog is None) != (self.pl_query_groups is None):
            raise ValueError("vdm_ligand requires pl_catalog and pl_query_groups together.")
        if self.pl_catalog is not None and not multi_site:
            raise ValueError("vdm_ligand PL observations require multi_site and the native placement bank.")
        if self.goal_context is not None and (not multi_site or self.compiled_catalog is None):
            raise ValueError("vdm_ligand goal_context requires multi_site and a complete compiled_catalog.")
        if indexed_backbone_gate not in {"exact", "legacy"}:
            raise ValueError("vdm_ligand.indexed_backbone_gate must be exact or legacy.")
        self.indexed_backbone_gate = indexed_backbone_gate
        if self.compiled_catalog is not None:
            self.library_references["compiled_catalog"] = file_reference(self.compiled_catalog / "catalog.json")
        if self.pl_catalog is not None:
            self.library_references["pl_catalog"] = file_reference(self.pl_catalog / "build.json")
            self.library_references["pl_query_groups"] = file_reference(self.pl_query_groups)
        if self.compiled_pl_catalog is not None:
            self.library_references["compiled_pl_catalog"] = file_reference(self.compiled_pl_catalog / "catalog.json")
        if self.goal_context is not None:
            self.library_references["goal_context"] = file_reference(self.goal_context)
            goals = json.loads(self.goal_context.read_text())
            if goals.get("schema") != "astrolabe.vdm_goal_context.v1" or not goals.get("native_audit"):
                raise ValueError("vdm_ligand requires goals bound to their native atom audit")
            for role in ("native_audit", "amino_acid_roles", "ligand_query_groups"):
                validate_reference(goals[role])
                self.library_references["goal_" + role] = goals[role]
            self.library_references["goal_points"] = goals["cavity_grid"]["points"]
            validate_reference(self.library_references["goal_points"])
            self.library_references["goal_comparison_points"] = goals["cavity_grid"]["comparison_points"]
            validate_reference(self.library_references["goal_comparison_points"])
            if (self.pl_query_groups is not None and goals["ligand_query_groups"]["sha256"] !=
                    self.library_references["pl_query_groups"]["sha256"]):
                raise ValueError("vdm_ligand chemical group input differs from the native goal context")
            self.goal_source_sha256 = goals["source"]["sha256"]
        self.output_dir = Path(output_dir).resolve()
        self.multi_site = multi_site
        self.binder_chain = binder_chain
        self.ligand_chain = ligand_chain
        if scan_workers is not None and (type(scan_workers) is not int or not 1 <= scan_workers <= 32):
            raise ValueError("vdm_ligand.scan_workers must be an integer in [1, 32].")
        self.scan_workers = scan_workers
        self.parent_placements = OrderedDict()
        self.combination_pool = None
        self._retained = None
        self._restored_binding = None
        self._standalone_run = None
        self.map_text = self.cg_atommap.read_text()
        self.groups = json.loads(self.map_text)
        if not isinstance(self.groups, dict) or not self.groups:
            raise ValueError("vdm_ligand requires a nonempty Designer chemical-group JSON map.")
        for key, entry in self.groups.items():
            if (not re.fullmatch(r"\d+_\d+", key) or not isinstance(entry, dict)
                    or not isinstance(entry.get("cg"), str) or not entry["cg"]
                    or not isinstance(entry.get("lgd_sel"), list) or not entry["lgd_sel"]
                    or not all(isinstance(atom, str) and atom for atom in entry["lgd_sel"])):
                raise ValueError(f"Invalid Designer chemical-group map entry {key!r}.")
            if not (self.database_path / entry["cg"]).is_dir():
                raise ValueError(f"vdm_ligand database is missing chemical group {entry['cg']!r}.")

    def shutdown(self):
        if self._native_observer is not None:
            self._native_observer.close()
            self._native_observer = None
        if self._session is not None:
            self._drain()
            self._session = None

    def _require_interaction_validation(self):
        if self.interaction_validation is None:
            raise ValueError(
                "Verified vdM proposals require interaction_validation (resident native observer). "
                "Configure it in the installation, constructor or VDM_DESIGN_INTERACTION_VALIDATION; "
                "a proximity-only proposal will not be dispatched.")

    def _interaction_observer(self):
        self._require_interaction_validation()
        if (self._native_observer is not None
                and self._native_observer.settings != interaction_configuration(self.interaction_validation)):
            raise ValueError("The interaction observer configuration changed within an active trajectory")
        if self._native_observer is None:
            self._native_observer = NativeObserver(self.interaction_validation,
                                                   self.output_dir / "interaction-validation")
        return self._native_observer

    def _start_designer(self):
        if self._session is None:
            backend = self.index["backend"]
            env = dict(os.environ, PYTHONPATH=backend, PYTHONDONTWRITEBYTECODE="1")
            self.output_dir.mkdir(parents=True, exist_ok=True)
            self._session = DesignerSession([str(self.python_bin), "-m", SAMPLER],
                                            backend, env, self.output_dir)
            self._drain = weakref.finalize(self, self._session.close)

    def _sample(self, features):
        for reference in self.library_references.values():
            validate_reference(reference)
        output = self.output_dir / uuid.uuid4().hex
        output.mkdir(parents=True)
        log = output / "designer.log"
        bank_path = output / "placements.sqlite"
        live = features.get("live_goals")
        goals = live["context"] if live else self.library_references.get("goal_context")
        groups = live["groups"]["path"] if live else self.pl_query_groups
        bank_args = ["--indexed_backbone_gate", self.indexed_backbone_gate]
        if self.source_channels != "all":
            bank_args += ["--source_channels", self.source_channels]
        if self.pl_backbone_gate != "none":
            bank_args += ["--pl_backbone_gate", self.pl_backbone_gate]
        if self.typed_tolerances is not None:
            bank_args += ["--pl_typed_tolerances", json.dumps(self.typed_tolerances, allow_nan=False)]
        if self.compiled_catalog is not None:
            bank_args += ["--compiled_catalog", str(self.compiled_catalog)]
        if self.pl_catalog is not None:
            bank_args += ["--pl_catalog", str(self.pl_catalog), "--pl_query_groups", str(groups)]
        if self.compiled_pl_catalog is not None:
            bank_args += ["--compiled_pl_catalog", str(self.compiled_pl_catalog)]
        if goals:
            bank_args += ["--goal_context", goals["path"]]
        if self.multi_site:
            context = output / "placement-context.json"
            context.write_text(json.dumps({
                "schema": "astrolabe.vdm_ligand_placement_context.v1",
                "receptor_chain": features["receptor_chain"],
                "ligand_chain": features["ligand_chain"],
                "sequence": features["sequence"],
                "residue_positions": features["residue_positions"],
                "allowed_residue_numbers": sorted(features["positions"]),
                "excluded_aas": sorted(features["excluded_aas"]),
                **({"goal_page": features.get("goal_page", 8)} if goals else {}),
                **({"clash_contract": features["clash_contract"]} if "clash_contract" in features else {}),
            }, allow_nan=False))
            bank_args += ["--defer_clashes", "--placement_bank", str(bank_path),
                          "--placement_context", str(context)]
        argv = ["--input_dir", str(features["structure"]), "--output_dir", str(output),
                "--vdm_database", str(self.database_path), "--cg_atommap", str(self.cg_atommap),
                "--protein_chains", features["receptor_chain"], "--ligand_chain", features["ligand_chain"],
                *(["--n_threads", str(self.scan_workers)] if self.scan_workers is not None else []), *bank_args]
        if self.index:
            self._start_designer()
            code = self._session.request(argv, log)
        else:
            env = dict(os.environ, PYTHONPATH=str(self.repo_path), PYTHONDONTWRITEBYTECODE="1")
            with log.open("w") as stream:
                code = subprocess.run([str(self.python_bin), "-m", SAMPLER, *argv],
                                      env=env, cwd=self.repo_path, stdout=stream,
                                      stderr=subprocess.STDOUT, check=False).returncode
        statuses = []
        logged_error = False
        with log.open(errors="replace") as stream:
            for line in stream:
                statuses.extend(re.findall(r" - INFO - Status: (\w+)", line))
                logged_error |= bool(re.search(r" - (?:ERROR|CRITICAL) - ", line))
        if code or statuses not in (["completed"], ["no_interface_residues"]) or logged_error:
            raise RuntimeError(f"vdm_ligand Designer failed (exit {code}). See {log}.")
        if self.multi_site:
            bank = PlacementBank(bank_path)
            with closing(bank.connect()) as db:
                metadata = {key: json.loads(value) for key, value in db.execute("SELECT key,value FROM metadata")}
            compact = metadata.get("schema") == "astrolabe.vdm_ligand_placement_bank.v2"
            if goals:
                reference = metadata.get("goal_reference") or {}
                if (not compact or reference.get("context", {}).get("context_sha256") !=
                        goals["sha256"]):
                    raise ValueError("vdm_ligand placement bank did not bind the requested native goals")
                if reference.get("traversal", {}).get("width") != features.get("goal_page", 8):
                    raise ValueError("vdm_ligand Designer did not acknowledge the requested traversal")
            legacy = (metadata.get("schema") == "astrolabe.vdm_ligand_placement_bank.v1"
                      and metadata.get("coordinate_semantics") == "PDB-3dp-parsed-float32"
                      and metadata.get("score_semantics") == "legacy-round-2dp")
            if not (legacy or compact):
                raise ValueError(f"vdm_ligand incompatible Designer placement bank: {bank_path}")
            return bank
        placements = self._placement_rows(features, output, log)
        return sorted(placements, key=lambda p: (p["ligand_rmsd"], -p["template_c_score"],
                                                 p["position"], p["placement_path"]))

    def _placement_rows(self, features, output, log):
        parser = PDBParser(QUIET=True, PERMISSIVE=False)
        for path in output.glob(f"chain_{features['receptor_chain']}/res_*/Lig-*_key_*.pdb"):
            motif, target = MOTIF.fullmatch(path.name), TARGET.fullmatch(path.parent.name)
            if motif is None or target is None:
                raise ValueError(f"Unrecognized vdM Designer placement path {path}.")
            number, original = int(target[1]), seq1(target[2])
            pos = features["positions"].get(number)
            if pos is None:
                continue
            if features["sequence"][pos] != original:
                raise ValueError(f"vdM Designer placement target does not match the receptor at {path}.")
            key = f"{motif[1]}_{motif[2]}"
            ligand_rmsd, c_score = map(float, (motif[3], motif[4]))
            if not (math.isfinite(ligand_rmsd) and math.isfinite(c_score)):
                raise ValueError(f"Non-finite vdM Designer placement score at {path}.")
            model = parser.get_structure("motif", path)[0]
            residue = model["X"][10]
            aa = seq1(residue.resname)
            if aa not in CANONICAL_AA or aa == original or aa in features["excluded_aas"]:
                continue
            group = self.groups[key]
            placement = {
                "position": pos, "residue_number": number, "from": original, "to": aa,
                "cg": group["cg"], "ligand_atoms": group["lgd_sel"], "cg_map_key": key,
                "ligand_rmsd": ligand_rmsd, "template_c_score": c_score,
                "template": motif[5], "placement_path": str(path), "designer_log": str(log),
            }
            yield placement

    def sample(self, features, budget, *, warm_only=False):
        self._require_interaction_validation()
        if not self.multi_site:
            raise ValueError("Verified single substitutions use multi_site=True with edit_budget=1")
        return self._compute_combination_at_budget(features, budget, warm_only=warm_only)

    @staticmethod
    def _draw_edit_count(rng, limit):
        return rng.randint(1, limit)

    def _compute_combination_at_budget(self, features, budget, *, warm_only=False):
        if self.cg_atommap.read_text() != self.map_text:
            raise ValueError("vdm_ligand chemical-group map changed during the run.")
        identity = (features["parent_id"], features["oligomer"], features["sequence"],
                    features["receptor_chain"], features["ligand_chain"],
                    json.dumps([sorted(features["positions"].items()), sorted(features["excluded_aas"]),
                                features.get("ligand_ccd"), features.get("covalent_bonds", ())]),
                    str(features["structure"]), file_reference(features["structure"])["sha256"])
        binding = features.get("draw_binding")

        def factory(resources):
            pool, reused = self._geometry(features, identity)
            sequence = features["sequence"]
            seen = set(pool.seen)
            seen.update(features.get("batch_reservations") or ())
            views = {}

            def view(bank):
                if bank.path not in views:
                    weighted = WeightedSites(bank, features["positions"].keys(), features["excluded_aas"],
                                             rotamer_policy=self.rotamer_policy)
                    resources.callback(weighted.close)
                    sampler = EligibleSites(weighted, pool, features["ligand_chain"], edit_budget=budget)
                    kernel = CompatibleSites(sampler, pool, features["ligand_chain"], sequence)
                    kernel.admission = InteractionAdmission(self, features, pool, kernel.goal_order)
                    resources.callback(kernel.close)
                    views[bank.path] = sampler, kernel
                return views[bank.path]

            def draw(seed):
                nonlocal reused
                started = time.perf_counter()
                bank = pool.placements
                rng = random if seed is None else random.Random(seed)
                expansions = 0
                edit_count = None
                while True:
                    sampler, compatible = view(bank)
                    cap = min(budget, len(sampler.sites))
                    page = ((bank.metadata.get("goal_reference") or {}).get("traversal")
                            if bank.compact else None)
                    complete = not page or page["complete"]
                    if edit_count is None:
                        # A partial page can omit whole sites. Freeze the draw
                        # against the parent mask before looking for a witness.
                        limit = cap if complete else min(budget, len(features["positions"]))
                        if limit > 0:
                            edit_count = self._draw_edit_count(rng, limit)
                    selected = compatible.draw_unique(rng, cap, seen, witnesses_only=not complete,
                                                      edit_count=edit_count) if cap else None
                    if selected is not None:
                        break
                    if complete:
                        if not cap:
                            raise self.infeasible("vdm_ligand_no_eligible_placements",
                                                     "No eligible placement for this parent and mask.")
                        reason = (CANDIDATES_EXHAUSTED if cap == edit_count == 1
                                  else "vdm_ligand_edit_count_exhausted")
                        raise self.infeasible(reason, f"No unseen compatible sequence with {edit_count} edits.")
                    # No finite page may issue an exhaustion result. Increasing
                    # width preserves all earlier source assignments and reaches
                    # the exact full-domain kernel in finitely many expansions.
                    width = page["width"] * 8
                    if width not in pool.expanded_banks:
                        contract = pool.immutable_clash_contract(features["positions"].values())
                        pool.expanded_banks[width] = self._sample(
                            {**features, "clash_contract": contract, "goal_page": width,
                             "live_goals": pool.live_goals})
                    bank = pool.expanded_banks[width]
                    expansions += 1
                edited = list(sequence)
                for placement, *_ in selected:
                    edited[placement["position"]] = placement["to"]
                designed = "".join(edited)
                reason, displaced = pool.clash(selected, features["ligand_chain"])
                if (reason is not None or designed in seen or len(selected) != edit_count
                        or sum(a != b for a, b in zip(designed, sequence)) != edit_count):
                    raise RuntimeError("Constraint search violated the native proposal contract.")
                validation = compatible.validation_evidence
                if not validation or validation.get("accepted") is not True:
                    raise RuntimeError("Constraint search returned an interaction-unverified proposal")
                seen.add(designed)
                telemetry = {
                    "geometry": "reused" if reused else "built",
                    "geometry_seconds": pool.build_seconds if not reused else 0.,
                    **({"index": self.library_references["installation"],
                        "backend_source_sha256": self.backend_source_sha256,
                        "goal_context": pool.live_goals["context"], "prior_edit_count": len(pool.past_edits)}
                       if pool.live_goals else {}),
                    "draw_seconds": time.perf_counter() - started,
                    "parent_id": features["parent_id"], "source_structure": str(pool.source),
                    "placement_bank": str(bank.path), "draw_seed": seed,
                    "goal_traversal": page, "goal_expansions": expansions,
                    "sampling_draws": 1, "requested_edit_count": edit_count,
                    "constraint_search": dict(compatible.stats),
                    "repair_witness": compatible.goal_evidence,
                    "rotamer_policy": self.rotamer_policy,
                    "placements_in_pool": sampler.count, "clash_radius_scale": CLASH_SCALE,
                    "eligible_placements": sampler.eligible_count,
                    "placement_eligibility": sampler.eligibility_stats,
                    "interaction_validation": validation,
                    "interaction_observer_counts": dict(self.validation_stats),
                    "displaced_old_sidechain_contacts": [[a+1, b+1] for a,b in displaced],
                }
                reused = True
                return pool, designed, selected, telemetry
            return draw

        if binding is None:
            with ExitStack() as resources:
                result = factory(resources)(features["proposal_seed"])
        else:
            key = (identity, budget, tuple(features["positions"].items()), features["excluded_aas"])
            if warm_only:
                binding.window.warm(binding, key=key, factory=factory, directory=self.output_dir)
                return
            result = binding.window.claim(binding, key=key, factory=factory, directory=self.output_dir)
        # A native draw window may own its speculative worker. Publish its
        # validated protocol into the caller before checkpointing or delivery.
        self._bind_native_validation(result[-1]["interaction_validation"])
        return (features, *result)

    def _bind_native_validation(self, validation):
        required = (("_validation_native_identity", "native_identity_sha256"),
                    ("_validation_native_protocol", "native_protocol_sha256"))
        if (validation.get("accepted") is not True
                or validation.get("schema") != "vdm.validated_proposal.v1"
                or not _has_current_energy_certificate(validation)):
            raise RuntimeError("Native draw did not return a validated proposal certificate")
        for attribute, field in required:
            actual = validation.get(field)
            if not actual or getattr(self, attribute, None) not in (None, actual):
                raise RuntimeError("Native draw protocol differs from the trajectory state")
        for attribute, field in required:
            setattr(self, attribute, validation[field])

    def _geometry(self, features, identity):
        if self.goal_context is not None and identity[-1] != self.goal_source_sha256:
            raise ValueError("vdm_ligand fixed-parent goal context does not match the current structure")
        live_id = (features["run_id"], *identity)
        pool = self.combination_pool
        if pool is not None and pool.identity == live_id:
            return pool, True
        started = time.perf_counter()
        saved = self._retained
        restored = saved is not None and tuple(saved["identity"]) == identity
        # Keep a speculative draw bound to its own frame, even while a new
        # parent's input is being prepared on the controller.
        checked, model = features.get("validated_parent", (identity[-1], None))
        if checked != identity[-1]:
            raise ValueError("Parent changed between vdM preparation and sampling")
        pool = _LigandPool.build(live_id, features, model)
        if restored:
            pool.placements = PlacementBank(saved["bank"]["path"])
            pool.bank_reference = saved["bank"]
            pool.live_goals = saved.get("live_goals", {})
            pool.seen.update(saved["seen"])
        else:
            source_features = features
            if self.index:
                directory = self.output_dir / uuid.uuid4().hex
                directory.mkdir(parents=True)
                pool.live_goals = prepare_live_goals(self.index, features, pool, directory)
            if self.goal_context is not None or self.index:
                source_features = {**features, "live_goals": pool.live_goals,
                                   "clash_contract": pool.immutable_clash_contract(features["positions"].values())}
            pool.placements = self._sample(source_features)
            pool.bank_reference = file_reference(pool.placements.path)
        pool.build_seconds = time.perf_counter() - started
        # Replacing a coordinate file is not accepting a new sequence.
        previous = self.combination_pool
        if previous is not None and previous.identity[:6] == live_id[:6]:
            pool.seen.update(previous.seen)
        elif saved is not None and tuple(saved["identity"][:5]) == identity[:5]:
            pool.seen.update(saved["seen"])
        if self.index:
            prior = None
            if previous is not None and previous.identity[0] == live_id[0]:
                prior = previous.identity[1:], previous.seen, previous.past_edits
            elif saved:
                prior = saved["identity"], saved["seen"], saved.get("past_edits", ())
            if prior and prior[0][1] == identity[1] and tuple(prior[0][3:5]) == identity[3:5]:
                previous_id, sequences, past = prior
                pool.past_edits.update(map(tuple, past))
                if previous_id[0] != identity[0] or previous_id[2] != identity[2]:
                    pool.past_edits.update((pos, aa) for seq in sequences for pos, aa in enumerate(seq)
                                           if aa != previous_id[2][pos])
        self.combination_pool = pool
        self._retained = None
        return pool, restored

    def _state_identity(self, binding):
        options = {}
        for name, default in (("rotamer_policy", "random"), ("source_channels", "all"),
                              ("pl_backbone_gate", "none"), ("typed_tolerances", None)):
            value = getattr(self, name)
            if value != default:
                options[name] = value
        return {"binding": binding, "database": str(self.database_path), "groups": self.groups,
                "designer": str(self.repo_path), "multi_site": self.multi_site,
                **({"sampling_policy": "compositional-validated-v3"} if self.multi_site else {}),
                "interaction_energy_policy_sha256": ENERGY_POLICY_SHA256,
                "interaction_validation": getattr(self, "interaction_validation", None),
                "binder_chain": self.binder_chain, "ligand_chain": self.ligand_chain,
                "library_references": self.library_references,
                **({"backend_source_sha256": self.backend_source_sha256} if self.index else {}),
                "indexed_backbone_gate": self.indexed_backbone_gate,
                **({"experimental_options": options} if options else {})}

    def snapshot_state(self, *, binding):
        active = self._restored_binding if self._restored_binding is not None else self._standalone_run
        if active is not None and binding != active:
            raise ValueError("Checkpoint binding differs from the active standalone run_id")
        pool = self.combination_pool
        saved = self._retained if pool is None else {
            **({"live_goals": pool.live_goals, "past_edits": sorted(pool.past_edits)}
               if pool.live_goals else {}),
            "identity": list(pool.identity[1:]), "bank": pool.bank_reference, "seen": sorted(pool.seen),
        }
        return self.state_type.create("ligand-vdm-bank", self._state_identity(binding), {
            "pool": saved,
            "native_validation_identity": self._validation_native_identity,
            "native_validation_protocol": self._validation_native_protocol})

    def restore_state(self, state, *, binding):
        payload = self.state_type.validate(state, "ligand-vdm-bank", self._state_identity(binding))
        saved = payload["pool"]
        native_identity = payload.get("native_validation_identity")
        native_protocol = payload.get("native_validation_protocol")
        if saved is not None:
            validate_reference(saved["bank"])
            for reference in saved.get("live_goals", {}).values():
                validate_reference(reference)
        if (self._standalone_run in (None, binding) and self._restored_binding in (None, binding) and
                self._validation_native_identity == native_identity and
                self._validation_native_protocol == native_protocol and
                self.snapshot_state(binding=binding).payload["pool"] == saved):
            self._restored_binding = binding
            return  # live journal readback; the worker owns its speculative suffix
        self._validation_native_identity = native_identity
        self._validation_native_protocol = native_protocol
        self.combination_pool = None
        self._retained = saved
        self._restored_binding = binding
        self._standalone_run = None

    def record_dispatched_combination(self, sequence):
        if self.combination_pool is None:
            # Replaying a completed native refill before a geometry reader exists.
            if sequence not in self._retained["seen"]:
                self._retained["seen"].append(sequence)
        else:
            self.combination_pool.seen.add(sequence)

    @classmethod
    def open(cls, *, asset_root, cg_atommap, python_bin, output_dir, library_version=None,
             scan_workers=None, binder_chain=None, ligand_chain=None, rotamer_policy="random",
             source_channels="all", pl_backbone_gate="none", typed_tolerances=None,
             interaction_validation=None):
        """Open the indexed installation; library_version pins its manifest SHA-256."""
        index, ref = load_index(asset_root, cg_atommap)
        if library_version is not None and ref["sha256"] != library_version:
            raise ValueError(f"Ligand installation version mismatch: {ref['path']}")
        return cls(asset_root=asset_root, require_index=True, database_path=index["database_path"],
                   repo_path=index["repo_path"], cg_atommap=cg_atommap, python_bin=python_bin,
                   output_dir=output_dir, scan_workers=scan_workers, multi_site=True,
                   binder_chain=binder_chain, ligand_chain=ligand_chain, rotamer_policy=rotamer_policy,
                   source_channels=source_channels, pl_backbone_gate=pl_backbone_gate,
                   typed_tolerances=typed_tolerances, interaction_validation=interaction_validation)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.shutdown()

    def prepare(self, request: DesignRequest):
        """Bind physical chains, covalent endpoints and the mutable mask to this parent."""
        self._require_interaction_validation()
        if type(request.edit_budget) is not int or request.edit_budget < 0:
            raise ValueError("edit_budget must be a nonnegative integer")
        if request.edit_budget == 0:
            raise self.infeasible("vdm_ligand_no_eligible_placements", "No allocated edits")
        if request.seed is not None and type(request.seed) is not int:
            raise ValueError("seed must be an integer or None")
        path = Path(request.structure).expanduser().resolve(strict=True)
        receptor, ligand = request.receptor_chain, request.ligand_chain
        if self.binder_chain not in (None, receptor) or self.ligand_chain not in (None, ligand):
            raise ValueError("Request chains differ from the configured receptor or ligand")
        if receptor == ligand or receptor in request.other_ccds or ligand in request.other_ccds:
            raise ValueError("Receptor, ligand and additional CCD chains must be distinct")
        if not set(request.excluded_aas) <= CANONICAL_AA:
            raise ValueError("excluded_aas must contain canonical one-letter amino acid codes")
        ccds = {**request.other_ccds, ligand: request.ligand_ccd}
        atoms = {chain: set() for chain in ccds}
        atoms[ligand].update(atom for group in self.groups.values() for atom in group["lgd_sel"])
        bonds = []
        for bond in request.covalent_bonds:
            if len(bond) != 2:
                raise ValueError("Each covalent bond requires two endpoints")
            ends = []
            for chain, pos, atom in bond:
                if type(pos) is not int or pos < 0 or not isinstance(atom, str) or not atom:
                    raise ValueError(f"Invalid covalent endpoint {chain, pos, atom}")
                if chain in ccds:
                    if pos != 0:
                        raise ValueError("A CCD endpoint has residue index zero")
                    atoms[chain].add(atom)
                ends.append((chain, pos, atom))
            bonds.append(tuple(ends))
        if self.index and self._session is None and self._retained is None:
            self._start_designer()
        sha = file_reference(path)["sha256"]
        key = (path, sha, ccds, atoms)
        if self._parsed is None or self._parsed[0] != key:
            model = _read_parent_model(path)
            self._parsed = key, _model_sequences(model, ccds, atoms), model
        _, (sequences, numbering, _), model = self._parsed
        if receptor not in sequences:
            raise ValueError(f"Missing receptor protein chain {receptor!r} in {path}")
        ids = numbering[receptor]
        if any(ins for _, ins in ids) or len({n for n, _ in ids}) != len(ids):
            raise ValueError("Designer requires unique receptor residue numbers without insertion codes")
        for ends in bonds:
            for chain, pos, atom in ends:
                if chain not in ccds:
                    if chain not in numbering or pos >= len(numbering[chain]):
                        raise ValueError(f"Missing covalent endpoint {chain, pos, atom}")
                    number, ins = numbering[chain][pos]
                    if atom not in model[chain][(' ', number, ins or ' ')]:
                        raise ValueError(f"Missing covalent atom {chain, pos, atom}")
        protected = {(pos, atom) for ends in bonds for chain, pos, atom in ends if chain == receptor}
        sites = request.mutable_sites
        if any(type(pos) is not int or not 0 <= pos < len(ids) for pos in sites) or len(set(sites)) != len(sites):
            raise ValueError("mutable_sites requires unique zero-based indices within the receptor")
        forbidden = {pos for pos, _ in protected}
        return dict(oligomer=request.assembly or ''.join(model.child_dict), structure=path,
                    sequence=sequences[receptor], receptor=receptor, receptor_chain=receptor,
                    ligand_chain=ligand, ligand_ccd=request.ligand_ccd,
                    positions={ids[pos][0]: pos for pos in sites if pos not in forbidden},
                    protein_sequences=sequences, protein_numbering=numbering, fixed_ccd_chains=ccds,
                    fixed_ccd_atoms=atoms, excluded_aas=frozenset(request.excluded_aas),
                    residue_positions={n: pos for pos, (n, _) in enumerate(ids)},
                    parent_id=request.parent_id, run_id=request.run_id, validated_parent=(sha, model),
                    covalent_receptor_atoms=protected, covalent_bonds=bonds, ranked=None,
                    proposal_seed=request.seed, edit_budget=request.edit_budget)

    def materialize(self, sampled, directory, step):
        features, pool, designed, selected, telemetry = sampled
        validation = telemetry.get("interaction_validation")
        if not validation or validation.get("accepted") is not True:
            raise RuntimeError("Refusing to materialize an interaction-unverified proposal")
        requirements = validation.get("requirements") or {}
        if (validation.get("schema") != "vdm.validated_proposal.v1"
                or requirements.get("valid") is not True
                or not _has_current_energy_certificate(validation)
                or not self._validation_native_identity or not self._validation_native_protocol
                or validation.get("native_identity_sha256") != self._validation_native_identity
                or validation.get("native_protocol_sha256") != self._validation_native_protocol
                or requirements.get("candidate_structure_sha256") != validation.get("candidate_structure_sha256")
                or requirements.get("parent_structure_sha256") != validation.get("parent_structure_sha256")
                or validation.get("parent_structure_sha256") != pool.identity[-1]):
            raise RuntimeError("Refusing to materialize an incomplete or mismatched native validation certificate")
        suffix = '.pdb' if pool.source.suffix.lower() == '.pdb' else '.cif'
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        prefix = 'proposal' if step is None else f'step-{step}'
        preview = directory / f'{prefix}-{uuid.uuid4().hex}-preview{suffix}'
        placements = [row[0] for row in selected]
        path = write_ligand_preview(pool.source, pool.model, features, selected, designed, preview)
        if file_reference(path)["sha256"] != validation.get("candidate_structure_sha256"):
            preview.unlink()
            raise RuntimeError("Materialized proposal differs from its validated joint pose")
        evidence = dict(mutation_count=len(placements), receptor_chain=features['receptor_chain'],
                        ligand_chain=features['ligand_chain'], ligand_ccd=features['ligand_ccd'],
                        placements=placements, **telemetry, preview_path=path)
        if step is not None:
            evidence["step"] = step
        return Proposal(designed, placements, path, evidence)

    def propose(self, request: DesignRequest) -> Proposal:
        """Draw one proposal. Successful delivery consumes its sequence for this parent."""
        if not self.multi_site:
            raise ValueError('propose requires multi_site or DesignEngine.open')
        if not isinstance(request.run_id, str) or not request.run_id:
            raise ValueError('run_id must be a nonempty string')
        if self._restored_binding is not None and self._restored_binding != request.run_id:
            raise ValueError('Request run_id differs from the restored checkpoint binding')
        if type(request.seed) is not int:
            raise ValueError('Standalone requests require an explicit integer seed for replay')
        if request.step is not None and (type(request.step) is not int or request.step < 0):
            raise ValueError('step must be a nonnegative integer when supplied')
        features = self.prepare(request)
        try:
            sampled = self.sample(features, request.edit_budget)
        finally:
            if self._retained is None and self.combination_pool is not None:
                self._restored_binding = None
                self._standalone_run = self.combination_pool.identity[0]
        result = self.materialize(sampled, self.output_dir / 'previews', request.step)
        self.record_dispatched_combination(result.sequence)
        return result
