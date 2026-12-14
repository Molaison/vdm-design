#!/usr/bin/env python3
"""Resident native interaction observer; candidate acceptance stays in vdM core.

Run in Astrolabe/PyRosetta after applying interaction-audit-hook.patch. Each stdin
line supplies request_id, preview, required_states, optional parent, and config.
Config is an object or JSON file path; --config supplies defaults. Responses start
with ``VDM_VALIDATION `` and have status=ok or status=error. Failed chemistry or
native work never yields an accepted observation.

The existing audit owns structure loading, physical chain ordinals, source atom
checks, params, and qualified covalent chemistry. Its callback operates on a private
pose clone. Required His tautomers are materialized with the native same-coordinate
replacement API; H packing preserves every heavy coordinate and residue type.

Native API references:
https://graylab.jhu.edu/PyRosetta.documentation/pyrosetta.rosetta.core.pack.task.html
https://graylab.jhu.edu/PyRosetta.documentation/pyrosetta.rosetta.core.pack.html
https://graylab.jhu.edu/PyRosetta.documentation/pyrosetta.rosetta.core.pose.html
https://graylab.jhu.edu/PyRosetta.documentation/pyrosetta.rosetta.numeric.random.html
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from contextlib import redirect_stdout
import copy
from dataclasses import asdict
import hashlib
import inspect
import json
import math
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import time
import traceback
from types import SimpleNamespace

from .interaction_contract import ENERGY_POLICY, ENERGY_POLICY_SHA256, ENERGY_SCHEMA


PREFIX = "VDM_VALIDATION "
SCHEMA = "vdm.native_interaction_observation.v1"
ROUNDING_LIMIT_A = 1e-12
INIT_FLAGS = "-mute all -constant_seed -jran 20261214 -packing:no_optH true -packing:flip_HNQ false"
ETABLE_TERMS = ("fa_atr", "fa_rep", "fa_sol")
PARTITION_TOLERANCE_REU = 1.e-6
CONFIG_KEYS = {
    "task_config", "binder_chains", "target_chains", "extra_residue_params",
    "covalent_ccd", "molfile_to_params", "hbond_energy_cutoff", "interface_distance",
    "buried_sasa_cutoff", "sasa_probe_radius",
}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_identity(value):
    path = Path(value).resolve(strict=True)
    if not path.is_file():
        raise ValueError(f"Expected a regular file: {path}")
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def load_config(value):
    if value is None:
        return {}
    if isinstance(value, str):
        value = json.loads(Path(value).read_text())
    if not isinstance(value, dict):
        raise ValueError("config must be an object or JSON file path")
    unknown = set(value) - CONFIG_KEYS
    if unknown:
        raise ValueError(f"Unknown native config keys: {sorted(unknown)}")
    return value


def normalize_config(defaults, supplied):
    config = {**defaults, **load_config(supplied)}
    for key in ("task_config", "binder_chains", "target_chains"):
        if key not in config:
            raise ValueError(f"Native config requires {key}")
    for key in ("binder_chains", "target_chains"):
        chains = config[key]
        if not isinstance(chains, list) or not chains or any(not isinstance(c, str) or not c for c in chains):
            raise ValueError(f"{key} must be a nonempty list of physical chain IDs")
        if len(set(chains)) != len(chains):
            raise ValueError(f"Duplicate chain in {key}")
    if set(config["binder_chains"]) & set(config["target_chains"]):
        raise ValueError("Binder and target chains must be disjoint")
    params = config.setdefault("extra_residue_params", [])
    if not isinstance(params, list) or any(not isinstance(p, str) for p in params):
        raise ValueError("extra_residue_params must be a list of paths")
    for key, default in (("hbond_energy_cutoff", 0.0), ("interface_distance", 5.0),
                         ("buried_sasa_cutoff", 1.0), ("sasa_probe_radius", 1.4)):
        value = config.setdefault(key, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{key} must be finite")
    if config["hbond_energy_cutoff"] > 0:
        raise ValueError("Native validation cannot qualify nonnegative HBond energies")
    if config["interface_distance"] <= 0 or config["buried_sasa_cutoff"] < 0 or config["sasa_probe_radius"] <= 0:
        raise ValueError("Invalid distance/SASA parameters")
    config.setdefault("covalent_ccd", None)
    config.setdefault("molfile_to_params", None)
    if bool(config["covalent_ccd"]) != bool(config["molfile_to_params"]):
        raise ValueError("Qualified covalent audit requires CCD and native parameterizer together")
    if config["covalent_ccd"] and params:
        raise ValueError("Qualified covalent audit owns its bound params")
    identities = {"task_config": file_identity(config["task_config"]),
                  "extra_residue_params": [file_identity(p) for p in params]}
    config["task_config"] = identities["task_config"]["path"]
    config["extra_residue_params"] = [p["path"] for p in identities["extra_residue_params"]]
    for key in ("covalent_ccd", "molfile_to_params"):
        if config[key]:
            identities[key] = file_identity(config[key])
            config[key] = identities[key]["path"]
    return config, identities


def required_states(value):
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError("required_states must map physical CHAIN:ORDINAL to native residue type")
    result = {}
    for key, state in value.items():
        if not isinstance(key, str) or not re.fullmatch(r"[^:\s]+:[1-9][0-9]*", key):
            raise ValueError(f"Invalid physical residue reference: {key!r}")
        if not isinstance(state, str) or not re.fullmatch(r"[A-Za-z0-9_]+(?::[A-Za-z0-9_]+)*", state):
            raise ValueError(f"Invalid native residue type: {state!r}")
        result[key] = state
    return result


def pose_indices(pose):
    indices = {}
    for ci in range(1, pose.num_chains() + 1):
        begin, end = pose.chain_begin(ci), pose.chain_end(ci)
        chain = pose.pdb_info().chain(begin)
        for ordinal, index in enumerate(range(begin, end + 1), 1):
            key = f"{chain}:{ordinal}"
            if key in indices:
                raise ValueError("Ambiguous physical residue mapping")
            indices[key] = index
    return indices


def xyz(residue, atom):
    value = residue.xyz(atom)
    return float(value.x), float(value.y), float(value.z)


def atom_snapshot(pose, heavy=True):
    result = {}
    for i in range(1, pose.total_residue() + 1):
        residue = pose.residue(i)
        atoms = range(1, residue.nheavyatoms() + 1) if heavy else range(residue.nheavyatoms() + 1, residue.natoms() + 1)
        for atom in atoms:
            if not residue.atom_type(atom).is_virtual():
                result[i, residue.atom_name(atom).strip()] = xyz(residue, atom)
    return result


def coordinate_delta(before, after):
    if before.keys() != after.keys():
        raise ValueError("Native operation changed the physical atom set")
    distances = [math.dist(before[key], after[key]) for key in before]
    return {"atom_count": len(before), "changed_exact": sum(d != 0 for d in distances),
            "max_displacement_A": max(distances, default=0.0)}


def restore_roundoff(pose, reference, rosetta):
    delta = coordinate_delta(reference, atom_snapshot(pose))
    if delta["max_displacement_A"] > ROUNDING_LIMIT_A:
        raise ValueError(f"Native operation moved fixed heavy atoms: {delta}")
    if delta["changed_exact"]:
        for (i, name), coord in reference.items():
            atom = pose.residue(i).atom_index(name)
            if xyz(pose.residue(i), atom) != coord:
                pose.set_xyz(rosetta.core.id.AtomID(atom, i), rosetta.numeric.xyzVector_double_t(*coord))
    if coordinate_delta(reference, atom_snapshot(pose))["changed_exact"]:
        raise ValueError("Could not preserve exact input heavy coordinates")
    return delta


class NativeObserver:
    def __init__(self, work_dir):
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.parent_cache = OrderedDict()
        self.initialized = False

    def initialize(self):
        if self.initialized:
            return
        started = time.perf_counter()
        import pyrosetta
        from astrolabe.mutators import rfd4_feedback
        from astrolabe.posthoc import interface_audit
        from astrolabe.utils import qualified_covalent_pose, mmcif_fallback
        from astrolabe.utils.pyrosetta_init import ensure_pyrosetta_initialized
        if "pose_preprocessor" not in inspect.signature(rfd4_feedback.analyze_pose_interface).parameters:
            raise RuntimeError("Astrolabe requires integration/astrolabe/interaction-audit-hook.patch")
        receipt = ensure_pyrosetta_initialized(pyrosetta, INIT_FLAGS, explicit=True, require_attested=True)
        self.pyrosetta, self.r = pyrosetta, pyrosetta.rosetta
        self.feedback, self.interface_audit = rfd4_feedback, interface_audit
        self.scorefxn = pyrosetta.create_score_function("ref2015")
        options = self.r.core.scoring.methods.EnergyMethodOptions(self.scorefxn.energy_method_options())
        options.hbond_options().decompose_bb_hb_into_pair_energies(True)
        self.scorefxn.set_energy_method_options(options)
        self.energy_terms = {name: getattr(self.r.core.scoring, name) for name in ETABLE_TERMS}
        self.weight_values = {str(term).split(".")[-1]: float(self.scorefxn.weights()[term])
                              for term in self.scorefxn.get_nonzero_weighted_scoretypes()}
        self.weights_digest = digest(self.weight_values)
        providers = []
        covered = set()
        for method in self.scorefxn.all_methods():
            names = {str(term).split(".")[-1] for term in method.score_types()}
            responsible = names.intersection(ETABLE_TERMS)
            if not responsible:
                continue
            # Generic ShortRangeTwoBodyEnergy SC methods may return a full
            # residue pair. Only the actual Etable provider is admissible here.
            if ("EtableEnergy" not in type(method).__name__
                    or not method.divides_backbone_and_sidechain_energetics()):
                raise RuntimeError("Native Etable sidechain partition is not supported")
            providers.append({"type": str(type(method)), "score_types": sorted(responsible),
                              "divides_backbone_and_sidechain_energetics": True})
            self.etable_method = method
            covered.update(responsible)
        if covered != set(ETABLE_TERMS) or len(providers) != 1:
            raise RuntimeError("Native scorefunction does not expose every required Etable term")
        self.etable_providers = providers
        self.native_identity = {"init": asdict(receipt), "worker": file_identity(__file__),
            "sources": [file_identity(m.__file__) for m in (rfd4_feedback, interface_audit, qualified_covalent_pose, mmcif_fallback)],
            "python": sys.version, "energy_policy_sha256": ENERGY_POLICY_SHA256,
            "scorefunction_weights": self.weight_values, "weights_sha256": self.weights_digest,
            "etable_providers": providers}
        self.native_digest = digest(self.native_identity)
        self.init_seconds = time.perf_counter() - started
        self.initialized = True

    def materialize_states(self, pose, states):
        indices = pose_indices(pose)
        changes = []
        for key, requested in states.items():
            if key not in indices:
                raise ValueError(f"Required residue is absent: {key}")
            i = indices[key]
            residue = pose.residue(i)
            current = residue.type().name()
            if current == requested or (":" not in requested and current.split(":")[0] == requested):
                continue
            # Explicitly supported same-heavy-atom tautomer conversion. Other
            # mismatches are errors; there is no fallback to a default microstate.
            if {current.split(":")[0], requested.split(":")[0]} != {"HIS", "HIS_D"}:
                raise ValueError(f"Unsupported or inconsistent requested microstate at {key}: {current} -> {requested}")
            desired = requested
            if ":" not in requested and ":" in current:
                desired += ":" + current.split(":", 1)[1]
            type_set = pose.residue_type_set_for_pose()
            if not type_set.has_name(desired):
                raise ValueError(f"Native residue type is unavailable: {desired}")
            new_type = type_set.name_map(desired)
            old_names = {residue.atom_name(a).strip() for a in range(1, residue.nheavyatoms() + 1)}
            new_names = {new_type.atom_name(a).strip() for a in range(1, new_type.nheavyatoms() + 1)}
            if old_names != new_names or residue.aa() != new_type.aa():
                raise ValueError("Requested microstate changes the heavy-atom identity")
            self.r.core.pose.replace_pose_residue_copying_existing_coordinates(pose, i, new_type)
            if pose.residue(i).type().name() != desired:
                raise ValueError(f"Native type replacement did not realize {desired}")
            changes.append({"residue": key, "before": current, "after": desired})
        return changes

    def preprocess(self, pose, states, seed):
        heavy_before = atom_snapshot(pose)
        microstate_changes = self.materialize_states(pose, states)
        state_roundoff = restore_roundoff(pose, heavy_before, self.r)
        indices = pose_indices(pose)
        types_before = {key: pose.residue(i).type().name() for key, i in indices.items()}
        hydrogen_before = atom_snapshot(pose, False)
        task = self.r.core.pack.task.TaskFactory.create_packer_task(pose)
        task.restrict_to_repacking()
        task.or_include_current(True)
        task.or_optimize_h_mode(True)
        histidines = self.r.utility.vector1_int()
        for i in range(1, pose.total_residue() + 1):
            if pose.residue(i).name3() == "HIS":
                histidines.append(i)
        task.or_fix_his_tautomer(histidines, True)
        if any(task.residue_task(i).flip_HNQ() for i in range(1, pose.total_residue() + 1)):
            raise ValueError("HNQ flips must be disabled")
        if any(not task.residue_task(i).fix_his_tautomer() for i in histidines):
            raise ValueError("Every histidine tautomer must be fixed")
        self.r.numeric.random.rg().set_seed(seed)
        before_score = float(self.scorefxn(pose))
        started = time.perf_counter()
        self.r.core.pack.pack_rotamers(pose, self.scorefxn, task)
        elapsed = time.perf_counter() - started
        hopt_roundoff = restore_roundoff(pose, heavy_before, self.r)
        types_after = {key: pose.residue(i).type().name() for key, i in indices.items()}
        if types_before != types_after:
            raise ValueError("Hydrogen optimization changed a fixed residue microstate")
        native_types = [{"chain": key.rsplit(":", 1)[0], "position": int(key.rsplit(":", 1)[1]), "residue_type": value}
                        for key, value in types_after.items()]
        return {"residue_types": native_types, "heavy_atoms_unchanged": True,
            "hydrogen_optimization": {
                "performed": True,
                "method": "native PackerTask optimize_h_mode + pack_rotamers", "scorefunction": "ref2015",
                "seed": seed, "seconds": elapsed, "all_histidine_tautomers_fixed": True,
                "flip_HNQ": False, "microstate_changes": microstate_changes,
                "state_heavy_roundoff_before_restoration": state_roundoff,
                "hopt_heavy_roundoff_before_restoration": hopt_roundoff,
                "heavy_max_displacement_A": 0.0, "heavy_coordinate_equality": "exact",
                "roundoff_restoration_limit_A": ROUNDING_LIMIT_A,
                "hydrogen_delta": coordinate_delta(hydrogen_before, atom_snapshot(pose, False)),
                "ref2015_before": before_score, "ref2015_after": float(self.scorefxn(pose))}}

    def pair_energy_observation(self, pose, structure_sha256, focus=None):
        """Observe one scored pose, retaining all short-range graph edges.

        SC credit uses only Etable terms whose provider supports native atom
        partitioning and CountPair. It excludes other energy methods even when
        their generic ``*_sc_sc`` fallback returns a whole-residue contribution.
        The four native partitions are checked against each measured graph edge.
        """
        self.scorefxn(pose)
        if pose.energies().use_nblist():
            raise RuntimeError("Native Etable partition requires a non-neighbor-list scoring pose")
        indices = pose_indices(pose)
        references = {index: {"chain": key.rsplit(":", 1)[0], "position": int(key.rsplit(":", 1)[1])}
                      for key, index in indices.items()}
        focus_indices = set(indices.values()) if focus is None else {indices[key] for key in focus}
        residues = {i: pose.residue(i) for i in references}
        atom_rows = {}
        sidechain_rows = {}
        for i, residue in residues.items():
            rows = []
            sidechain = []
            for atom in range(1, residue.nheavyatoms() + 1):
                atom_type = residue.atom_type(atom)
                if atom_type.is_virtual():
                    continue
                row = (atom, residue.atom_name(atom).strip(), xyz(residue, atom), float(atom_type.lj_radius()))
                rows.append(row)
                if atom >= residue.first_sidechain_atom():
                    if residue.atom_is_backbone(atom):
                        raise RuntimeError("Native sidechain interval contains a backbone heavy atom")
                    sidechain.append(row)
            atom_rows[i], sidechain_rows[i] = rows, sidechain

        contact_counts = {"examined_heavy_atom_pairs": 0, "excluded_by_native_countpair": 0}

        def closest(i, j, side, count_pair):
            atoms_a = sidechain_rows[i] if side == "a" else atom_rows[i]
            atoms_b = sidechain_rows[j] if side == "b" else atom_rows[j]
            best = None
            for atom_a, name_a, coord_a, radius_a in atoms_a:
                for atom_b, name_b, coord_b, radius_b in atoms_b:
                    contact_counts["examined_heavy_atom_pairs"] += 1
                    # The public Etable getter uses its actual crossover and
                    # calculate_interres rules, including ligand connections.
                    # Rosetta CountPair's True with initial weight=1 implies a
                    # positive weight; the Python API does not return its value.
                    if not count_pair.count(atom_a, atom_b, 1.0, 0):
                        contact_counts["excluded_by_native_countpair"] += 1
                        continue
                    distance = math.dist(coord_a, coord_b)
                    radius_sum = radius_a + radius_b
                    gap = distance - radius_sum
                    key = (gap, distance, name_a, name_b)
                    if best is None or key < best[0]:
                        best = (key, {"atom_a": name_a, "atom_b": name_b,
                                      "distance_A": distance, "lj_radius_sum_A": radius_sum,
                                      "surface_gap_A": gap, "countpair_eligible": True})
            return best[1] if best is not None else None

        weights = self.scorefxn.weights()
        graph = pose.energies().energy_graph()
        active = tuple(graph.active_2b_score_types())
        pairs = []
        max_error = 0.0
        decomposed = 0
        for i in range(1, pose.total_residue() + 1):
            for j in range(i + 1, pose.total_residue() + 1):
                edge = graph.find_edge(i, j)
                if edge is None:
                    continue
                terms = {str(term).split(".")[-1]: float(edge[term]) * float(weights[term])
                         for term in active if edge[term] != 0 and weights[term] != 0}
                terms.setdefault("fa_rep", 0.0)
                row = {"residue_a": references[i], "residue_b": references[j],
                       "weighted_total": sum(terms.values()), "weighted_terms": terms}
                if i in focus_indices or j in focus_indices:
                    count_pair = self.etable_method.get_count_pair_function(i, j, pose, self.scorefxn)
                    if count_pair is None:
                        raise RuntimeError("Native Etable did not supply a CountPair function")
                    # a_bb/b_sc and b_bb/a_sc are directional. Both are required
                    # to reconstruct the full pair and isolate either SC.
                    maps = {}
                    for name, method, first, second in (
                        ("bb", self.scorefxn.eval_ci_2b_bb_bb, i, j),
                        ("ab", self.scorefxn.eval_ci_2b_bb_sc, i, j),
                        ("ba", self.scorefxn.eval_ci_2b_bb_sc, j, i),
                        ("ss", self.scorefxn.eval_ci_2b_sc_sc, i, j),
                    ):
                        values = self.r.core.scoring.EMapVector()
                        method(residues[first], residues[second], pose, values)
                        maps[name] = {key: float(values[term]) * float(weights[term])
                                      for key, term in self.energy_terms.items()}
                    for name, term in self.energy_terms.items():
                        measured = sum(part[name] for part in maps.values())
                        expected = float(edge[term]) * float(weights[term])
                        error = abs(measured - expected)
                        max_error = max(max_error, error)
                        if error > PARTITION_TOLERANCE_REU:
                            raise RuntimeError(f"Native Etable partition did not reconstruct pair {i},{j} {name}: {measured} vs {expected}")
                    decomposed += 1
                    for side, index, other_part in (("a", i, "ba"), ("b", j, "ab")):
                        if index not in focus_indices:
                            continue
                        sc_terms = {name: maps["ss"][name] + maps[other_part][name] for name in ETABLE_TERMS}
                        # Gly and other genuinely empty SC intervals are still
                        # explicit measurements, never an unknown missing field.
                        if not sidechain_rows[index] and any(abs(value) > PARTITION_TOLERANCE_REU for value in sc_terms.values()):
                            raise RuntimeError("An empty sidechain has nonzero native Etable energy")
                        row["sidechain_" + side] = {
                            "partition": "sidechain_to_all",
                            "method": "native Etable ci_2b_sc_sc + partner_bb_to_sc",
                            "weighted_terms": sc_terms,
                            "weighted_lj": sc_terms["fa_atr"] + sc_terms["fa_rep"],
                            "nearest_contact": closest(i, j, side, count_pair),
                        }
                pairs.append(row)
        return {"schema": ENERGY_SCHEMA, "structure_sha256": structure_sha256,
                "scorefunction": "ref2015", "weights_sha256": self.weights_digest,
                "energy_policy_sha256": ENERGY_POLICY_SHA256,
                "decompose_bb_hb_into_pair_energies": True, "complete": True,
                "scope": "all short-range EnergyGraph edges", "pairs": pairs,
                "sidechain_partition_validation": {"etable_providers": self.etable_providers,
                    "use_nblist": False, "pair_count": decomposed,
                    "max_reconstruction_error_REU": max_error,
                    "reconstruction_tolerance_REU": PARTITION_TOLERANCE_REU,
                    "contact_geometry": "minimum CountPair-eligible heavy-atom LJ surface gap in the native SC interval",
                    "contact_count_pair_method": "native Etable get_count_pair_function + CountPairFunction.count",
                    "contact_count_pair_counts": contact_counts}}

    def observe(self, structure, states, config, identities, energy_focus=None):
        import yaml
        structure_id = file_identity(structure)
        state_id = digest({"structure": structure_id["sha256"], "states": states,
                           "config": config, "files": identities, "native": self.native_digest})
        seed = int(state_id[:8], 16) % 2147483646 + 1
        task_config = yaml.safe_load(Path(config["task_config"]).read_text())
        if not isinstance(task_config, dict):
            raise ValueError("Task configuration must be a mapping")
        if task_config.get("covalent_bonds") and not config["covalent_ccd"]:
            raise ValueError("Task declares covalent chemistry; qualified CCD route is required")
        if not config["covalent_ccd"]:
            self.interface_audit._check_source_connections(structure_id["path"], config["target_chains"])
        processor_receipt = {}
        def process_pose(pose):
            if processor_receipt:
                raise RuntimeError("Native audit invoked its preprocessor more than once")
            processor_receipt.update(self.preprocess(pose, states, seed))
            processor_receipt["energy_pairs"] = self.pair_energy_observation(pose, structure_id["sha256"], energy_focus)
        options = {key: config[key] for key in ("hbond_energy_cutoff", "interface_distance", "buried_sasa_cutoff", "sasa_probe_radius")}
        options["pose_preprocessor"] = process_pose
        started = time.perf_counter()
        if config["covalent_ccd"]:
            covalent_work = self.work_dir / state_id
            covalent_work.mkdir(exist_ok=True)
            args = SimpleNamespace(**config, structure=structure_id["path"], output=str(covalent_work / "native.json"))
            native = self.interface_audit._bound_feedback(args, task_config, options)
        else:
            native = self.feedback.analyze_interface(structure_id["path"], config["binder_chains"], config["target_chains"],
                        extra_residue_params=config["extra_residue_params"], **options)
        if not processor_receipt:
            raise RuntimeError("Native audit did not run the required fixed-heavy-atom H optimization")
        if file_identity(structure_id["path"]) != structure_id:
            raise ValueError("Structure changed during native audit")
        raw = native.to_dict()
        observation = {key: raw[key] for key in ("binder_chains", "target_chains", "hbonds", "polar_atoms", "provenance", "metrics", "interface_empty")}
        observation["provenance"]["structure_sha256"] = structure_id["sha256"]
        observation.update(processor_receipt, schema=SCHEMA, structure=structure_id,
            required_states=states, native_identity_sha256=self.native_digest,
            protocol_sha256=digest({"config": config, "files": identities, "energy_policy_sha256": ENERGY_POLICY_SHA256,
                                    "weights_sha256": self.weights_digest}), audit_seconds=time.perf_counter() - started)
        canonical(observation)
        return observation

    def handle(self, request, defaults):
        if not isinstance(request, dict):
            raise ValueError("Request must be a JSON object")
        if "request_id" not in request or not isinstance(request["request_id"], (str, int)):
            raise ValueError("Request requires a string or integer request_id")
        if not isinstance(request.get("preview"), str):
            raise ValueError("Request requires preview path")
        config, identities = normalize_config(defaults, request.get("config"))
        states = required_states(request.get("required_states"))
        self.initialize()
        observation = self.observe(request["preview"], states, config, identities, energy_focus=set(states) or None)
        result = {"request_id": request["request_id"], "status": "ok", "observation": observation,
                  "receipt": {"native_identity": self.native_identity, "init_seconds": self.init_seconds,
                              "config": config, "input_identities": identities,
                              "energy_policy": ENERGY_POLICY, "energy_policy_sha256": ENERGY_POLICY_SHA256}}
        if request.get("parent") is not None:
            parent = request["parent"]
            if not isinstance(parent, str):
                raise ValueError("parent must be a structure path")
            parent_states = required_states(request.get("parent_required_states"))
            key = digest({"parent": file_identity(parent), "states": parent_states, "config": config,
                          "files": identities, "native": self.native_digest})
            hit = key in self.parent_cache
            if not hit:
                self.parent_cache[key] = self.observe(parent, parent_states, config, identities)
                while len(self.parent_cache) > 16:
                    self.parent_cache.popitem(last=False)
            self.parent_cache.move_to_end(key)
            result["parent_observation"] = copy.deepcopy(self.parent_cache[key])
            if states:
                for row in result["parent_observation"]["energy_pairs"]["pairs"]:
                    for side in ("a", "b"):
                        residue = row["residue_" + side]
                        if f"{residue['chain']}:{residue['position']}" not in states:
                            row.pop("sidechain_" + side, None)
            result["receipt"]["parent_cache_hit"] = hit
        return result


def serve(observer, defaults):
    for line in sys.stdin:
        if not line.strip():
            continue
        request = None
        try:
            request = json.loads(line)
            with redirect_stdout(sys.stderr):
                result = observer.handle(request, defaults)
            encoded = canonical(result)
        except Exception as error:
            traceback.print_exc(file=sys.stderr)
            request_id = request.get("request_id") if isinstance(request, dict) else None
            encoded = canonical({"request_id": request_id, "status": "error",
                                 "error": {"type": type(error).__name__, "message": str(error)}})
        print(PREFIX + encoded, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="JSON native protocol defaults")
    parser.add_argument("--work-dir", type=Path, help="Scratch directory for the qualified covalent reader")
    args = parser.parse_args()
    defaults = load_config(args.config)
    if args.work_dir:
        serve(NativeObserver(args.work_dir), defaults)
    else:
        with TemporaryDirectory(prefix="vdm-native-interactions-") as directory:
            serve(NativeObserver(directory), defaults)


if __name__ == "__main__":
    main()
