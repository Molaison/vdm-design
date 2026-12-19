"""Turn search witnesses into assertions on one measured, chemically typed pose.

This module does not calculate hydrogen bonds or infer them from a distance.
``build_requirements`` consumes zero-based placement/goal positions; all atom
references in its result and in native observations use one-based chain ordinals.
``assess`` consumes one measured audit, never a union of per-edge audits.
It has no PyRosetta dependency. The caller supplies the observer.
"""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
import math

from .diagnostics import BACKBONE, compare_audits


SCHEMA = "vdm.interaction_requirements.v1"
ENERGY_SCHEMA = "vdm.native_pair_energy.v1"
ENERGY_TOLERANCE_REU = 1.e-6
PACKING_SURFACE_GAP_A = .5
ENERGY_POLICY = {
    "schema": "vdm.native_pair_energy_policy.v1",
    "scorefunction": "ref2015",
    "pair_energy_scope": "weighted short-range EnergyGraph",
    "numeric_tolerance_REU": ENERGY_TOLERANCE_REU,
    "polar_claim": "qualifying exact HBondSet edge and negative residue-pair energy",
    "new_repulsion": "reject pair above max(parent, 0) with increased weighted fa_rep",
    "packing_sidechain_terms": ["fa_atr", "fa_rep"],
    "packing_sidechain_partition": "native Etable sidechain-to-all, including attached hydrogens",
    "packing_requires_negative_and_improved_sidechain_lj": True,
    "packing_requires_negative_residue_pair": True,
    "packing_requires_positive_joint_voxel_gain": True,
    "packing_heavy_contact_max_surface_gap_A": PACKING_SURFACE_GAP_A,
    "packing_contact_count_pair": "native Etable CountPair eligible heavy-atom pairs",
    "packing_scope": "declared anchor; joint goals need at least one participating edited sidechain",
    "observed_pl_contact_scope": "actual ligand-chain contact, not original source atom-pair reproduction",
}
ENERGY_POLICY_SHA256 = hashlib.sha256(json.dumps(
    ENERGY_POLICY, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
AA3 = dict(zip(
    "ACDEFGHIKLMNPQRSTVWY",
    "ALA CYS ASP GLU PHE GLY HIS ILE LYS LEU MET ASN PRO GLN ARG SER THR VAL TRP TYR".split(),
))
# These patches alter termini, not sidechain protonation. Other variants remain
# part of the chemical state: blindly splitting at ':' would lose protonation.
TERMINAL_VARIANTS = frozenset({
    "NtermProteinFull", "CtermProteinFull", "LowerProteinFull", "UpperProteinFull",
})

# The scorer consumes the common schema and residue constants above.
from .fast_scorer import (
    FAST_SCORER_POLICY as FAST_ENERGY_POLICY,
    FAST_SCORER_POLICY_SHA256 as FAST_ENERGY_POLICY_SHA256,
    FAST_HBOND_METHOD, FAST_SCOREFUNCTION, FAST_SIDECHAIN_METHOD, FAST_WEIGHTS, FAST_WEIGHTS_SHA256,
)

POLICY_REGISTRY = {
    ENERGY_POLICY_SHA256: {
        "energy_policy": ENERGY_POLICY,
        "scorefunction": ENERGY_POLICY["scorefunction"],
        "sidechain_method": "native Etable ci_2b_sc_sc + partner_bb_to_sc",
        "hbond_method_validator": lambda method: "HBondSet" in str(method),
    },
    FAST_ENERGY_POLICY_SHA256: {
        "energy_policy": FAST_ENERGY_POLICY,
        "scorefunction": FAST_SCOREFUNCTION,
        "sidechain_method": FAST_SIDECHAIN_METHOD,
        "hbond_method_validator": lambda method: method == FAST_HBOND_METHOD,
        "weights_sha256": FAST_WEIGHTS_SHA256,
    },
}


class _Invalid(ValueError):
    def __init__(self, reason, detail=None):
        self.reason, self.detail = reason, detail
        super().__init__(reason)


def _integer(value, minimum=0):
    if type(value) is not int or value < minimum:
        raise _Invalid("invalid_goal_evidence", "Invalid chain ordinal or placement position")
    return value


def _ref(value):
    if not isinstance(value, Mapping):
        raise _Invalid("invalid_atom_reference")
    chain, name = value.get("chain"), value.get("atom")
    if not isinstance(chain, str) or not chain or not isinstance(name, str) or not name:
        raise _Invalid("invalid_atom_reference")
    return {"chain": chain, "position": _integer(value.get("position"), 1), "atom": name}


def _site(value):
    return value["chain"], value["position"], value["atom"]


def _residue(value):
    return value["chain"], value["position"]


def _edge(a, b):
    return tuple(sorted((_site(a), _site(b))))


def _state(value):
    if not isinstance(value, str) or not value:
        raise _Invalid("missing_required_state")
    parts = value.split(":")
    return ":".join([parts[0]] + sorted(p for p in parts[1:] if p not in TERMINAL_VARIANTS))


def _state_aa(value):
    return next((aa for aa, name in AA3.items() if value.split(":")[0].split("_")[0] == name), None)


def same_goal_intent(original, alternative, *, rows, context):
    """Compare goal identities while allowing candidate atoms/states to change.

    Retain each anchor position, exact target/retained-partner AtomRef, and pair
    relationship. Composition order, proxy scores, candidate atom names and
    microstate choices do not define the intent. Packing and removal cannot
    replace a polar goal. A missing original witness has no intent to compare;
    a fallback caller may construct a new goal before invoking admission.

    This comparison deliberately does not require the original microstates to
    be compatible: a consistent alternative may repair a conflicting state
    choice while preserving every goal. ``build_requirements`` and ``assess``
    still validate the alternative independently.
    """
    try:
        receptor = context["receptor_chain"]
        if not isinstance(receptor, str) or not receptor:
            return False
        positions = [_integer((row if isinstance(row, Mapping) else row[0])["position"])
                     for row in rows]
        if not positions or len(set(positions)) != len(positions):
            return False
        targets = context.get("polar_targets", [])

        def target_ref(direct):
            index = _integer(direct["target_id"])
            value = targets[index]
            pos = value.get("position")
            if value.get("kind") == "ligand" and pos is None:
                pos = 0
            return _site(_ref({"chain": value["chain"], "position": _integer(pos) + 1,
                               "atom": value["atom"]}))

        def intent(witness):
            if not isinstance(witness, Mapping) or not witness:
                raise _Invalid("missing_goal_evidence")
            goals = set()

            def visit(evidence, scope):
                if evidence.get("kind") == "composition":
                    used = set()
                    for part in evidence["modules"]:
                        group = {_integer(p) for p in part["positions"]}
                        if not group or len(group) != len(part["positions"]) or group & used or not group <= scope:
                            raise _Invalid("invalid_composition_positions")
                        visit(part["witness"], group)
                        used.update(group)
                    if used != scope:
                        raise _Invalid("uncovered_placements")
                    return
                if evidence.get("kind") == "joint_packing":
                    explicit = evidence["positions"]
                    if (evidence.get("evidence") != "net_voxel_gain" or len(explicit) != len(scope)
                            or {_integer(p) for p in explicit} != scope):
                        raise _Invalid("invalid_joint_packing_evidence")
                    goals.add(("joint_packing", tuple((receptor, p + 1) for p in sorted(scope))))
                    return
                paired = evidence.get("kind") == "pair"
                if len(scope) != (2 if paired else 1):
                    raise _Invalid("invalid_module_positions")
                pos = _integer(evidence["anchor_position"]) if paired else next(iter(scope))
                if pos not in scope:
                    raise _Invalid("invalid_anchor_position")
                anchor = receptor, pos + 1
                direct = evidence["anchor"] if paired else evidence
                label = direct["evidence"]
                if label == "polar_proximity":
                    goals.add(("polar_target", anchor, target_ref(direct)))
                elif label == "polar_replacement_proximity":
                    replaced = target_ref(direct) if "target_id" in direct else None
                    goals.add(("polar_replacement", anchor, replaced, _site(_ref(direct["partner"]))))
                elif label == "sidechain_polar_removal":
                    goals.add(("polar_removal", anchor, target_ref(direct)))
                elif label in {"net_voxel_gain", "observed_pl_contact"}:
                    goals.add((label, anchor))
                elif label == "requires_new_partner" and paired:
                    replaced = target_ref(direct) if "target_id" in direct else None
                    goals.add(("new_polar_partner", anchor, replaced))
                else:
                    raise _Invalid("unsupported_goal_evidence")
                if paired:
                    complementary = evidence.get("complementary_proximity") or {}
                    has_polar_pair = bool(complementary.get("atoms"))
                    if has_polar_pair and len(complementary["atoms"]) != 2:
                        raise _Invalid("invalid_pair_evidence")
                    goals.add(("pair_relation", tuple((receptor, p + 1) for p in sorted(scope)),
                               has_polar_pair, bool(evidence.get("requires_displacement"))))

            visit(witness, set(positions))
            return frozenset(goals)

        before, after = intent(original), intent(alternative)
        return bool(before) and before == after
    except (_Invalid, KeyError, TypeError, IndexError, ValueError, AttributeError):
        return False


def build_requirements(rows, witness, context, *, policy_sha256=None):
    """Resolve a single, pair, or composed witness without consulting aliases.

    Return a JSON-compatible dict with ``valid``, ``reason``, ``claims`` (exact
    atom pairs), ``required_states`` and flat ``modules``. Malformed, incomplete,
    or contradictory evidence returns ``valid=False`` and cannot pass assessment.
    ``rows`` is the existing (placement, names, coordinates, radii) sequence.
    """
    if policy_sha256 is None:
        policy_sha256 = ENERGY_POLICY_SHA256
    result = {"schema": SCHEMA, "energy_policy_sha256": policy_sha256,
              "valid": False, "reason": None, "claims": [],
              "required_states": [], "modules": [], "edited_residues": []}
    if not isinstance(policy_sha256, str) or policy_sha256 not in POLICY_REGISTRY:
        result["reason"] = "invalid_interaction_requirements"
        return result
    if not witness:
        result["reason"] = "missing_goal_evidence"
        return result
    try:
        receptor = context["receptor_chain"]
        if not isinstance(receptor, str) or not receptor:
            raise _Invalid("invalid_goal_context")
        result["ligand_chain"] = context.get("ligand_chain")
        source = context.get("source") or {}
        if not isinstance(source, Mapping):
            raise _Invalid("invalid_goal_context")
        result["parent_structure_sha256"] = source.get("sha256")
        targets = context.get("polar_targets", [])
        placements, atom_names, states, edges = {}, {}, {}, {}
        for row in rows:
            placement = row if isinstance(row, Mapping) else row[0]
            pos, aa = _integer(placement["position"]), placement["to"]
            if pos in placements or aa not in AA3:
                raise _Invalid("invalid_placements", "Repeated position or unknown amino acid")
            placements[pos] = aa
            atom_names[pos] = None if isinstance(row, Mapping) else set(row[1])
            edit = {"chain": receptor, "position": pos + 1, "aa": aa}
            if policy_sha256 == FAST_ENERGY_POLICY_SHA256 and atom_names[pos] is not None:
                edit["placement_atoms"] = sorted(atom_names[pos])
            result["edited_residues"].append(edit)
        if not placements:
            raise _Invalid("missing_placements")

        def atom(pos, name):
            ref = _ref({"chain": receptor, "position": pos + 1, "atom": name})
            if atom_names[pos] is not None and name not in atom_names[pos]:
                raise _Invalid("claimed_atom_missing_from_placement", ref)
            return ref

        def state(pos, value):
            normalized = _state(value)
            if _state_aa(normalized) != placements[pos]:
                raise _Invalid("state_amino_acid_mismatch", {"position": pos + 1, "state": value})
            if pos in states and states[pos] != normalized:
                raise _Invalid("conflicting_required_states", {"position": pos + 1,
                               "states": [states[pos], normalized]})
            states[pos] = normalized

        def target(direct):
            index = _integer(direct["target_id"])
            if index >= len(targets):
                raise _Invalid("invalid_goal_target")
            value = targets[index]
            pos = value.get("position")
            if value.get("kind") == "ligand" and pos is None:
                pos = 0  # Live-goal contract has one ligand residue in its chain.
            return value, _ref({"chain": value["chain"], "position": _integer(pos) + 1,
                                "atom": value["atom"]})

        def retained(ref):
            if (ref["chain"] == receptor and ref["position"] - 1 in placements
                    and ref["atom"] not in BACKBONE):
                raise _Invalid("mutated_goal_partner", ref)
            return ref

        def claim(a, b, kind, module):
            key = _edge(a, b)
            if key[0] == key[1]:
                raise _Invalid("self_interaction_claim")
            if key not in edges:
                edges[key] = {"id": "edge-" + str(len(edges) + 1), "kind": kind,
                              "endpoint_a": a, "endpoint_b": b, "modules": []}
                result["claims"].append(edges[key])
            edge = edges[key]
            if module["id"] not in edge["modules"]:
                edge["modules"].append(module["id"])
            if edge["id"] not in module["claim_ids"]:
                module["claim_ids"].append(edge["id"])

        def visit(evidence, scope):
            if not isinstance(evidence, Mapping):
                raise _Invalid("invalid_goal_evidence")
            if evidence.get("kind") == "composition":
                parts, used = evidence.get("modules", []), set()
                if not parts:
                    raise _Invalid("missing_goal_evidence")
                for part in parts:
                    positions = part["positions"]
                    group = {_integer(p) for p in positions}
                    if not group or len(group) != len(positions) or group & used or not group <= scope:
                        raise _Invalid("invalid_composition_positions")
                    visit(part["witness"], group)
                    used.update(group)
                if used != scope:
                    raise _Invalid("uncovered_placements")
                return
            if evidence.get("kind") == "joint_packing":
                positions = evidence.get("positions", [])
                if (evidence.get("evidence") != "net_voxel_gain" or
                        len(positions) != len(scope) or {_integer(p) for p in positions} != scope):
                    raise _Invalid("invalid_joint_packing_evidence")
                result["modules"].append({
                    "id": "module-" + str(len(result["modules"]) + 1),
                    "kind": "joint_packing", "evidence": "net_voxel_gain",
                    "positions": [p + 1 for p in sorted(scope)], "claim_ids": [],
                    "objectives": ["joint_packing"],
                    "packing_residues": [{"chain": receptor, "position": p + 1} for p in sorted(scope)],
                    "packing_mode": "joint",
                })
                return
            paired = evidence.get("kind") == "pair"
            if len(scope) != (2 if paired else 1):
                raise _Invalid("invalid_module_positions")
            pos = _integer(evidence["anchor_position"]) if paired else next(iter(scope))
            if pos not in scope:
                raise _Invalid("invalid_anchor_position")
            direct = evidence["anchor"] if paired else evidence
            label = direct["evidence"]
            module = {"id": "module-" + str(len(result["modules"]) + 1),
                      "kind": evidence.get("kind"), "evidence": label,
                      "positions": [p + 1 for p in sorted(scope)], "claim_ids": [], "objectives": []}
            result["modules"].append(module)
            if label == "polar_proximity":
                _, other = target(direct)
                state(pos, direct.get("state"))
                claim(atom(pos, direct["atom"]), retained(other), "direct", module)
            elif label == "polar_replacement_proximity":
                state(pos, direct.get("state"))
                claim(atom(pos, direct["atom"]), retained(_ref(direct["partner"])), "replacement", module)
            elif label == "sidechain_polar_removal":
                definition, old_atom = target(direct)
                if (definition["kind"] != "protein_sidechain" or
                        _residue(old_atom) != (receptor, pos + 1)):
                    raise _Invalid("invalid_removal_target")
                module["objectives"].append("polar_removal")
                module["removed_target"] = old_atom
            elif label in {"net_voxel_gain", "observed_pl_contact"}:
                module["objectives"].append("joint_packing")
                module["packing_mode"] = "anchor"
                module["packing_residues"] = [{"chain": receptor, "position": pos + 1}]
                if label == "observed_pl_contact":
                    chain = context["ligand_chain"]
                    if not isinstance(chain, str) or not chain:
                        raise _Invalid("invalid_goal_context")
                    module["packing_contact_chain"] = chain
            elif label != "requires_new_partner" or not paired:
                raise _Invalid("unsupported_goal_evidence", label)
            if paired:
                complement = evidence.get("complementary_proximity") or {}
                if complement:
                    names, required = complement["atoms"], complement["states"]
                    if len(names) != 2 or len(required) != 2:
                        raise _Invalid("invalid_pair_evidence")
                    other = next(iter(scope - {pos}))
                    state(pos, required[0])
                    state(other, required[1])
                    claim(atom(pos, names[0]), atom(other, names[1]), "pair", module)
                elif label == "requires_new_partner" or not evidence.get("requires_displacement"):
                    raise _Invalid("missing_pair_interaction_evidence")
            if module["claim_ids"]:
                module["objectives"].append("claimed_hbonds")
            if not module["objectives"]:
                raise _Invalid("missing_goal_evidence")

        visit(witness, set(placements))
        result["required_states"] = [{"chain": receptor, "position": pos + 1, "residue_type": value}
                                     for pos, value in sorted(states.items())]
        result["valid"], result["reason"] = True, "requirements_built"
    except _Invalid as exc:
        result["reason"], result["detail"] = exc.reason, exc.detail
    except (KeyError, TypeError, IndexError, ValueError) as exc:
        result["reason"], result["detail"] = "invalid_goal_evidence", str(exc)
    return result


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _residue_ref(value):
    if not isinstance(value, Mapping):
        raise _Invalid("invalid_native_pair_energy")
    ref = _ref({**value, "atom": "_residue"})
    return {"chain": ref["chain"], "position": ref["position"]}


def _pair_key(a, b):
    return tuple(sorted((_residue(a), _residue(b))))


def _check_partition(value, method):
    if (not isinstance(value, Mapping) or value.get("partition") != "sidechain_to_all"
            or value.get("method") != method):
        raise _Invalid("unverified_native_sidechain_partition")


def _check_fast_sidechain(value, a, b, placement_atoms):
    _check_partition(value, FAST_SIDECHAIN_METHOD)
    terms = value.get("weighted_terms")
    if not isinstance(terms, Mapping) or set(terms) != {"fa_atr", "fa_rep"}:
        raise _Invalid("invalid_native_sidechain_energy")
    for field in ("examined_heavy_atom_pairs", "excluded_by_countpair"):
        if field in value and (type(value[field]) is not int or value[field] < 0):
            raise _Invalid("invalid_native_countpair_counts")
    examined = value.get("examined_heavy_atom_pairs")
    excluded = value.get("excluded_by_countpair", 0)
    contact = value.get("nearest_contact")
    if examined is not None and (excluded > examined or (contact is not None and excluded == examined)):
        raise _Invalid("invalid_native_countpair_counts")
    if contact is None:
        return
    if not isinstance(contact, Mapping):
        raise _Invalid("invalid_native_sidechain_contact")
    for side, residue in (("a", a), ("b", b)):
        name = contact.get("atom_" + side)
        if not isinstance(name, str) or not name.strip() or name != name.strip():
            raise _Invalid("invalid_native_sidechain_contact")
        # PDB hydrogen names may carry a leading digit (e.g. 1HG).
        if (name.lstrip("0123456789").upper().startswith(("H", "D"))
                or str(contact.get("element_" + side, "")).strip().upper() in {"H", "D"}):
            raise _Invalid("invalid_native_sidechain_contact")
        inventory = placement_atoms.get(_residue(residue))
        # Placements supply only sidechains. The partner may be backbone.
        if inventory is not None and name not in BACKBONE and name not in inventory:
            raise _Invalid("invalid_native_sidechain_contact")


def _energy_pairs(observation, pose_id, policy_sha256, placement_atoms):
    """Read a complete sparse native graph; an absent edge then means zero.

    The graph covers short-range two-body terms. Packing uses a separately
    measured sidechain-to-all partition under the same policy.
    """
    envelope = observation.get("energy_pairs")
    if not isinstance(envelope, Mapping):
        raise _Invalid("missing_native_pair_energy")
    if envelope.get("schema") != ENERGY_SCHEMA:
        raise _Invalid("unsupported_native_pair_energy_schema")
    if envelope.get("structure_sha256") != pose_id:
        raise _Invalid("pair_energy_pose_mismatch")
    policy = POLICY_REGISTRY[policy_sha256]
    # Legacy external audits may describe their scorefunction in free text.
    # FastPhysical always records its exact identity in both locations.
    reported = observation["provenance"].get("scorefunction")
    fast = policy_sha256 == FAST_ENERGY_POLICY_SHA256
    if (fast or reported == FAST_SCOREFUNCTION) and reported != policy["scorefunction"]:
        raise _Invalid("native_pair_energy_policy_mismatch")
    optimization = observation.get("hydrogen_optimization", {})
    if isinstance(optimization, Mapping) and "scorefunction" in optimization:
        if (optimization["scorefunction"] == FAST_SCOREFUNCTION) != fast:
            raise _Invalid("native_pair_energy_policy_mismatch")
    if (envelope.get("scorefunction") != policy["scorefunction"]
            or envelope.get("decompose_bb_hb_into_pair_energies") is not True
            or envelope.get("energy_policy_sha256") != policy_sha256):
        raise _Invalid("native_pair_energy_policy_mismatch")
    weights = envelope.get("weights_sha256")
    if (not isinstance(weights, str) or len(weights) != 64
            or any(character not in "0123456789abcdef" for character in weights)):
        raise _Invalid("missing_native_pair_energy_weights")
    if (weights == FAST_WEIGHTS_SHA256) != fast:
        raise _Invalid("incomparable_native_pair_energy")
    partition = envelope.get("sidechain_partition_validation", {})
    method = policy["sidechain_method"]
    if fast and (not isinstance(partition, Mapping) or partition.get("method") != method
                 or envelope.get("sidechain_method", method) != method):
        raise _Invalid("unverified_native_sidechain_partition")
    if envelope.get("complete") is not True:
        raise _Invalid("incomplete_native_pair_energy")
    rows = envelope.get("pairs")
    if not isinstance(rows, list):
        raise _Invalid("invalid_native_pair_energy")
    residues = [_residue(_residue_ref(row)) for row in observation.get("residue_types", [])]
    if not residues or len(residues) != len(set(residues)):
        raise _Invalid("invalid_energy_residue_domain")
    residues = frozenset(residues)
    pairs = {}
    for row in rows:
        a, b = _residue_ref(row["residue_a"]), _residue_ref(row["residue_b"])
        key = _pair_key(a, b)
        if key[0] == key[1] or key in pairs:
            raise _Invalid("duplicate_or_self_native_pair_energy", [a, b])
        if not set(key) <= residues:
            raise _Invalid("unknown_energy_residue", [a, b])
        # FastPhysical attests every reported side. Legacy Etable partitions
        # are checked only when used for a packing comparison.
        if fast:
            for side in ("sidechain_a", "sidechain_b"):
                if side in row:
                    _check_fast_sidechain(row[side], a, b, placement_atoms)
        terms = row.get("weighted_terms")
        if (not _finite(row.get("weighted_total")) or not isinstance(terms, Mapping)
                or (fast and not terms.keys() <= FAST_WEIGHTS.keys())
                or not _finite(terms.get("fa_rep")) or any(not _finite(v) for v in terms.values())):
            raise _Invalid("invalid_native_pair_energy", [a, b])
        try:
            total = math.fsum(terms.values())
        except (ValueError, OverflowError):
            raise _Invalid("invalid_native_pair_energy", [a, b]) from None
        if abs(row["weighted_total"] - total) > ENERGY_TOLERANCE_REU:
            raise _Invalid("inconsistent_native_pair_energy", [a, b])
        pairs[key] = {**row, "residue_a": a, "residue_b": b}
    return envelope, pairs, residues


def _energy_context(requirements, observation, parent_observation, pose_id):
    policy_sha256 = requirements["energy_policy_sha256"]
    placement_atoms = {_residue(edit): edit["placement_atoms"] for edit in requirements["edited_residues"]
                       if "placement_atoms" in edit}
    envelope, candidate, residues = _energy_pairs(observation, pose_id, policy_sha256, placement_atoms)
    if not isinstance(parent_observation, Mapping):
        raise _Invalid("missing_parent_native_observation")
    provenance = parent_observation.get("provenance")
    if not isinstance(provenance, Mapping):
        raise _Invalid("invalid_parent_native_observation")
    parent_id = provenance.get("structure_sha256")
    if not requirements.get("parent_structure_sha256") or parent_id != requirements["parent_structure_sha256"]:
        raise _Invalid("parent_observation_pose_mismatch")
    before, parent, parent_residues = _energy_pairs(parent_observation, parent_id, policy_sha256, {})
    if envelope["weights_sha256"] != before["weights_sha256"]:
        raise _Invalid("incomparable_native_pair_energy")
    if residues != parent_residues:
        raise _Invalid("incomparable_energy_residue_domain")
    edits = {_residue(edit) for edit in requirements["edited_residues"]}
    repulsive = []
    for key in sorted(candidate):
        if not edits.intersection(key):
            continue
        after, old = candidate[key], parent.get(key)
        old_total = old["weighted_total"] if old is not None else 0.
        old_rep = old["weighted_terms"]["fa_rep"] if old is not None else 0.
        rep = after["weighted_terms"]["fa_rep"]
        unfavorable = (after["weighted_total"] > max(old_total, 0.) + ENERGY_TOLERANCE_REU
                       and rep > old_rep + ENERGY_TOLERANCE_REU)
        # Strong attraction elsewhere on a residue can mask a localized clash.
        spike = policy_sha256 == FAST_ENERGY_POLICY_SHA256 and rep >= 3.0 and rep - old_rep >= 2.0
        if unfavorable or spike:
            repulsive.append({"residue_a": after["residue_a"], "residue_b": after["residue_b"],
                              "candidate_weighted_total": after["weighted_total"],
                              "parent_weighted_total": old_total,
                              "candidate_weighted_fa_rep": after["weighted_terms"]["fa_rep"],
                              "parent_weighted_fa_rep": old_rep})
    return {"candidate": candidate, "parent": parent,
            "sidechain_method": POLICY_REGISTRY[policy_sha256]["sidechain_method"],
            "weights_sha256": envelope["weights_sha256"], "repulsive_pairs": repulsive}


def _sidechain_lj(pair, residue, method):
    side = "a" if _residue(pair["residue_a"]) == _residue(residue) else "b"
    value = pair.get("sidechain_" + side)
    if not isinstance(value, Mapping):
        raise _Invalid("missing_native_sidechain_energy")
    _check_partition(value, method)
    terms = value.get("weighted_terms")
    energy = value.get("weighted_lj")
    if (not isinstance(terms, Mapping) or not _finite(energy)
            or any(not _finite(terms.get(name)) for name in ("fa_atr", "fa_rep"))
            or abs(energy - terms["fa_atr"] - terms["fa_rep"]) > ENERGY_TOLERANCE_REU):
        raise _Invalid("invalid_native_sidechain_energy")
    return side, value


def _packing_contact(module, energy):
    """Require improvement from a declared edited SC on one favorable pair.

    This is an existential condition for a joint packing goal. Displacement
    support residues need not each improve independently. All edited pairs
    separately remain subject to the global new-repulsion policy.
    """
    residues = module.get("packing_residues")
    if not isinstance(residues, list) or not residues:
        return "missing_packing_residue_evidence", []
    allowed_chain = module.get("packing_contact_chain")
    unknown, candidates = [], []
    for residue in residues:
        key = _residue(_residue_ref(residue))
        for pair_key, pair in energy["candidate"].items():
            if key not in pair_key or pair["weighted_total"] >= -ENERGY_TOLERANCE_REU:
                continue
            other = pair_key[1] if pair_key[0] == key else pair_key[0]
            if allowed_chain is not None and other[0] != allowed_chain:
                continue
            try:
                side, measured = _sidechain_lj(pair, residue, energy["sidechain_method"])
                contact = measured.get("nearest_contact")
                if contact is None:
                    continue
                if not isinstance(contact, Mapping):
                    raise _Invalid("invalid_native_sidechain_contact")
                if contact.get("countpair_eligible") is not True:
                    raise _Invalid("packing_contact_excluded_by_count_pair")
                names = [contact.get("atom_a"), contact.get("atom_b")]
                if any(not isinstance(name, str) or not name for name in names):
                    raise _Invalid("invalid_native_sidechain_contact")
                if contact["atom_" + side] in BACKBONE:
                    raise _Invalid("packing_contact_is_backbone")
                d, radii, gap = (contact.get(name) for name in
                                 ("distance_A", "lj_radius_sum_A", "surface_gap_A"))
                if (not all(_finite(v) for v in (d, radii, gap)) or d < 0 or radii <= 0
                        or abs(d - radii - gap) > ENERGY_TOLERANCE_REU):
                    raise _Invalid("invalid_native_sidechain_contact")
                if gap > PACKING_SURFACE_GAP_A + ENERGY_TOLERANCE_REU:
                    continue
                old_pair = energy["parent"].get(pair_key)
                old_energy = 0. if old_pair is None else _sidechain_lj(
                    old_pair, residue, energy["sidechain_method"])[1]["weighted_lj"]
                value = measured["weighted_lj"]
                if value >= -ENERGY_TOLERANCE_REU or value >= old_energy - ENERGY_TOLERANCE_REU:
                    continue
                candidates.append({"packing_residue": dict(residue), "residue_a": pair["residue_a"],
                    "residue_b": pair["residue_b"], "candidate_pair_weighted_total": pair["weighted_total"],
                    "candidate_sidechain_weighted_lj": value, "parent_sidechain_weighted_lj": old_energy,
                    "candidate_sidechain_weighted_terms": dict(measured["weighted_terms"]),
                    "nearest_contact": dict(contact), "partition": measured["partition"],
                    "method": measured["method"]})
            except _Invalid as exc:
                unknown.append(exc.reason)
    if candidates:
        return None, candidates
    return (unknown[0] if unknown else "unverified_packing_sidechain_contact"), []


def _observation(observation, policy):
    """Validate the measured envelope; no chemistry is inferred from atom names."""
    if not isinstance(observation, Mapping):
        raise _Invalid("missing_native_observation")
    provenance = observation.get("provenance", {})
    if not isinstance(provenance, Mapping):
        raise _Invalid("missing_native_hbond_protocol")
    pose_id = provenance.get("structure_sha256")
    if not isinstance(pose_id, str) or not pose_id:
        raise _Invalid("missing_observation_pose_identity")
    if not policy["hbond_method_validator"](provenance.get("hbond_method")):
        raise _Invalid("missing_native_hbond_protocol")
    try:
        cutoff = float(provenance["hbond_energy_cutoff"])
    except (KeyError, TypeError, ValueError):
        raise _Invalid("missing_native_hbond_protocol") from None
    fast = policy["scorefunction"] == FAST_SCOREFUNCTION
    if not math.isfinite(cutoff) or (fast and cutoff > 0.):
        raise _Invalid("invalid_native_hbond_protocol")
    types = {}
    for row in observation.get("residue_types", []):
        ref = _ref({**row, "atom": "_residue"})
        key = _residue(ref)
        if key in types:
            raise _Invalid("duplicate_observed_residue_state", list(key))
        types[key] = _state(row["residue_type"])
    polar = {}
    for row in observation["polar_atoms"]:
        ref = _ref(row["atom"])
        if fast and type(row.get("source_present")) is not bool:
            raise _Invalid("incomplete_native_buns_observation")
        if row.get("source_present") is not True:
            continue
        if _site(ref) in polar:
            raise _Invalid("duplicate_observed_polar_atom", ref)
        if row.get("role") not in {"DONOR", "ACCEPTOR", "BOTH"}:
            raise _Invalid("invalid_observed_atom_role", ref)
        if row.get("pose_id", pose_id) != pose_id:
            raise _Invalid("mixed_pose_observation")
        polar[_site(ref)] = row
        # Some native audits attach the full Rosetta type to every polar atom.
        # A plain three-letter residue_name cannot establish a HIS microstate.
        if row.get("residue_type"):
            value = _state(row["residue_type"])
            if _residue(ref) in types and types[_residue(ref)] != value:
                raise _Invalid("conflicting_observed_residue_states", list(_residue(ref)))
            types[_residue(ref)] = value
    bonds = {}
    for bond in observation["hbonds"]:
        a, b = _ref(bond["donor"]), _ref(bond["acceptor"])
        energy = bond.get("energy")
        if bond.get("pose_id", pose_id) != pose_id:
            raise _Invalid("mixed_pose_observation")
        if not _finite(energy) or type(bond.get("qualifying")) is not bool:
            raise _Invalid("invalid_native_hbond_observation")
        if bond["qualifying"] != (energy < cutoff):
            raise _Invalid("inconsistent_native_hbond_qualification")
        if not bond["qualifying"]:
            continue
        if _site(a) not in polar or _site(b) not in polar:
            if fast:
                raise _Invalid("missing_native_hbond_endpoint")
            continue
        if (polar[_site(a)]["role"] not in {"DONOR", "BOTH"} or
                polar[_site(b)]["role"] not in {"ACCEPTOR", "BOTH"}):
            raise _Invalid("native_hbond_role_mismatch")
        bonds.setdefault(_edge(a, b), []).append(dict(bond))
    return pose_id, types, polar, bonds


def _check_fast_buns(observation, polar, bonds):
    satisfied = {site for edge in bonds for site in edge}
    if any(row["satisfied"] != (site in satisfied) for site, row in polar.items()):
        raise _Invalid("inconsistent_native_polar_satisfaction")
    metrics = observation.get("metrics", {})
    if not isinstance(metrics, Mapping):
        raise _Invalid("invalid_native_buns_observation")
    if "complex_buns" in metrics:
        count = sum(row["buried"] and not row["satisfied"] for row in polar.values())
        if type(metrics["complex_buns"]) is not int or metrics["complex_buns"] != count:
            raise _Invalid("inconsistent_native_complex_buns")


def _packing_result(packing, requirements, pose_id):
    if not isinstance(packing, Mapping):
        return "missing_joint_packing"
    if packing.get("joint") is not True:
        return "packing_not_joint"
    parent_id = requirements.get("parent_structure_sha256")
    if not parent_id or not packing.get("parent_structure_sha256") or not packing.get("candidate_structure_sha256"):
        return "unbound_packing_observation"
    if (packing["parent_structure_sha256"] != parent_id or
            packing["candidate_structure_sha256"] != pose_id):
        return "packing_pose_mismatch"
    gain = packing.get("net_voxel_gain")
    if not _finite(gain):
        return "invalid_joint_packing_measurement"
    return None if gain > 0 else "nonpositive_joint_packing_gain"


def assess(requirements, observation, parent_observation=None, packing=None):
    """Admit only goals actually observed on the same candidate pose.

    ``residue_types`` is a list of ``{chain, position, residue_type}`` with actual
    residue type names. Each qualifying H-bond record needs its finite energy;
    its boolean must agree with the native protocol's existing energy cutoff.
    Both poses must carry complete, comparable native pair-energy graphs. Exact
    polar contacts need favorable residue-pair energies, and no edited pair may
    become newly unfavorable with increased fa_rep. Packing needs joint voxel
    gain and an improved, attractive native SC LJ contact on its declared scope.
    Polar removal additionally requires a reduction of buried unsatisfied atoms.
    FastPhysical rejects any new buried unsatisfied atom or severe repulsive spike.
    These are coordinate-level observations, not affinity or fold predictions.
    """
    policy_sha256 = requirements.get("energy_policy_sha256") if isinstance(requirements, Mapping) else None
    policy = POLICY_REGISTRY.get(policy_sha256) if isinstance(policy_sha256, str) else None
    result = {"schema": "vdm.interaction_assessment.v1", "accepted": False, "reason": None,
              "verified_edges": [], "missing_edges": [], "modules": [], "required_states": [],
              "energy_policy": policy["energy_policy"] if policy else None, "energy_policy_sha256": policy_sha256,
              "qualification": "Declared goals assessed on one measured pose and reported chemical state; "
                               "hydrogen optimization is not inferred from contact qualification."}
    if policy is None:
        result["reason"] = "invalid_interaction_requirements"
        return result
    if not requirements.get("valid"):
        result["reason"] = requirements.get("reason") or "invalid_interaction_requirements"
        return result
    fast = policy_sha256 == FAST_ENERGY_POLICY_SHA256
    try:
        if requirements.get("schema") != SCHEMA or not requirements.get("modules"):
            raise _Invalid("invalid_interaction_requirements")
        result["required_states"] = requirements["required_states"]
        known_objectives = {"claimed_hbonds", "joint_packing", "polar_removal"}
        claims = {claim["id"] for claim in requirements["claims"]}
        edits = {_residue(edit) for edit in requirements["edited_residues"]}
        covered = set()
        for module in requirements["modules"]:
            objectives, references = set(module["objectives"]), set(module["claim_ids"])
            if (not objectives or not objectives <= known_objectives or not references <= claims
                    or ("claimed_hbonds" in objectives) != bool(references)):
                raise _Invalid("invalid_interaction_requirements")
            if "joint_packing" in objectives:
                packing_residues = module.get("packing_residues", [])
                selected = {_residue(_residue_ref(value)) for value in packing_residues}
                scope = {key for key in edits if key[1] in module["positions"]}
                if (not selected or not selected <= scope or len(selected) != len(packing_residues)
                        or module.get("packing_mode") not in {"anchor", "joint"}
                        or (module["packing_mode"] == "anchor" and len(selected) != 1)
                        or (module["packing_mode"] == "joint" and selected != scope)):
                    raise _Invalid("invalid_packing_residue_scope")
                if module["evidence"] == "observed_pl_contact":
                    chain = requirements.get("ligand_chain")
                    if not chain or module.get("packing_contact_chain") != chain:
                        raise _Invalid("invalid_packing_ligand_scope")
            covered.update(references)
        if covered != claims or len(claims) != len(requirements["claims"]) or not requirements["edited_residues"]:
            raise _Invalid("invalid_interaction_requirements")
        pose_id, types, polar, bonds = _observation(observation, policy)
        result["structure_sha256"] = pose_id
        result["native_protocol"] = dict(observation["provenance"])
        result["heavy_atoms_unchanged"] = observation.get("heavy_atoms_unchanged")
        result["hydrogen_optimization"] = observation.get("hydrogen_optimization")
        if observation.get("heavy_atoms_unchanged") is False:
            raise _Invalid("heavy_atoms_changed")
        if requirements.get("candidate_structure_sha256", pose_id) != pose_id:
            raise _Invalid("observation_pose_mismatch")
        for edit in requirements["edited_residues"]:
            actual = types.get(_residue(edit))
            if actual is None:
                raise _Invalid("missing_observed_residue_state", edit)
            if _state_aa(actual) != edit["aa"]:
                raise _Invalid("observed_amino_acid_mismatch", {**edit, "actual": actual})
        result["observed_states"] = [{"chain": edit["chain"], "position": edit["position"],
                                      "residue_type": types[_residue(edit)]}
                                     for edit in requirements["edited_residues"]]
        for required in requirements["required_states"]:
            actual = types.get(_residue(required))
            if actual != _state(required["residue_type"]):
                raise _Invalid("observed_state_mismatch", {**required, "actual": actual})
        verified = set()
        for claim in requirements["claims"]:
            contacts = bonds.get(_edge(claim["endpoint_a"], claim["endpoint_b"]), [])
            row = {**claim, "native_hbonds": contacts}
            if contacts:
                verified.add(claim["id"])
                result["verified_edges"].append(row)
            else:
                result["missing_edges"].append(row)
        result["declared_edges"] = len(requirements["claims"])
        failures = ["unverified_claimed_hbond"] if result["missing_edges"] else []
        energy, energy_error, energy_verified = None, None, set()
        energy_failures, claimed_pairs = [], []
        try:
            energy = _energy_context(requirements, observation, parent_observation, pose_id)
            if energy["repulsive_pairs"]:
                # Report the clash before its downstream packing failure, while
                # preserving legacy failure ordering for external observations.
                if fast:
                    failures.append("new_unfavorable_repulsive_pair")
                else:
                    energy_failures.append("new_unfavorable_repulsive_pair")
            for claim in requirements["claims"]:
                key = _pair_key(claim["endpoint_a"], claim["endpoint_b"])
                measured = energy["candidate"].get(key)
                value = measured["weighted_total"] if measured is not None else 0.
                favorable = value < -ENERGY_TOLERANCE_REU
                if favorable:
                    energy_verified.add(claim["id"])
                claimed_pairs.append({"claim_id": claim["id"], "residue_a": {
                    "chain": key[0][0], "position": key[0][1]}, "residue_b": {
                    "chain": key[1][0], "position": key[1][1]},
                    "candidate_weighted_total": value, "favorable": favorable,
                    "native_edge_present": measured is not None})
            result["native_pair_energy"] = {
                "energy_policy_sha256": policy_sha256,
                "weights_sha256": energy["weights_sha256"],
                "candidate_structure_sha256": pose_id,
                "parent_structure_sha256": requirements["parent_structure_sha256"],
                "candidate_and_parent_complete": True,
                "new_unfavorable_repulsive_pairs": energy["repulsive_pairs"],
                "claimed_pairs": claimed_pairs,
            }
        except _Invalid as exc:
            energy_error = exc.reason
            result["native_pair_energy_error"] = {"reason": exc.reason, "detail": exc.detail}
            energy_failures.append(energy_error)
        # ``verified_edges`` retains its HBondSet meaning for audit consumers;
        # acceptance additionally requires this separately recorded pair gate.
        for edge in result["verified_edges"]:
            edge["pair_energy_verified"] = edge["id"] in energy_verified
        delta, parent_polar, audit_error = None, None, None
        if fast or any("polar_removal" in m["objectives"] for m in requirements["modules"]):
            if parent_observation is None:
                audit_error = "missing_parent_native_observation"
            else:
                try:
                    parent_id, _, parent_polar, parent_bonds = _observation(parent_observation, policy)
                    if not requirements.get("parent_structure_sha256") or parent_id != requirements["parent_structure_sha256"]:
                        raise _Invalid("parent_observation_pose_mismatch")
                    if any(type(row.get(key)) is not bool for rows in (parent_polar, polar)
                           for row in rows.values() for key in ("buried", "satisfied", "interface")):
                        raise _Invalid("incomplete_native_buns_observation")
                    if fast:
                        _check_fast_buns(observation, polar, bonds)
                        _check_fast_buns(parent_observation, parent_polar, parent_bonds)
                    result["audit_delta"] = compare_audits(parent_observation, observation)
                    delta = result["audit_delta"]["complex"]
                except _Invalid as exc:
                    audit_error = exc.reason
                except (KeyError, TypeError, ValueError):
                    audit_error = "incomparable_parent_native_observation"
        for module in requirements["modules"]:
            errors, packing_contacts = [], []
            if not set(module["claim_ids"]) <= verified:
                errors.append("unverified_claimed_hbond")
            if "joint_packing" in module["objectives"]:
                error = _packing_result(packing, requirements, pose_id)
                if error is None:
                    if energy is None:
                        error = energy_error
                    else:
                        error, packing_contacts = _packing_contact(module, energy)
                if error:
                    errors.append(error)
            if "polar_removal" in module["objectives"]:
                error = audit_error
                if error is None:
                    ref = module["removed_target"]
                    old = parent_polar.get(_site(ref))
                    if old is None or old.get("buried") is not True or old.get("satisfied") is not False:
                        error = "removal_target_not_native_buns"
                    elif any(site[:2] == _residue(ref) and site[2] not in BACKBONE for site in polar):
                        error = "sidechain_polar_removal_not_observed"
                    elif delta["net_buns_reduction"] <= 0:
                        error = "nonpositive_native_buns_reduction"
                if error:
                    errors.append(error)
            if module["claim_ids"]:
                if energy is None:
                    errors.append(energy_error)
                elif not set(module["claim_ids"]) <= energy_verified:
                    errors.append("unfavorable_claimed_residue_pair")
            result["modules"].append({"id": module["id"], "objectives": module["objectives"],
                                      "accepted": not errors, "reasons": list(dict.fromkeys(errors)),
                                      "packing_contacts": packing_contacts})
            failures.extend(errors)
        failures.extend(energy_failures)
        if fast:
            if audit_error:
                failures.append(audit_error)
            elif delta["new_unsatisfied"]:
                failures.append("new_buried_unsatisfied_atoms")
        result["failures"] = list(dict.fromkeys(failures))
        result["accepted"] = not failures
        result["reason"] = failures[0] if failures else "verified_declared_goals"
        if delta is not None:
            result["native_buns_delta"] = delta
        if isinstance(packing, Mapping):
            result["joint_packing"] = dict(packing)
    except _Invalid as exc:
        result["reason"], result["detail"] = exc.reason, exc.detail
    except (KeyError, TypeError, IndexError, ValueError) as exc:
        result["reason"], result["detail"] = "invalid_native_observation", str(exc)
    return result
