"""Evidence comparisons for vdM proposals; no inferred energies or ranking weights.

Atom audits use the existing Astrolabe interface-audit JSON contract. This module
only compares measured observations and never recomputes Rosetta chemistry.
"""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping

from .state import digest


BACKBONE = frozenset({"N", "CA", "C", "O", "OXT"})
AUDIT_PROTOCOL_FIELDS = (
    "burial_definition", "buried_sasa_cutoff", "hbond_energy_cutoff",
    "hbond_method", "interface_definition", "interface_distance",
    "pair_energy_method", "polar_role_definition", "residue_identity",
    "sasa_method", "sasa_probe_radius", "satisfaction_definition",
    "scorefunction", "source_chain_namespace", "extra_residue_params",
    "pyrosetta_version", "decompose_bb_hb_into_pair_energies", "shape_method",
)
FUNNEL_STAGES = (
    "raw_hits", "unique_observations", "unique_placements", "feasible_placements",
    "unique_sequences", "evaluated_proposals", "improved_proposals",
)


def model_input_identity(model_input: Mapping) -> str:
    """Hash the *actual* downstream input, including seeds, templates and config.

    The caller must pass its complete scientific model input. Paths should be
    replaced by content references by that caller if the model dereferences them.
    No vdM provenance is added and no input fields are silently discarded here.
    """
    if not isinstance(model_input, Mapping) or not model_input:
        raise ValueError("A nonempty actual model input is required")
    return digest(dict(model_input))


def proposal_identity(sequence, *, receptor_chain, edits=(), model_input=None):
    """Keep sequence, selected placements, observations and model input separate."""
    observations, hits, placements = set(), set(), set()
    for edit in edits:
        source = edit.get("source_provenance", {})
        # These are producer IDs, not independent PDB or homolog counts.
        if "bank_source_id" in edit:
            observations.add((source.get("bank"), edit["bank_source_id"]))
        if "descriptor_hit_id" in edit:
            hits.add(str(edit["descriptor_hit_id"]))
        if edit.get("placement_path"):
            placements.add(edit["placement_path"])
    return {
        "sequence": digest({receptor_chain: sequence}),
        "selected_source_records": [list(x) for x in sorted(observations, key=repr)],
        "descriptor_hits": sorted(hits) if hits else None,
        "selected_placements": sorted(placements),
        "model_input": None if model_input is None else model_input_identity(model_input),
        "qualification": "Source record aliases are not independent natural-source support. "
                         "Sequence equality alone does not establish equal model inputs.",
    }


def candidate_funnel(**counts):
    """Unmeasured stages stay null. Different identity domains need not be monotone."""
    unknown = counts.keys() - set(FUNNEL_STAGES)
    if unknown:
        raise ValueError(f"Unknown funnel stages: {sorted(unknown)}")
    result = {key: counts.get(key) for key in FUNNEL_STAGES}
    for key, value in result.items():
        if value is not None and (type(value) is not int or value < 0):
            raise ValueError(f"{key} must be a nonnegative integer or null")
    if (result["improved_proposals"] is not None and result["evaluated_proposals"] is not None
            and result["improved_proposals"] > result["evaluated_proposals"]):
        raise ValueError("Improved proposals exceed evaluated proposals")
    return result


def _atom_site(atom):
    return atom["chain"], atom["position"], atom["atom"]


def _polar_atoms(audit):
    result = {}
    for row in audit["polar_atoms"]:
        if not row["source_present"]:
            continue
        site = _atom_site(row["atom"])
        # A GLN NE2 and a HIS NE2 at the same position are different atoms.
        identity = (*site, "" if site[2] in BACKBONE else row["residue_name"], row["role"])
        if identity in result:
            raise ValueError(f"Duplicate polar atom in audit: {identity}")
        result[identity] = row
    return result


def _audit_protocol(audit):
    provenance = audit.get("provenance", {})
    missing = [key for key in AUDIT_PROTOCOL_FIELDS if provenance.get(key) is None]
    if missing:
        raise ValueError(f"Audit protocol evidence is missing: {', '.join(missing)}")
    if not audit.get("binder_chains") or not audit.get("target_chains"):
        raise ValueError("Audit chain-group evidence is required")
    return {"parameters": {key: provenance.get(key) for key in AUDIT_PROTOCOL_FIELDS},
            "binder_chains": audit.get("binder_chains"),
            "target_chains": audit.get("target_chains")}


def _hbonds(audit, polar):
    sites = {_atom_site(row["atom"]): identity for identity, row in polar.items()}
    result = set()
    for bond in audit["hbonds"]:
        if not bond["qualifying"]:
            continue
        donor, acceptor = _atom_site(bond["donor"]), _atom_site(bond["acceptor"])
        if donor in sites and acceptor in sites:
            # Multiple donor hydrogens to the same acceptor count as one contact.
            result.add((sites[donor], sites[acceptor]))
    return result


def _unsatisfied_delta(before, after, *, interface_only):
    def unsatisfied(rows):
        return {key for key, row in rows.items() if row["buried"] and not row["satisfied"]
                and (not interface_only or row["interface"])}

    old, new = unsatisfied(before), unsatisfied(after)
    lost = old - new
    satisfied = {key for key in lost if key in after and after[key]["satisfied"]}
    removed = {key for key in lost if key not in after}
    exposed = {key for key in lost if key in after and not after[key]["satisfied"]
               and not after[key]["buried"]}
    left_scope = lost - satisfied - removed - exposed
    return {
        "parent_buns": len(old), "child_buns": len(new),
        "net_buns_reduction": len(old) - len(new),
        "repaired_by_hbond": sorted(satisfied), "removed_polar_atoms": sorted(removed),
        "exposed_polar_atoms": sorted(exposed), "left_interface_scope": sorted(left_scope),
        "new_unsatisfied": sorted(new - old), "retained_unsatisfied": sorted(old & new),
    }


def compare_audits(parent, child):
    """Compare actual observations using the same audit parameters and chain groups.

    Positive net_buns_reduction means fewer buried unsatisfied atoms. Removal,
    exposure, an interface-scope change and an added H bond remain distinct.
    """
    protocol = _audit_protocol(parent)
    if protocol != _audit_protocol(child):
        raise ValueError("Parent and child audit protocols or chain groups differ")
    if not parent.get("provenance") or not child.get("provenance"):
        raise ValueError("Audit method provenance is required for a paired comparison")
    before, after = _polar_atoms(parent), _polar_atoms(child)
    old_contacts, new_contacts = _hbonds(parent, before), _hbonds(child, after)
    numeric = {}
    for key in sorted(parent.get("metrics", {}).keys() & child.get("metrics", {}).keys()):
        a, b = parent["metrics"][key], child["metrics"][key]
        if (isinstance(a, (int, float)) and not isinstance(a, bool)
                and isinstance(b, (int, float)) and not isinstance(b, bool)
                and math.isfinite(a) and math.isfinite(b)):
            numeric[key] = {"parent": a, "child": b, "child_minus_parent": b - a}
    return {
        "protocol_sha256": digest(protocol),
        "parent_structure_sha256": parent["provenance"].get("structure_sha256"),
        "child_structure_sha256": child["provenance"].get("structure_sha256"),
        "interface": _unsatisfied_delta(before, after, interface_only=True),
        "complex": _unsatisfied_delta(before, after, interface_only=False),
        "hbonds": {"gained": sorted(new_contacts - old_contacts),
                   "lost": sorted(old_contacts - new_contacts),
                   "retained_count": len(old_contacts & new_contacts)},
        "metrics": numeric,
        "inventory_scope": "Reported source-present polar atoms; complete-complex coverage is not inferred. "
                           "The complex field includes reported atoms outside the interface scope.",
        "qualification": "Atom-audit delta at measured coordinates and declared protonation; "
                         "neither a binding free energy nor a structure-prediction confidence.",
    }


def proposal_delta(parent, preview, predicted=None, *, packing=None, evaluator=None):
    """Link parent → preview → prediction without relabeling missing evidence."""
    pv = compare_audits(parent, preview)
    result = {"parent_to_preview": pv, "parent_to_predicted": None,
              "preview_to_predicted": None, "preview_repairs_retained_after_prediction": None,
              "packing": packing, "evaluator": evaluator}
    if predicted is not None:
        pp = compare_audits(parent, predicted)
        result["parent_to_predicted"] = pp
        result["preview_to_predicted"] = compare_audits(preview, predicted)
        proposed = {tuple(x) for x in pv["interface"]["repaired_by_hbond"]}
        retained = {tuple(x) for x in pp["interface"]["repaired_by_hbond"]}
        result["preview_repairs_retained_after_prediction"] = {
            "preview_count": len(proposed), "retained_count": len(proposed & retained),
            "lost": sorted(proposed - retained),
        }
    return result


def sampling_summary(records):
    """Aggregate attempts, including failures; do not call geometry an improvement."""
    rows = list(records)
    if any(r.get("evaluated") and not r.get("model_input_id") for r in rows):
        raise ValueError("Evaluated rows require the actual model_input_id")
    successes = [r for r in rows if r.get("success")]
    sequence_keys = {r["identity"]["sequence"] for r in successes}
    by_cache = {}
    for state in ("built", "reused", "unknown"):
        chosen = [r for r in rows if r.get("cache_state", "unknown") == state]
        if chosen:
            wall = sum(r["seconds"] for r in chosen)
            by_cache[state] = {"attempts": len(chosen), "successes": sum(bool(r.get("success")) for r in chosen),
                               "seconds": wall, "seconds_per_attempt": wall / len(chosen)}
    positions = Counter(str(edit["position"]) for row in successes for edit in row["edits"])
    substitutions = {(edit["position"], edit["to"]) for row in successes for edit in row["edits"]}
    evals = {r["model_input_id"] for r in rows if r.get("evaluated") and r.get("model_input_id")}
    improvements = {r["model_input_id"] for r in rows if r.get("evaluated") and r.get("improved")
                    and r.get("model_input_id")}
    any_evaluation = any(r.get("evaluated") for r in rows)
    seconds = sum(r["seconds"] for r in rows)
    return {
        "attempts": len(rows), "successful_proposals": len(successes),
        "failures": dict(Counter(r.get("reason", "unknown") for r in rows if not r.get("success"))),
        "unique_sequences": len(sequence_keys), "duplicate_sequences": len(successes) - len(sequence_keys),
        "actual_edits": dict(Counter(str(len(r["edits"])) for r in successes)),
        "distinct_positions": len(positions), "position_frequency": dict(positions),
        "distinct_substitutions": len(substitutions), "cache_groups": by_cache,
        "sampling_seconds": seconds,
        "unique_sequences_per_sampling_second": len(sequence_keys) / seconds if seconds else None,
        "funnel": candidate_funnel(unique_sequences=len(sequence_keys),
                                   evaluated_proposals=len(evals) if any_evaluation else None,
                                   improved_proposals=len(improvements) if any_evaluation else None),
        "qualification": "Sampling timings exclude post-run bank census and quality audit. "
                         "Evaluation and physical improvement remain unmeasured until linked results exist.",
    }
