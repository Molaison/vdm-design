"""Explicit synthetic energy observations for non-energy contract regressions.

These values isolate bookkeeping and search behavior. They are not measurements
of the archived structures or predictions for the toy placement coordinates.
"""
from copy import deepcopy
from itertools import combinations

from vdm_design.interaction_contract import ENERGY_POLICY_SHA256, ENERGY_SCHEMA, assess


def residue(position, chain="A"):
    return {"chain": chain, "position": position}


def sidechain(*, atr=-2., rep=.5, atom_a="CB", atom_b="CB", gap=0., contact=True):
    return {"partition": "sidechain_to_all",
            "method": "native Etable ci_2b_sc_sc + partner_bb_to_sc",
            "weighted_terms": {"fa_atr": atr, "fa_rep": rep}, "weighted_lj": atr + rep,
            "nearest_contact": {"atom_a": atom_a, "atom_b": atom_b, "distance_A": 3.4 + gap,
                                "lj_radius_sum_A": 3.4, "surface_gap_A": gap,
                                "countpair_eligible": True} if contact else None}


def pair_energy(a, b, *, total=-2., rep=.5, sc_a=None, sc_b=None):
    result = {"residue_a": a, "residue_b": b, "weighted_total": total,
              "weighted_terms": {"fa_atr": total - rep, "fa_rep": rep}}
    if sc_a is not None:
        result["sidechain_a"] = sc_a
    if sc_b is not None:
        result["sidechain_b"] = sc_b
    return result


def energy_observation(observation, pairs=()):
    observation["energy_pairs"] = {
        "schema": ENERGY_SCHEMA, "structure_sha256": observation["provenance"]["structure_sha256"],
        "scorefunction": "ref2015", "weights_sha256": "a" * 64,
        "energy_policy_sha256": ENERGY_POLICY_SHA256,
        "decompose_bb_hb_into_pair_energies": True, "complete": True, "pairs": list(pairs)}
    return observation


def favorable_energy_context(observation, parent=None, *, parent_sha=None):
    """Add controlled favorable pair terms and return a comparable parent."""
    known = {(row["chain"], row["position"]) for row in observation["residue_types"]}
    for atom in observation["polar_atoms"]:
        ref = atom["atom"]
        key = ref["chain"], ref["position"]
        if key not in known:
            observation["residue_types"].append({"chain": key[0], "position": key[1],
                                                  "residue_type": atom["residue_name"]})
            known.add(key)
    refs = [residue(position, chain) for chain, position in sorted(known)]
    energy_observation(observation, [pair_energy(a, b, sc_a=sidechain(), sc_b=sidechain())
                                     for a, b in combinations(refs, 2)])
    if parent is None:
        parent = deepcopy(observation)
        parent["provenance"]["structure_sha256"] = parent_sha
    energy_observation(parent, [pair_energy(a, b, total=0., sc_a=sidechain(atr=-.5, contact=False),
                                           sc_b=sidechain(atr=-.5, contact=False))
                                for a, b in combinations(refs, 2)])
    return parent


def assess_with_favorable_energy(requirements, observation, parent=None, *, packing=None):
    parent = favorable_energy_context(observation, parent,
                                      parent_sha=requirements["parent_structure_sha256"])
    return assess(requirements, observation, parent, packing)
