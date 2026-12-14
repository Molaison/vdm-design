"""Native pair/SC policy regressions with explicit controlled energy records.

HBondSet alone can pass a pose with a repulsive residue pair. These tests isolate
the new pair-level policy; the numeric records are fixtures, not new native
measurements or whole-pose folding/binding-energy estimates.
"""
from copy import deepcopy

import pytest

from vdm_design.interaction_contract import ENERGY_TOLERANCE_REU, assess, build_requirements
from energy_fixtures import energy_observation, pair_energy, residue, sidechain
from test_interaction_contract import PARENT, audit, bond, context, packing_observation, polar, ref, row, target


def observations(*, polar_claim=True, edits=((1, "SER"),)):
    states = list(edits) + [(p, aa) for p, aa in ((2, "ASP"), (3, "TYR"), (4, "ALA"))
                           if p not in {p for p, _ in edits}]
    child = audit([polar(1, "OG", "SER", "BOTH"), polar(2, "OD1", "ASP", "ACCEPTOR")]
                  if polar_claim else [],
                  [bond(ref(1, "OG"), ref(2, "OD1"), energy=-.14102900591069797)]
                  if polar_claim else [], states)
    child["residue_types"].append({"chain": "B", "position": 1, "residue_type": "LIG"})
    parent = audit(states=[(p, "ALA" if p == 1 else aa) for p, aa in states], structure=PARENT)
    parent["residue_types"].append({"chain": "B", "position": 1, "residue_type": "LIG"})
    energy_observation(child, [pair_energy(residue(1), residue(2))])
    energy_observation(parent)
    return child, parent


def polar_case():
    req = build_requirements([row(1, "S", "CB", "OG")], {
        "kind": "protein", "evidence": "polar_proximity", "atom": "OG",
        "state": "SER", "target_id": 0}, context(target(2, "OD1")))
    child, parent = observations()
    return req, child, parent


def packing_case(*, kind="cavity", joint=False):
    rows = [row(1, "V", "CB", "CG1", "CG2")]
    witness = {"kind": kind, "evidence": "observed_pl_contact" if kind == "protein_ligand" else "net_voxel_gain"}
    if joint:
        rows.append(row(2, "A", "CB"))
        witness = {"kind": "joint_packing", "evidence": "net_voxel_gain", "positions": [0, 1]}
    req = build_requirements(rows, witness, context())
    child, parent = observations(polar_claim=False, edits=((1, "VAL"), (2, "ALA")))
    child["energy_pairs"]["pairs"] = [pair_energy(residue(1), residue(2), sc_a=sidechain())]
    return req, child, parent


@pytest.mark.parametrize("total", [0., 1., 10.16])
def test_exact_qualifying_hbond_does_not_excuse_unfavorable_claimed_pair(total):
    req, child, parent = polar_case()
    child["energy_pairs"]["pairs"][0] = pair_energy(residue(1), residue(2), total=total)
    decision = assess(req, child, parent)
    assert not decision["accepted"]
    assert "unfavorable_claimed_residue_pair" in decision["failures"]
    assert len(decision["verified_edges"]) == 1  # The measured HB itself still exists.
    assert decision["verified_edges"][0]["pair_energy_verified"] is False


def test_a_different_negative_pair_cannot_substitute_for_the_claimed_pair():
    req, child, parent = polar_case()
    child["energy_pairs"]["pairs"] = [pair_energy(residue(1), residue(2), total=.1),
                                        pair_energy(residue(1), residue(3), total=-10.)]
    assert "unfavorable_claimed_residue_pair" in assess(req, child, parent)["failures"]


def test_unclaimed_new_repulsive_neighbor_rejects_an_otherwise_qualified_polar_goal():
    req, child, parent = polar_case()
    child["energy_pairs"]["pairs"].append(pair_energy(residue(1), residue(3), total=39.41, rep=50.))
    parent["energy_pairs"]["pairs"].append(pair_energy(residue(1), residue(3), total=-3.43, rep=.5))
    decision = assess(req, child, parent)
    assert decision["reason"] == "new_unfavorable_repulsive_pair"
    assert decision["verified_edges"][0]["pair_energy_verified"]
    assert decision["native_pair_energy"]["new_unfavorable_repulsive_pairs"][0]["residue_b"] == residue(3)


@pytest.mark.parametrize("old_total,new_total,old_rep,new_rep,accepted", [
    (5., 5., 10., 10., True),       # An unchanged parent burden is retained.
    (5., 4., 10., 12., True),       # The pair improved despite higher fa_rep.
    (5., 6., 10., 10., True),       # This policy is specifically new repulsion.
    (5., 6., 10., 10.1, False),
    (-3., -1., 1., 20., True),      # The pair is still favorable.
])
def test_repulsive_gate_uses_the_specified_parent_baseline(old_total, new_total, old_rep, new_rep, accepted):
    req, child, parent = polar_case()
    child["energy_pairs"]["pairs"].append(pair_energy(residue(1), residue(3), total=new_total, rep=new_rep))
    parent["energy_pairs"]["pairs"].append(pair_energy(residue(1), residue(3), total=old_total, rep=old_rep))
    assert assess(req, child, parent)["accepted"] is accepted


def test_unchanged_residue_pairs_and_whole_pose_energy_are_not_a_new_gate():
    req, child, parent = polar_case()
    child["energy_pairs"]["pairs"].append(pair_energy(residue(3), residue(4), total=100., rep=200.))
    child["hydrogen_optimization"] = {"ref2015_after": 1000.}
    parent["hydrogen_optimization"] = {"ref2015_after": -1000.}
    assert assess(req, child, parent)["accepted"]


def test_absent_parent_edge_is_zero_only_for_a_complete_graph():
    req, child, parent = polar_case()
    child["energy_pairs"]["pairs"].append(pair_energy(residue(1), residue(3), total=1., rep=2.))
    decision = assess(req, child, parent)
    assert decision["reason"] == "new_unfavorable_repulsive_pair"
    assert decision["native_pair_energy"]["new_unfavorable_repulsive_pairs"][0]["parent_weighted_total"] == 0.
    parent["energy_pairs"]["complete"] = False
    assert assess(req, child, parent)["reason"] == "incomplete_native_pair_energy"


@pytest.mark.parametrize("damage,reason", [
    ("missing_child", "missing_native_pair_energy"),
    ("missing_parent", "missing_parent_native_observation"),
    ("wrong_pose", "pair_energy_pose_mismatch"),
    ("old_policy", "native_pair_energy_policy_mismatch"),
    ("different_weights", "incomparable_native_pair_energy"),
    ("nonfinite", "invalid_native_pair_energy"),
    ("mismatched_total", "inconsistent_native_pair_energy"),
    ("duplicate", "duplicate_or_self_native_pair_energy"),
    ("unknown_residue", "unknown_energy_residue"),
])
def test_missing_or_incomparable_native_energy_evidence_fails_closed(damage, reason):
    req, child, parent = polar_case()
    if damage == "missing_child":
        child.pop("energy_pairs")
    elif damage == "missing_parent":
        parent = None
    elif damage == "wrong_pose":
        child["energy_pairs"]["structure_sha256"] = "wrong-pose"
    elif damage == "old_policy":
        child["energy_pairs"]["energy_policy_sha256"] = "0" * 64
    elif damage == "different_weights":
        parent["energy_pairs"]["weights_sha256"] = "b" * 64
    elif damage == "nonfinite":
        child["energy_pairs"]["pairs"][0]["weighted_total"] = float("nan")
    elif damage == "mismatched_total":
        child["energy_pairs"]["pairs"][0]["weighted_terms"] = {"fa_atr": 0., "fa_rep": 50.}
    elif damage == "duplicate":
        child["energy_pairs"]["pairs"].append(pair_energy(residue(2), residue(1)))
    else:
        child["energy_pairs"]["pairs"].append(pair_energy(residue(1), residue(999)))
    decision = assess(req, child, parent)
    assert not decision["accepted"] and decision["reason"] == reason


def test_only_numerical_tolerance_is_used_near_the_zero_boundary():
    req, child, parent = polar_case()
    child["energy_pairs"]["pairs"][0] = pair_energy(residue(1), residue(2), total=-ENERGY_TOLERANCE_REU / 2)
    assert not assess(req, child, parent)["accepted"]
    child["energy_pairs"]["pairs"][0] = pair_energy(residue(1), residue(2), total=-2 * ENERGY_TOLERANCE_REU)
    assert assess(req, child, parent)["accepted"]


def test_packing_passes_with_joint_gain_and_an_actual_improved_sidechain_contact():
    req, child, parent = packing_case()
    decision = assess(req, child, parent, packing_observation(1))
    assert decision["accepted"]
    contact = decision["modules"][0]["packing_contacts"][0]
    assert contact["packing_residue"] == residue(1)
    assert contact["candidate_sidechain_weighted_lj"] < contact["parent_sidechain_weighted_lj"] == 0.


@pytest.mark.parametrize("sc_lj,old_sc_lj,pair_total", [(0., 0., -10.), (.2, 0., -10.),
                                                        (-1., -2., -10.), (-2., 0., 1.)])
def test_old_backbone_energy_or_nonimproving_sc_cannot_certify_new_packing(sc_lj, old_sc_lj, pair_total):
    req, child, parent = packing_case()
    child["energy_pairs"]["pairs"] = [pair_energy(residue(1), residue(2), total=pair_total,
                                                   sc_a=sidechain(atr=sc_lj - .5))]
    parent["energy_pairs"]["pairs"] = [pair_energy(residue(1), residue(2), total=0.,
                                                    sc_a=sidechain(atr=old_sc_lj - .5))]
    assert not assess(req, child, parent, packing_observation(10))["accepted"]


def test_an_existing_parent_edge_without_sc_measurement_is_unknown_not_zero():
    req, child, parent = packing_case()
    parent["energy_pairs"]["pairs"] = [pair_energy(residue(1), residue(2), total=0.)]
    decision = assess(req, child, parent, packing_observation(1))
    assert decision["reason"] == "missing_native_sidechain_energy"


def test_single_anchor_cannot_borrow_another_sc_but_joint_goal_can_use_cooperative_support():
    req, child, parent = packing_case()
    child["energy_pairs"]["pairs"][0].update(sidechain_a=sidechain(atr=-.5), sidechain_b=sidechain())
    assert not assess(req, child, parent, packing_observation(1))["accepted"]
    joint, _, _ = packing_case(joint=True)
    decision = assess(joint, child, parent, packing_observation(1))
    assert decision["accepted"]
    assert decision["modules"][0]["packing_contacts"][0]["packing_residue"] == residue(2)


def test_observed_pl_goal_requires_an_actual_ligand_contact():
    req, child, parent = packing_case(kind="protein_ligand")
    assert not assess(req, child, parent, packing_observation(1))["accepted"]
    child["energy_pairs"]["pairs"].append(pair_energy(residue(1), residue(1, "B"), sc_a=sidechain(atom_b="C1")))
    assert assess(req, child, parent, packing_observation(1))["accepted"]


@pytest.mark.parametrize("gap,accepted", [(.5, True), (.5001, False)])
def test_packing_near_contact_is_bound_to_the_declared_native_radius_gap(gap, accepted):
    req, child, parent = packing_case()
    child["energy_pairs"]["pairs"][0]["sidechain_a"] = sidechain(gap=gap)
    assert assess(req, child, parent, packing_observation(1))["accepted"] is accepted


def test_sidechain_b_contact_orientation_is_not_confused_with_partner_backbone():
    req, child, parent = packing_case()
    child["energy_pairs"]["pairs"] = [pair_energy(residue(2), residue(1),
                                                  sc_b=sidechain(atom_a="N", atom_b="CB"))]
    assert assess(req, child, parent, packing_observation(1))["accepted"]
    child["energy_pairs"]["pairs"][0]["sidechain_b"]["nearest_contact"].update(atom_a="CB", atom_b="N")
    assert assess(req, child, parent, packing_observation(1))["reason"] == "packing_contact_is_backbone"


@pytest.mark.parametrize("damage,reason", [("generic_partition", "unverified_native_sidechain_partition"),
    ("mismatched_lj", "invalid_native_sidechain_energy"), ("wrong_gap", "invalid_native_sidechain_contact"),
    ("no_contact", "unverified_packing_sidechain_contact")])
def test_packing_needs_the_measured_partition_and_consistent_contact(damage, reason):
    req, child, parent = packing_case()
    measured = child["energy_pairs"]["pairs"][0]["sidechain_a"]
    if damage == "generic_partition":
        measured["method"] = "generic sc_sc that may include backbone"
    elif damage == "mismatched_lj":
        measured["weighted_lj"] -= 1
    elif damage == "wrong_gap":
        measured["nearest_contact"]["surface_gap_A"] = -1.
    else:
        measured["nearest_contact"] = None
    assert assess(req, child, parent, packing_observation(1))["reason"] == reason


def test_packing_scope_cannot_be_reassigned_to_an_unedited_or_wrong_chain_residue():
    req, child, parent = packing_case()
    req["modules"][0]["packing_residues"] = [residue(2)]
    assert assess(req, child, parent, packing_observation(1))["reason"] == "invalid_packing_residue_scope"
    req, child, parent = packing_case(kind="protein_ligand")
    req["modules"][0]["packing_contact_chain"] = "A"
    assert assess(req, child, parent, packing_observation(1))["reason"] == "invalid_packing_ligand_scope"


@pytest.mark.parametrize("eligible", [False, None])
def test_excluded_or_unverified_covalent_neighbor_cannot_certify_packing(eligible):
    req, child, parent = packing_case()
    contact = child["energy_pairs"]["pairs"][0]["sidechain_a"]["nearest_contact"]
    if eligible is None:
        contact.pop("countpair_eligible")
    else:
        contact["countpair_eligible"] = eligible
    decision = assess(req, child, parent, packing_observation(1))
    assert decision["reason"] == "packing_contact_excluded_by_count_pair"
