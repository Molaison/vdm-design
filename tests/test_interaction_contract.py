"""Regression projections of the three gpcr101 archived proposals, plus policy tests.

Archive: native-benchmark/composition-4/natural/gpcr101, parent 0, steps 1–3.
The eight atom pairs/distances and three qualifying contacts below were read from
records.jsonl + quality/step-{1,2,3}.json. Contact absence is an observation from
that fixed-coordinate audit, not proof that hydrogen reorientation cannot help.
Evidence manifest: vdm-interaction-evidence.json, SHA256
0ea6bed13e37f52739d197ca1be96ca5170348dbcaf4354c86fba8324dd2abea.
Only contact/state fields needed by this contract are projected; these fixtures
are not whole native audits or a sample of the full candidate bank.
"""
from copy import deepcopy

import pytest

from vdm_design.diagnostics import AUDIT_PROTOCOL_FIELDS
from vdm_design.interaction_contract import assess, build_requirements, same_goal_intent
from energy_fixtures import assess_with_favorable_energy, favorable_energy_context


PARENT = "0764e2f0de501d40381d37844b5232bec9dfa338abdc82273deae4537aaf1d9b"
CHILD = "e" * 64


def ref(pos, atom, chain="A"):
    return {"chain": chain, "position": pos, "atom": atom}


def row(pos, aa, *atoms):
    return ({"position": pos - 1, "to": aa}, atoms, (), ())


def target(pos, atom, *, chain="A", kind="protein_sidechain"):
    return {"chain": chain, "position": None if kind == "ligand" else pos - 1,
            "atom": atom, "kind": kind}


def context(*targets):
    return {"receptor_chain": "A", "ligand_chain": "B", "polar_targets": list(targets),
            "source": {"sha256": PARENT}}


def polar(pos, name, residue, role, *, satisfied=False, buried=True, chain="A"):
    return {"atom": ref(pos, name, chain), "source_present": True, "residue_name": residue,
            "role": role, "buried": buried, "satisfied": satisfied, "interface": True}


def bond(donor, acceptor, energy=-1., hydrogen="H"):
    return {"donor": donor, "acceptor": acceptor, "energy": energy, "qualifying": energy < 0,
            "hydrogen": {**donor, "atom": hydrogen}}


def audit(atoms=(), bonds=(), states=(), *, structure=CHILD):
    return {"polar_atoms": list(atoms), "hbonds": list(bonds), "residue_types": [
                {"chain": "A", "position": pos, "residue_type": state} for pos, state in states],
            "binder_chains": ["A"], "target_chains": ["B"],
            "provenance": {**dict.fromkeys(AUDIT_PROTOCOL_FIELDS, "fixed-test"),
                           "hbond_method": "Rosetta HBondSet", "hbond_energy_cutoff": "0.0",
                           "structure_sha256": structure}}


def pair(pos, direct, atoms, states, *, distance=None):
    return {"kind": "pair", "anchor_kind": "protein", "anchor_position": pos - 1,
            "anchor": direct, "complementary_proximity": {
                "atoms": atoms, "states": states, "distance_A": distance},
            "requires_displacement": False}


def composed(*parts):
    return {"kind": "composition", "modules": [
        {"positions": [pos - 1 for pos in positions], "witness": witness}
        for positions, witness in parts]}


def archived_step(step):
    if step == 1:
        rows = [row(136, "S", "CB", "OG"), row(179, "D", "CB", "CG", "OD1", "OD2")]
        witness = pair(179, {"evidence": "polar_proximity", "atom": "OD2", "state": "ASP",
                             "target_id": 0, "distance_A": 2.931951335020323},
                       ["OD1", "OG"], ["ASP", "SER"], distance=3.9420904041148175)
        ctx = context(target(175, "OG"))
        obs = audit([polar(179, "OD2", "ASP", "ACCEPTOR"), polar(175, "OG", "SER", "BOTH"),
                     polar(179, "OD1", "ASP", "ACCEPTOR"), polar(136, "OG", "SER", "BOTH")],
                    states=[(136, "SER"), (179, "ASP")])
    elif step == 2:
        rows = [row(175, "A", "CB"), row(284, "D", "CB", "CG", "OD1", "OD2"),
                row(288, "K", "CB", "CG", "CD", "CE", "NZ")]
        witness = composed(([284, 288], pair(288, {
            "evidence": "polar_proximity", "atom": "NZ", "state": "LYS", "target_id": 0,
            "distance_A": 2.9653523019901367}, ["NZ", "OD1"], ["LYS", "ASP"],
            distance=3.174514675020828)),
            ([175], {"kind": "protein", "evidence": "sidechain_polar_removal", "target_id": 1}))
        ctx = context(target(85, "OD1"), target(175, "OG"))
        obs = audit([polar(288, "NZ", "LYS", "DONOR"), polar(85, "OD1", "ASP", "ACCEPTOR"),
                     polar(284, "OD1", "ASP", "ACCEPTOR")],
                    states=[(175, "ALA"), (284, "ASP"), (288, "LYS")])
    else:
        rows = [row(81, "N", "CB", "CG", "OD1", "ND2"),
                row(85, "Q", "CB", "CG", "CD", "OE1", "NE2"),
                row(86, "R", "CB", "CG", "CD", "NE", "CZ", "NH1", "NH2"),
                row(171, "E", "CB", "CG", "CD", "OE1", "OE2")]
        witness = composed(([86, 171], pair(86, {
            "evidence": "polar_proximity", "atom": "NH2", "state": "ARG", "target_id": 0,
            "distance_A": 2.8298714292994562}, ["NH2", "OE2"], ["ARG", "GLU"],
            distance=3.2572556738439187)),
            ([81, 85], pair(85, {"evidence": "polar_replacement_proximity", "atom": "OE1",
                "state": "GLN", "target_id": 1, "partner": ref(288, "OH"),
                "distance_A": 2.985333416838474}, ["NE2", "OD1"], ["GLN", "ASN"],
                distance=2.7371038394350875)))
        ctx = context(target(175, "OG"), target(85, "OD1"))
        atoms = [polar(86, "NH2", "ARG", "DONOR"), polar(175, "OG", "SER", "BOTH"),
                 polar(171, "OE2", "GLU", "ACCEPTOR"), polar(85, "OE1", "GLN", "ACCEPTOR"),
                 polar(288, "OH", "TYR", "BOTH"), polar(85, "NE2", "GLN", "DONOR"),
                 polar(81, "OD1", "ASN", "ACCEPTOR"), polar(86, "NH1", "ARG", "DONOR"),
                 polar(136, "O", "THR", "ACCEPTOR"), polar(137, "O", "ILE", "ACCEPTOR")]
        # Both additional backbone bonds are real observations, but cannot
        # substitute for the claimed Arg–Glu or Gln–Tyr / Gln–Asn contacts.
        bonds = [bond(ref(86, "NH2"), ref(175, "OG"), -1.6895254498338246, "1HH2"),
                 bond(ref(86, "NH2"), ref(136, "O"), -0.5127147482264601, "2HH2"),
                 bond(ref(86, "NH1"), ref(137, "O"), -0.2638100288283658, "2HH1")]
        obs = audit(atoms, bonds, [(81, "ASN"), (85, "GLN"), (86, "ARG"), (171, "GLU")])
    return rows, witness, ctx, obs


@pytest.mark.parametrize("step,declared,verified", [(1, 2, 0), (2, 2, 0), (3, 4, 1)])
def test_archived_proposals_fail_exact_claimed_contacts(step, declared, verified):
    rows, witness, ctx, obs = archived_step(step)
    req = build_requirements(rows, witness, ctx)
    assert req["valid"], req
    decision = assess(req, obs)
    assert not decision["accepted"]
    assert decision["reason"] == "unverified_claimed_hbond"
    assert decision["declared_edges"] == declared
    assert len(decision["verified_edges"]) == verified
    assert len(decision["missing_edges"]) == declared - verified


def single_requirement():
    rows = [row(2, "D", "CB", "CG", "OD1", "OD2")]
    witness = {"kind": "ligand", "evidence": "polar_proximity", "atom": "OD1",
               "state": "ASP", "target_id": 0}
    req = build_requirements(rows, witness, context(target(1, "N1", chain="B", kind="ligand")))
    obs = audit([polar(2, "OD1", "ASP", "ACCEPTOR"), polar(1, "N1", "LIG", "DONOR", chain="B")],
                [bond(ref(1, "N1", "B"), ref(2, "OD1"))], [(2, "ASP")])
    return req, obs


def test_single_ligand_target_uses_one_based_native_chain_ordinal():
    req, obs = single_requirement()
    assert req["valid"] and req["claims"][0]["endpoint_b"] == ref(1, "N1", "B")
    assert assess_with_favorable_energy(req, obs)["accepted"]


def test_all_edges_can_pass_on_one_native_pose():
    rows, witness, ctx, obs = archived_step(1)
    obs["hbonds"] = [bond(ref(175, "OG"), ref(179, "OD2")),
                     bond(ref(136, "OG"), ref(179, "OD1"))]
    assert assess_with_favorable_energy(build_requirements(rows, witness, ctx), obs)["accepted"]


def test_same_pair_with_multiple_donor_hydrogens_is_one_verified_edge():
    req, obs = single_requirement()
    obs["hbonds"].append({**obs["hbonds"][0], "hydrogen": ref(1, "H2", "B")})
    decision = assess_with_favorable_energy(req, obs)
    assert decision["accepted"] and len(decision["verified_edges"]) == 1
    assert len(decision["verified_edges"][0]["native_hbonds"]) == 2


def test_missing_witness_is_explicitly_rejected():
    req = build_requirements([row(1, "A", "CB")], None, context())
    assert assess(req, None)["reason"] == "missing_goal_evidence"


def test_proximity_alone_or_any_other_hbond_cannot_satisfy_claim():
    req, obs = single_requirement()
    obs["hbonds"] = [bond(ref(1, "N1", "B"), ref(2, "OD2"))]
    obs["polar_atoms"].append(polar(2, "OD2", "ASP", "ACCEPTOR"))
    assert assess(req, obs)["reason"] == "unverified_claimed_hbond"


def test_different_pose_edge_union_is_not_accepted():
    req, obs = single_requirement()
    obs["hbonds"][0]["pose_id"] = "another-pose"
    assert assess(req, obs)["reason"] == "mixed_pose_observation"


def test_observation_must_be_bound_to_the_materialized_candidate():
    req, obs = single_requirement()
    req["candidate_structure_sha256"] = "another-candidate"
    assert assess(req, obs)["reason"] == "observation_pose_mismatch"


def test_hydrogen_optimization_receipt_is_preserved_never_inferred():
    req, obs = single_requirement()
    legacy = assess(req, obs)
    assert legacy["hydrogen_optimization"] is None and legacy["heavy_atoms_unchanged"] is None
    receipt = {"method": "native-fixed-heavy-H-only", "changed_hydrogens": 52}
    obs.update(heavy_atoms_unchanged=True, hydrogen_optimization=receipt)
    measured = assess_with_favorable_energy(req, obs)
    assert measured["accepted"] and measured["hydrogen_optimization"] == receipt
    assert measured["heavy_atoms_unchanged"] is True
    obs["heavy_atoms_unchanged"] = False
    assert assess(req, obs)["reason"] == "heavy_atoms_changed"


def test_native_energy_and_qualifier_must_agree_without_a_new_threshold():
    req, obs = single_requirement()
    obs["hbonds"][0]["energy"] = 0.01
    assert assess(req, obs)["reason"] == "inconsistent_native_hbond_qualification"
    obs["hbonds"][0]["qualifying"] = False
    assert assess(req, obs)["reason"] == "unverified_claimed_hbond"


def test_synthetic_or_role_incompatible_atoms_do_not_verify_contact():
    req, obs = single_requirement()
    obs["polar_atoms"][0]["source_present"] = False
    assert assess(req, obs)["reason"] == "unverified_claimed_hbond"
    obs["polar_atoms"][0]["source_present"] = True
    obs["polar_atoms"][1]["role"] = "ACCEPTOR"
    assert assess(req, obs)["reason"] == "native_hbond_role_mismatch"


def test_one_histidine_cannot_take_different_states_for_its_two_edges():
    rows = [row(1, "H", "ND1", "NE2"), row(2, "D", "OD1")]
    witness = pair(1, {"evidence": "polar_proximity", "atom": "ND1", "state": "HIS_D", "target_id": 0},
                   ["NE2", "OD1"], ["HIS", "ASP"])
    req = build_requirements(rows, witness, context(target(5, "OD1")))
    assert req["reason"] == "conflicting_required_states"
    assert not assess(req, None)["accepted"]


def test_actual_histidine_state_and_other_protonation_variants_are_preserved():
    rows = [row(1, "H", "ND1", "NE2")]
    witness = {"kind": "protein", "evidence": "polar_proximity", "atom": "ND1",
               "state": "HIS_D", "target_id": 0}
    req = build_requirements(rows, witness, context(target(5, "OD1")))
    obs = audit([polar(1, "ND1", "HIS", "DONOR"), polar(5, "OD1", "ASP", "ACCEPTOR")],
                [bond(ref(1, "ND1"), ref(5, "OD1"))], [(1, "HIS")])
    assert assess(req, obs)["reason"] == "observed_state_mismatch"
    obs["residue_types"][0]["residue_type"] = "HIS_D:NtermProteinFull"
    assert assess_with_favorable_energy(req, obs)["accepted"]
    req, obs = single_requirement()
    obs["residue_types"][0]["residue_type"] = "ASP:protonated"
    assert assess(req, obs)["reason"] == "observed_state_mismatch"


def test_three_letter_residue_name_does_not_establish_the_actual_microstate():
    req, obs = single_requirement()
    obs["residue_types"] = []
    assert assess(req, obs)["reason"] == "missing_observed_residue_state"


def test_composition_cannot_keep_an_old_target_sidechain_after_replacing_it():
    direct = {"kind": "protein", "evidence": "polar_proximity", "atom": "NZ",
              "state": "LYS", "target_id": 0}
    packing = {"kind": "cavity", "evidence": "net_voxel_gain", "gain_voxels": 10}
    req = build_requirements([row(1, "K", "NZ"), row(2, "N", "OD1", "ND2")],
                             composed(([1], direct), ([2], packing)), context(target(2, "OD1")))
    assert req["reason"] == "mutated_goal_partner"


def packing_requirement():
    req = build_requirements([row(1, "V", "CB", "CG1", "CG2"), row(2, "A", "CB")],
        composed(([1], {"kind": "cavity", "evidence": "net_voxel_gain", "gain_voxels": 10}),
                 ([2], {"kind": "cavity", "evidence": "net_voxel_gain", "gain_voxels": 20})), context())
    return req, audit(states=[(1, "VAL"), (2, "ALA")])


def packing_observation(gain):
    return {"joint": True, "net_voxel_gain": gain, "parent_structure_sha256": PARENT,
            "candidate_structure_sha256": CHILD}


def test_packing_requires_actual_joint_gain_not_the_sum_of_witness_scores():
    req, obs = packing_requirement()
    assert assess(req, obs)["reason"] == "missing_joint_packing"
    assert assess(req, obs, packing=packing_observation(0))["reason"] == "nonpositive_joint_packing_gain"
    assert assess(req, obs, packing=packing_observation(-1))["reason"] == "nonpositive_joint_packing_gain"
    positive = assess_with_favorable_energy(req, obs, packing=packing_observation(5))
    assert positive["accepted"] and not positive["verified_edges"]
    separate = {**packing_observation(30), "joint": False}
    assert assess(req, obs, packing=separate)["reason"] == "packing_not_joint"


def test_joint_packing_must_be_for_the_same_parent_and_candidate():
    req, obs = packing_requirement()
    packed = packing_observation(5)
    packed["candidate_structure_sha256"] = "wrong-candidate"
    assert assess(req, obs, packing=packed)["reason"] == "packing_pose_mismatch"


def test_explicit_joint_packing_covers_all_edits_without_inventing_single_gains():
    rows = [row(1, "V", "CB"), row(2, "A", "CB")]
    witness = {"kind": "joint_packing", "evidence": "net_voxel_gain", "positions": [0, 1],
               "gain_voxels": 1000}
    req = build_requirements(rows, witness, context())
    assert req["valid"] and len(req["modules"]) == 1
    assert req["modules"][0]["positions"] == [1, 2]
    assert req["modules"][0]["objectives"] == ["joint_packing"]
    obs = audit(states=[(1, "VAL"), (2, "ALA")])
    assert assess(req, obs)["reason"] == "missing_joint_packing"
    assert assess(req, obs, packing=packing_observation(0))["reason"] == "nonpositive_joint_packing_gain"
    assert assess_with_favorable_energy(req, obs, packing=packing_observation(1))["accepted"]
    witness["positions"] = [0]
    assert build_requirements(rows, witness, context())["reason"] == "invalid_joint_packing_evidence"


def removal_requirement():
    req = build_requirements([row(1, "A", "CB")],
        {"kind": "protein", "evidence": "sidechain_polar_removal", "target_id": 0},
        context(target(1, "OG")))
    parent = audit([polar(1, "OG", "SER", "BOTH")], states=[(1, "SER")], structure=PARENT)
    child = audit(states=[(1, "ALA")])
    favorable_energy_context(child, parent)
    return req, parent, child


def test_removal_needs_native_target_buns_and_actual_net_reduction():
    req, parent, child = removal_requirement()
    assert assess(req, child)["reason"] == "missing_parent_native_observation"
    accepted = assess(req, child, parent)
    assert accepted["accepted"] and accepted["native_buns_delta"]["net_buns_reduction"] == 1
    new_burden = deepcopy(child)
    new_burden["polar_atoms"].append(polar(4, "OD1", "ASN", "ACCEPTOR"))
    assert assess(req, new_burden, parent)["reason"] == "nonpositive_native_buns_reduction"
    parent["polar_atoms"][0]["buried"] = False
    assert assess(req, child, parent)["reason"] == "removal_target_not_native_buns"


def test_removal_cannot_compare_different_native_protocols():
    req, parent, child = removal_requirement()
    parent["provenance"]["buried_sasa_cutoff"] = "different"
    assert assess(req, child, parent)["reason"] == "incomparable_parent_native_observation"


def test_missing_native_burial_or_satisfaction_is_unknown_not_false():
    req, parent, child = removal_requirement()
    del parent["polar_atoms"][0]["buried"]
    assert assess(req, child, parent)["reason"] == "incomplete_native_buns_observation"


def test_displacement_with_no_claimed_objective_is_rejected():
    witness = {"kind": "pair", "anchor_position": 0,
               "anchor": {"evidence": "requires_new_partner"},
               "complementary_proximity": {}, "requires_displacement": True}
    req = build_requirements([row(1, "N", "ND2", "OD1"), row(2, "A", "CB")], witness, context())
    assert req["reason"] == "missing_pair_interaction_evidence"


def test_intent_allows_another_candidate_atom_but_retains_exact_target():
    rows, witness, ctx, _ = archived_step(1)
    alternative = deepcopy(witness)
    alternative["anchor"]["atom"] = "OD1"
    alternative["complementary_proximity"]["atoms"] = ["OD2", "OG"]
    assert same_goal_intent(witness, alternative, rows=rows, context=ctx)
    ctx["polar_targets"].append(target(175, "O"))
    alternative["anchor"]["target_id"] = 1
    assert not same_goal_intent(witness, alternative, rows=rows, context=ctx)
    ctx["polar_targets"][1] = dict(ctx["polar_targets"][0])
    assert same_goal_intent(witness, alternative, rows=rows, context=ctx)


def test_intent_cannot_replace_polar_network_with_packing_or_drop_the_pair():
    rows, witness, ctx, _ = archived_step(1)
    packing = {"kind": "joint_packing", "evidence": "net_voxel_gain", "positions": [135, 178]}
    assert not same_goal_intent(witness, packing, rows=rows, context=ctx)
    alternative = deepcopy(witness)
    alternative["complementary_proximity"] = {}
    alternative["requires_displacement"] = True
    assert not same_goal_intent(witness, alternative, rows=rows, context=ctx)
    alternative = deepcopy(witness)
    alternative["anchor_position"] = 135
    assert not same_goal_intent(witness, alternative, rows=rows, context=ctx)


def test_intent_keeps_replacement_partner_and_old_target():
    rows, witness, ctx, _ = archived_step(3)
    alternative = deepcopy(witness)
    second = alternative["modules"][1]["witness"]
    second["anchor"]["atom"] = "NE2"
    assert same_goal_intent(witness, alternative, rows=rows, context=ctx)
    second["anchor"]["partner"]["atom"] = "O"
    assert not same_goal_intent(witness, alternative, rows=rows, context=ctx)
    second["anchor"]["partner"]["atom"] = "OH"
    second["anchor"]["target_id"] = 0
    assert not same_goal_intent(witness, alternative, rows=rows, context=ctx)


def test_intent_preserves_all_composed_goals_independent_of_order():
    rows, witness, ctx, _ = archived_step(2)
    alternative = deepcopy(witness)
    alternative["modules"].reverse()
    assert same_goal_intent(witness, alternative, rows=rows, context=ctx)
    alternative["modules"][0]["witness"] = {"kind": "cavity", "evidence": "net_voxel_gain"}
    assert not same_goal_intent(witness, alternative, rows=rows, context=ctx)


def test_intent_can_repair_state_choices_but_not_mix_states_during_acceptance():
    rows = [row(1, "H", "ND1", "NE2"), row(2, "K", "NZ")]
    witness = pair(1, {"evidence": "polar_proximity", "atom": "ND1", "state": "HIS_D", "target_id": 0},
                   ["NE2", "NZ"], ["HIS", "LYS"])
    ctx = context(target(5, "OD1"))
    alternative = deepcopy(witness)
    alternative["complementary_proximity"]["states"][0] = "HIS_D"
    assert same_goal_intent(witness, alternative, rows=rows, context=ctx)
    assert build_requirements(rows, witness, ctx)["reason"] == "conflicting_required_states"
    assert build_requirements(rows, alternative, ctx)["valid"]


def test_no_original_witness_is_not_a_matching_intent():
    rows = [row(1, "A", "CB")]
    witness = {"kind": "cavity", "evidence": "net_voxel_gain"}
    assert not same_goal_intent(None, witness, rows=rows, context=context())
