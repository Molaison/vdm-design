"""Directional hints change visit order, never certify or delete contacts.

These equal-distance examples are deliberately small geometry oracles. Native
HBondSet remains responsible for hydrogens, microstates and final acceptance.
"""
from collections import defaultdict
import json
import sqlite3
from types import SimpleNamespace

import numpy as np
import pytest

from vdm_design.goal_order import GoalOrder


def row(pos, aa, atoms):
    return ({"position": pos, "to": aa}, tuple(atoms),
            np.asarray(list(atoms.values()), dtype=float), np.full(len(atoms), 1.7))


def target(*, chain="A", pos=8):
    return {"chain": chain, "position": pos, "atom": "OD1", "residue_name": "ASP",
            "xyz": [0., 0., 0.], "kind": "protein_sidechain", "role": "ACCEPTOR",
            "role_status": "confirmed"}


def make_goal(tmp_path, *, environment=(), targets=(), points=((100., 0., 0.),)):
    groups, roles, inventory = (tmp_path / name for name in ("groups.json", "roles.json", "inventory.json"))
    groups.write_text(json.dumps({"groups": []}))
    roles.write_text(json.dumps({"states": [
        {"aa": "S", "residue_type": "SER", "atoms": [
            {"name": "OG", "backbone": False, "donor": True, "acceptor": True}]},
        {"aa": "D", "residue_type": "ASP", "atoms": [
            {"name": name, "backbone": False, "donor": False, "acceptor": True}
            for name in ("OD1", "OD2")]},
    ]}))
    inventory.write_text(json.dumps({"polar_atoms": [{
        "atom": {"chain": "A", "position": 9, "atom": "OD1"},
        "source_present": True, "xyz": [0., 0., 0.], "role": "ACCEPTOR", "residue_name": "ASP"}]}))
    grid = tmp_path / "points.npy"
    np.save(grid, np.asarray(points, dtype=float))
    context = {"receptor_chain": "A", "ligand_chain": "B", "polar_targets": list(targets),
               "polar_center_radius_A": 4., "ligand_query_groups": {"path": str(groups)},
               "amino_acid_roles": {"path": str(roles)}, "native_audit": {"path": str(inventory)},
               "cavity_grid": {"comparison_points": {"path": str(grid)}}}
    bank = SimpleNamespace(path=tmp_path / "bank.sqlite", metadata={"goal_reference": {
        "context": context, "traversal": {"width": 8}}})
    pool = SimpleNamespace(environment=list(environment), goal_cache={}, past_edits=set())
    return GoalOrder(SimpleNamespace(bank=bank, representatives=()), pool)


def serine(*, inward=False, missing_base=False):
    atoms = {"OG": (2.9, 0., 0.)}
    if not missing_base:
        # The O-C bond points away from the other polar center in the first
        # orientation; the second points directly toward it, at equal O-D.
        atoms["CB"] = (1.9, 0., 0.) if inward else (2.9 + 1./3, np.sqrt(8./9), 0.)
    return row(0, "S", atoms)


def retained(*, chain="A", pos=8, inward=False):
    return [(pos, "OD1", chain, np.array([0., 0., 0.]), 1.52),
            (pos, "CG", chain, np.array([1., 0., 0.] if inward else [-.5, np.sqrt(.75), 0.]), 1.7)]


def test_protein_contact_orders_both_endpoints_at_identical_distance(tmp_path):
    goal = make_goal(tmp_path, environment=retained(), targets=[target()])
    good = goal._direct_options(serine(), 0, ())
    inward_source = goal._direct_options(serine(inward=True), 0, ())
    assert len(good) == len(inward_source) == 1
    assert good[0][1]["distance_A"] == inward_source[0][1]["distance_A"] == pytest.approx(2.9)
    assert good[0][0] < inward_source[0][0]
    other_dir = tmp_path / "inward-target"
    other_dir.mkdir()
    other = make_goal(other_dir, environment=retained(inward=True), targets=[target()])
    inward_target = other._direct_options(serine(), 0, ())
    assert len(inward_target) == 1 and good[0][0] < inward_target[0][0]
    # Even the poorest OH orientation remains an opportunity for native H-only
    # optimization and explicit-H evaluation. No hard angle threshold is added.
    assert other._direct_options(serine(inward=True), 0, ())


def test_pair_order_uses_direction_on_both_residues_without_dropping_options(tmp_path):
    goal = make_goal(tmp_path)
    acceptor = row(1, "D", {"OD1": (0., 0., 0.), "OD2": (5.8, 0., 0.),
                             "CG": (-.5, np.sqrt(.75), 0.)})
    choices = goal._pair_options(serine(), acceptor, {})
    assert [choice[1]["atoms"] for choice in choices] == [["OG", "OD1"], ["OG", "OD2"]]
    assert choices[0][0] < choices[1][0]
    assert [choice[1]["distance_A"] for choice in choices] == pytest.approx([2.9, 2.9])
    reverse = goal._pair_options(acceptor, serine(), {})
    assert [choice[0] for choice in reverse] == pytest.approx([choice[0] for choice in choices])


@pytest.mark.parametrize("fixed_position", [8, None])
def test_missing_bases_and_other_chain_ordinals_stay_neutral_and_reachable(tmp_path, fixed_position):
    # A:9 has a deliberately poor base, while C:9 has no known base. C:9 must
    # not borrow the A:9 coordinates even if the ordinals coincide.
    env = retained(inward=True) + [(fixed_position, "OD1", "C", np.zeros(3), 1.52)]
    goal = make_goal(tmp_path, environment=env, targets=[target(chain="C")])
    choices = goal._direct_options(serine(missing_base=True), 0, ())
    assert len(choices) == 1
    assert np.isfinite(choices[0][0]) and choices[0][0] == pytest.approx(0.)
    pair = goal._pair_options(serine(missing_base=True), row(1, "D", {"OD1": (0., 0., 0.)}), {})
    assert len(pair) == 1 and np.isfinite(pair[0][0])


def test_rank_targets_keeps_all_matches_and_changes_protein_representative(tmp_path):
    goal = make_goal(tmp_path, environment=retained(), targets=[target()])
    rows = {"bad-first": serine(inward=True), "good-second": serine(),
            "outside-direct-radius": row(0, "S", {"OG": (10., 0., 0.), "CB": (11., 0., 0.)})}
    with sqlite3.connect(":memory:") as db:
        db.executescript("CREATE TABLE placements(pos INTEGER, aa TEXT, path TEXT, coords BLOB);"
                         "CREATE TABLE goal_matches(path TEXT, target_id INTEGER);")
        for path, value in rows.items():
            db.execute("INSERT INTO placements VALUES(?,?,?,?)", (0, "S", path, value[2].astype("<f8").tobytes()))
            db.execute("INSERT INTO goal_matches VALUES(?,?)", (path, 0))
        bank = SimpleNamespace(path=tmp_path / "bank.sqlite", atom_types={"S": (rows["bad-first"][1], rows["bad-first"][3])},
                               metadata={"goal_reference": {"traversal": {"width": 8}}})
        weighted = SimpleNamespace(db=db, bank=bank, identity_counts={(0, "S"): len(rows)}, allows=lambda path: True)
        ranked = list(goal.polar.rank_targets(weighted, {0: target()}, goal.roles, goal.radius))
        assert ranked[0][-1] == "good-second"
        assert {entry[-1] for entry in ranked} == set(rows)
        assert ranked[-1][-1] == "outside-direct-radius"
        # The old distance representative alone used to hide the better
        # orientation on the first page. The planner now uses the soft ranking.
        goal.entries["protein"] = [(0, "S", 0, "bad-first")]
        sampler = SimpleNamespace(weighted=weighted, sites={0}, counts=weighted.identity_counts,
                                  candidate=lambda path: (rows[path], frozenset(), True))
        plans, _ = goal._plans(sampler)
        assert len(plans) == 1 and plans[0][3] == "good-second"
        assert {entry[-1] for entry in goal.entries["protein"]} == set(rows)


def test_same_site_apolar_removal_survives_directional_ordering(tmp_path):
    same = target(pos=0)
    goal = make_goal(tmp_path, targets=[same])
    replacement = row(0, "A", {"CB": (30., 0., 0.)})
    with sqlite3.connect(":memory:") as db:
        db.executescript("CREATE TABLE placements(pos INTEGER, aa TEXT, path TEXT, coords BLOB);"
                         "CREATE TABLE goal_matches(path TEXT, target_id INTEGER);")
        db.execute("INSERT INTO placements VALUES(?,?,?,?)", (0, "A", "remove", replacement[2].astype("<f8").tobytes()))
        db.execute("INSERT INTO goal_matches VALUES(?,?)", ("remove", 0))
        weighted = SimpleNamespace(db=db, identity_counts={(0, "A"): 1},
                                   bank=SimpleNamespace(atom_types={"A": (replacement[1], replacement[3])}))
        ranked = list(goal.polar.rank_targets(weighted, {0: same}, goal.roles, goal.radius,
                     replacement_error=lambda value: goal._replacement(value, ())[0]))
        assert ranked == [(0, "A", 0, "remove")]
        assert goal._direct_options(replacement, 0, ())[0][1]["evidence"] == "sidechain_polar_removal"


@pytest.mark.parametrize("fixed_position", [0, None])
def test_real_packing_initialization_preserves_fixed_chain_coverage(tmp_path, fixed_position):
    # Both chains cover voxel 0, but only A:1 is replaced. C:1 retains that
    # volume even when an environment supplies a non-None chain-local ordinal.
    env = [(0, "CB", "A", np.array([-1.4, 0., 0.]), 1.7),
           (fixed_position, "CG", "C", np.array([1.4, 0., 0.]), 1.7)]
    goal = make_goal(tmp_path, environment=env, points=[(0., 0., 0.), (10., 0., 0.)])
    assert goal._packing is None
    change = row(0, "V", {"CB": (10., 0., 0.)})
    assert goal.joint_packing([change]) == {"added_voxels": 1, "lost_voxels": 0, "net_voxel_gain": 1}
    assert goal._packing_gain(change) == 1
