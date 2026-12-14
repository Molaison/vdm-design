"""Search completeness and physical occupancy regressions for goal admission.

Synthetic native observations isolate combinatorial correctness: a distance-best
claim may fail while another atom/state claim on the very same pose succeeds.
The packing oracles count actual unions on explicit grid points independently of
the per-edit scores used for ordering.
"""
from collections import Counter, defaultdict
from functools import lru_cache
import random
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial import cKDTree

from vdm_design.constraints import CompatibleSites
from vdm_design.goal_order import GoalOrder
from vdm_design.interaction_contract import build_requirements
from energy_fixtures import assess_with_favorable_energy as assess
from test_interaction_contract import audit, bond, context, packing_observation, polar, ref, target


def placement(pos, aa, atoms):
    return ({"position": pos, "residue_number": pos + 1, "to": aa}, tuple(atoms),
            np.asarray(list(atoms.values()), dtype=float), np.full(len(atoms), 1.7))


def make_goal(tmp_path, *, targets=(), roles=None, neighbors=(), points=((100., 0., 0.),), environment=()):
    grid_path = tmp_path / "points.npy"
    np.save(grid_path, np.asarray(points, dtype=float))
    goal = object.__new__(GoalOrder)
    goal.context = context(*targets)
    goal.targets, goal.receptor, goal.radius = list(targets), "A", 4.
    goal.pool = SimpleNamespace(environment=list(environment), clash=lambda *args, **kwargs: (None, []))
    goal.roles = defaultdict(list, roles or {})
    goal.neighbors = list(neighbors)
    goal.neighbor_tree = cKDTree(np.asarray([row["xyz"] for row in neighbors], dtype=float).reshape(-1, 3))
    goal.polar = SimpleNamespace(errors=lambda t, aa, name, xyz: abs(float(np.linalg.norm(xyz[name] - t["xyz"])) - 2.9))
    goal.grid = {"comparison_points": {"path": str(grid_path)}}
    goal._packing = None
    goal._coverage = lru_cache(maxsize=128)(goal._atom_voxels)
    return goal


def make_sampler(goal, rows, admission, *, prioritized=False, original=None):
    entries = {str(i): row for i, row in enumerate(rows)}
    counts, identities = {}, defaultdict(set)
    for row in rows:
        pos, aa = row[0]["position"], row[0]["to"]
        counts[pos, aa] = counts.get((pos, aa), 0) + 1
        identities[pos].add(aa)
    weighted = SimpleNamespace(sites=dict.fromkeys(identities, 1.), identity_counts=counts,
        identities=identities, identity_weights=dict.fromkeys(counts, 1.), representatives=(),
        materialize=entries.__getitem__, values=lambda pos, aa, rng: (
            path for path, row in entries.items() if (row[0]["position"], row[0]["to"]) == (pos, aa)))
    sampler = CompatibleSites(weighted, goal.pool, "B", original or "A" * (max(identities) + 1), admission=admission)
    sampler.goal_order = goal
    if not prioritized:
        goal.draw = lambda *args, **kwargs: None  # Force the documented complete fallback.
    return sampler


@pytest.mark.parametrize("replacement", [False, True])
def test_failed_best_atom_does_not_exhaust_same_pose_with_another_native_contact(tmp_path, replacement):
    rows = [placement(0, "D", {"OD1": (2.9, 0., 0.), "OD2": (2.9, 2.2, 0.)})]
    t = target(1, "OG") if replacement else target(1, "OH", chain="B", kind="ligand")
    t.update(xyz=[0., 0., 0.], role="BOTH", role_status="confirmed")
    neighbor = {**polar(1, "OH", "TYR", "BOTH", chain="B"), "xyz": [0., 0., 0.]}
    goal = make_goal(tmp_path, targets=[t], neighbors=[neighbor],
                     roles={('D', name): [(False, True, "ASP")] for name in ("OD1", "OD2")})
    obs = audit([polar(1, "OD1", "ASP", "ACCEPTOR"), polar(1, "OD2", "ASP", "ACCEPTOR"), neighbor],
                [bond(ref(1, "OH", "B"), ref(1, "OD2"))], [(1, "ASP")])
    checked = []

    def admit(selected, witness):
        checked.append(witness["atom"])
        return assess(build_requirements(selected, witness, goal.context), obs)

    sampler = make_sampler(goal, rows, admit, original="S" if replacement else "A")
    try:
        selected = sampler.draw_unique(random.Random(1), 1, set(), edit_count=1)
        assert selected is not None
        assert checked[:2] == ["OD1", "OD2"]
        assert sampler.goal_evidence["atom"] == "OD2"
        assert "D" not in sampler.infeasible
    finally:
        sampler.close()


def test_histidine_state_alternative_is_reached_on_identical_heavy_coordinates(tmp_path):
    rows = [placement(0, "H", {"ND1": (2.9, 0., 0.), "NE2": (2.9, 2.2, 0.)})]
    t = {**target(1, "OH", chain="B", kind="ligand"), "xyz": [0., 0., 0.],
         "role": "BOTH", "role_status": "confirmed"}
    goal = make_goal(tmp_path, targets=[t], roles={
        ("H", "ND1"): [(False, True, "HIS"), (True, False, "HIS_D")],
        ("H", "NE2"): [(True, False, "HIS"), (False, True, "HIS_D")]})
    checked = []

    def admit(selected, witness):
        req = build_requirements(selected, witness, goal.context)
        state = req["required_states"][0]["residue_type"]
        checked.append(state)
        obs = audit([polar(1, "ND1", "HIS", "DONOR" if state == "HIS_D" else "ACCEPTOR"),
                     polar(1, "NE2", "HIS", "ACCEPTOR" if state == "HIS_D" else "DONOR"),
                     polar(1, "OH", "TYR", "BOTH", chain="B")],
                    [bond(ref(1, "ND1"), ref(1, "OH", "B"))] if state == "HIS_D" else [], [(1, state)])
        return assess(req, obs)

    sampler = make_sampler(goal, rows, admit)
    try:
        assert sampler.draw_unique(random.Random(1), 1, set(), edit_count=1) is not None
        assert checked[:2] == ["HIS", "HIS_D"]
        assert sampler.goal_evidence["state"] == "HIS_D"
    finally:
        sampler.close()


def test_pair_keeps_second_atom_pair_after_the_distance_best_pair_fails(tmp_path):
    rows = [placement(0, "R", {"NH1": (2.9, 0., 0.), "NH2": (2.9, 2.2, 0.)}),
            placement(1, "E", {"OE1": (5.8, 0., 0.), "OE2": (5.8, 2.2, 0.)})]
    t = {**target(1, "OH", chain="B", kind="ligand"), "xyz": [0., 0., 0.],
         "role": "BOTH", "role_status": "confirmed"}
    roles = {(aa, name): [(aa == "R", aa == "E", "ARG" if aa == "R" else "GLU")]
             for aa, names in (("R", ("NH1", "NH2")), ("E", ("OE1", "OE2"))) for name in names}
    goal = make_goal(tmp_path, targets=[t], roles=roles)
    obs = audit([polar(1, "NH1", "ARG", "DONOR"), polar(1, "NH2", "ARG", "DONOR"),
                 polar(2, "OE1", "GLU", "ACCEPTOR"), polar(2, "OE2", "GLU", "ACCEPTOR"),
                 polar(1, "OH", "TYR", "BOTH", chain="B")],
                [bond(ref(1, "NH1"), ref(1, "OH", "B")), bond(ref(1, "NH2"), ref(2, "OE2"))],
                [(1, "ARG"), (2, "GLU")])
    sampler = make_sampler(goal, rows, lambda selected, witness:
        assess(build_requirements(selected, witness, goal.context), obs))
    try:
        assert sampler.draw_unique(random.Random(1), 2, set(), edit_count=2) is not None
        assert sampler.goal_evidence["complementary_proximity"]["atoms"] == ["NH2", "OE2"]
        assert len(sampler.validation_evidence["verified_edges"]) == 2
    finally:
        sampler.close()


def test_joint_packing_counts_new_union_and_shared_old_loss_once(tmp_path):
    environment = [(0, "CB", "A", np.array([-1.4, 0., 0.]), 1.7),
                   (1, "CB", "A", np.array([1.4, 0., 0.]), 1.7)]
    goal = make_goal(tmp_path, points=[(0., 0., 0.), (10., 0., 0.)], environment=environment)
    rows = [placement(0, "V", {"CB": (8.6, 0., 0.)}), placement(1, "V", {"CB": (11.4, 0., 0.)})]
    assert [goal._packing_gain(row) for row in rows] == [1, 1]
    assert goal.joint_packing(rows) == {"added_voxels": 1, "lost_voxels": 1, "net_voxel_gain": 0}
    # Keeping either original owner preserves the shared old voxel.
    assert goal.joint_packing(rows[:1])["lost_voxels"] == 0


def test_joint_packing_keeps_coverage_of_fixed_atoms(tmp_path):
    environment = [(0, "CB", "A", np.array([-1.4, 0., 0.]), 1.7),
                   (None, "CG", "C", np.array([1.4, 0., 0.]), 1.7)]
    goal = make_goal(tmp_path, points=[(0., 0., 0.), (10., 0., 0.)], environment=environment)
    rows = [placement(0, "V", {"CB": (10., 0., 0.)})]
    assert goal.joint_packing(rows) == {"added_voxels": 1, "lost_voxels": 0, "net_voxel_gain": 1}


def test_joint_gain_without_positive_single_gain_remains_reachable(tmp_path):
    # A's replacement refills B's old voxel and one free voxel; B refills A's.
    # Single deltas are 0 and -1, but their union adds one voxel and loses none.
    environment = [(0, "CB", "A", np.array([0., 0., 0.]), 1.7),
                   (1, "CB", "A", np.array([8.5, 0., 0.]), 1.7)]
    goal = make_goal(tmp_path, points=[(0., 0., 0.), (10., 0., 0.), (11., 0., 0.)], environment=environment)
    rows = [placement(0, "V", {"CB": (10.5, 0., 0.)}), placement(1, "V", {"CB": (0., 0., 0.)})]
    assert [goal._packing_gain(row) for row in rows] == [0, -1]
    assert goal.joint_packing(rows)["net_voxel_gain"] == 1
    obs = audit(states=[(1, "VAL"), (2, "VAL")])

    def admit(selected, witness):
        return assess(build_requirements(selected, witness, goal.context), obs,
                      packing=packing_observation(goal.joint_packing(selected)["net_voxel_gain"]))

    sampler = make_sampler(goal, rows, admit)
    try:
        assert sampler.draw_unique(random.Random(2), 2, set(), edit_count=2) is not None
        assert sampler.goal_evidence["kind"] == "joint_packing"
        assert sampler.goal_evidence["positions"] == [0, 1]
        assert sampler.validation_evidence["modules"][0]["objectives"] == ["joint_packing"]
        assert "VV" not in sampler.infeasible
    finally:
        sampler.close()


def test_prioritized_rejection_publishes_the_alternative_verified_witness(tmp_path):
    rows = [placement(0, "D", {"OD1": (2.9, 0., 0.), "OD2": (2.9, 2.2, 0.)})]
    t = {**target(1, "OH", chain="B", kind="ligand"), "xyz": [0., 0., 0.],
         "role": "BOTH", "role_status": "confirmed"}
    goal = make_goal(tmp_path, targets=[t], roles={
        ("D", name): [(False, True, "ASP")] for name in ("OD1", "OD2")})
    wrong = {"kind": "ligand", "evidence": "polar_proximity", "atom": "OD1", "state": "ASP", "target_id": 0}
    goal._modules = lambda *args, **kwargs: iter([(rows, wrong)])
    obs = audit([polar(1, "OD1", "ASP", "ACCEPTOR"), polar(1, "OD2", "ASP", "ACCEPTOR"),
                 polar(1, "OH", "TYR", "BOTH", chain="B")],
                [bond(ref(1, "OH", "B"), ref(1, "OD2"))], [(1, "ASP")])
    sampler = make_sampler(goal, rows, lambda selected, witness:
        assess(build_requirements(selected, witness, goal.context), obs), prioritized=True)
    try:
        selected = sampler.draw_unique(random.Random(0), 1, set(), witnesses_only=True, edit_count=1)
        assert selected is not None
        assert sampler.goal_evidence["atom"] == "OD2"
        assert sampler.validation_evidence["verified_edges"][0]["endpoint_a"] == ref(1, "OD2")
    finally:
        sampler.close()


def test_partial_page_miss_does_not_cache_sequence_infeasibility(tmp_path):
    rows = [placement(0, "D", {"OD1": (2.9, 0., 0.)})]
    goal = make_goal(tmp_path)
    sampler = make_sampler(goal, rows, lambda *args: {"accepted": False, "reason": "unverified_claimed_hbond"})
    try:
        assert sampler.draw_unique(random.Random(0), 1, set(), witnesses_only=True, edit_count=1) is None
        assert not sampler.infeasible
        assert sampler.stats["sequence_nodes"] == 0
    finally:
        sampler.close()


def test_same_ordinal_on_a_fixed_chain_is_not_a_replacement_target(tmp_path):
    rows = [placement(0, "D", {"OD1": (2.9, 0., 0.)})]
    t = {**target(1, "OG", chain="C"), "xyz": [0., 0., 0.], "role": "BOTH", "role_status": "confirmed"}
    goal = make_goal(tmp_path, targets=[t], roles={("D", "OD1"): [(False, True, "ASP")]})
    witnesses = list(goal.witnesses_for(rows))
    assert witnesses and witnesses[0]["evidence"] == "polar_proximity"
    assert goal._protected_sites(witnesses[0]) == set()


@pytest.mark.parametrize("chain,kind,allowed", [
    ("C", "protein_sidechain", True), ("A", "protein_backbone", True),
    ("A", "protein_sidechain", False),
])
def test_pair_planning_only_protects_the_actual_replaced_target_sidechain(tmp_path, chain, kind, allowed):
    rows = [placement(1, "R", {"NH1": (2.9, 0., 0.)}),
            placement(0, "E", {"OE1": (5.8, 0., 0.)})]
    t = {**target(1, "O" if kind == "protein_backbone" else "OH", chain=chain, kind=kind),
         "xyz": [0., 0., 0.], "role": "ACCEPTOR", "role_status": "confirmed"}
    goal = make_goal(tmp_path, targets=[t], roles={
        ("R", "NH1"): [(True, False, "ARG")], ("E", "OE1"): [(False, True, "GLU")]})
    direct = {"evidence": "polar_proximity", "atom": "NH1", "state": "ARG", "target_id": 0}
    goal.entries = defaultdict(list)
    goal.reps = [(0, "E", "1")]
    goal.pool.past_edits = set()
    goal._plans = lambda sampler: ([("protein", 1, "R", "0", frozenset(), 0., direct, False)], {})
    sampler = make_sampler(goal, rows, lambda *args: {"accepted": False})
    sampler.usage = Counter()
    try:
        modules = list(goal._modules(sampler, random.Random(0), 2, set(), 0, 32))
        assert bool(modules) is allowed
        if modules:
            assert [r[0]["position"] for r in modules[0][0]] == [0, 1]
    finally:
        sampler.close()


def composition_case(tmp_path, *, pairs, singles, accept):
    """Control module opportunities while keeping draw and final admission real."""
    rows = [placement(pos, "V", {"CB": (10. * pos, 0., 0.)})
            for pos in range(2 * pairs + singles)]
    pair_modules = [(rows[2 * i:2 * i + 2], {
        "kind": "pair", "anchor_kind": "cavity", "anchor_position": 2 * i,
        "anchor": {"evidence": "net_voxel_gain", "gain_voxels": 1},
        "complementary_proximity": {}, "requires_displacement": True})
        for i in range(pairs)]
    single_modules = [([value], {"kind": "cavity", "evidence": "net_voxel_gain", "gain_voxels": 1})
                      for value in rows[2 * pairs:]]
    goal = make_goal(tmp_path)
    goal._modules = lambda sampler, rng, size, *args, **kwargs: iter(
        pair_modules if size == 2 else single_modules)
    # This fixture varies the complete pose, not alternative atom claims.
    goal.witnesses_for = lambda rows: iter(())
    attempted = []

    def admission(selected, witness):
        positions = tuple(value[0]["position"] for value in selected)
        attempted.append(positions)
        return {"accepted": accept(positions), "reason": "controlled_native_result"}

    sampler = make_sampler(goal, rows, admission, prioritized=True)
    return sampler, attempted


def test_composition_visits_another_prefix_before_exhausting_the_first_pair(tmp_path):
    # Pair 0 fails in every shown context. Pair 1 + pair 2 is accepted. A DFS
    # tries 79 second partners under pair 0 before ever testing that combination.
    sampler, attempted = composition_case(tmp_path, pairs=80, singles=0,
                                           accept=lambda positions: positions == (2, 3, 4, 5))
    try:
        selected = sampler.draw_unique(random.Random(0), 4, set(), witnesses_only=True, edit_count=4)
        assert selected is not None
        assert attempted[-1] == (2, 3, 4, 5)
        assert len(attempted) <= 3
    finally:
        sampler.close()


def test_composition_interleaves_partitions_before_a_pair_page_is_consumed(tmp_path):
    # Only four single modules together pass. The two-pair and pair-plus-two-
    # singles partitions each get one attempt before the four-single partition.
    sampler, attempted = composition_case(tmp_path, pairs=20, singles=4,
        accept=lambda positions: positions == (40, 41, 42, 43))
    try:
        selected = sampler.draw_unique(random.Random(0), 4, set(), witnesses_only=True, edit_count=4)
        assert selected is not None
        assert attempted[-1] == (40, 41, 42, 43)
        assert len(attempted) <= 3
    finally:
        sampler.close()


def test_a_native_rejected_module_remains_available_in_other_contexts(tmp_path):
    sampler, attempted = composition_case(tmp_path, pairs=4, singles=0, accept=lambda positions: False)
    try:
        assert sampler.draw_unique(random.Random(0), 4, set(), witnesses_only=True, edit_count=4) is None
        # Every distinct two-module combination is still tried once. A failure
        # involving pair 0 neither deletes pair 0 nor repeats its permutations.
        expected = {(2 * a, 2 * a + 1, 2 * b, 2 * b + 1)
                    for a in range(4) for b in range(a + 1, 4)}
        assert set(attempted) == expected
        assert len(attempted) == len(expected)
        assert not sampler.infeasible  # A page miss is not domain exhaustion.
    finally:
        sampler.close()


def test_composition_reaches_a_disjoint_module_after_many_shared_anchor_pairs(tmp_path):
    # Real pair streams can contain a long run for one anchor. All joins within
    # that run repeat site 0, but the last module makes a valid four-edit pose.
    # Structurally impossible joins must not consume its native lookahead.
    rows = [placement(pos, "V", {"CB": (10. * pos, 0., 0.)}) for pos in range(43)]
    goal = make_goal(tmp_path)
    evidence = {"kind": "pair", "anchor_kind": "cavity", "anchor_position": 0,
                "anchor": {"evidence": "net_voxel_gain", "gain_voxels": 1},
                "complementary_proximity": {}, "requires_displacement": True}
    modules = [([rows[0], rows[pos]], evidence) for pos in range(1, 41)]
    modules.append((rows[41:], {**evidence, "anchor_position": 41}))
    goal._modules = lambda sampler, rng, size, *args, **kwargs: iter(modules if size == 2 else ())
    goal.witnesses_for = lambda rows: iter(())
    attempted = []

    def admission(selected, witness):
        attempted.append(tuple(value[0]["position"] for value in selected))
        return {"accepted": attempted[-1] == (0, 1, 41, 42)}

    sampler = make_sampler(goal, rows, admission, prioritized=True)
    try:
        assert sampler.draw_unique(random.Random(0), 4, set(), witnesses_only=True, edit_count=4) is not None
        assert attempted == [(0, 1, 41, 42)]
    finally:
        sampler.close()


@pytest.mark.parametrize("previously_seen", [False, True])
def test_fair_composition_preserves_mixed_partition_domain_and_retained_partners(tmp_path, previously_seen):
    sampler, attempted = composition_case(tmp_path, pairs=3, singles=3, accept=lambda positions: False)
    goal = sampler.goal_order
    goal.targets = [target(7, "OG")]
    original = goal._modules

    def modules(*args, **kwargs):
        for rows, evidence in original(*args, **kwargs):
            if len(rows) == 2 and rows[0][0]["position"] == 0:
                evidence = {**evidence, "anchor": {**evidence["anchor"], "target_id": 0}}
            yield rows, evidence

    goal._modules = modules
    # Exhaustive oracle for this small page: every pair-pair or pair-single-
    # single grouping, excluding changes to pair 0's retained partner at site 6.
    expected = {(2 * a, 2 * a + 1, 2 * b, 2 * b + 1)
                for a in range(3) for b in range(a + 1, 3)}
    expected |= {(2 * a, 2 * a + 1, x, y)
                 for a in range(3) for x in range(6, 9) for y in range(x + 1, 9)
                 if a != 0 or x != 6}
    seen = {"AAVVVVAAA"} if previously_seen else set()
    if previously_seen:
        expected.remove((2, 3, 4, 5))
    try:
        assert sampler.draw_unique(random.Random(0), 4, seen, witnesses_only=True, edit_count=4) is None
        assert set(attempted) == expected
        assert len(attempted) == len(expected)
        assert not sampler.infeasible
    finally:
        sampler.close()
