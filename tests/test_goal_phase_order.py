"""Phase fairness must not depend on already having accepted a candidate."""
from collections import Counter, defaultdict
import random

import pytest

from test_goal_validation import make_goal, make_sampler, placement
from test_interaction_contract import target


def phase_case(tmp_path, counts, accepted_kind):
    goal = make_goal(tmp_path, targets=[target(1, "N1", chain="B", kind="ligand")])
    goal.entries, goal.reps = defaultdict(list), []
    goal.pool.past_edits = set()
    rows, plans, expected = [], [], defaultdict(list)
    for kind, count in counts.items():
        aa, atom = {"ligand": ("N", "ND2"), "protein": ("A", "CB"), "cavity": ("V", "CB")}[kind]
        for rank in range(count):
            pos = len(rows)
            rows.append(placement(pos, aa, {atom: (10. * pos, 0., 0.)}))
            if kind == "ligand":
                direct = {"evidence": "polar_proximity", "atom": atom, "state": "ASN", "target_id": 0}
            elif kind == "protein":
                direct = {"evidence": "sidechain_polar_removal", "target_id": len(goal.targets)}
                goal.targets.append(target(pos + 1, "OG"))
            else:
                direct = {"evidence": "net_voxel_gain", "gain_voxels": 1}
            plans.append((kind, pos, aa, str(pos), frozenset(), float(rank), direct, False))
            expected[kind].append(pos)
    goal._plans = lambda sampler: (plans, {})
    # Each module has one controlled goal; a failed polar claim is never
    # relabeled as packing by the admission stand-in or an alternative witness.
    goal.witnesses_for = lambda rows: iter(())
    attempts = []

    def admission(selected, witness):
        attempts.append((witness["kind"], selected[0][0]["position"]))
        return {"accepted": witness["kind"] == accepted_kind, "reason": "controlled_phase_result"}

    sampler = make_sampler(goal, rows, admission, prioritized=True, original="S" * len(rows))
    sampler.usage = Counter()
    return goal, sampler, expected, attempts


@pytest.mark.parametrize("accepted_kind,maximum_checks", [("protein", 2), ("cavity", 3)])
def test_later_phase_is_reached_despite_256_failed_ligand_opportunities(tmp_path, accepted_kind, maximum_checks):
    goal, sampler, expected, attempts = phase_case(tmp_path,
        {"ligand": 256, "protein": 1, "cavity": 1}, accepted_kind)
    try:
        selected = sampler.draw_unique(random.Random(0), 1, set(), witnesses_only=True, edit_count=1)
        assert selected is not None
        assert sampler.goal_evidence["kind"] == accepted_kind
        assert attempts[-1] == (accepted_kind, expected[accepted_kind][0])
        assert len(attempts) <= maximum_checks
        assert not sampler.infeasible
    finally:
        sampler.close()


@pytest.mark.parametrize("dispatched", [0, 1, 2, 3])
def test_round_robin_preserves_every_module_and_its_phase_internal_order(tmp_path, dispatched):
    goal, sampler, expected, _ = phase_case(tmp_path,
        {"ligand": 4, "protein": 3, "cavity": 2}, "unused")
    try:
        modules = list(goal._modules(sampler, random.Random(7), 1, set(), dispatched, 32))
        actual = defaultdict(list)
        for group, witness in modules:
            actual[witness["kind"]].append(group[0][0]["position"])
        assert dict(actual) == dict(expected)
        assert len(modules) == sum(map(len, expected.values()))
        phases = ["ligand", "protein", "cavity", "pair"]
        phases = phases[dispatched:] + phases[:dispatched]
        assert [w["kind"] for _, w in modules[:3]] == [p for p in phases if p in expected]
        # Atom/state/target declarations retain their exact meaning.
        for _, witness in modules:
            if witness["kind"] == "ligand":
                assert (witness["atom"], witness["state"], witness["target_id"]) == ("ND2", "ASN", 0)
    finally:
        sampler.close()


@pytest.mark.parametrize("counts,accepted_kind", [
    ({"cavity": 2}, "cavity"), ({"protein": 2, "cavity": 1}, "protein"),
    ({"ligand": 2}, "ligand"),
])
def test_empty_phases_do_not_stall_or_drop_available_goals(tmp_path, counts, accepted_kind):
    _, sampler, _, attempts = phase_case(tmp_path, counts, accepted_kind)
    try:
        assert sampler.draw_unique(random.Random(3), 1, set(), witnesses_only=True, edit_count=1) is not None
        assert attempts[0][0] == accepted_kind
        assert len(attempts) == 1
    finally:
        sampler.close()
