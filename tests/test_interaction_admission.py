"""A failed whole-pose contact must not discard a valid alternate rotamer."""
import random

from test_sequence_sampling import bank, kernel
from vdm_design.bank import WeightedSites
from vdm_design.goal_order import GoalOrder


def test_complete_search_keeps_an_alternate_after_interaction_rejection(tmp_path):
    b = bank(tmp_path, [("bad", 0, "N", {}), ("rescue", 0, "N", {})],
             [(0, "N", "polar", 0, "bad"), (0, "N", "polar", 1, "rescue")])
    weighted = WeightedSites(b, [1], [], rotamer_policy="representatives_first")
    sampler = kernel(weighted, "A")
    checked = []

    def admission(rows, witness):
        key = rows[0][0]["key"]
        checked.append(key)
        return {"accepted": key == "rescue", "reason": "unconfirmed_contact"}

    sampler.admission = admission
    try:
        rows = sampler.draw_unique(random.Random(0), 1, set(), edit_count=1)
        assert rows[0][0]["key"] == "rescue"
        assert checked == ["bad", "rescue"]
        assert "N" not in sampler.infeasible
    finally:
        sampler.close()
        weighted.close()


def test_goal_path_uses_the_same_whole_pose_admission(tmp_path):
    b = bank(tmp_path, [("bad", 0, "N", {}), ("rescue", 0, "N", {})])
    weighted = WeightedSites(b, [1], [])
    sampler = kernel(weighted, "A")
    goal = object.__new__(GoalOrder)
    goal.pool = sampler.pool
    goal._protected_sites = lambda evidence: set()

    def modules(*args, **kwargs):
        for key in ("bad", "rescue"):
            yield [sampler.candidate(key)[0]], {"kind": "protein", "test": key}

    goal._modules = modules
    goal.witnesses_for = lambda rows: iter(())
    sampler.goal_order = goal
    sampler.admission = lambda rows, witness: {
        "accepted": rows[0][0]["key"] == "rescue", "reason": "unconfirmed_contact"}
    try:
        rows = sampler.draw_unique(random.Random(0), 1, set(), edit_count=1)
        assert rows[0][0]["key"] == "rescue"
        assert sampler.goal_evidence["test"] == "rescue"
    finally:
        sampler.close()
        weighted.close()
