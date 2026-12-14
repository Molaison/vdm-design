"""Regression for protein compression hidden by a ligand-only ordering proxy."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

from vdm_design.engine import _LigandPool
from vdm_design.goal_order import GoalOrder


def test_soft_compression_detects_current_clash_gap_without_deleting_pair_rescue():
    env = [(1, "CG", "A", np.array([2.6, 0., 0.]), 1.7),
           (0, "CA", "A", np.array([-1.5, 0., 0.]), 1.7),
           (0, "CB", "A", np.array([0., 0., 0.]), 1.7)]
    pool = _LigandPool((), Path("unused.pdb"), None, None, env,
                       cKDTree([x[3] for x in env]), set())
    row = ({"position": 0, "to": "A"}, ["CB"], np.array([[0., 0., 0.]]), np.array([1.7]))
    assert pool.clash([row], "B")[0] is None
    assert np.isclose(pool.compression_risk([row]), .8)
    assert pool.compression_risk([row], vacated_positions={1}) == 0


def test_less_compressed_conformer_is_prioritized_before_identity_representative_choice():
    order = object.__new__(GoalOrder)
    order.context = {"polar_inventory": True}
    order.targets = [{"kind": "ligand", "role_status": "known", "priority": 0}]
    order.radius, order.roles = 4., {}
    order.entries = {"ligand": [(0, "K", 0, "bad"), (0, "K", 0, "good")],
                     "protein": [], "cavity": [], "protein_ligand": []}
    order.reps = []
    order.pool = SimpleNamespace(goal_cache={})
    # The bad conformer points toward its target but compresses another residue.
    order.polar = SimpleNamespace(rank_targets=lambda *_a, **_kw: iter(order.entries["ligand"]))
    rows = {name: ({"position": 0, "to": "K", "path": name}, [], np.empty((0, 3)), [])
            for name in ("bad", "good")}
    order._risks = {"bad": (.8, 0), "good": (.1, 0)}
    order._ordering_rows = lambda sampler: {name: (row, frozenset(), True) for name, row in rows.items()}
    order._direct = lambda row, target, needs: (
        0 if row[0]["path"] == "bad" else .1, {"evidence": "polar_proximity"})
    bank = SimpleNamespace(path=Path("bank.sqlite"), metadata={"goal_reference": {"traversal": {"width": 8}}})
    weighted = SimpleNamespace(bank=bank, edit_budget=1)
    sampler = SimpleNamespace(weighted=weighted, sites={0}, counts={(0, "K"): 2})
    plans, _ = order._plans(sampler)
    assert len(plans) == 1
    assert plans[0][3] == "good"
    assert len(rows) == 2
