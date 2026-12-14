"""Native prefilter equivalence, conditional rescue and partial-page behavior."""
import hashlib
import itertools
import json
import random
import sqlite3
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial import cKDTree

from vdm_design.bank import PlacementBank, WeightedSites
from vdm_design.constraints import CompatibleSites
from vdm_design.eligibility import EligibleSites
from vdm_design.engine import _LigandPool


def make_bank(tmp_path, rows, representatives=()):
    path = tmp_path / "placements.sqlite"
    with sqlite3.connect(path) as db:
        db.executescript("""
            CREATE TABLE placements(path TEXT PRIMARY KEY,pos INTEGER,residue INTEGER,
              aa TEXT,score REAL,coords BLOB,source_id INTEGER);
            CREATE INDEX identity_paths ON placements(pos,aa,path);
            CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT);
            CREATE TABLE aa_atoms(aa TEXT PRIMARY KEY,names TEXT,radii BLOB);
            CREATE TABLE sites(pos INTEGER PRIMARY KEY,chain TEXT,residue INTEGER,original TEXT);
            CREATE TABLE source_records(source_id INTEGER PRIMARY KEY,details TEXT);
            CREATE TABLE goal_representatives(pos INTEGER,aa TEXT,kind TEXT,target_id INTEGER,path TEXT,count INTEGER);
        """)
        metadata = {
            "schema": "astrolabe.vdm_ligand_placement_bank.v2", "count": len(rows),
            "goal_reference": {"traversal": {"width": 8, "complete": False,
                                                "deferred_source_assignments": 500}},
        }
        db.executemany("INSERT INTO metadata VALUES(?,?)",
                       [(key, json.dumps(value)) for key, value in metadata.items()])
        db.execute("INSERT INTO aa_atoms VALUES(?,?,?)",
                   ("A", '["CB"]', np.array([1.7], dtype="<f8").tobytes()))
        for pos in sorted({row[1] for row in rows}):
            db.execute("INSERT INTO sites VALUES(?,?,?,?)", (pos, "A", pos + 1, "G"))
        for i, (path_name, pos, xyz) in enumerate(rows, 1):
            db.execute("INSERT INTO placements VALUES(?,?,?,?,?,?,?)",
                       (path_name, pos, pos + 1, "A", 0.,
                        np.asarray([xyz], dtype="<f8").tobytes(), -i))
            details = {"position": pos, "residue_number": pos + 1,
                       "from": "G", "to": "A", "key": path_name}
            db.execute("INSERT INTO source_records VALUES(?,?)", (-i, json.dumps(details)))
        for pos, count in Counter(row[1] for row in rows).items():
            first = next(row[0] for row in rows if row[1] == pos)
            db.execute("INSERT INTO goal_representatives VALUES(?,?,?,?,?,?)",
                       (pos, "A", "all", -1, first, count))
        for pos, kind, target, path_name in representatives:
            db.execute("INSERT INTO goal_representatives VALUES(?,?,?,?,?,?)",
                       (pos, "A", kind, target, path_name, 1))
    return PlacementBank(path)


def native_pool():
    # These isolated carbon atoms exercise the production clash predicate.  The
    # old sidechains are 4 A apart so one replacement can require either or both.
    environment = [(pos, "CB", "A", np.array(xyz, float), 1.7)
                   for pos, xyz in ((0, (0, 0, 0)), (1, (10, 0, 0)), (2, (14, 0, 0)))]
    environment.append((None, "C1", "L", np.array([100., 0., 0.]), 1.7))
    return _LigandPool(("test",), Path("parent.pdb"), None, None, environment,
                       cKDTree([row[3] for row in environment]), set())


def feasible_combinations(weighted, pool, budget):
    """Small exhaustive oracle using only the final native whole-pose rule."""
    answer = set()
    for size in range(1, budget + 1):
        for sites in itertools.combinations(sorted(weighted.sites), size):
            domains = [list(weighted.values(pos, "A", random.Random(0))) for pos in sites]
            for paths in itertools.product(*domains):
                rows = [weighted.materialize(path) for path in paths]
                reason, _ = pool.clash(rows, "L")
                if reason is None:
                    answer.add(paths)
    return answer


@pytest.mark.parametrize("policy", ["random", "representatives_first"])
def test_native_prefilter_preserves_exhaustive_oracle_and_pair_rescue(tmp_path, policy):
    rows = [
        ("fixed", 0, (100, 0, 0)),
        ("anchor", 0, (9, 0, 0)),
        ("over-budget", 0, (12, 0, 0)),
        ("orphan", 0, (14, 0, 0)),
        ("bad-representative", 1, (9.2, 0, 0)),
        ("rescue", 1, (20, 5, 0)),
        ("all-bad-site", 2, (100, 0, 0)),
        ("outside-mask", 4, (50, 0, 0)),
    ]
    bank = make_bank(tmp_path, rows, [(0, "polar", 0, "fixed"),
                                     (0, "cavity", -1, "anchor"),
                                     (1, "polar", 1, "bad-representative")])
    digest = hashlib.sha256(bank.path.read_bytes()).hexdigest()
    source = WeightedSites(bank, [1, 2, 3], [], rotamer_policy=policy)
    original_counts = dict(source.identity_counts)
    original_reps = list(source.representatives)
    pool = native_pool()
    queries = []
    source.db.set_trace_callback(queries.append)
    view = EligibleSites(source, pool, "L", edit_budget=2)
    try:
        assert not any("source_records" in query for query in queries)
        assert view.bank is bank and view.db is source.db
        assert view.count == 8 and view.eligible_count == 3
        assert view.eligibility_stats["input_placements"] == 7
        assert view.eligibility_stats["fixed_context_clash"] == 2
        assert view.eligibility_stats["edit_budget_rejected"] == 1
        assert view.eligibility_stats["unavailable_dependency_rejected"] == 1
        assert view.eligibility_stats["conditional_placements"] == 1
        assert view.eligibility_stats["clash_reasons"] == {"ligand_clash": 2}
        assert view.identity_counts == {(0, "A"): 1, (1, "A"): 2}
        assert source.identity_counts == original_counts
        assert source.representatives == original_reps
        assert view.representatives == [(0, "A", "cavity", -1, "anchor"),
                                        (1, "A", "polar", 1, "bad-representative")]
        assert view.identity_weights == {(0, "A"): 1., (1, "A"): 1.}
        assert view.space_size(2) == 3
        for seed in range(5):
            values = list(view.values(1, "A", random.Random(seed)))
            assert len(values) == len(set(values)) == 2
            assert set(values) == {"bad-representative", "rescue"}
        with pytest.raises(KeyError):
            view.materialize("fixed")

        assert feasible_combinations(view, pool, 2) == feasible_combinations(source, pool, 2)
        kernel_view = SimpleNamespace(
            sites=view.sites, identity_counts=view.identity_counts,
            identities=view.identities, identity_weights=view.identity_weights,
            representatives=(), materialize=view.materialize, values=view.values)
        kernel = CompatibleSites(kernel_view, pool, "L", "GGG")
        try:
            selected = kernel._geometry({0: "A", 1: "A"}, random.Random(0))
            assert {row[0]["key"] for row in selected} == {"anchor", "rescue"}
            assert pool.clash(selected, "L")[0] is None
        finally:
            kernel.close()
    finally:
        view.close()
    assert hashlib.sha256(bank.path.read_bytes()).hexdigest() == digest


def test_dependency_closure_can_empty_a_partial_page_without_claiming_exhaustion(tmp_path):
    bank = make_bank(tmp_path, [("needs-one", 0, (9, 0, 0)),
                                ("needs-two", 1, (14, 0, 0)),
                                ("fixed", 2, (100, 0, 0))])
    source = WeightedSites(bank, [1, 2, 3], [])
    traversal = dict(bank.metadata["goal_reference"]["traversal"])
    view = EligibleSites(source, native_pool(), "L", edit_budget=3)
    try:
        assert view.eligible_count == 0
        assert view.sites == {} and view.identity_counts == {}
        assert view.eligibility_stats["unavailable_dependency_rejected"] == 2
        assert list(view.values(0, "A", random.Random(0))) == []
        assert view.space_size(3) == 0
        assert bank.metadata["goal_reference"]["traversal"] == traversal
        assert traversal["complete"] is False
        assert source.count == 3
    finally:
        view.close()


def test_pool_cache_reuses_facts_but_invalidates_budget_mask_and_parent(tmp_path, monkeypatch):
    bank = make_bank(tmp_path, [("needs-two", 0, (12, 0, 0)),
                                ("one-free", 1, (20, 5, 0)),
                                ("two-free", 2, (30, 5, 0))])
    pool = native_pool()
    native_clash = pool.clash
    calls = []

    def counted_clash(*args, **kwargs):
        calls.append(1)
        return native_clash(*args, **kwargs)

    monkeypatch.setattr(pool, "clash", counted_clash)

    def view_for(budget, positions=(1, 2, 3)):
        return EligibleSites(WeightedSites(bank, positions, []), pool, "L", edit_budget=budget)

    first = view_for(3)
    try:
        assert first.allows("needs-two")
        assert first.eligibility_stats["cache_hit"] == 0
        assert first.eligibility_stats["native_clash_calls"] == 3
        reference_order = list(first.values(0, "A", random.Random(7)))
        # Public metadata belongs to the view, not to the cached facts.
        first.identity_counts.clear()
        first.eligibility_stats["clash_reasons"]["synthetic"] = 10
    finally:
        first.close()
    repeated = view_for(3)
    try:
        assert repeated.eligibility_stats["cache_hit"] == 1
        assert repeated.eligibility_stats["native_clash_calls"] == 0
        assert len(calls) == 3
        assert repeated.identity_counts == {(0, "A"): 1, (1, "A"): 1, (2, "A"): 1}
        assert "synthetic" not in repeated.eligibility_stats["clash_reasons"]
        assert list(repeated.values(0, "A", random.Random(7))) == reference_order
    finally:
        repeated.close()

    smaller_budget = view_for(2)
    try:
        assert smaller_budget.eligibility_stats["cache_hit"] == 0
        assert not smaller_budget.allows("needs-two")
        assert smaller_budget.eligibility_stats["edit_budget_rejected"] == 1
        assert len(calls) == 6
    finally:
        smaller_budget.close()

    smaller_mask = view_for(3, positions=(1, 2))
    try:
        assert smaller_mask.eligibility_stats["cache_hit"] == 0
        assert not smaller_mask.allows("needs-two")
        assert smaller_mask.eligibility_stats["clash_reasons"] == {"retained_atom_clash": 1}
        assert len(calls) == 8
    finally:
        smaller_mask.close()

    pool.identity = ("different-parent",)
    new_parent = view_for(3)
    try:
        assert new_parent.eligibility_stats["cache_hit"] == 0
        assert len(calls) == 11
    finally:
        new_parent.close()
