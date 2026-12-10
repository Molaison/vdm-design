"""Sequence identity, complete conformer coverage and conditional pair rescue."""
import json
import random
import sqlite3
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from vdm_design.bank import PlacementBank, WeightedSites
from vdm_design.constraints import CompatibleSites
from vdm_design.engine import DesignEngine


def bank(tmp_path, rows, representatives=()):
    """Build a compact bank with real SQLite coordinate and identity columns."""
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
        db.executemany("INSERT INTO metadata VALUES(?,?)", [
            ("schema", json.dumps("astrolabe.vdm_ligand_placement_bank.v2")),
            ("count", json.dumps(len(rows))),
        ])
        for aa in sorted({r[2] for r in rows}):
            db.execute("INSERT INTO aa_atoms VALUES(?,?,?)", (aa, '["CB"]', np.array([1.7], dtype='<f8').tobytes()))
        for pos in sorted({r[1] for r in rows}):
            db.execute("INSERT INTO sites VALUES(?,?,?,?)", (pos, "A", pos + 1, "A"))
        counts = Counter((r[1], r[2]) for r in rows)
        for i, (name, pos, aa, flags) in enumerate(rows, 1):
            db.execute("INSERT INTO placements VALUES(?,?,?,?,?,?,?)",
                       (name, pos, pos + 1, aa, 0., np.array([[i, 0., 0.]], dtype='<f8').tobytes(), -i))
            db.execute("INSERT INTO source_records VALUES(?,?)", (-i, json.dumps(dict(
                position=pos, residue_number=pos + 1, to=aa, **{"from": "A"}, key=name, **flags))))
        for (pos, aa), count in counts.items():
            first = next(r[0] for r in rows if r[1:3] == (pos, aa))
            db.execute("INSERT INTO goal_representatives VALUES(?,?,?,?,?,?)", (pos, aa, "all", -1, first, count))
        for pos, aa, kind, target, name in representatives:
            db.execute("INSERT INTO goal_representatives VALUES(?,?,?,?,?,?)", (pos, aa, kind, target, name, 1))
    return PlacementBank(path)


class Pool:
    def clash(self, rows, ligand_chain, *, vacated_positions=()):
        if any(r[0].get("invalid") for r in rows):
            return "backbone_clash", []
        keys = {r[0]["key"] for r in rows}
        if {"anchor", "bad-representative"} <= keys:
            return "new_sidechain_clash", []
        displaced = [(r[0]["position"], p) for r in rows for p in r[0].get("needs", ())]
        return None, displaced


def kernel(weighted, sequence="AA"):
    # Exercise the exact finite-domain fallback independently of goal ranking.
    view = SimpleNamespace(sites=weighted.sites, identity_counts=weighted.identity_counts,
                           identities=weighted.identities, identity_weights=weighted.identity_weights,
                           representatives=(), materialize=weighted.materialize, values=weighted.values)
    return CompatibleSites(view, Pool(), "L", sequence)


def test_representatives_are_lazy_and_complete(tmp_path):
    rows = [(f"p{i}", 0, "N", {}) for i in range(5)]
    b = bank(tmp_path, rows, [(0, "N", "polar", 0, "p4"), (0, "N", "cavity", -1, "p2"),
                              (0, "N", "polar", 1, "p4")])
    w = WeightedSites(b, [1], [], rotamer_policy="representatives_first")
    try:
        rng = random.Random(3)
        before = rng.getstate()
        it = w.values(0, "N", rng)
        assert [next(it), next(it)] == ["p2", "p4"]
        assert rng.getstate() == before  # no OFFSET query / random fallback needed yet
        values = ["p2", "p4", *it]
        assert len(values) == len(set(values)) == 5
        assert set(values) == {r[0] for r in rows}
    finally:
        w.close()


def test_representative_conflict_keeps_alternate_rotamer_rescue(tmp_path):
    rows = [("anchor", 0, "N", {"needs": [1]}),
            ("bad-representative", 1, "Q", {"needs": [0]}),
            ("rescue", 1, "Q", {"needs": [0]})]
    b = bank(tmp_path, rows, [(0, "N", "polar", 0, "anchor"), (1, "Q", "polar", 1, "bad-representative")])
    w = WeightedSites(b, [1, 2], [], rotamer_policy="representatives_first")
    k = kernel(w)
    try:
        selected = k.draw_unique(random.Random(0), 2, set(), edit_count=2)
        assert {r[0]["key"] for r in selected} == {"anchor", "rescue"}
        assert k.stats["materialized_candidates"] == 3
        k.candidate.cache_clear()
        k.compatible.cache_clear()
        replay = k.draw_unique(random.Random(0), 2, set(), edit_count=2)
        assert [r[0]["key"] for r in replay] == [r[0]["key"] for r in selected]
    finally:
        k.close()
        w.close()


def test_preferred_witness_reduces_unnecessary_coordinate_reads(tmp_path):
    rows = [(f"p{i}", 0, "N", {"invalid": i != 4}) for i in range(5)]
    b = bank(tmp_path, rows, [(0, "N", "polar", 0, "p4")])
    counts = {}
    for policy in ("random", "representatives_first"):
        w = WeightedSites(b, [1], [], rotamer_policy=policy)
        k = kernel(w, "A")
        try:
            selected = k._geometry({0: "N"}, random.Random(0))
            assert selected[0][0]["key"] == "p4"
            counts[policy] = k.stats["materialized_candidates"]
            assert set(w.values(0, "N", random.Random(0))) == {r[0] for r in rows}
        finally:
            k.close()
            w.close()
    assert counts == {"random": 2, "representatives_first": 1}


@pytest.mark.parametrize("policy", ["random", "representatives_first"])
def test_geometric_multiplicity_does_not_bias_sequence_identity(tmp_path, policy):
    rows = [(f"n{i}", 0, "N", {}) for i in range(40)] + [("q", 0, "Q", {})]
    b = bank(tmp_path, rows, [(0, "N", "polar", 0, "n39"), (0, "Q", "polar", 0, "q")])
    w = WeightedSites(b, [1], [], rotamer_policy=policy)
    k = kernel(w, "A")
    try:
        counts = Counter(k.draw_unique(random.Random(seed), 1, set(), edit_count=1)[0][0]["to"]
                         for seed in range(400))
        assert 160 < counts["N"] < 240
        assert w.identity_weights[0, "N"] == w.identity_weights[0, "Q"] == 1.
    finally:
        k.close()
        w.close()


def test_noop_and_seen_sequence_do_not_materialize(tmp_path):
    rows = [("noop", 0, "A", {}), ("n1", 0, "N", {}), ("n2", 0, "N", {}), ("q", 0, "Q", {})]
    b = bank(tmp_path, rows)
    w = WeightedSites(b, [1], [])
    k = kernel(w, "A")
    try:
        selected = k.draw_unique(random.Random(4), 1, {"N"}, edit_count=1)
        assert selected[0][0]["to"] == "Q"
        assert k.stats["materialized_candidates"] == 1
    finally:
        k.close()
        w.close()


def test_default_policy_checkpoint_identity_and_option_binding():
    engine = object.__new__(DesignEngine)
    attrs = dict(database_path="database", groups={"cg": 1}, repo_path="designer", multi_site=True,
                 binder_chain=None, ligand_chain=None, library_references={}, index=None,
                 indexed_backbone_gate="exact", rotamer_policy="random", source_channels="all",
                 pl_backbone_gate="none", typed_tolerances=None)
    engine.__dict__.update(attrs)
    baseline = engine._state_identity("run")
    assert "experimental_options" not in baseline
    engine.rotamer_policy = "representatives_first"
    assert engine._state_identity("run")["experimental_options"] == {"rotamer_policy": "representatives_first"}
    engine.rotamer_policy = "random"
    assert engine._state_identity("run") == baseline
