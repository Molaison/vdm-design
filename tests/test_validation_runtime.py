"""Exercise the real dispatch/receipt boundary without a native installation.

Only the expensive observer and bank producer are controlled fixtures.  The
engine, request preparation, finite-domain search, native clash predicate,
admission contract, preview writer and scientific checkpoint remain real.
The returned observations are synthetic protocol fixtures, not new scientific
evidence about the toy coordinates.
"""
from collections import defaultdict
from contextlib import ExitStack
from copy import deepcopy
from functools import lru_cache
import json
from pathlib import Path
import queue
import sqlite3
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from Bio.PDB import MMCIFIO
from scipy.spatial import cKDTree

from vdm_design.admission import InteractionAdmission
from vdm_design.bank import PlacementBank, WeightedSites
from vdm_design.constraints import CompatibleSites
from vdm_design.eligibility import EligibleSites
from vdm_design.engine import DesignEngine, _LigandPool, _read_parent_model
from vdm_design.goal_order import GoalOrder
from vdm_design.interaction_client import NativeObservationError, NativeObserver
from vdm_design.request import DesignRequest, ProposalInfeasible
from vdm_design.state import ScientificState, file_reference

from test_eligibility import make_bank, native_pool
from test_interaction_contract import audit, bond, context, polar, ref, target
from energy_fixtures import favorable_energy_context


PROTOCOL = "1" * 64
NATIVE = "2" * 64
SETTINGS = {"command": ["controlled-native-observer"], "config": {"audit": "fixed"}}


@pytest.fixture
def engines(tmp_path, monkeypatch):
    monkeypatch.delenv("VDM_DESIGN_INTERACTION_VALIDATION", raising=False)
    backend, database = tmp_path / "backend", tmp_path / "database"
    backend.mkdir()
    (database / "ph").mkdir(parents=True)
    groups = tmp_path / "groups.json"
    groups.write_text(json.dumps({"0_0": {"cg": "ph", "lgd_sel": ["N1"]}}))
    opened = []

    def create(settings=SETTINGS):
        engine = DesignEngine(python_bin=sys.executable, repo_path=backend,
            database_path=database, cg_atommap=groups, output_dir=tmp_path / f"out-{len(opened)}",
            interaction_validation=deepcopy(settings))
        opened.append(engine)
        return engine

    yield create
    for engine in opened:
        engine.shutdown()


@pytest.fixture
def parent(tmp_path):
    rows = []

    def atom(kind, name, residue, chain, number, xyz, element):
        x, y, z = xyz
        rows.append(f"{kind:<6}{len(rows)+1:5d} {name:^4} {residue:>3} {chain}{number:4d}    "
                    f"{x:8.3f}{y:8.3f}{z:8.3f}{1.:6.2f}{0.:6.2f}          {element:>2}\n")

    for number, offset in ((1, 0.), (2, 10.)):
        for name, point, element in (("N", (0., 0., 0.), "N"),
                                     ("CA", (1.45, 0., 0.), "C"),
                                     ("C", (2., 1.4, 0.), "C"),
                                     ("O", (1.4, 2.4, 0.), "O")):
            atom("ATOM", name, "GLY", "A", number, (point[0] + offset, *point[1:]), element)
    atom("HETATM", "N1", "LIG", "B", 1, (.3, -6.5, 0.), "N")
    path = tmp_path / "parent.pdb"
    path.write_text("".join(rows) + "END\n")
    return path


def request(parent, **changes):
    return DesignRequest(**{**dict(structure=parent, receptor_chain="A", ligand_chain="B",
        ligand_ccd="LIG", mutable_sites=[0, 1], seed=7, edit_budget=1, run_id="run"), **changes})


class RecordingObserver:
    """Protocol-aware native stand-in that binds every reply to actual bytes."""
    def __init__(self, settings, *, protocol=PROTOCOL, identity=NATIVE, contacts=False):
        self.settings = deepcopy(settings)
        self.protocol, self.identity, self.contacts = protocol, identity, contacts
        self.requests, self.replies = [], []

    def request(self, *, preview, parent, required_states):
        def observe(path, child):
            model = _read_parent_model(Path(path))
            states = [(i, residue.resname) for i, residue in enumerate(model["A"], 1)]
            atoms, bonds = [], []
            if child and self.contacts:
                atoms = [polar(1, "OD1", "ASP", "ACCEPTOR", satisfied=True),
                         polar(1, "N1", "LIG", "DONOR", satisfied=True, chain="B")]
                bonds = [bond(ref(1, "N1", "B"), ref(1, "OD1"))]
            result = audit(atoms, bonds, states, structure=file_reference(path)["sha256"])
            result["residue_types"] = [{"chain": chain.id, "position": i, "residue_type": residue.resname}
                for chain in model for i, residue in enumerate(chain, 1)]
            result.update(heavy_atoms_unchanged=True, native_identity_sha256=self.identity,
                protocol_sha256=self.protocol, hydrogen_optimization={
                    "performed": True, "all_histidine_tautomers_fixed": True, "flip_HNQ": False})
            return result

        self.requests.append(dict(preview_bytes=Path(preview).read_bytes(),
            candidate_sha=file_reference(preview)["sha256"], parent_sha=file_reference(parent)["sha256"],
            required_states=deepcopy(required_states)))
        result = {"observation": observe(preview, True), "parent_observation": observe(parent, False)}
        favorable_energy_context(result["observation"], result["parent_observation"])
        self.replies.append(result)
        return result

    def close(self):
        pass


@pytest.fixture
def admission_case(engines, parent):
    engine = engines()
    features = engine.prepare(request(parent))
    pool = _LigandPool.build(("run", "admission-fixture", file_reference(parent)["sha256"]), features)
    ctx = context(target(1, "N1", chain="B", kind="ligand"))
    ctx["source"] = file_reference(parent)
    goals = SimpleNamespace(context=ctx, joint_packing=lambda rows: {
        "added_voxels": 0, "lost_voxels": 0, "net_voxel_gain": 0})
    names = ("CB", "CG", "OD1", "OD2")
    rows = [({"position": 0, "residue_number": 1, "from": "G", "to": "D"}, names,
             np.array([[1.45013, -1.50027, 0.], [1.45, -3., 0.],
                       [.3, -3.6, 0.], [2.6, -3.6, 0.]]), np.array([1.7, 1.7, 1.52, 1.52]))]
    witness = {"kind": "ligand", "evidence": "polar_proximity", "atom": "OD1",
               "state": "ASP", "target_id": 0}
    observer = RecordingObserver(engine.interaction_validation, contacts=True)
    engine._native_observer = observer
    admission = InteractionAdmission(engine, features, pool, goals)
    return SimpleNamespace(engine=engine, features=features, pool=pool, rows=rows, witness=witness,
                           observer=observer, admission=admission)


@pytest.mark.parametrize("entry", ["prepare", "sample"])
def test_missing_observer_fails_before_sampling_or_preparation(engines, tmp_path, entry):
    engine = engines(None)
    with pytest.raises(ValueError, match="require interaction_validation"):
        if entry == "prepare":
            engine.prepare(request(tmp_path / "intentionally-missing.pdb"))
        else:
            engine.sample({}, 1)
    assert engine.combination_pool is None and engine._session is None


@pytest.mark.parametrize("receipt", [None, {}, {"accepted": False}])
def test_unverified_proposal_cannot_materialize(engines, tmp_path, receipt):
    engine = engines()
    directory = tmp_path / "unverified-output"
    sampled = ({}, None, "D", [], {"interaction_validation": receipt})
    with pytest.raises(RuntimeError, match="interaction-unverified"):
        engine.materialize(sampled, directory, 1)
    assert not directory.exists()


@pytest.mark.parametrize("suffix", [".pdb", ".cif"])
def test_final_preview_sha_matches_the_observed_pose_and_receipt(admission_case, tmp_path, suffix):
    c = admission_case
    if suffix == ".cif":
        source = tmp_path / "parent.cif"
        writer = MMCIFIO()
        writer.set_structure(c.pool.model)
        writer.save(str(source))
        c.features = c.engine.prepare(request(source))
        c.pool = _LigandPool.build(("run", "admission-fixture", file_reference(source)["sha256"]), c.features)
        goals = deepcopy(c.admission.goals)
        goals.context["source"] = file_reference(source)
        c.admission = InteractionAdmission(c.engine, c.features, c.pool, goals)
    decision = c.admission(c.rows, c.witness)
    assert decision["accepted"], decision
    proposal = c.engine.materialize((c.features, c.pool, "DG", c.rows,
        {"interaction_validation": decision}), tmp_path / "delivered", 1)
    final = file_reference(proposal.preview)["sha256"]
    assert final == decision["candidate_structure_sha256"] == c.observer.requests[0]["candidate_sha"]
    assert decision["parent_structure_sha256"] == file_reference(c.pool.source)["sha256"]
    assert decision["requirements"]["candidate_structure_sha256"] == final
    assert decision["native_protocol_sha256"] == PROTOCOL
    assert c.observer.requests[0]["required_states"] == {"A:1": "ASP"}
    assert Path(proposal.preview).read_bytes() == c.observer.requests[0]["preview_bytes"]


def test_coordinate_change_after_validation_is_rejected_and_artifact_removed(admission_case, tmp_path):
    c = admission_case
    decision = c.admission(c.rows, c.witness)
    altered = deepcopy(c.rows)
    altered[0][2][0, 0] += .02
    directory = tmp_path / "altered"
    with pytest.raises(RuntimeError, match="differs from its validated joint pose"):
        c.engine.materialize((c.features, c.pool, "DG", altered,
            {"interaction_validation": decision}), directory, 2)
    assert not list(directory.iterdir())


def test_bare_accepted_flag_and_pose_sha_are_not_a_validation_receipt(admission_case, tmp_path):
    c = admission_case
    decision = c.admission(c.rows, c.witness)
    truncated = {"accepted": True, "candidate_structure_sha256": decision["candidate_structure_sha256"]}
    with pytest.raises(RuntimeError):
        c.engine.materialize((c.features, c.pool, "DG", c.rows,
            {"interaction_validation": truncated}), tmp_path / "truncated-receipt", 1)


@pytest.mark.parametrize("field", ["native_identity_sha256", "native_protocol_sha256"])
def test_materialization_rejects_a_receipt_from_a_different_native_protocol(admission_case, tmp_path, field):
    c = admission_case
    decision = deepcopy(c.admission(c.rows, c.witness))
    decision[field] = "f" * 64
    with pytest.raises(RuntimeError):
        c.engine.materialize((c.features, c.pool, "DG", c.rows,
            {"interaction_validation": decision}), tmp_path / "different-protocol", 1)


@pytest.mark.parametrize("damage", ["legacy_policy", "legacy_requirement_policy", "missing_pair_energy",
    "legacy_pair_policy", "pair_pose_mismatch", "incomplete_pairs", "repulsive_pair_failure"])
def test_materialization_rejects_pre_energy_policy_certificates(admission_case, tmp_path, damage):
    c = admission_case
    decision = deepcopy(c.admission(c.rows, c.witness))
    assert decision["accepted"]
    if damage == "legacy_policy":
        decision["energy_policy_sha256"] = "0" * 64
    elif damage == "legacy_requirement_policy":
        decision["requirements"].pop("energy_policy_sha256")
    elif damage == "missing_pair_energy":
        decision.pop("native_pair_energy")
    elif damage == "legacy_pair_policy":
        decision["native_pair_energy"]["energy_policy_sha256"] = "0" * 64
    elif damage == "pair_pose_mismatch":
        decision["native_pair_energy"]["candidate_structure_sha256"] = "0" * 64
    elif damage == "incomplete_pairs":
        decision["native_pair_energy"]["candidate_and_parent_complete"] = False
    else:
        decision["native_pair_energy"]["new_unfavorable_repulsive_pairs"] = [{"candidate_weighted_total": 39.41}]
    directory = tmp_path / damage
    binding = c.engine._validation_native_identity, c.engine._validation_native_protocol
    with pytest.raises(RuntimeError):
        c.engine._bind_native_validation(decision)
    assert binding == (c.engine._validation_native_identity, c.engine._validation_native_protocol)
    with pytest.raises(RuntimeError):
        c.engine.materialize((c.features, c.pool, "DG", c.rows,
            {"interaction_validation": decision}), directory, 1)
    assert not directory.exists()


@pytest.mark.parametrize("field,value", [("complete", False), ("energy_policy_sha256", "0" * 64),
                                       ("structure_sha256", "0" * 64)])
def test_cached_pair_energies_are_checked_against_pose_and_active_policy(admission_case, field, value):
    c = admission_case
    assert c.admission(c.rows, c.witness)["accepted"]
    c.observer.replies[0]["observation"]["energy_pairs"][field] = value
    with pytest.raises(NativeObservationError, match="pose-bound pair energies"):
        c.admission(c.rows, c.witness)
    assert len(c.observer.requests) == 1


def test_cache_reuses_observation_but_keeps_the_pose_contract(admission_case):
    c = admission_case
    first = c.admission(c.rows, c.witness)
    second = c.admission(c.rows, c.witness)
    assert first["accepted"] and second["accepted"]
    assert len(c.observer.requests) == 1
    assert c.engine.validation_stats["observation_cache_hits"] == 1
    # A stale/incorrect native receipt cannot become trusted because it was cached.
    c.observer.replies[0]["observation"]["provenance"]["structure_sha256"] = "0" * 64
    with pytest.raises(NativeObservationError, match="different joint pose"):
        c.admission(c.rows, c.witness)


@pytest.mark.parametrize("field,value", [("heavy_atoms_unchanged", False),
    ("hydrogen_optimization", {"performed": True, "all_histidine_tautomers_fixed": False, "flip_HNQ": False})])
def test_cached_native_flags_are_revalidated(admission_case, field, value):
    c = admission_case
    assert c.admission(c.rows, c.witness)["accepted"]
    c.observer.replies[0]["observation"][field] = value
    with pytest.raises(NativeObservationError, match="fixed-heavy, fixed-state"):
        c.admission(c.rows, c.witness)
    assert len(c.observer.requests) == 1


def test_changed_active_configuration_does_not_reuse_native_cache(admission_case):
    c = admission_case
    assert c.admission(c.rows, c.witness)["accepted"]
    c.engine.interaction_validation["config"]["audit"] = "different-audit"
    with pytest.raises(ValueError, match="configuration changed"):
        c.admission(c.rows, c.witness)
    assert c.engine.validation_stats["observation_cache_hits"] == 0
    assert len(c.observer.requests) == 1


@pytest.mark.parametrize("field", ["_validation_native_identity", "_validation_native_protocol"])
def test_cached_observation_must_match_the_trajectory_protocol(admission_case, field):
    c = admission_case
    assert c.admission(c.rows, c.witness)["accepted"]
    setattr(c.engine, field, "f" * 64)
    with pytest.raises(NativeObservationError, match="differs from the trajectory state"):
        c.admission(c.rows, c.witness)
    assert len(c.observer.requests) == 1


@pytest.fixture
def runtime(engines, parent, tmp_path, monkeypatch):
    bank = make_bank(tmp_path, [("first-a", 0, (1.45, -1.5, 0.)),
        ("first-b", 0, (1.45, -1.65, 0.)), ("second-a", 1, (11.45, -1.5, 0.))])
    ctx = {**context(), "source": file_reference(parent), "polar_center_radius_A": 4.}
    with sqlite3.connect(bank.path) as db:
        db.execute("UPDATE metadata SET value=? WHERE key='goal_reference'", (json.dumps({
            "context": ctx, "traversal": {"width": 8, "complete": True}}),))
    bank = PlacementBank(bank.path)
    grid = tmp_path / "packing-points.npy"
    np.save(grid, np.array([[1.45, -3., 0.], [11.45, -3., 0.]]))

    def goals(weighted, pool):
        goal = object.__new__(GoalOrder)
        goal.context, goal.targets, goal.receptor, goal.radius = ctx, [], "A", 4.
        goal.pool, goal.roles, goal.neighbors = pool, defaultdict(list), []
        goal.neighbor_tree = cKDTree(np.empty((0, 3)))
        goal.grid, goal._packing = {"comparison_points": {"path": str(grid)}}, None
        goal._coverage = lru_cache(maxsize=128)(goal._atom_voxels)
        goal.draw = lambda *args, **kwargs: None  # Exercise complete fallback, not ranking hints.
        return goal

    monkeypatch.setattr("vdm_design.goal_order.GoalOrder", goals)

    def create(*, protocol=PROTOCOL, settings=SETTINGS):
        engine = engines(settings)
        engine._sample = lambda features: bank  # Only the external library producer is omitted.
        engine._native_observer = RecordingObserver(engine.interaction_validation, protocol=protocol)
        return engine

    return SimpleNamespace(create=create, parent=parent, request=request(parent), bank=bank, context=ctx)


def test_complete_dispatch_and_resume_do_not_repeat_a_sequence(runtime):
    original = runtime.create()
    first = original.propose(runtime.request)
    checkpoint = original.snapshot_state(binding="run")
    assert original.combination_pool.seen == {first.sequence}
    assert "interaction_observations" not in checkpoint.payload["pool"]

    restored = runtime.create()
    restored.restore_state(checkpoint, binding="run")
    second = restored.propose(runtime.request)
    assert first.sequence != second.sequence
    assert {first.sequence, second.sequence} == {"AG", "GA"}
    assert restored.combination_pool.seen == {"AG", "GA"}
    assert len(restored._native_observer.requests) == 1  # Resume re-observes instead of restoring caches.
    with pytest.raises(ProposalInfeasible) as error:
        restored.propose(runtime.request)
    assert error.value.reason == "vdm_candidates_exhausted"
    assert len(restored._native_observer.requests) == 1


def test_completed_refill_replay_reserves_seen_before_geometry_rebuild(runtime):
    original = runtime.create()
    first = original.propose(runtime.request)
    restored = runtime.create()
    restored.restore_state(original.snapshot_state(binding="run"), binding="run")
    assert restored.combination_pool is None
    replayed = next(iter({"AG", "GA"} - {first.sequence}))
    restored.record_dispatched_combination(replayed)
    restored.record_dispatched_combination(replayed)
    assert set(restored._retained["seen"]) == {"AG", "GA"}
    assert len(restored._retained["seen"]) == 2
    with pytest.raises(ProposalInfeasible) as error:
        restored.propose(runtime.request)
    assert error.value.reason == "vdm_candidates_exhausted"
    assert restored.combination_pool.seen == {"AG", "GA"}
    assert not restored._native_observer.requests


def test_pending_batch_reservations_prevent_duplicate_sequence_draws(runtime):
    engine = runtime.create()
    features = engine.prepare(runtime.request)
    features["batch_reservations"] = {"AG"}
    sampled = engine.sample(features, 1)
    assert sampled[2] == "GA"
    assert engine.combination_pool.seen == set()  # The pending owner has not dispatched either sequence.
    assert len(engine._native_observer.requests) == 1


def test_failed_delivery_does_not_consume_the_sequence(runtime, monkeypatch):
    engine = runtime.create()
    materialize = engine.materialize
    sampled_sequences = []

    def fail(sampled, *args):
        sampled_sequences.append(sampled[2])
        raise RuntimeError("controlled delivery failure")

    monkeypatch.setattr(engine, "materialize", fail)
    with pytest.raises(RuntimeError, match="controlled delivery failure"):
        engine.propose(runtime.request)
    assert engine.combination_pool.seen == set()
    monkeypatch.setattr(engine, "materialize", materialize)
    delivered = engine.propose(runtime.request)
    assert delivered.sequence == sampled_sequences[0]
    assert engine.combination_pool.seen == {delivered.sequence}


def test_same_parent_coordinate_update_keeps_dispatched_sequence_history(runtime):
    engine = runtime.create()
    first = engine.propose(runtime.request)
    old_pool = engine.combination_pool
    # Replace one fixed backbone coordinate while retaining the same physical
    # chain, parent ID and sequence. The live native goal reference moves with it.
    lines = runtime.parent.read_text().splitlines(keepends=True)
    for i, line in enumerate(lines):
        if line.startswith("ATOM") and int(line[22:26]) == 2 and line[12:16].strip() == "O":
            lines[i] = line[:30] + f"{float(line[30:38]) + .1:8.3f}" + line[38:]
            break
    runtime.parent.write_text("".join(lines))
    runtime.context["source"] = file_reference(runtime.parent)
    second = engine.propose(runtime.request)
    assert engine.combination_pool is not old_pool
    assert {first.sequence, second.sequence} == {"AG", "GA"}
    assert engine.combination_pool.seen == {"AG", "GA"}
    assert len(engine._native_observer.requests) == 2


def test_configured_but_unavailable_observer_cannot_dispatch(runtime):
    engine = runtime.create(settings={"command": [str(runtime.parent.parent / "absent-native-executable")]})
    engine._native_observer = None
    with pytest.raises(FileNotFoundError):
        engine.propose(runtime.request)
    assert engine.combination_pool.seen == set()
    assert not (engine.output_dir / "previews").exists()


def test_speculative_factory_reserves_sequences_without_dispatch(runtime):
    engine = runtime.create()
    features = engine.prepare(runtime.request)

    class Window:
        def claim(self, binding, *, key, factory, directory):
            if not hasattr(self, "draw"):
                self.draw = factory(resources)
            return self.draw(binding.seed)

    with ExitStack() as resources:
        binding = SimpleNamespace(window=Window(), seed=7)
        features["draw_binding"] = binding
        first = engine.sample(features, 1)
        second = engine.sample(features, 1)
        assert {first[2], second[2]} == {"AG", "GA"}
        assert engine.combination_pool.seen == set()  # Only delivery advances durable scientific seen.
        with pytest.raises(ProposalInfeasible):
            engine.sample(features, 1)


def test_worker_returned_validation_protocol_is_bound_before_checkpoint(runtime):
    worker = runtime.create()
    selected = worker.sample(worker.prepare(runtime.request), 1)
    caller = runtime.create()
    features = caller.prepare(runtime.request)
    window = SimpleNamespace(claim=lambda binding, **kwargs: selected[1:])
    features["draw_binding"] = SimpleNamespace(window=window)
    assert caller._validation_native_identity is None
    assert caller._validation_native_protocol is None
    received = caller.sample(features, 1)
    assert received[-1]["interaction_validation"] == selected[-1]["interaction_validation"]
    state = caller.snapshot_state(binding="run")
    assert state.payload["native_validation_identity"] == NATIVE
    assert state.payload["native_validation_protocol"] == PROTOCOL
    assert not caller._native_observer.requests


def test_incompatible_worker_receipt_does_not_partially_bind_native_identity(runtime):
    worker = runtime.create()
    selected = worker.sample(worker.prepare(runtime.request), 1)
    caller = runtime.create()
    caller._validation_native_protocol = "f" * 64
    features = caller.prepare(runtime.request)
    features["draw_binding"] = SimpleNamespace(window=SimpleNamespace(
        claim=lambda binding, **kwargs: selected[1:]))
    with pytest.raises(RuntimeError, match="protocol differs"):
        caller.sample(features, 1)
    assert caller._validation_native_identity is None
    assert caller._validation_native_protocol == "f" * 64


def test_resume_rejects_a_changed_native_protocol_before_dispatch(runtime):
    original = runtime.create()
    first = original.propose(runtime.request)
    checkpoint = original.snapshot_state(binding="run")
    restored = runtime.create(protocol="a" * 64)
    restored.restore_state(checkpoint, binding="run")
    with pytest.raises(NativeObservationError, match="differs from the trajectory state"):
        restored.propose(runtime.request)
    assert restored.combination_pool.seen == {first.sequence}
    assert len(restored._native_observer.requests) == 1


@pytest.mark.parametrize("change", [
    {"command": ["another-native-observer"]}, {"config": {"audit": "changed"}},
    {"env": {"NATIVE_PROTOCOL": "changed"}},
])
def test_checkpoint_is_bound_to_observer_configuration(runtime, change):
    original = runtime.create()
    original.propose(runtime.request)
    checkpoint = original.snapshot_state(binding="run")
    changed = runtime.create(settings={**SETTINGS, **change})
    before = changed.snapshot_state(binding="run").to_dict()
    with pytest.raises(ValueError, match="Incompatible"):
        changed.restore_state(checkpoint, binding="run")
    assert changed.snapshot_state(binding="run").to_dict() == before
    assert not changed._native_observer.requests


def test_failed_reference_validation_does_not_publish_restored_fields(runtime):
    engine = runtime.create()
    engine.propose(runtime.request)
    before = engine.snapshot_state(binding="run")
    payload = deepcopy(before.payload)
    payload["pool"]["bank"]["sha256"] = "f" * 64
    payload["native_validation_identity"] = "a" * 64
    payload["native_validation_protocol"] = "b" * 64
    corrupt = ScientificState.create(before.protocol, before.identity, payload)
    pool = engine.combination_pool
    with pytest.raises(ValueError, match="reference changed"):
        engine.restore_state(corrupt, binding="run")
    assert engine.combination_pool is pool
    assert engine.snapshot_state(binding="run").to_dict() == before.to_dict()


def test_live_journal_readback_still_validates_referenced_bank_bytes(runtime):
    engine = runtime.create()
    engine.propose(runtime.request)
    checkpoint = engine.snapshot_state(binding="run")
    pool = engine.combination_pool
    with runtime.bank.path.open("ab") as handle:
        handle.write(b"changed-after-checkpoint")
    with pytest.raises(ValueError, match="reference changed"):
        engine.restore_state(checkpoint, binding="run")
    assert engine.combination_pool is pool
    assert engine._restored_binding is None


def test_changed_checkpoint_protocol_drops_old_native_derived_caches(runtime):
    engine = runtime.create()
    engine.propose(runtime.request)
    before = engine.snapshot_state(binding="run")
    assert engine.combination_pool.interaction_observations
    payload = deepcopy(before.payload)
    payload["native_validation_protocol"] = "b" * 64
    changed = ScientificState.create(before.protocol, before.identity, payload)
    engine.restore_state(changed, binding="run")
    assert engine.combination_pool is None
    assert engine._retained == payload["pool"]
    assert engine._validation_native_protocol == "b" * 64


def test_goal_plan_cache_respects_budget_changed_eligibility(tmp_path):
    bank = make_bank(tmp_path, [("needs-site-one", 0, (9., 0., 0.)),
        ("free-zero", 0, (30., 0., 0.)), ("free-one", 1, (40., 0., 0.))])
    pool = native_pool()
    old_keys = None
    for budget in (2, 1):
        weighted = WeightedSites(bank, [1, 2], [])
        view = EligibleSites(weighted, pool, "L", edit_budget=budget)
        sampler = CompatibleSites(view, pool, "L", "GGG")
        goal = object.__new__(GoalOrder)
        goal.pool, goal.context, goal.targets = pool, {}, []
        goal.entries = defaultdict(list, cavity=[(pos, "A", -1, path)
            for path, pos in (("needs-site-one", 0), ("free-zero", 0), ("free-one", 1)) if view.allows(path)])
        goal.reps = [(pos, aa, path) for pos, aa, _, path in goal.entries["cavity"]]
        goal._packing_gain = lambda row: 1
        try:
            plans, _ = goal._plans(sampler)
            keys = set(sampler.counts)
            if budget == 2:
                old_keys = keys
                assert any(plan[3] == "needs-site-one" for plan in plans)
            else:
                assert keys == old_keys
                assert not view.allows("needs-site-one")
                assert all(view.allows(plan[3]) for plan in plans)
                assert any(plan[3] == "free-zero" for plan in plans)
        finally:
            sampler.close()
            view.close()


@pytest.mark.parametrize("reply", ["not-json", json.dumps({"request_id": "old", "status": "ok", "observation": {}}),
    json.dumps({"request_id": "1", "status": "error", "error": "native failed"}), None])
def test_observer_protocol_errors_are_errors_not_scientific_exhaustion(tmp_path, reply):
    # Isolate the line protocol without starting a subprocess or a PyRosetta import.
    observer = object.__new__(NativeObserver)
    observer.settings = {"config": {}, "timeout_seconds": .01}
    observer.log_path = tmp_path / "native.log"
    observer.counter, observer.closed = 0, False
    observer.process = SimpleNamespace(poll=lambda: None,
        stdin=SimpleNamespace(write=lambda data: None, flush=lambda: None))
    observer.responses = queue.Queue()
    observer.responses.put(reply)
    with pytest.raises(NativeObservationError):
        observer.request(preview="candidate.pdb", parent="parent.pdb", required_states={})
