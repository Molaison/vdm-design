import random
import json

import pytest

from vdm_design.benchmarking import matched_edit_draw, run_replay


def test_matching_actual_edits_keeps_later_rng_state():
    original = lambda rng, limit: rng.randint(1, limit)
    a, b = random.Random(36), random.Random(36)
    expected_draw = original(a, 4)
    forced = 1 if expected_draw != 1 else 4
    assert matched_edit_draw(original, forced)(b, 4) == forced
    assert a.getstate() == b.getstate()


def test_matched_count_cannot_shrink_or_overrun_mutable_domain():
    original = lambda rng, limit: rng.randint(1, limit)
    with pytest.raises(ValueError):
        matched_edit_draw(original, 0)
    with pytest.raises(ValueError, match="bound"):
        matched_edit_draw(original, 4)(random.Random(36), 2)


def test_initialization_failure_preserves_unexecuted_attempts(tmp_path, monkeypatch):
    from vdm_design.engine import DesignEngine

    def unavailable(**kwargs):
        raise FileNotFoundError("fixture assets unavailable")

    monkeypatch.setattr(DesignEngine, "open", unavailable)
    job = tmp_path / "job.json"
    job.write_text(json.dumps({"installation": {}, "request": {}}))
    trajectory = tmp_path / "trajectory"
    trajectory.mkdir()
    (trajectory / "workload.json").write_text(json.dumps({"schedule": [0], "parents": [{"id": 0}]}))
    (trajectory / "records.jsonl").write_text(json.dumps({"parent": 0}) + "\n")
    result = run_replay(job, trajectory, tmp_path / "result")
    assert result["execution_errors"] == 1 and result["unexecuted_attempts"] == 1
    assert result["attempts"] == 0
    assert result["initialization_failure"]["error_type"] == "FileNotFoundError"
    assert (tmp_path / "result" / "summary.json").is_file()


@pytest.mark.parametrize("failure", ["parent_hash", "missing_matched_count", "wrong_actual_count"])
def test_invalid_controls_stop_with_an_auditable_receipt(tmp_path, monkeypatch, failure):
    from vdm_design.engine import DesignEngine
    from vdm_design.request import Proposal
    from vdm_design.state import file_reference

    class FakeEngine:
        backend_source_sha256, library_references = "fixture", {}
        _draw_edit_count = staticmethod(lambda rng, limit: rng.randint(1, limit))
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def propose(self, request):
            return Proposal("NS", [{"position": 0, "to": "N"}, {"position": 1, "to": "S"}],
                            "preview", {"geometry": "built"})

    monkeypatch.setattr(DesignEngine, "open", lambda **kwargs: FakeEngine())
    parent = tmp_path / "parent.cif"
    parent.write_text("frozen fixture")
    job = tmp_path / "job.json"
    job.write_text(json.dumps({"installation": {}, "request": {
        "structure": str(parent), "receptor_chain": "A", "ligand_chain": "B", "ligand_ccd": "LIG",
        "mutable_sites": [0, 1], "seed": 1, "edit_budget": 2}}))
    trajectory = tmp_path / "trajectory"
    trajectory.mkdir()
    (trajectory / "workload.json").write_text(json.dumps({"schedule": [0], "budget": 2,
        "parents": [{"id": 0, "path": str(parent), "seqs": {"A": "AA"}}]}))
    old = {"step": 1, "parent": 0, "success": True, "eligible_positions": [0, 1], "seed": 1,
           "parent_sha256": file_reference(parent)["sha256"], "telemetry": {"mutation_count": 1}}
    if failure == "parent_hash": old["parent_sha256"] = "changed"
    if failure == "missing_matched_count": old["telemetry"] = {}
    (trajectory / "records.jsonl").write_text(json.dumps(old) + "\n")
    result = run_replay(job, trajectory, tmp_path / "result", force_matched_edits=True)
    assert result["execution_errors"] == 1 and result["abort_failure"] is not None
    assert result["first_proposal_latency_seconds"] is None
    if failure == "wrong_actual_count":
        assert result["attempts"] == 1 and result["unexecuted_attempts"] == 0
        assert result["failures"] == {"matched_control_violation": 1}
    else:
        assert result["attempts"] == 0 and result["unexecuted_attempts"] == 1
