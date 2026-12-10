import copy

import pytest

from vdm_design.diagnostics import (AUDIT_PROTOCOL_FIELDS, candidate_funnel, compare_audits, model_input_identity,
                                    proposal_delta, sampling_summary)


def atom(pos, name="OD1", residue="ASP", *, satisfied=False, buried=True, interface=True):
    return {"atom": {"chain": "A", "position": pos, "atom": name}, "residue_name": residue,
            "role": "ACCEPTOR", "source_present": True, "buried": buried,
            "interface": interface, "satisfied": satisfied}


def audit(atoms, hbonds=()):
    return {"polar_atoms": atoms, "hbonds": list(hbonds), "metrics": {"energy": 3.},
            "provenance": {key: "fixed-test" for key in AUDIT_PROTOCOL_FIELDS},
            "binder_chains": ["A"], "target_chains": ["B"]}


def test_delta_separates_repairs_removal_exposure_and_new_debt():
    parent = audit([atom(i) for i in range(1, 5)])
    child = audit([atom(1, satisfied=True), atom(3, buried=False), atom(4, interface=False), atom(5)])
    delta = compare_audits(parent, child)
    local = delta["interface"]
    assert (local["parent_buns"], local["child_buns"], local["net_buns_reduction"]) == (4, 1, 3)
    assert len(local["repaired_by_hbond"]) == len(local["removed_polar_atoms"]) == 1
    assert len(local["exposed_polar_atoms"]) == len(local["left_interface_scope"]) == 1
    assert len(local["new_unsatisfied"]) == 1
    assert delta["complex"]["net_buns_reduction"] == 2


def test_changed_sidechain_identity_is_not_a_retained_repair():
    parent = audit([atom(1, "NE2", "GLN")])
    child = audit([atom(1, "NE2", "HIS", satisfied=True)])
    result = compare_audits(parent, child)["interface"]
    assert len(result["removed_polar_atoms"]) == 1
    assert result["repaired_by_hbond"] == []


def test_incomparable_protocol_rejected_and_prediction_missing_is_null():
    parent = audit([atom(1)])
    preview = audit([atom(1, satisfied=True)])
    assert proposal_delta(parent, preview)["parent_to_predicted"] is None
    predicted = audit([atom(1)])
    result = proposal_delta(parent, preview, predicted)
    assert result["preview_repairs_retained_after_prediction"]["retained_count"] == 0
    bad = copy.deepcopy(preview)
    bad["provenance"]["buried_sasa_cutoff"] = "5.0"
    with pytest.raises(ValueError, match="protocols"):
        compare_audits(parent, bad)


def test_same_sequence_different_actual_model_inputs_have_different_ids():
    first = {"sequence": "ASD", "seed": 1, "template_sha256": "a"}
    assert model_input_identity(first) == model_input_identity(dict(reversed(list(first.items()))))
    assert model_input_identity(first) != model_input_identity({**first, "seed": 2})
    assert model_input_identity(first) != model_input_identity({**first, "template_sha256": "b"})
    with pytest.raises(ValueError):
        model_input_identity({})


def test_unknown_audit_protocol_is_not_treated_as_matching():
    unknown = audit([atom(1)])
    unknown["provenance"] = {"irrelevant": "metadata"}
    with pytest.raises(ValueError, match="missing"):
        compare_audits(unknown, unknown)


def test_evaluated_results_without_model_input_cannot_be_counted_as_zero():
    with pytest.raises(ValueError, match="model_input_id"):
        sampling_summary([{"evaluated": True}])


def test_hbond_contact_dedup_and_global_loss_remain_visible():
    atoms = [atom(1), atom(2), atom(3)]
    first = {"donor": atoms[0]["atom"], "acceptor": atoms[1]["atom"], "qualifying": True}
    second = {"donor": atoms[0]["atom"], "acceptor": atoms[2]["atom"], "qualifying": True}
    parent = audit(atoms, [first, first])
    child = audit(atoms, [second])
    delta = compare_audits(parent, child)
    assert len(delta["hbonds"]["lost"]) == len(delta["hbonds"]["gained"]) == 1
    assert delta["hbonds"]["retained_count"] == 0


def test_synthetic_added_atoms_are_excluded_from_retention_evidence():
    synthetic = atom(1, "OXT")
    synthetic["source_present"] = False
    delta = compare_audits(audit([synthetic]), audit([]))
    assert delta["complex"]["parent_buns"] == 0
    assert delta["complex"]["removed_polar_atoms"] == []


def test_unknown_funnel_stages_are_not_zero_and_failures_stay_in_denominator():
    assert candidate_funnel(unique_sequences=3)["evaluated_proposals"] is None
    with pytest.raises(ValueError):
        candidate_funnel(evaluated_proposals=1, improved_proposals=2)
    success = {"success": True, "seconds": 2., "cache_state": "built",
               "identity": {"sequence": "a"}, "edits": [{"position": 2, "to": "S"}]}
    result = sampling_summary([success, {"success": False, "seconds": 3., "reason": "infeasible"}])
    assert result["attempts"] == 2 and result["successful_proposals"] == 1
    assert result["sampling_seconds"] == 5. and result["unique_sequences_per_sampling_second"] == .2
    assert result["funnel"]["evaluated_proposals"] is None
