"""Check actual serialized joint coordinates before reserving a sequence."""
from __future__ import annotations
from collections import OrderedDict
import hashlib
import json
import numpy as np
from .interaction_client import NativeObservationError
from .interaction_contract import AA3, ENERGY_SCHEMA, ENERGY_POLICY_SHA256, build_requirements, assess
from .diagnostics import compare_audits
from .preview import write_ligand_preview


def serialized_rows(rows):
    return [(p, names, np.array([[float(f"{float(x):.3f}") for x in point] for point in xyz],
            dtype=float).reshape(-1, 3), radii) for p, names, xyz, radii in rows]


class InteractionAdmission:
    """Validate the joint pose; rejection never reserves its sequence."""
    def __init__(self, engine, features, pool, goals):
        self.engine, self.features, self.pool, self.goals = engine, features, pool, goals
        if goals is None:
            raise ValueError("Verified vdM sampling requires a live goal context")
        if not hasattr(pool, "interaction_observations"):
            pool.interaction_observations = OrderedDict()
        if not hasattr(pool, "interaction_geometry"):
            pool.interaction_geometry = OrderedDict()
        self.observations = pool.interaction_observations
        self.geometry = pool.interaction_geometry

    def _preview(self, rows):
        sequence = list(self.features["sequence"])
        for placement, *_ in rows:
            sequence[placement["position"]] = placement["to"]
        directory = self.engine.output_dir / "interaction-validation"
        directory.mkdir(parents=True, exist_ok=True)
        suffix = ".pdb" if self.pool.source.suffix.lower() == ".pdb" else ".cif"
        preview = directory / ("candidate" + suffix)
        write_ligand_preview(self.pool.source, self.pool.model, self.features,
                             rows, "".join(sequence), preview)
        return preview, hashlib.sha256(preview.read_bytes()).hexdigest()

    def __call__(self, rows, witness):
        before = self.engine.validation_stats["native_observations"]
        result = self._validate(rows, witness)
        status = "accepted" if result.get("accepted") is True else str(result.get("reason", "unconfirmed"))
        self.engine.validation_stats["admission_" + status] += 1
        if self.engine.validation_stats["native_observations"] != before or result.get("accepted") is True:
            directory = self.engine.output_dir / "interaction-validation"
            directory.mkdir(parents=True, exist_ok=True)
            event = {"accepted": result.get("accepted") is True, "reason": status,
                     "failures": result.get("failures", []),
                     "candidate_structure_sha256": result.get("candidate_structure_sha256"),
                     "edits": [{"position": p["position"], "to": p["to"],
                                "placement_path": p.get("placement_path")} for p, *_ in rows],
                     "parent_structure": str(self.pool.source),
                     "goal": witness, "missing_edges": result.get("missing_edges", []),
                     "energy_policy_sha256": result.get("energy_policy_sha256"),
                     "native_pair_energy": result.get("native_pair_energy"),
                     "native_pair_energy_error": result.get("native_pair_energy_error"),
                     "new_unsatisfied": result.get("audit_delta", {}).get("complex", {}).get("new_unsatisfied", []),
                     "native_observations": self.engine.validation_stats["native_observations"]}
            with (directory / "admissions.jsonl").open("a") as stream:
                stream.write(json.dumps(event, allow_nan=False) + "\n")
        return result

    def _validate(self, rows, witness):
        rows = serialized_rows(rows)
        req = build_requirements(rows, witness, self.goals.context)
        if not req["valid"]:
            return {"accepted": False, "reason": req["reason"]}
        geometry_key = tuple((p["position"], p["to"], tuple(names), xyz.tobytes())
                             for p, names, xyz, _ in rows)
        preview = None
        geometry = self.geometry.get(geometry_key)
        if geometry is None:
            reason, _ = self.pool.clash(rows, self.features["ligand_chain"])
            if reason:
                return {"accepted": False, "reason": "serialized_" + reason}
            preview, sha = self._preview(rows)
            geometry = {"sha": sha, "packing": self.goals.joint_packing(rows)}
            self.geometry[geometry_key] = geometry
            if len(self.geometry) > 128:
                self.geometry.popitem(last=False)
        else:
            self.geometry.move_to_end(geometry_key)
        sha = geometry["sha"]
        req["candidate_structure_sha256"] = sha
        states = {f"{s['chain']}:{s['position']}": AA3[s["aa"]] for s in req["edited_residues"]}
        states.update({f"{s['chain']}:{s['position']}": s["residue_type"] for s in req["required_states"]})
        settings_key = json.dumps(self.engine.interaction_validation, sort_keys=True, allow_nan=False)
        key = sha, json.dumps(states, sort_keys=True), settings_key
        if key in self.observations:
            measured = self.observations[key]
            self.observations.move_to_end(key)
            self.engine.validation_stats["observation_cache_hits"] += 1
        else:
            if preview is None:
                preview, current_sha = self._preview(rows)
                if current_sha != sha:
                    raise NativeObservationError("Serialized geometry changed within the parent pool")
            measured = self.engine._interaction_observer().request(
                preview=preview, parent=self.pool.source, required_states=states)
            self.engine.validation_stats["native_observations"] += 1
        # Cached observations obey the same pose, state and protocol contract.
        self._check_observation(measured["observation"], sha)
        parent = measured.get("parent_observation")
        if not isinstance(parent, dict):
            raise NativeObservationError("Native observer omitted the paired parent observation")
        self._check_observation(parent, req["parent_structure_sha256"])
        bindings = {}
        for attribute, field in (("_validation_native_identity", "native_identity_sha256"),
                                 ("_validation_native_protocol", "protocol_sha256")):
            actual = measured["observation"].get(field)
            expected = getattr(self.engine, attribute, None)
            if not actual or expected not in (None, actual) or parent.get(field) != actual:
                raise NativeObservationError("Native interaction protocol differs from the trajectory state")
            bindings[attribute] = actual
        if "audit_delta" not in measured:
            try:
                measured["audit_delta"] = compare_audits(parent, measured["observation"])
            except (KeyError, TypeError, ValueError) as exc:
                raise NativeObservationError("Native parent and child audits are not comparable") from exc
        for attribute, actual in bindings.items():
            setattr(self.engine, attribute, actual)
        self.observations[key] = measured
        if len(self.observations) > 128:
            self.observations.popitem(last=False)
        packing = {"joint": True, **geometry["packing"],
                   "parent_structure_sha256": req["parent_structure_sha256"],
                   "candidate_structure_sha256": sha}
        result = assess(req, measured["observation"],
                        parent_observation=measured.get("parent_observation"), packing=packing)
        result.update(candidate_structure_sha256=sha, audit_delta=measured["audit_delta"])
        if result["accepted"] and measured["audit_delta"]["complex"]["new_unsatisfied"]:
            return {"accepted": False, "reason": "new_buried_unsatisfied_atoms",
                    "candidate_structure_sha256": sha,
                    "audit_delta": measured["audit_delta"]}
        if result["accepted"]:
            result.update(schema="vdm.validated_proposal.v1", requirements=req,
                          candidate_structure_sha256=sha,
                          parent_structure_sha256=req["parent_structure_sha256"], packing=packing,
                          audit_delta=measured["audit_delta"],
                          hydrogen_optimization=measured["observation"]["hydrogen_optimization"],
                          observed_residue_types=measured["observation"].get("residue_types"),
                          downstream_requirement="Apply the recorded residue states and revalidate after any coordinate change.",
                          native_protocol_sha256=measured["observation"].get("protocol_sha256"),
                          native_identity_sha256=measured["observation"].get("native_identity_sha256"))
        return result

    @staticmethod
    def _check_observation(observation, sha):
        if not isinstance(observation, dict):
            raise NativeObservationError("Native observer did not return an observation object")
        optimization = observation.get("hydrogen_optimization")
        if (observation.get("heavy_atoms_unchanged") is not True
                or not isinstance(optimization, dict) or optimization.get("performed") is not True
                or optimization.get("all_histidine_tautomers_fixed") is not True
                or optimization.get("flip_HNQ") is not False):
            raise NativeObservationError("Native observer did not establish fixed-heavy, fixed-state H optimization")
        provenance = observation.get("provenance")
        if not isinstance(provenance, dict) or provenance.get("structure_sha256") != sha:
            raise NativeObservationError("Native observation belongs to a different joint pose")
        energy = observation.get("energy_pairs")
        if (not isinstance(energy, dict) or energy.get("schema") != ENERGY_SCHEMA
                or energy.get("structure_sha256") != sha or energy.get("complete") is not True
                or energy.get("energy_policy_sha256") != ENERGY_POLICY_SHA256):
            raise NativeObservationError("Native observer omitted complete, pose-bound pair energies under the active policy")
