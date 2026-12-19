"""Check actual serialized joint coordinates before reserving a sequence."""
from __future__ import annotations
from collections import OrderedDict
from copy import deepcopy
import hashlib
import json
import numpy as np
from .interaction_client import NativeObservationError, policy_sha256_for
from .interaction_contract import AA3, ENERGY_SCHEMA, ENERGY_POLICY_SHA256, build_requirements, assess
from .diagnostics import compare_audits
from .preview import write_ligand_preview
from .tier1_field import REF2015_REF

_AA3_TO_1 = {
    **{v: k for k, v in AA3.items()},
    "HID": "H", "HIE": "H", "HIP": "H",
    "CYX": "C", "CYM": "C",
    "ASH": "D", "GLH": "E", "LYN": "K",
}

# Tier-2 admission ceilings (candidate minus parent, in weighted REU).
_TIER2_MAX_IFACE_UA_REP = 3.0
_TIER2_MAX_TOTAL_UA_REP_BASE = 4.0
_TIER2_MAX_TOTAL_UA_REP_PER_EXTRA_EDIT = 1.0
_TIER2_MAX_IFACE_NET_WITH_SOL_UA = 2.0
_TIER2_MAX_TOTAL_NET_WITH_SOL_UA_BASE = 3.0
_TIER2_MAX_TOTAL_NET_WITH_SOL_UA_PER_EXTRA_EDIT = 1.0


def _unpaired_cys_polar_claims(req, wt_sequence=""):
    """Return any claimed_hbonds edges where a mutated free CYS claims H-bonding via SG."""
    mutated_cys_sites = set()
    for edit in req.get("edited_residues", ()):
        if edit.get("aa") != "C":
            continue
        pos0 = int(edit["position"]) - 1
        wt_aa = wt_sequence[pos0] if 0 <= pos0 < len(wt_sequence) else None
        if wt_aa != "C":
            mutated_cys_sites.add((edit["chain"], int(edit["position"])))
    if not mutated_cys_sites:
        return []
    bad = []
    for claim in req.get("claims", ()):
        for ep_key in ("endpoint_a", "endpoint_b"):
            ep = claim.get(ep_key)
            if (
                isinstance(ep, dict)
                and ep.get("atom") == "SG"
                and (ep.get("chain"), ep.get("position")) in mutated_cys_sites
            ):
                bad.append(claim)
                break
    return bad


def _tier2_ref_delta(edits, candidate_obs, parent_obs):
    if edits is not None:
        total = 0.0
        for wt_aa, mut_aa in edits:
            if wt_aa in REF2015_REF and mut_aa in REF2015_REF:
                total += REF2015_REF[mut_aa] - REF2015_REF[wt_aa]
        return total
    cand_rt = candidate_obs.get("residue_types") if isinstance(candidate_obs, dict) else None
    par_rt = parent_obs.get("residue_types") if isinstance(parent_obs, dict) else None
    if isinstance(cand_rt, dict) and isinstance(par_rt, dict):
        total = 0.0
        for key, mut_res3 in cand_rt.items():
            wt_res3 = par_rt.get(key)
            if wt_res3 is None or wt_res3 == mut_res3:
                continue
            wt_aa = _AA3_TO_1.get(str(wt_res3).upper())
            mut_aa = _AA3_TO_1.get(str(mut_res3).upper())
            if wt_aa in REF2015_REF and mut_aa in REF2015_REF:
                total += REF2015_REF[mut_aa] - REF2015_REF[wt_aa]
        return total
    return 0.0


def _tier2_delta(candidate_obs, parent_obs, edits=None):
    cand_t2 = candidate_obs.get("tier2_physics") if isinstance(candidate_obs, dict) else None
    par_t2 = parent_obs.get("tier2_physics") if isinstance(parent_obs, dict) else None
    if not (isinstance(cand_t2, dict) and isinstance(par_t2, dict)):
        return None
    req_base = (
        "total_fa_sol",
        "interface_fa_sol",
        "total_ua_fa_rep",
        "interface_ua_fa_rep",
        "total_energy_with_sol_ua",
        "interface_energy_with_sol_ua",
    )
    for k in req_base:
        if k not in cand_t2 or k not in par_t2:
            return None

    d_sol = float(cand_t2["total_fa_sol"]) - float(par_t2["total_fa_sol"])
    d_lig_sol = float(cand_t2["interface_fa_sol"]) - float(par_t2["interface_fa_sol"])
    if (
        "total_pair_energy" in cand_t2 and "total_pair_energy" in par_t2
        and "interface_pair_energy" in cand_t2 and "interface_pair_energy" in par_t2
        and "total_raw_fa_rep" in cand_t2 and "total_raw_fa_rep" in par_t2
        and "interface_raw_fa_rep" in cand_t2 and "interface_raw_fa_rep" in par_t2
    ):
        # One-sided implicit-H UA excess: penalizes new mutant aliphatic/aromatic H clashes
        # at full +0.20 A strength without rewarding cavity-creating deletions of packed WT cores.
        # Compare ua_fa_rep against heavy_fa_rep (exact same heavy-atom pair mask) so explicit
        # polar-H repulsion in raw_fa_rep can never mask new implicit-H clashes.
        cand_tot_raw = float(cand_t2["total_raw_fa_rep"])
        par_tot_raw = float(par_t2["total_raw_fa_rep"])
        cand_lig_raw = float(cand_t2["interface_raw_fa_rep"])
        par_lig_raw = float(par_t2["interface_raw_fa_rep"])
        cand_tot_heavy = float(cand_t2["total_heavy_fa_rep"]) if "total_heavy_fa_rep" in cand_t2 else cand_tot_raw
        par_tot_heavy = float(par_t2["total_heavy_fa_rep"]) if "total_heavy_fa_rep" in par_t2 else par_tot_raw
        cand_lig_heavy = float(cand_t2["interface_heavy_fa_rep"]) if "interface_heavy_fa_rep" in cand_t2 else cand_lig_raw
        par_lig_heavy = float(par_t2["interface_heavy_fa_rep"]) if "interface_heavy_fa_rep" in par_t2 else par_lig_raw
        cand_tot_ua = float(cand_t2["total_ua_fa_rep"])
        par_tot_ua = float(par_t2["total_ua_fa_rep"])
        cand_lig_ua = float(cand_t2["interface_ua_fa_rep"])
        par_lig_ua = float(par_t2["interface_ua_fa_rep"])

        d_tot_ua_excess = max(0.0, max(0.0, cand_tot_ua - cand_tot_heavy) - max(0.0, par_tot_ua - par_tot_heavy))
        d_lig_ua_excess = max(0.0, max(0.0, cand_lig_ua - cand_lig_heavy) - max(0.0, par_lig_ua - par_lig_heavy))
        d_ua_rep = (cand_tot_raw - par_tot_raw) + d_tot_ua_excess
        d_lig_ua_rep = (cand_lig_raw - par_lig_raw) + d_lig_ua_excess
        d_tot_net = (float(cand_t2["total_pair_energy"]) - float(par_t2["total_pair_energy"])) + d_sol + d_tot_ua_excess
        d_lig_net = (float(cand_t2["interface_pair_energy"]) - float(par_t2["interface_pair_energy"])) + d_lig_sol + d_lig_ua_excess
    else:
        d_ua_rep = float(cand_t2["total_ua_fa_rep"]) - float(par_t2["total_ua_fa_rep"])
        d_lig_ua_rep = float(cand_t2["interface_ua_fa_rep"]) - float(par_t2["interface_ua_fa_rep"])
        d_tot_net = float(cand_t2["total_energy_with_sol_ua"]) - float(par_t2["total_energy_with_sol_ua"])
        d_lig_net = float(cand_t2["interface_energy_with_sol_ua"]) - float(par_t2["interface_energy_with_sol_ua"])

    d_ref = _tier2_ref_delta(edits, candidate_obs, parent_obs)
    return {
        "delta_fa_sol": d_sol,
        "delta_lig_fa_sol": d_lig_sol,
        "delta_ua_fa_rep": d_ua_rep,
        "delta_lig_ua_fa_rep": d_lig_ua_rep,
        "delta_ref": d_ref,
        "delta_total_energy_with_sol_ua": d_tot_net + d_ref,
        "delta_interface_energy_with_sol_ua": d_lig_net,
    }


def serialized_rows(rows):
    return [(p, names, np.array([[float(f"{float(x):.3f}") for x in point] for point in xyz],
            dtype=float).reshape(-1, 3), radii) for p, names, xyz, radii in rows]


class InteractionAdmission:
    """Validate the joint pose; rejection never reserves its sequence."""
    def __init__(self, engine, features, pool, goals, commit_binding=True):
        self.engine, self.features, self.pool, self.goals = engine, features, pool, goals
        self.commit_binding = bool(commit_binding)
        self._observed_native_identity = None
        self._observed_native_protocol = None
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
                     "tier2_delta": result.get("tier2_delta"),
                     "new_unsatisfied": result.get("audit_delta", {}).get("complex", {}).get("new_unsatisfied", []),
                     "native_observations": self.engine.validation_stats["native_observations"]}
            with (directory / "admissions.jsonl").open("a") as stream:
                stream.write(json.dumps(event, allow_nan=False) + "\n")
        return result

    def _validate(self, rows, witness):
        rows = serialized_rows(rows)
        settings = self.engine.interaction_validation
        policy_sha256 = policy_sha256_for(settings)
        req = build_requirements(rows, witness, self.goals.context, policy_sha256=policy_sha256)
        if not req["valid"]:
            return {"accepted": False, "reason": req["reason"]}
        bad_cys_claims = _unpaired_cys_polar_claims(req, self.features.get("sequence", ""))
        if bad_cys_claims:
            return {
                "accepted": False,
                "reason": "unverified_claimed_hbond",
                "failures": ["unverified_claimed_hbond"],
                "missing_edges": bad_cys_claims,
            }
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
        observer = self.engine._interaction_observer()
        if getattr(observer, "policy_sha256", policy_sha256) != policy_sha256:
            raise NativeObservationError("Interaction observer differs from the active policy")
        # Defaults and the contents of typing files can change independently of
        # the engine settings. Lightweight observers may expose only request().
        effective = getattr(observer, "effective_settings", getattr(observer, "settings", settings))
        key = (sha, json.dumps(states, sort_keys=True), policy_sha256,
               json.dumps(effective, sort_keys=True, allow_nan=False),
               getattr(observer, "native_identity_sha256", None), getattr(observer, "protocol_sha256", None))
        if key in self.observations:
            measured = self.observations[key]
            self.observations.move_to_end(key)
            self.engine.validation_stats["observation_cache_hits"] += 1
        else:
            if preview is None:
                preview, current_sha = self._preview(rows)
                if current_sha != sha:
                    raise NativeObservationError("Serialized geometry changed within the parent pool")
            measured = observer.request(
                preview=preview, parent=self.pool.source, required_states=states)
            self.engine.validation_stats["native_observations"] += 1
        # Cached observations obey the same pose, state and protocol contract.
        self._check_observation(measured["observation"], sha, policy_sha256)
        parent = measured.get("parent_observation")
        if not isinstance(parent, dict):
            raise NativeObservationError("Native observer omitted the paired parent observation")
        self._check_observation(parent, req["parent_structure_sha256"], policy_sha256)
        bindings = {}
        for attribute, local_attr, field in (
            ("_validation_native_identity", "_observed_native_identity", "native_identity_sha256"),
            ("_validation_native_protocol", "_observed_native_protocol", "protocol_sha256"),
        ):
            actual = measured["observation"].get(field)
            committed = getattr(self.engine, attribute, None)
            observed = getattr(self, local_attr, None)
            if (not actual
                    or committed not in (None, actual)
                    or observed not in (None, actual)
                    or parent.get(field) != actual):
                raise NativeObservationError("Native interaction protocol differs from the trajectory state")
            bindings[attribute] = (local_attr, actual)
        packing = {"joint": True, **geometry["packing"],
                   "parent_structure_sha256": req["parent_structure_sha256"],
                   "candidate_structure_sha256": sha}
        result = assess(req, measured["observation"], parent_observation=parent, packing=packing)
        # Reuse the comparison made for FastPhysical and polar removal. Other
        # external goals still require the admission-level BUN gate.
        if "audit_delta" not in result:
            try:
                result["audit_delta"] = compare_audits(parent, measured["observation"])
            except (KeyError, TypeError, ValueError) as exc:
                raise NativeObservationError("Native parent and child audits are not comparable") from exc
        for attribute, (local_attr, actual) in bindings.items():
            setattr(self, local_attr, actual)
            if self.commit_binding:
                setattr(self.engine, attribute, actual)
        self.observations[key] = measured
        if len(self.observations) > 128:
            self.observations.popitem(last=False)
        result["candidate_structure_sha256"] = sha
        wt_sequence = self.features.get("sequence", "")
        ref_edits = [
            (wt_sequence[p["position"]], p["to"])
            for p, *_ in rows
            if isinstance(p.get("position"), int) and 0 <= p["position"] < len(wt_sequence)
        ]
        t2_delta = _tier2_delta(measured["observation"], parent, edits=ref_edits)
        if t2_delta is not None:
            result["tier2_delta"] = t2_delta
        if result["accepted"] and result["audit_delta"]["complex"]["new_unsatisfied"]:
            result.update(accepted=False, reason="new_buried_unsatisfied_atoms")
            result["failures"].append(result["reason"])
        if result["accepted"] and t2_delta is not None:
            extra_edits = max(0, len(rows) - 1)
            max_total_ua_rep = _TIER2_MAX_TOTAL_UA_REP_BASE + _TIER2_MAX_TOTAL_UA_REP_PER_EXTRA_EDIT * extra_edits
            max_total_net = _TIER2_MAX_TOTAL_NET_WITH_SOL_UA_BASE + _TIER2_MAX_TOTAL_NET_WITH_SOL_UA_PER_EXTRA_EDIT * extra_edits
            if (t2_delta["delta_lig_ua_fa_rep"] > _TIER2_MAX_IFACE_UA_REP
                    or t2_delta["delta_ua_fa_rep"] > max_total_ua_rep):
                result.update(accepted=False, reason="tier2_united_atom_steric_clash")
                result["failures"].append(result["reason"])
            elif (t2_delta["delta_interface_energy_with_sol_ua"] > _TIER2_MAX_IFACE_NET_WITH_SOL_UA
                    or t2_delta["delta_total_energy_with_sol_ua"] > max_total_net):
                reason = (
                    "tier2_desolvation_penalty"
                    if (t2_delta["delta_lig_fa_sol"] > 0.5 or t2_delta["delta_fa_sol"] > 0.5)
                    else "tier2_net_energy_unfavorable"
                )
                result.update(accepted=False, reason=reason)
                result["failures"].append(result["reason"])
        if result["accepted"]:
            result.update(schema="vdm.validated_proposal.v1", requirements=req,
                          parent_structure_sha256=req["parent_structure_sha256"], packing=packing,
                          observed_residue_types=measured["observation"].get("residue_types"),
                          downstream_requirement="Apply the recorded residue states and revalidate after any coordinate change.",
                          native_protocol_sha256=measured["observation"].get("protocol_sha256"),
                          native_identity_sha256=measured["observation"].get("native_identity_sha256"))
        # Nested contact and provenance fields may still refer to cached evidence.
        return deepcopy(result)

    @staticmethod
    def _check_observation(observation, sha, policy_sha256=ENERGY_POLICY_SHA256):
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
                or energy.get("energy_policy_sha256") != policy_sha256):
            raise NativeObservationError("Native observer omitted complete, pose-bound pair energies under the active policy")
