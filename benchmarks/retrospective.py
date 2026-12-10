"""Recompute bounded calibration summaries from the saved task-260 evidence bundle.

This is historical analysis, not a benchmark of the current refinement. Exported
atom audits are deliberately trimmed, so they cannot support a full atom-inventory
delta. Their retained paired summaries and selected contacts are used explicitly.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path, sources):
    sources[str(path)] = sha(path)
    return json.loads(path.read_text())


def prediction_batches(root, sources):
    throughput = {(r["case"], r["arm"]): r for r in csv.DictReader(
        (root / "throughput.csv").open(encoding="utf-8-sig"))}
    sources[str(root / "throughput.csv")] = sha(root / "throughput.csv")
    summary, details = [], []
    for case in ("gpcr", "zbv"):
        for arm in ("baseline", "candidate"):
            folder = root / case / arm
            paired = read(folder / "paired.json", sources)
            rep = {(r["id"], r["sample_id"]): r for r in read(folder / "repulsion.json", sources)}
            native = read(folder / "quality.json", sources)
            parents = {r["sample_id"]: r for r in paired if r["id"] == "00"}
            groups = defaultdict(list)
            for row in paired:
                if row["id"] != "00":
                    groups[row["id"]].append(row)
            parent_score = mean(r["score"] for r in parents.values())
            native_scores = {r["card"]: r["score"] for r in native["records"] if r["status"] == "scored"}
            values = []
            for identity, rows in sorted(groups.items()):
                valid = (len(rows) == len(parents) and {r["sample_id"] for r in rows} == set(parents)
                         and all(r["valid"] for r in rows))
                if not valid:
                    values.append({"case": case, "arm": arm, "id": identity, "valid": False})
                    continue
                for row in rows:
                    if row["repair"]["parent_audit"]["sha256"] != parents[row["sample_id"]]["audit"]["sha256"]:
                        raise ValueError("Prediction audit is paired to the wrong parent sample")
                score = mean(r["score"] for r in rows)
                if abs(score - native_scores[identity]) > 1e-8:
                    raise ValueError("Aggregated paired score does not reproduce the native evaluator")
                item = {
                    "case": case, "arm": arm, "id": identity, "valid": True, "samples": len(rows),
                    "score": score, "score_delta": score - parent_score,
                    "mean_net_buns_reduction": mean(r["repair"]["net_buns_reduction"] for r in rows),
                    "mean_new_unsatisfied": mean(len(r["repair"]["new_unsatisfied"]) for r in rows),
                    "mean_net_packing_A3": mean(r["packing"]["net_environment_occupancy_gain_A3"] for r in rows),
                    "mean_fa_rep_delta": mean(rep[identity, r["sample_id"]]["rep"] -
                                               rep["00", r["sample_id"]]["rep"] for r in rows),
                    "ligand_repaired_samples": sum(r["repair"]["confirmed_ligand_hbond_repairs"] > 0 for r in rows),
                }
                values.append(item)
            valid = [v for v in values if v["valid"]]
            improved = [v for v in valid if v["score_delta"] > 0]
            original = throughput[case, arm]
            if len(improved) != int(original["improving"]) or len(groups) != int(original["unique"]):
                raise ValueError("Stored throughput disagrees with sequence-level prediction outcomes")
            summary.append({
                "case": case, "arm": arm, "planned_proposals": int(original["planned"]),
                "generated_sequences": len(groups), "prediction_samples": sum(len(v) for v in groups.values()),
                "valid_sequences": len(valid), "score_improved_sequences": len(improved),
                "score_improved_but_mean_buns_worse": sum(v["mean_net_buns_reduction"] < 0 for v in improved),
                "score_improved_but_mean_repulsion_worse": sum(v["mean_fa_rep_delta"] > 0 for v in improved),
                "score_improved_with_neither_burden_worse": sum(v["mean_net_buns_reduction"] >= 0
                                                                and v["mean_fa_rep_delta"] <= 0 for v in improved),
                "all_sequences_with_new_unsatisfied": sum(v["mean_new_unsatisfied"] > 0 for v in valid),
                "original_evaluator_definition": native["quality_definition"],
            })
            details.extend(values)
    return summary, details


def contact_key(atom):
    return atom["chain"], atom["position"], atom["atom"]


def contacts(audit):
    return {(contact_key(h["donor"]), contact_key(h["acceptor"]))
            for h in audit["hbonds"] if h["qualifying"]}


def mechanism_retention(root, sources):
    targets = {
        "gpcr": {"direct_ligand": (("A", 88, "ND2"), ("B", 1, "N3")),
                 "second_shell": (("A", 266, "NE2"), ("A", 88, "OD1"))},
        "zbv": {"direct_ligand": (("A", 87, "NE2"), ("B", 1, "O1D")),
                "second_shell": (("A", 108, "ND2"), ("A", 87, "OE1"))},
    }
    result = []
    for case, expected in targets.items():
        preview = read(root / case / "ab.audit.json", sources)
        observed_preview = contacts(preview)
        paired = read(root / case / "mechanism/paired.json", sources)
        selected = [r for r in paired if r["id"] == "03"]
        predictions = [read(root / case / "mechanism" / ("03_" + r["sample_id"] + ".audit.json"), sources)
                       for r in selected]
        result.append({"case": case, "samples": len(selected),
            "contacts": {name: {"preview_present": key in observed_preview,
                                 "predicted_retained": sum(key in contacts(a) for a in predictions)}
                         for name, key in expected.items()},
            "preview_net_buns_reduction": preview["repair"]["net_buns_reduction"],
            "predicted_net_buns_reduction": [r["repair"]["net_buns_reduction"] for r in selected],
            "preview_packing_A3": preview["packing"]["net_environment_occupancy_gain_A3"],
            "predicted_mean_packing_A3": mean(r["packing"]["net_environment_occupancy_gain_A3"] for r in selected),
            "scope": "Only the two explicitly retained contacts; trimmed audits do not support whole-contact retention."})
    return result


def witness_calibration(root, sources):
    details = []
    for case in ("gpcr101", "drd101", "zbv001", "zbv002", "zbv003"):
        folder = root / "trajectory" / (case + "-wave3risk")
        rp = folder / "records.jsonl"
        sources[str(rp)] = sha(rp)
        records = {r["step"]: r for r in map(json.loads, rp.read_text().splitlines())}
        quality = read(folder / "quality/summary.json", sources)
        for q in quality:
            r = records[q["step"]]
            if not q["success"] or not r["success"]:
                details.append({"case": case, "step": q["step"], "success": False})
                continue
            evidence = r["telemetry"]
            if q["preview"]["path"] != evidence["preview_path"]:
                raise ValueError("Preview quality does not identify the same generated preview")
            w = evidence["repair_witness"]
            details.append({"case": case, "step": q["step"], "success": True,
                "parent_sha256": r["parent_sha256"], "preview_sha256": q["preview"]["sha256"],
                "goal_kind": w["kind"], "actual_edits": evidence["mutation_count"],
                "unmatched_polar_centers_proxy": w.get("unmatched_polar_centers"),
                "estimated_overlap_A_proxy": w.get("estimated_overlap_A"),
                "net_buns_reduction": q["net"], "new_unsatisfied": len(q["repair"]["new_unsatisfied"]),
                "ligand_hbond_repairs": q["ligand"], "net_packing_A3": q["volume"],
                "short_range_interface_energy_delta": q["metrics"]["short_range_interface_pair_energy"] -
                                                      q["reference"]["short_range_interface_pair_energy"]})
    summaries = []
    for kind in sorted({r["goal_kind"] for r in details if r["success"]}):
        rows = [r for r in details if r.get("goal_kind") == kind]
        summaries.append({"goal_kind": kind, "proposals": len(rows),
            "net_buns_improved": sum(r["net_buns_reduction"] > 0 for r in rows),
            "new_unsatisfied_present": sum(r["new_unsatisfied"] > 0 for r in rows),
            "ligand_hbond_repaired": sum(r["ligand_hbond_repairs"] > 0 for r in rows),
            "positive_packing": sum(r["net_packing_A3"] > 0 for r in rows),
            "short_range_energy_worse": sum(r["short_range_interface_energy_delta"] > 0 for r in rows)})
    return summaries, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence_bundle", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    sources = {}
    prediction_summary, prediction_rows = prediction_batches(args.evidence_bundle, sources)
    mechanism = mechanism_retention(args.evidence_bundle, sources)
    witnesses, witness_rows = witness_calibration(args.evidence_bundle, sources)
    zero_debt = [r for r in witness_rows if r.get("success")
                 and r["unmatched_polar_centers_proxy"] == 0]
    result = {"schema": "vdm_design.historical_calibration.v1",
              "scope": "Historical pre-composition-4 evidence; no new-code or channel-ablation claim.",
              "prediction_batches": prediction_summary, "mechanism_retention": mechanism,
              "preview_witness_calibration": witnesses,
              "polar_risk_proxy": {"zero_debt_proposals": len(zero_debt),
                                   "zero_debt_but_new_audited_unsatisfied": sum(r["new_unsatisfied"] > 0 for r in zero_debt),
                                   "qualification": "Local geometric unmatched-center proxy cannot certify zero whole-preview polar burden."},
              "sources_sha256": sources}
    (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    for name, rows in (("prediction_rows", prediction_rows), ("witness_rows", witness_rows)):
        (args.output / (name + ".jsonl")).write_text("".join(json.dumps(row) + "\n" for row in rows))
    print(json.dumps({k: v for k, v in result.items() if k != "sources_sha256"}, indent=2))


if __name__ == "__main__":
    main()
