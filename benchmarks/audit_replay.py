"""Pair a real replay with the existing Astrolabe physical audit protocol.

Run in an interpreter with the user's Astrolabe/PyRosetta evaluator installed.
This optional benchmark client does not add an Astrolabe dependency to the core.
"""
import argparse
import json
from pathlib import Path

from vdm_design.diagnostics import proposal_delta
from vdm_design.state import file_reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("protocol_command", type=Path,
                        help="Existing task-260 physical-audit command.json")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("output must be new or empty")
    args.output.mkdir(parents=True, exist_ok=True)
    from astrolabe.posthoc import interface_audit
    from astrolabe.posthoc.vdm_packing import prepare, compare

    command = json.loads(args.protocol_command.read_text())["argv"]
    audit_parser = argparse.ArgumentParser()
    interface_audit.add_arguments(audit_parser)
    audit_args = audit_parser.parse_args(command[3:command.index("--goal-context-output")])
    rows = [json.loads(line) for line in (args.replay / "records.jsonl").read_text().splitlines()]
    parents, results = {}, []

    def audit(structure, label):
        audit_args.structure = str(structure)
        audit_args.output = str(args.output / (label + ".json"))
        if interface_audit.run_cli(audit_args) != 0:
            raise RuntimeError("Existing physical audit failed")
        return json.loads(Path(audit_args.output).read_text()), file_reference(audit_args.output)

    for row in rows:
        result = {"step": row["step"], "parent": row["parent"], "success": row["success"]}
        if row["success"]:
            request = row["request"]
            ref = file_reference(request["structure"])
            if ref != row["parent_reference"]:
                raise ValueError("Parent coordinates changed after replay")
            audit_args.binder_chains = [chain for chain in request["assembly"]
                                        if chain != request["ligand_chain"]]
            audit_args.target_chains = [request["ligand_chain"]]
            parent_key = ref["sha256"]
            if parent_key not in parents:
                label = "parent-" + parent_key[:16]
                parent, parent_audit = audit(request["structure"], label)
                grid = prepare(request["structure"], ligand_chain=request["ligand_chain"],
                               protein_chains=audit_args.binder_chains, output_dir=args.output / label)
                parents[parent_key] = parent, parent_audit, grid
            parent, parent_audit, grid = parents[parent_key]
            preview, preview_audit = audit(row["preview"], "step-" + str(row["step"]))
            packing = compare(row["preview"], grid)
            result.update(parent_audit=parent_audit, preview_audit=preview_audit,
                          preview=file_reference(row["preview"]), identity=row["identity"],
                          delta=proposal_delta(parent, preview, packing=packing))
        else:
            result["reason"] = row["reason"]
        results.append(result)
        (args.output / "deltas.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    (args.output / "protocol.json").write_text(json.dumps({
        "source_command": file_reference(args.protocol_command),
        "source_replay": file_reference(args.replay / "manifest.json"),
        "predicted_structures_evaluated": False,
        "qualification": "Fixed-parent previews only; prediction validation requires paired model outputs."
    }, indent=2) + "\n")
    print(json.dumps({"attempts": len(rows), "audited_previews": sum(bool(r["success"]) for r in rows)}))


if __name__ == "__main__":
    main()
