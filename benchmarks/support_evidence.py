"""Recount the original selected PL aliases without treating them as independent hits.

Usage: PYTHONPATH=src python benchmarks/support_evidence.py EVIDENCE_DIR OUTPUT.json
This is a retrospective evidence check, not a sampler benchmark or a source prior
estimated from the full library. It uses the archived native provenance records.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from vdm_design.priors import summarize_support
from vdm_design.state import file_reference


def recount(root):
    root = Path(root)
    path = root / "library/selected-full1-chemistry.json"
    audit = json.loads(path.read_text())
    comparisons = {case: json.loads((root / case / "candidate/source-comparison.json").read_text())
                   for case in ("gpcr", "zbv")}
    aliases = {}
    for case, data in comparisons.items():
        for proposal in data["records"]:
            for placement in proposal["placements"]:
                for hit in placement["pl"]:
                    aliases.setdefault((case, proposal["id"], placement["edit"], hit["observation"]), []).append(hit)
    rows, counters, pairs, sources, observations, assemblies, examples = [], Counter(), set(), set(), set(), set(), []
    for proposal in audit["proposals"]:
        for annotation in proposal["annotations"]:
            case, ordinal, edit = proposal["case"], proposal["ordinal"], annotation["edit"]
            oid, source = annotation["oid"], annotation["source"]
            options = aliases[(case, ordinal, edit, oid)]
            # One observation can have different Typed frames as well as an
            # Exact alias. Pair the actual archived match, not the first channel
            # occurrence. RMSD equality is record identity here, not a new
            # scientific matching threshold.
            channel = "typed_contact_frame" if annotation["match_type"] == "typed_frame" else "exact_radius2"
            matches = [hit for hit in options if hit["provenance"]["search_channel"] == channel
                       and hit["rmsd"] == annotation["rmsd"]]
            if len(matches) != 1:
                raise ValueError("Selected annotation does not identify one archived descriptor alias")
            provenance = matches[0]["provenance"]
            if channel == "typed_contact_frame":
                frame = provenance["query_frame_definition"]
                atoms = [frame[name] for name in ("center_atom", "base_atom", "plane_atom") if frame.get(name)]
                if atoms != annotation["query_atoms"]:
                    raise ValueError("Selected annotation and archived query frame differ")
            signature = provenance.get("role_signature", provenance.get("chemistry_signature"))
            stratum = dict(case=case, channel=channel, chemical_signature=signature,
                           backbone_condition="none")
            rows.append(dict(position=int(edit[1:-1]) - 1, aa=edit[-1], library=provenance["library_sha"],
                             observation_id=oid, source_id=source["pdb_id"].lower(), stratum=stratum))
            sources.add(source["pdb_id"].lower())
            observations.add((provenance["library_sha"], oid))
            assemblies.add(source["sha256"])
            pairs.add(json.dumps([source["sha256"], source["protein"], source["ligand"]], sort_keys=True))
            counters[channel] += 1
            for atom, distance, contact_type in annotation["source_center_contacts"]:
                counters["contact:" + contact_type] += 1
            examples.append(dict(case=case, proposal=ordinal, edit=edit, observation=oid,
                                 pdb_id=source["pdb_id"], channel=channel,
                                 chemical_signature=signature,
                                 source_frame_id=provenance.get("source_frame_id"),
                                 query_atoms=annotation["query_atoms"],
                                 library_support_count=provenance.get("support_count"),
                                 library_support_unit=provenance.get("support_unit")))
    summary = summarize_support(rows, row_unit="placement_source_alias")
    return dict(schema="vdm_design.selected_source_support.v1",
                scope="Original full-1 selected PL placements only. No inference about the unsampled candidate domain.",
                selected_aliases=len(rows), unique_observations=len(observations),
                distinct_structure_support=len(sources), distinct_assembly_support=len(assemblies),
                source_residue_ligand_pairs=len(pairs),
                independent_source_support=None, counts=dict(counters), rows=summary,
                selected_evidence=examples,
                sources=[file_reference(path), *[file_reference(root / c / "candidate/source-comparison.json") for c in comparisons]],
                decision="Keep uniform sequence priors. These selected-source counts cannot estimate an unbiased natural prior; "
                         "PDB support is available, homology-independent support and a matched background are not.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = recount(args.evidence)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k not in {"rows", "selected_evidence", "sources"}}, indent=2))
