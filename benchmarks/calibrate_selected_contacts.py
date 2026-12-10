"""Recompute selected real PL transfer errors from byte-pinned native assemblies.

This is selected-hit sensitivity, not full-library recall, design success or a
calibration of a default threshold. Original receipt mismatches are excluded.
"""
import argparse
from collections import Counter
import gzip
import hashlib
import io
import itertools
import json
from pathlib import Path
import re
from time import perf_counter

from Bio.PDB import MMCIFParser
from Bio.SeqUtils import seq1
import numpy as np

from vdm_core.pl_backbone import measure_structure, _key
from vdm_core.pl_catalog import backbone_frame
from vdm_core.typed_geometry import accepted, metrics, validate_tolerances


def structure(path):
    raw = Path(path).read_bytes()
    text = gzip.decompress(raw).decode() if str(path).endswith(".gz") else raw.decode()
    return MMCIFParser(QUIET=True, auth_chains=False, auth_residues=True).get_structure("native", io.StringIO(text))


def residue(model, identity):
    matches = [r for r in model[identity["label_asym_id"]]
               if r.id[1] == identity["auth_seq_id"] and r.id[2].strip() == identity.get("insertion_code", "")
               and r.resname == identity["component"]]
    if len(matches) != 1:
        raise ValueError("nonunique native source residue: " + str(identity))
    return matches[0]


def local_points(protein, ligand, names, typed):
    origin, rotation = backbone_frame({"backbone_named": {name: protein[name].coord for name in ("N","CA","C")}})
    real = np.asarray([ligand[name].coord for name in names], dtype=float)
    if typed and len(real) > 1:
        center = real[0]
        axis = real[1]-center; axis /= np.linalg.norm(axis)
        points = [center, center+axis]
        if len(real) == 3:
            vector = real[2]-center; vector -= axis*np.dot(axis,vector); vector /= np.linalg.norm(vector)
            points.append(center+vector)
        real = np.asarray(points)
    return (real-origin)@rotation


def run(evidence, sources, with_ss):
    started = perf_counter()
    selected = json.loads((evidence/"library/selected-full1-chemistry.json").read_text())
    parents = {name: structure(evidence/name/"parent.cif")[0] for name in ("gpcr","zbv")}
    backbone = {name: measure_structure(evidence/name/"parent.cif", with_ss=with_ss) for name in parents}
    cached = {}
    rows, geometries = [], []
    for proposal in selected["proposals"]:
        case = proposal["case"]
        parent = parents[case]
        target_ligand, = list(parent["B"])
        for annotation in proposal["annotations"]:
            source = annotation["source"]
            row = {"case":case, "proposal":proposal["ordinal"], "edit":annotation["edit"],
                   "observation_id":annotation["oid"], "pdb_id":source["pdb_id"],
                   "source_path":Path(source["path"]).name, "match_type":annotation["match_type"],
                   "recorded_virtual_rmsd_A":annotation["rmsd"],
                   "source_center_contacts":annotation["source_center_contacts"],
                   "target_role":annotation["target_role"]}
            path = sources/Path(source["path"]).name
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            row.update(source_sha256=digest, expected_source_sha256=source["sha256"])
            if digest != source["sha256"]:
                row["status"] = "source_snapshot_mismatch"
                rows.append(row); continue
            if digest not in cached:
                cached[digest] = structure(path), measure_structure(path, expected_sha256=digest, with_ss=with_ss)
            native_structure, native_backbone = cached[digest]
            model_id = source["protein"].get("model","1")
            native_model, = [m for m in native_structure if str(m.serial_num or m.id+1) == model_id]
            protein, ligand = residue(native_model,source["protein"]), residue(native_model,source["ligand"])
            old, number, new = re.fullmatch(r"([A-Z])(\d+)([A-Z])",annotation["edit"]).groups()
            target = parent["A"][int(number)]
            if seq1(target.resname) != old or seq1(protein.resname) != new:
                raise ValueError("receipt sequence identity does not match the original structures")
            typed = annotation["match_type"] == "typed_frame"
            a = local_points(protein,ligand,annotation["source_atoms"],typed)
            b = local_points(target,target_ligand,annotation["query_atoms"],typed)
            legacy = float(np.sqrt(np.mean(np.sum((a-b)**2,axis=1))))
            if typed and len(a) == 3:
                # Both plane signs were explicitly enumerated in the original catalog.
                legacy = min(float(np.sqrt(np.mean(np.sum((x-y)**2,axis=1))))
                    for sa,sb in itertools.product((-1,1),repeat=2)
                    for x in [np.stack([a[0],a[1],a[0]+sa*(a[2]-a[0])])]
                    for y in [np.stack([b[0],b[1],b[0]+sb*(b[2]-b[0])])])
            row.update(status="measured")
            if typed:
                row.update(recomputed_virtual_rmsd_A=legacy,
                           legacy_rmsd_reconstruction_error_A=abs(legacy-annotation["rmsd"]))
                row["geometry"] = {k:float(v[0]) if np.isfinite(v[0]) else None for k,v in metrics(a[None],b).items()}
                geometries.append((len(rows),a,b))
            else:
                row["geometry_status"] = "exact_atom_automorphism_not_in_selected_receipt"
            identity = source["protein"]
            native = native_backbone["records"].get(_key(model_id,identity["label_asym_id"],identity["auth_seq_id"],identity.get("insertion_code","")),{})
            target_bb = backbone[case]["records"].get(_key("1","A",int(number)),{})
            row["backbone"] = {"source":native, "target":target_bb}
            for mode in ("phi_psi","phi_psi_ss"):
                reject,unknown = False,False
                for angle in ("phi","psi"):
                    x,y=native.get(angle),target_bb.get(angle)
                    if x is None or y is None: unknown=True
                    elif abs((x-y+180.)%360.-180.) > 35.: reject=True
                if mode == "phi_psi_ss":
                    x,y=native.get("sse"),target_bb.get("sse")
                    if x is None or y is None: unknown=True
                    elif x != y: reject=True
                row[mode] = "reject" if reject else "retain_unknown" if unknown else "retain"
            rows.append(row)
    grid=[]
    for position,axis,plane in itertools.product((.25,.5,.75,1.),(15.,30.,60.,None),(15.,30.,60.,None)):
        policy = validate_tolerances({"position_A":position,"axis_deg":axis,"plane_deg":plane})
        retained=[i for i,a,b in geometries if accepted(a[None],b,policy)[0]]
        edits={(rows[i]["case"],rows[i]["proposal"],rows[i]["edit"]) for i in retained}
        grid.append({"tolerances":policy,"measured_typed_aliases":len(geometries),"retained_typed_aliases":len(retained),
                     "selected_edit_instances_with_retained_PL_alias":len(edits),"retained_row_indices":retained})
    summary={"aliases":len(rows),"measured":sum(r["status"]=="measured" for r in rows),
             "typed_measured":len(geometries),"native_files_sha_verified":len(cached),
             "source_snapshot_mismatch":sum(r["status"]=="source_snapshot_mismatch" for r in rows),
             "phi_psi":dict(Counter(r["phi_psi"] for r in rows if r["status"]=="measured")),
             "phi_psi_ss":dict(Counter(r["phi_psi_ss"] for r in rows if r["status"]=="measured")),
             "max_typed_rmsd_reconstruction_error_A":max(r["legacy_rmsd_reconstruction_error_A"] for r in rows if "legacy_rmsd_reconstruction_error_A" in r),
             "seconds":perf_counter()-started}
    measurements = {"target:"+name: {k:v for k,v in document.items() if k != "records"}
                    for name,document in backbone.items()}
    measurements.update({"source:"+digest: {k:v for k,v in document.items() if k != "records"}
                         for digest,(_,document) in cached.items()})
    summary["source_ss_unknown_aliases"] = sum(r["status"] == "measured" and r["backbone"]["source"].get("sse") is None for r in rows)
    summary["target_ss_unknown_aliases"] = sum(r["status"] == "measured" and r["backbone"]["target"].get("sse") is None for r in rows)
    return {"schema":"vdm_selected_native_calibration_v1", "scope":"25 previously selected PL aliases from two fixed real parents; no unsampled candidates or new predictions",
            "interpretation":"Sensitivity evidence only. No new default calibrated; selected-hit truncation prevents design-effect or recall estimates. Edit instances are keyed by case/proposal/edit, not globally unique coordinate placements.",
            "with_dssp":with_ss, "structure_measurements":measurements,
            "summary":summary, "rows":rows, "typed_sensitivity":grid}


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--evidence",type=Path,required=True)
    parser.add_argument("--sources",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--with-ss",action="store_true")
    args=parser.parse_args()
    result=run(args.evidence,args.sources,args.with_ss)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps(result["summary"],indent=2))
