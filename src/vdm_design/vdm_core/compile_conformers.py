"""Compile every complete central X10 sidechain into fixed-stride mmap arrays.

No ligand query, score rank, rotamer cap, or AA proposal policy is applied here.
The source central-residue backbone annotation is checked before publication.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from Bio.PDB.ic_data import residue_atom_bond_state
from Bio.SeqUtils import seq3

from .compiled_catalog import CompiledCatalog, sha256

FORMAT = "combs-central-conformer-arrays-v1"
CANONICAL = "ACDEFGHIKLMNPQRSTVWY"
MAINCHAIN = {"N", "CA", "C", "O", "OXT"}


def atom_store_identity(catalog):
    entries = [item for item in catalog.manifest["files"]
               if not item["file"].endswith((".descriptors.npy", ".motif_ids.npy"))]
    values = [(item["file"], item["sha256"]) for item in entries]
    return hashlib.sha256(json.dumps(values, separators=(",", ":")).encode()).hexdigest()


def sidechain_elements(aa):
    return {} if aa == "G" else {
        "CB": "C", **{name: state[0] for name, state in residue_atom_bond_state.get(aa, {}).items()}}


def extract_arrays(source, aa):
    names = sorted(sidechain_elements(aa))
    requested = names + ["N", "CA", "C", "O"]
    ids = np.flatnonzero(source.array("central_aa") == seq3(aa).upper())
    if not len(ids):
        return None
    dictionaries = source.dictionaries
    name_order = np.full(len(dictionaries["name"]), -1, dtype=np.int16)
    for index, name in enumerate(requested):
        if name in dictionaries["name"]:
            name_order[dictionaries["name"].index(name)] = index
    rows = np.flatnonzero((source.array("chain") == dictionaries["chain"].index("X")) &
                         (source.array("resnum") == 10) &
                         (source.array("resname") == dictionaries["resname"].index(seq3(aa).upper())))
    motif_ids = np.searchsorted(source.array("offsets"), rows, side="right") - 1
    local_ids = np.searchsorted(ids, motif_ids)
    if np.any(local_ids >= len(ids)) or not np.array_equal(ids[local_ids], motif_ids):
        raise ValueError("central motif identity disagrees with its residue atom rows")
    atom_orders = name_order[source.array("name")[rows]]
    known = atom_orders >= 0
    flat = local_ids[known] * len(requested) + atom_orders[known]
    counts = np.bincount(flat, minlength=len(ids) * len(requested)).reshape(len(ids), len(requested))
    row_ids = np.full(counts.shape, -1, dtype=np.int64)
    row_ids.reshape(-1)[flat] = rows[known]
    sc_heavy = np.array([name not in MAINCHAIN and
                         not name.lstrip("0123456789").startswith(("H", "D"))
                         for name in dictionaries["name"]], dtype=bool)
    sc_counts = np.bincount(local_ids[sc_heavy[source.array("name")[rows]]], minlength=len(ids))
    valid = np.all(counts[:, :-1] == 1, axis=1) & (counts[:, -1] <= 1) & (sc_counts == len(names))
    # Every central atom must carry one uniform residue backbone annotation.
    # Do not silently approximate an ANY-central-row predicate by the CA row.
    ca_rows = row_ids[:, len(names) + 1]
    uniform = np.ones(len(ids), dtype=bool)
    with_ca = ca_rows[local_ids] >= 0
    for column in ("phi", "psi", "dssp"):
        values = source.array(column)
        observed = values[rows[with_ca]]
        reference = values[ca_rows[local_ids[with_ca]]]
        equal = ((observed == reference) | (np.isnan(observed) & np.isnan(reference))
                 if np.issubdtype(values.dtype, np.floating) else observed == reference)
        uniform[np.unique(local_ids[with_ca][~equal])] = False
    if np.any(valid & ~uniform):
        raise ValueError("nonuniform central X10 annotations require an explicit ragged backbone domain")
    kept = np.flatnonzero(valid)
    selected = row_ids[kept]
    ca_rows = selected[:, len(names) + 1]
    coords = source.array("coords")
    sc = np.ascontiguousarray(coords[selected[:, :len(names)]])
    bb = np.full((len(kept), 4, 3), np.nan, dtype=coords.dtype)
    bb[:, :3] = coords[selected[:, len(names):len(names) + 3]]
    have_o = selected[:, -1] >= 0
    bb[have_o, 3] = coords[selected[have_o, -1]]
    arrays = dict(motif_ids=ids[kept], coords=sc, backbone=bb,
                  phi=np.asarray(source.array("phi")[ca_rows]),
                  psi=np.asarray(source.array("psi")[ca_rows]),
                  dssp=np.asarray(dictionaries["dssp"])[source.array("dssp")[ca_rows]],
                  score=np.asarray(source.array("score")[ids[kept]]))
    return dict(arrays=arrays, sidechain_names=names,
                elements=[sidechain_elements(aa)[name] for name in names],
                source_motifs=len(ids), complete_motifs=len(kept),
                rejected_incomplete_motifs=int((~valid).sum()),
                central_annotation_uniform=True)


def compile_conformers(compiled_catalog, database_path, output):
    started = time.perf_counter()
    catalog = CompiledCatalog(compiled_catalog, database_path)
    output = Path(output).resolve()
    temporary = output.with_name(output.name + ".building")
    if output.exists() or temporary.exists():
        raise FileExistsError("conformer compilation requires a new output directory")
    temporary.mkdir(parents=True)
    manifest = dict(format=FORMAT, source_manifest_sha256=catalog.manifest["source_manifest_sha256"],
                    atom_store_sha256=atom_store_identity(catalog),
                    parent_catalog_sha256=sha256(catalog.directory / "catalog.json"),
                    compiler_sha256=sha256(__file__), units="angstrom",
                    coordinate_frame=catalog.manifest["coordinate_frame"],
                    backbone_annotation="uniform central source X10 only", groups=[], files=[])
    for cg in sorted(catalog.manifest["cgs"]):
        source = catalog.cg(cg)
        cg_source, cg_complete = 0, 0
        for aa in CANONICAL:
            compiled = extract_arrays(source, aa)
            if compiled is None:
                continue
            directory = temporary / cg / aa
            directory.mkdir(parents=True)
            arrays = compiled.pop("arrays")
            for name, values in arrays.items():
                path = directory / (name + ".npy")
                np.save(path, values, allow_pickle=False)
                stat = path.stat()
                manifest["files"].append(dict(file=str(path.relative_to(temporary)), bytes=stat.st_size,
                    mtime_ns=stat.st_mtime_ns, sha256=sha256(path), shape=list(values.shape), dtype=str(values.dtype)))
                path.chmod(0o444)
            manifest["groups"].append(dict(cg=cg, aa=aa, directory=str(directory.relative_to(temporary)), **compiled))
            cg_source += compiled["source_motifs"]
            cg_complete += compiled["complete_motifs"]
        if cg_source != source.metadata["motifs"]:
            raise ValueError("complete catalog contains an unaccounted noncanonical motif")
        print(json.dumps(dict(cg=cg, source_motifs=cg_source, complete_motifs=cg_complete)), flush=True)
    manifest["source_motifs"] = sum(group["source_motifs"] for group in manifest["groups"])
    manifest["complete_motifs"] = sum(group["complete_motifs"] for group in manifest["groups"])
    manifest["wall_seconds"] = time.perf_counter() - started
    (temporary / "conformers.json").write_text(json.dumps(manifest, indent=2))
    (temporary / "conformers.json").chmod(0o444)
    temporary.rename(output)
    print(json.dumps(dict(status="complete", output=str(output),
        source_motifs=manifest["source_motifs"], complete_motifs=manifest["complete_motifs"],
        wall_seconds=manifest["wall_seconds"])), flush=True)


class ConformerCatalog:
    def __init__(self, directory, compiled_catalog):
        self.directory = Path(directory).resolve()
        self.manifest = json.loads((self.directory / "conformers.json").read_text())
        if self.manifest["format"] != FORMAT or self.manifest["compiler_sha256"] != sha256(__file__):
            raise ValueError("conformer catalog compiler/format changed; explicitly recompile")
        if (self.manifest["source_manifest_sha256"] != compiled_catalog.manifest["source_manifest_sha256"] or
                self.manifest["atom_store_sha256"] != atom_store_identity(compiled_catalog)):
            raise ValueError("conformer catalog does not match the complete source atom store")
        for entry in self.manifest["files"]:
            stat = (self.directory / entry["file"]).stat()
            if (stat.st_size, stat.st_mtime_ns) != (entry["bytes"], entry["mtime_ns"]):
                raise ValueError("immutable conformer array metadata changed")

    def arrays(self, group):
        root = self.directory / group["directory"]
        return {name: np.load(root / (name + ".npy"), mmap_mode="r", allow_pickle=False)
                for name in ("motif_ids", "coords", "backbone", "phi", "psi", "dssp", "score")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("compiled_catalog", "vdm_database", "output"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    compile_conformers(args.compiled_catalog, args.vdm_database, args.output)
