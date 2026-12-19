"""Optional PL backbone tests derived from the original structures, with receipts.

Missing measurements pass and are counted. A missing measurement is never
invented from the N--CA--C frame, nor silently classified as a loop.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np


def _key(model, chain, number, insertion=""):
    return json.dumps([str(model), str(chain), int(number), str(insertion).strip()], separators=(",", ":"))


def _dihedral(*atoms):
    from Bio.PDB.vectors import calc_dihedral
    with np.errstate(divide="ignore",invalid="ignore"):
        value = float(np.degrees(calc_dihedral(*(atom.get_vector() for atom in atoms))))
    return value if np.isfinite(value) else None


@lru_cache(maxsize=4)
def dssp_version(executable):
    result = subprocess.run([executable, "--version"], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, timeout=10)
    match = re.search(r"\b(\d+)\.(\d+)(?:\.(\d+))?", result.stdout + result.stderr)
    if result.returncode or match is None:
        raise OSError("DSSP version could not be established")
    return match.group(0)


def dssp_command(executable, path):
    version = dssp_version(executable)
    options = ["--output-format=mmcif"] if int(version.split(".")[0]) >= 4 else []
    return [executable, *options, str(path)]


def _dssp_cif_input(data):
    """Protein-only DSSP input, retaining original atom columns verbatim.

    Custom ligand identifiers need not exist in DSSP's CCD. This projection
    removes only non-protein records; it never rounds or rebuilds coordinates.
    Protein entity declarations preserve modified residues when available.
    """
    from Bio.PDB import MMCIFIO, is_aa
    polymers = {identity for identity, kind in zip(data.get("_entity_poly.entity_id", ()),
                data.get("_entity_poly.type", ())) if kind.startswith("polypeptide")}
    components = data["_atom_site.label_comp_id"]
    if polymers:
        keep = [i for i, identity in enumerate(data["_atom_site.label_entity_id"]) if identity in polymers]
    else:
        keep = [i for i, component in enumerate(components) if is_aa(component)]
    # Preserve polymer sequence/assembly metadata. Reconstructing it from just
    # atom_site can fail for valid native structures with discontinuities.
    projected = dict(data)
    projected.update({key: [values[i] for i in keep] for key, values in data.items() if key.startswith("_atom_site.")})
    used_components = {components[i] for i in keep}
    for prefix, identity_key in (("_chem_comp.", "_chem_comp.id"),
            ("_chem_comp_atom.", "_chem_comp_atom.comp_id"), ("_chem_comp_bond.", "_chem_comp_bond.comp_id")):
        if identity_key in data:
            selected = [i for i, identity in enumerate(data[identity_key]) if identity in used_components]
            for key, values in data.items():
                if key.startswith(prefix):
                    projected[key] = [values[i] for i in selected]
    output = io.StringIO()
    writer = MMCIFIO(); writer.set_dict(projected); writer.save(output)
    return output.getvalue()


def measure_structure(path, *, expected_sha256=None, with_ss=False):
    """Read true peptide neighbors; DSSP is evaluated once per entire structure."""
    from Bio.PDB import MMCIFParser, PDBParser, is_aa
    from Bio.PDB.MMCIF2Dict import MMCIF2Dict
    path = Path(path)
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError("PL native source bytes differ from the pinned observation: " + str(path))
    text = (gzip.decompress(raw) if path.suffix == ".gz" else raw).decode()
    cif = path.name.endswith((".cif", ".mmcif", ".cif.gz", ".mmcif.gz"))
    parser = MMCIFParser(QUIET=True, auth_chains=False, auth_residues=True) if cif else PDBParser(QUIET=True)
    structure = parser.get_structure("backbone", io.StringIO(text))
    first_model = next(iter(structure))
    first_serial = str(first_model.serial_num or first_model.id + 1)
    auth = {}
    if cif:
        data = MMCIF2Dict(io.StringIO(text))
        auth = dict(zip(data.get("_atom_site.label_asym_id", []), data.get("_atom_site.auth_asym_id", [])))
    records, auth_keys = {}, defaultdict(list)
    for model in structure:
        serial = str(model.serial_num or model.id + 1)
        for chain in model:
            residues = [r for r in chain if is_aa(r, standard=True)]
            for i, residue in enumerate(residues):
                key = _key(serial, chain.id, residue.id[1], residue.id[2])
                item = {"phi": None, "psi": None, "sse": None, "dssp": None,
                        "component": residue.resname, "phi_psi_basis": "native_peptide_neighbors"}
                if all(name in residue for name in ("N", "CA", "C")):
                    if i and "C" in residues[i-1] and np.linalg.norm(residues[i-1]["C"].coord-residue["N"].coord) <= 2.0:
                        item["phi"] = _dihedral(residues[i-1]["C"], residue["N"], residue["CA"], residue["C"])
                    if i+1 < len(residues) and "N" in residues[i+1] and np.linalg.norm(residue["C"].coord-residues[i+1]["N"].coord) <= 2.0:
                        item["psi"] = _dihedral(residue["N"], residue["CA"], residue["C"], residues[i+1]["N"])
                records[key] = item
                if model.id == 0:
                    auth_keys[(auth.get(chain.id, chain.id), residue.id[1], residue.id[2])].append(key)
    reason, version, error = "not_requested", None, None
    input_basis, input_digest = None, None
    annotation_counts = Counter()
    if with_ss:
        executable = shutil.which("mkdssp") or shutil.which("dssp")
        if executable is None:
            reason = "dssp_unavailable"
        else:
            from Bio.PDB.DSSP import make_dssp_dict
            with TemporaryDirectory(prefix="vdm-backbone-") as temporary:
                input_path = Path(temporary) / ("input.cif" if cif else "input.pdb")
                output_path = Path(temporary) / "output.dssp"
                if cif:
                    text = _dssp_cif_input(data)
                    input_basis = "protein_atom_site_columns_unchanged_metadata_preserved"
                else:
                    input_basis = "original_pdb_atom_records"
                if not cif and not text.startswith("HEADER"):
                    text = "HEADER    VDM SCIENTIFIC BACKBONE\n" + text
                input_path.write_text(text)
                input_digest = hashlib.sha256(text.encode()).hexdigest()
                try:
                    version = dssp_version(executable)
                    result = subprocess.run(dssp_command(executable, input_path),
                                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=30)
                    if result.returncode == 0 and result.stdout.strip():
                        if int(version.split(".")[0]) >= 4:
                            output = MMCIF2Dict(io.StringIO(result.stdout))
                            label_keys = defaultdict(set)
                            columns = [output["_atom_site."+name] for name in ("label_asym_id", "label_seq_id",
                                "auth_asym_id", "auth_seq_id", "pdbx_PDB_ins_code", "pdbx_PDB_model_num")]
                            for chain, sequence, auth_chain, number, insertion, model in zip(*columns):
                                if model != first_serial or number in {".", "?"}:
                                    continue
                                key = _key(model, chain if cif else auth_chain, int(number),
                                           "" if insertion in {".", "?"} else insertion)
                                if key in records:
                                    label_keys[(chain, sequence)].add(key)
                            names = ["label_asym_id", "label_seq_id", "secondary_structure"]
                            assignments = [(label_keys.get((chain, sequence), ()), symbol) for chain, sequence, symbol
                                in zip(*(output["_dssp_struct_summary."+name] for name in names))]
                        else:
                            output_path.write_text(result.stdout)
                            annotation, _ = make_dssp_dict(str(output_path))
                            assignments = [(auth_keys.get((chain, residue_id[1], residue_id[2]), ()), values[1])
                                           for (chain, residue_id), values in annotation.items()]
                        for keys, symbol in assignments:
                            if len(keys) != 1:
                                annotation_counts["ambiguous" if keys else "unmapped"] += 1
                                continue
                            if symbol == "?":
                                annotation_counts["unknown_symbol"] += 1
                                continue
                            records[next(iter(keys))].update(dssp=symbol, sse=("H" if symbol in "HGI" else
                                "E" if symbol in "EB" else "L"), ss_basis="mkdssp")
                            annotation_counts["mapped"] += 1
                        reason = "measured"
                    else:
                        reason = "dssp_failed"
                        error = "return_code=" + str(result.returncode) + ": " + result.stderr.strip()[:300]
                except subprocess.TimeoutExpired:
                    reason = "dssp_timeout"
                except OSError:
                    reason = "dssp_unavailable_or_version_unknown"
                except (ValueError, IndexError, KeyError) as failure:
                    reason, error = "dssp_parse_failed", type(failure).__name__
    return {"schema": "vdm_native_backbone_v5", "source_sha256": digest,
            "first_model": first_serial, "dssp_status": reason,
            "dssp_version": version, "dssp_error": error, "dssp_annotation_counts": dict(annotation_counts),
            "dssp_input_basis": input_basis, "dssp_input_sha256": input_digest,
            "records": records}


class BackboneFilter:
    def __init__(self, mode, target_path, residues, cache_dir=None, tolerance=35.):
        if mode not in {"phi_psi", "phi_psi_ss"}:
            raise ValueError("unsupported experimental PL backbone mode")
        self.mode, self.residues, self.tolerance = mode, residues, float(tolerance)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.loaded = {}
        self.counts = Counter()
        self.dssp_runtime = None
        if self.mode == "phi_psi_ss":
            executable = shutil.which("mkdssp") or shutil.which("dssp")
            try:
                version = dssp_version(executable) if executable is not None else None
            except (OSError, subprocess.TimeoutExpired):
                version = None
            self.dssp_runtime = {"executable": executable, "version": version}
        self.target = self._load(target_path, None)

    def _load(self, path, digest):
        identity = str(Path(path).resolve()), digest
        if identity in self.loaded:
            return self.loaded[identity]
        path = Path(path)
        try:
            stat = path.stat()
        except OSError:
            result = {"records": {}, "reason": "source_missing"}
        else:
            cache_key = hashlib.sha256(json.dumps(["vdm_native_backbone_v5", identity, self.mode,
                self.dssp_runtime, stat.st_size, stat.st_mtime_ns]).encode()).hexdigest()
            cache_path = self.cache_dir / (cache_key + ".json") if self.cache_dir is not None else None
            if cache_path is not None and cache_path.is_file():
                result = json.loads(cache_path.read_text())
                self.counts["structure_cache_hits"] += 1
            else:
                try:
                    result = measure_structure(path, expected_sha256=digest, with_ss=self.mode == "phi_psi_ss")
                except ValueError as error:
                    if "pinned observation" in str(error):
                        raise
                    result = {"records": {}, "reason": "source_parse_failed", "error": type(error).__name__}
                except (OSError, KeyError) as error:
                    result = {"records": {}, "reason": "source_parse_failed", "error": type(error).__name__}
                # Runtime failures are recoverable (e.g. a missing CCD file).
                # Do not turn a temporarily unavailable annotation into a
                # permanent unknown when the source bytes remain unchanged.
                if cache_path is not None and result.get("dssp_status") in {"not_requested", "measured"}:
                    cache_path.write_text(json.dumps(result, allow_nan=False))
                self.counts["structures_measured"] += 1
        self.loaded[identity] = result
        return result

    def _target_record(self, residue):
        # The existing ProDy caller uses its first coordinate set, label chain
        # IDs (unite_chains=False) and author residue numbers. It excludes sites
        # with duplicate N/CA/C atoms at one chain/number. Resolve a unique
        # insertion code here without guessing or assuming model serial 1.
        if not hasattr(self, "target_lookup"):
            self.target_lookup = defaultdict(list)
            first = self.target.get("first_model", "1")
            for key, record in self.target["records"].items():
                model, chain, number, insertion = json.loads(key)
                if model == first:
                    self.target_lookup[(chain, number)].append((insertion, record))
        matches = self.target_lookup.get((str(residue["chain"]), int(residue["resnum"])), ())
        if "insertion_code" in residue:
            matches = [row for row in matches if row[0] == residue["insertion_code"].strip()]
        if len(matches) == 1:
            return matches[0][1]
        self.counts["target_identity_unknown"] += 1
        return {}

    def accepts(self, source, residue_id):
        protein = source["protein"]
        model = protein.get("model", "1")
        document = self._load(source["path"], source["sha256"])
        native = document["records"].get(_key(model, protein["label_asym_id"],
            protein["auth_seq_id"], protein.get("insertion_code", "")), {})
        residue = self.residues[residue_id]
        target = self._target_record(residue)
        self.counts["tested_hits"] += 1
        unknown, reject = False, False
        for name in ("phi", "psi"):
            observed, desired = native.get(name), target.get(name)
            if observed is None or desired is None:
                unknown = True
                self.counts[name + "_unknown"] += 1
            elif abs((observed-desired+180.) % 360.-180.) > self.tolerance:
                reject = True
        if self.mode == "phi_psi_ss":
            observed, desired = native.get("sse"), target.get("sse")
            if observed is None or desired is None:
                unknown = True
                self.counts["ss_unknown"] += 1
            elif observed != desired:
                reject = True
        self.counts["rejected_hits" if reject else "retained_hits"] += 1
        if unknown and not reject:
            self.counts["unknown_retained_hits"] += 1
        return not reject

    def report(self):
        return {"mode": self.mode, "phi_psi_tolerance_deg": self.tolerance,
                "status": "experimental_uncalibrated", "unknown_policy": "retain_and_count",
                "ss_basis": "mkdssp" if self.mode == "phi_psi_ss" else None,
                "dssp_runtime": getattr(self, "dssp_runtime", None),
                **dict(self.counts)}
