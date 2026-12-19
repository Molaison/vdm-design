"""Compile each complete CG descriptor schema once and batch all site queries."""
from collections import defaultdict
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from functools import lru_cache

import numpy as np
import polars as pl

from .exact_radius import ExactRadiusIndex, RadiusHits
from . import native_cache


KEYS = ["CG", "rota", "probe_name"]


def backbone_row_mask(frame, phi, psi, sse, config):
    """Original source-row backbone predicate on contiguous column arrays."""
    valid = np.ones(len(frame), dtype=bool)
    if getattr(config, "backbone_use_dssp", True) and "dssp" in frame.columns:
        values = frame["dssp"].cast(pl.Utf8).fill_null("").to_numpy()
        kinds = np.where(np.isin(values, ["H", "G", "I"]), "H",
                         np.where(np.isin(values, ["E", "B"]), "E", "L"))
        valid &= kinds == sse
    tolerance = float(getattr(config, "backbone_phi_psi_tol_deg", 35.0))
    for name, target in [("phi", phi), ("psi", psi)]:
        if target is not None and name in frame.columns:
            values = frame[name].cast(pl.Float64).to_numpy()
            valid &= np.isfinite(values) & (np.abs((values - target + 180.) % 360. - 180.) <= tolerance)
    return valid


def backbone_rows_pass(frame, phi, psi, sse, config):
    """Original ANY-row backbone predicate, evaluated only on reached motifs."""
    return bool(backbone_row_mask(frame, phi, psi, sse, config).any())


class CompiledRadius:
    """Immutable per-CG centroid grid. Preserve ordered source labels and exact atom RMSD."""
    def __init__(self, source, archive=None):
        from .pl_spatial import CELL, cell_code
        self.values = np.asarray(source)
        if source.dtype != np.float64 or source.ndim != 3 or source.shape[1] < 1 or source.shape[2] != 3:
            raise ValueError("Expected complete double-precision CG descriptors")
        self.atom_count = source.shape[1]
        if archive is not None and archive.is_file():
            with np.load(archive, allow_pickle=False) as grid:
                self.order, self.cells = grid["order"], grid["cells"]
            return
        if not np.isfinite(source).all():
            raise ValueError("Non-finite CG coordinates")
        centers = self.values.mean(axis=1)
        codes = cell_code(np.floor(centers / CELL))
        self.order = np.argsort(codes, kind="stable")
        ordered = codes[self.order]
        begin = np.flatnonzero(np.r_[True, ordered[1:] != ordered[:-1]]) if len(ordered) else np.empty(0, dtype=int)
        self.cells = np.column_stack((ordered[begin], begin, np.r_[begin[1:], len(ordered)][:len(begin)]))

        if archive is not None and os.access(archive.parent, os.W_OK):
            with TemporaryDirectory(dir=archive.parent) as tmp:
                temp = Path(tmp) / archive.name
                np.savez(temp, order=self.order, cells=self.cells)
                temp.replace(archive)

    def query(self, points, rmsd, workers=4):
        from .batch_pl import cell_ranges
        from .pl_spatial import CELL
        points = np.asarray(points, dtype=np.float64)
        if (not np.isfinite(points).all() or points.shape[1:] != self.values.shape[1:]
                or not np.isfinite(rmsd) or rmsd < 0):
            raise ValueError("Invalid CG query")
        if not len(points):
            return []
        limit = np.sqrt(self.atom_count)*rmsd
        ranges = cell_ranges(self.cells, points.mean(axis=1), rmsd + 1.e-8, CELL)
        offsets = np.searchsorted(ranges[:, 0], np.arange(len(points)+1))
        result = []
        for q, (start, end) in enumerate(zip(offsets, offsets[1:])):
            if start == end:
                result.append(RadiusHits(np.empty(0, dtype=np.int64), np.empty(0)))
                continue
            ids = np.concatenate([self.order[a:b] for _, a, b in ranges[start:end]])
            delta = (self.values[ids] - points[q]).reshape(len(ids), -1)
            distances = np.sqrt(np.einsum("ij,ij->i", delta, delta))
            selected = np.flatnonzero(distances <= limit)
            selected = selected[np.argsort(ids[selected])]
            result.append(RadiusHits(ids[selected], distances[selected] / np.sqrt(self.values.shape[1])))
        return result


@lru_cache(maxsize=2)
def _descriptor_ids(manifest):
    return {row["file"]: row for row in json.loads(manifest)["files"]}


@lru_cache(maxsize=12)
def _compiled_index(path, size, mtime_ns, inode):
    from .pl_spatial import CELL
    root = path.parent.parent
    entry = _descriptor_ids((root / "catalog.json").read_bytes())[path.relative_to(root).as_posix()]
    if (entry["bytes"], entry["mtime_ns"]) != (size, mtime_ns):
        raise ValueError("Immutable CG descriptor metadata changed")
    archive = native_cache() / f"cg-v1-{CELL}-{entry['sha256']}.npz"
    return CompiledRadius(np.load(path, allow_pickle=False, mmap_mode="r"), archive)


def compile_schema(frame, mapping, extract):
    """Preserve the original ordered-atom and label extraction exactly."""
    atom_count = len(mapping["correspond_names"])
    if atom_count < 1 or len(mapping["lgd_sel"]) != atom_count:
        raise ValueError("ligand and library ordered contact atoms differ in length")
    if not isinstance(frame, pl.DataFrame):
        from .compiled_catalog import schema_key, CachedLabels
        key = schema_key(mapping)
        if key not in frame.metadata["schemas"]:
            raise ValueError("Ordered CG schema is absent from the compiled catalog")
        path = frame.directory / (key + ".descriptors.npy")
        stat = path.stat()
        labels = CachedLabels(frame, frame.array(key + ".motif_ids"))
        index = _compiled_index(path, stat.st_size, stat.st_mtime_ns, stat.st_ino)
        if index.atom_count != atom_count:
            raise ValueError("compiled CG descriptor atom count disagrees with ligand selection")
        return labels, index
    labels, coordinates = extract(
        frame, mapping["represent_name"], mapping["correspond_resname"],
        mapping["correspond_names"],
    )
    index = ExactRadiusIndex(coordinates.reshape(-1, atom_count, 3))
    return labels, index


def search_cg_group(frame, cg_ids, mappings, residue_data, ligands, config,
                    extract, write_pdb, bank_sink=None, gate_mode="legacy",
                    rmsd_threshold=None):
    """Return full-domain hits; legacy gate mode freezes original cache semantics.

    Geometry is queried before the backbone condition, so a CG's full descriptor
    index is shared across all backbone states. This reorders exact predicates;
    it does not weaken them. Motif atom rows are gathered in one semi-join only
    after the batch has produced candidate IDs.
    """
    if rmsd_threshold is None:
        rmsd_threshold = getattr(config, "cg_rmsd_threshold", None)
    if rmsd_threshold is None:
        rmsd_threshold = 0.50
    rmsd_threshold = float(rmsd_threshold)
    if not np.isfinite(rmsd_threshold) or rmsd_threshold < 0.0:
        raise ValueError("rmsd_threshold must be finite and nonnegative")
    started = perf_counter()
    phases = defaultdict(float)
    schemas = {}
    queries = []
    gate_cache = {}
    for cg_id in cg_ids:
        mapping = mappings[cg_id]
        if len(mapping["lgd_sel"]) != len(mapping["correspond_names"]):
            raise ValueError("ligand and library ordered contact atoms differ in length")
        schema = (mapping["represent_name"], mapping["correspond_resname"],
                  tuple(mapping["correspond_names"]))
        if schema not in schemas:
            stamp = perf_counter()
            schemas[schema] = compile_schema(frame, mapping, extract)
            phases["compile_schema_and_index"] += perf_counter() - stamp
        eligible = getattr(config, "eligible_residues_per_cg", None)
        allowed = None
        if eligible is not None and cg_id in eligible:
            allowed = {(r["chain"], r["pdb_num"]) for r in eligible[cg_id]}
        world_ligand = [np.array([ligand.select("name " + atom).getCoords()[0]
                                 for atom in mapping["lgd_sel"]]) for ligand in ligands]
        for residue in residue_data:
            if allowed is not None and (residue["chain"], residue["resnum"]) not in allowed:
                continue
            gate = None
            if getattr(config, "backbone_gating", False):
                phi, psi, sse = residue["phi"], residue["psi"], residue["sse"]
                if gate_mode == "legacy":
                    bin_deg = float(getattr(config, "backbone_bin_deg", 20.0))
                    key = (sse, None if phi is None else int(round(float(phi) / bin_deg)),
                           None if psi is None else int(round(float(psi) / bin_deg)))
                    if key not in gate_cache:
                        if len(gate_cache) >= int(getattr(config, "backbone_cache_max", 32)):
                            gate_cache.clear()
                        gate_cache[key] = (phi, psi, sse)
                    gate = gate_cache[key]
                elif gate_mode in ("exact", "query_any"):
                    gate = (phi, psi, sse)
                else:
                    raise ValueError("backbone gate mode must be legacy, query_any, or exact")
            for ligand_id, world in enumerate(world_ligand):
                queries.append({"cg_id": cg_id, "schema": schema, "residue": residue,
                                "ligand_id": ligand_id, "gate": gate,
                                "coords": residue["tf_to_canonical"].apply(world)})

    grouped_queries = defaultdict(list)
    for query in queries:
        grouped_queries[query["schema"]].append(query)
    reached_labels = []
    for schema, batch in grouped_queries.items():
        labels, index = schemas[schema]
        stamp = perf_counter()
        hits = index.query(np.array([q["coords"] for q in batch]), rmsd_threshold,
                           workers=int(getattr(config, "indexed_workers", 4)))
        phases["batch_radius_query"] += perf_counter() - stamp
        for query, hit in zip(batch, hits):
            query["hits"] = hit
            if len(hit.ids):
                reached_labels.append(labels[hit.ids])

    stamp = perf_counter()
    motifs = {}
    if reached_labels:
        keys = pl.concat(reached_labels).unique()
        # Preserve source row order within each motif, including first-row score.
        if isinstance(frame, pl.DataFrame):
            reached = frame.join(keys, on=KEYS, how="semi", maintain_order="left")
            motifs = reached.partition_by(KEYS, as_dict=True, maintain_order=True)
        else:
            motifs = frame.materialize(keys)
    phases["materialize_reached_motifs"] += perf_counter() - stamp

    count = 0
    audit = []
    for query in queries:
        labels, _index = schemas[query["schema"]]
        residue, cg_id, ligand_id = query["residue"], query["cg_id"], query["ligand_id"]
        accepted = []
        stamp = perf_counter()
        for motif_id, rmsd in zip(query["hits"].ids, query["hits"].rmsds):
            key = tuple(labels.row(int(motif_id)))
            motif = motifs[key]
            aa_filter = (config.allowed_aa_types.get(mappings[cg_id]["cg"])
                         if getattr(config, "allowed_aa_types", None) else None)
            if aa_filter and not motif.filter((pl.col("chain") == "X") & (pl.col("resnum") == 10))[
                    "resname"].is_in(aa_filter).any():
                continue
            if getattr(config, "use_hbond_only", False) and not motif["hbond"].any():
                continue
            if query["gate"] is not None:
                gate_rows = (motif.filter((pl.col("chain") == "X") & (pl.col("resnum") == 10))
                             if gate_mode == "exact" else motif)
                if not backbone_rows_pass(gate_rows, *query["gate"], config):
                    continue
            accepted.append((key, float(rmsd), motif))
        phases["backbone_hit_predicate"] += perf_counter() - stamp
        audit.append({"cg_id": list(cg_id), "chain": residue["chain"],
                      "residue": residue["resnum"], "ligand_id": ligand_id,
                      "gate": query["gate"], "broad_hits": len(query["hits"].ids),
                      "hits": [{"key": list(key), "rmsd": rmsd} for key, rmsd, _ in accepted]})
        if not accepted:
            continue
        stamp = perf_counter()
        if bank_sink is not None:
            for key, rmsd, motif in accepted:
                if bank_sink.add(cg_id, mappings[cg_id], residue, ligand_id, key, rmsd, motif) is not None:
                    count += 1
        else:
            count += write_pdb(query, accepted)
        phases["write_placements"] += perf_counter() - stamp
    phases["total_cg"] = perf_counter() - started
    return {"total_vdms": count, "queries": len(queries), "schemas": len(schemas), "backbone_gate": gate_mode,
            "indexed_motifs": [len(index.values) for _, index in schemas.values()],
            "phases": dict(phases), "query_audit": audit}
