"""Query typed PDB ligand contacts through the shared exact radius primitive."""
from collections import defaultdict
from contextlib import closing, nullcontext
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sqlite3
from time import perf_counter
import numpy as np

from . import file_sha256
from .exact_radius import ExactRadiusIndex
from .unified_catalog import (
    SOURCE_CHANNEL_PL_EXACT,
    SOURCE_CHANNEL_PL_TYPED,
    SOURCE_TIER_DIRECT,
)


def backbone_frame(residue):
    named = residue["backbone_named"]
    origin = np.asarray(named["CA"], dtype=float)
    x = np.asarray(named["C"]) - origin
    x /= np.linalg.norm(x)
    y = np.asarray(named["N"]) - origin
    y -= np.dot(y, x) * x
    y /= np.linalg.norm(y)
    return origin, np.column_stack([x, y, np.cross(x, y)])


def _connect(path):
    db = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    return db


def query_catalog(catalog_dir, query_groups_path, residues, ligand, sink, workers=4, rmsd=.50,
                  frame_rmsd=.50, compiled_pl_catalog=None, structure_path=None,
                  source_channels="all", typed_tolerances=None, pl_backbone_gate="none", backbone_cache=None):
    """Query all source shards and every true chemical automorphism; no top-k."""
    started = perf_counter()
    from .typed_geometry import validate_tolerances
    typed_tolerances = validate_tolerances(typed_tolerances)
    if source_channels not in {"all", "combs_exact"}:
        raise ValueError("PL query requires all or combs_exact channels")
    if pl_backbone_gate not in {"none", "phi_psi", "phi_psi_ss"}:
        raise ValueError("invalid PL backbone gate")
    backbone = None
    if pl_backbone_gate != "none":
        if structure_path is None:
            raise ValueError("experimental PL backbone gate requires the parent structure")
        from .pl_backbone import BackboneFilter
        backbone = BackboneFilter(pl_backbone_gate, structure_path, residues, backbone_cache)
    catalog = Path(catalog_dir)
    build_path = catalog / "build.json"
    build = json.loads(build_path.read_text())
    if build["schema"] != "protein-ligand-contact-v1" or build["status"] not in (
            "complete", "complete_with_source_failures"):
        raise ValueError("PL catalog is not a terminal protein-ligand-contact-v1 inventory")
    groups_path = Path(query_groups_path)
    groups = json.loads(groups_path.read_text())
    provenance = {"library_sha": hashlib.sha256(build_path.read_bytes()).hexdigest(),
                  "query_groups_sha": hashlib.sha256(groups_path.read_bytes()).hexdigest(),
                  "compiler_id": build["compiler_id"], "snapshot_id": build["snapshot_id"],
                  "source_status": build["status"], "source_scope": build["scope"]}
    coordinates = _query_coordinates(groups, ligand, structure_path)
    if compiled_pl_catalog is not None:
        from .compile_pl_index import FORMAT
        from .pl_spatial import SpatialPL
        keys = {"e" + group["chemistry_signature"] for group in groups["groups"]}
        if source_channels == "all":
            keys.update("r" + spec["role_signature"] for group in groups["groups"] for spec in group["role_frames"])
        index = SpatialPL(compiled_pl_catalog, catalog, build, FORMAT, tuple(sorted(keys)))
        provenance["compiled_pl_catalog_sha"] = index.manifest_sha
        publish = _indexed(catalog, build, groups, coordinates, residues, provenance,
                           index, rmsd, frame_rmsd, workers, typed_tolerances, source_channels, backbone)
        probe_seconds = perf_counter() - started

        def finish(destination):
            writing = perf_counter()
            result = publish(destination)
            result["seconds"] = probe_seconds + (perf_counter() - writing)
            return result
        return finish if sink is None else finish(sink)
    grouped = defaultdict(list)
    for group_id, group in enumerate(groups["groups"]):
        grouped[group["chemistry_signature"]].append((group_id, group))
    frames = [backbone_frame(residue) for residue in residues]
    count = 0
    statistics = {"schemas": 0, "queries": 0, "native_hits": 0,
                  "source_observations": 0, "parts": len(build["parts"]), "provenance": provenance}
    for signature, target_groups in grouped.items():
        queries = []
        for group_id, group in target_groups:
            world = np.asarray([coordinates[atom] for atom in group["atom_names"]])
            for residue_id, (origin, rotation) in enumerate(frames):
                local = (world - origin) @ rotation
                for permutation_id, permutation in enumerate(group["automorphisms"]):
                    queries.append((residue_id, group_id, group, permutation_id,
                                    local[np.asarray(permutation, dtype=int)]))
        if not queries:
            continue
        support = defaultdict(set)
        for part in build["parts"]:
            with closing(_connect(catalog / part["file"])) as db:
                for row in db.execute(
                        "SELECT DISTINCT aa,json_extract(source,'$.pdb_id') AS pdb "
                        "FROM observations WHERE chemistry_signature=?", (signature,)):
                    support[row["aa"]].add(row["pdb"])
        for part in build["parts"]:
            with closing(_connect(catalog / part["file"])) as db:
                rows = db.execute("SELECT observation_id,fragment_xyz FROM observations "
                                  "WHERE chemistry_signature=? ORDER BY observation_id", (signature,)).fetchall()
                if not rows:
                    continue
                descriptors = np.stack([np.frombuffer(row["fragment_xyz"], dtype="<f4").reshape(-1, 3)
                                        for row in rows])
                index = ExactRadiusIndex(descriptors)
                matches = index.query(np.stack([query[-1] for query in queries]), rmsd, workers=workers)
                statistics["schemas"] += 1
                statistics["queries"] += len(queries)
                statistics["source_observations"] += len(rows)
                # Automorphisms preserve one physical sidechain. Deduplicate
                # only that identical observation/site/group coordinate state.
                unique = {}
                for query, hits in zip(queries, matches):
                    residue_id, group_id, group, permutation_id, _coords = query
                    for source_id, distance in zip(hits.ids, hits.rmsds):
                        observation_id = rows[int(source_id)]["observation_id"]
                        key = (residue_id, group_id, observation_id)
                        if key not in unique:
                            unique[key] = [float(distance), permutation_id, 1, group]
                        else:
                            value = unique[key]
                            value[2] += 1
                            if distance < value[0]:
                                value[0], value[1] = float(distance), permutation_id
                for (residue_id, group_id, observation_id), (distance, permutation_id, multiplicity, group) in unique.items():
                    row = db.execute("SELECT * FROM observations WHERE observation_id=?", (observation_id,)).fetchone()
                    if backbone is not None and not backbone.accepts(json.loads(row["source"]), residue_id):
                        continue
                    origin, rotation = frames[residue_id]
                    local = np.frombuffer(row["sidechain_xyz"], dtype="<f4").reshape(-1, 3)
                    observation = {"protein_aa": row["aa"],
                        "sidechain_names": json.loads(row["sidechain_names"]), "world_xyz": local @ rotation.T + origin,
                        "provenance": {**_part_provenance(provenance, part), "source_type": "protein_ligand",
                            "source_tier": SOURCE_TIER_DIRECT, "source_channel": SOURCE_CHANNEL_PL_EXACT,
                            "catalog_source_type": "PL",
                            "score_domain": "unscored_pl", "sampling_prior": 0.,
                            "search_channel": "exact_radius2", "max_atom_rmsd_A": rmsd,
                            "interaction_center_atom": group["center_atom"],
                            "support_count": len(support[row["aa"]]),
                            "support_unit": "distinct_PDB_per_chemistry_and_AA", "support_id": row["support_id"],
                            "observation_id": observation_id, "chemistry_signature": signature,
                            "source": json.loads(row["source"]), "quality": json.loads(row["quality"]),
                            "source_contacts": json.loads(row["contacts"]), "atom_types": group["atom_types"],
                            "bonds": group["bonds"], "matched_automorphism": group["automorphisms"][permutation_id],
                            "matched_symmetry_count": multiplicity, "coordinate_frame": "CA-origin-orthonormal-NCA-C"}}
                    if sink.add_pl(group_id, group, residues[residue_id], distance, observation) is not None:
                        count += 1
    statistics["exact_radius2_native_hits"] = count
    if source_channels == "all" and "typed_contact_frame" in build.get("channels", []):
        role = query_role_frames(catalog, build, groups, residues, coordinates, sink, provenance,
                                 workers=workers, rmsd=frame_rmsd, typed_tolerances=typed_tolerances,
                                 backbone=backbone)
        statistics["typed_contact_frame"] = role
        statistics["queries"] += role["queries"]
        statistics["schemas"] += role["schemas"]
        count += role["native_hits"]
    statistics["native_hits"] = count
    if backbone is not None:
        statistics["backbone_conditioning"] = backbone.report()
    statistics["seconds"] = perf_counter() - started
    return statistics


def descriptor_points(definition, coordinates):
    """Construct geometry independently; the CCD data owns chemical typing."""
    center = np.asarray(coordinates[definition["center_atom"]], dtype=float)
    if definition["descriptor_kind"] == "contact_point_v1":
        return center.reshape(1, 3)
    axis = np.asarray(coordinates[definition["base_atom"]], dtype=float) - center
    axis /= np.linalg.norm(axis)
    scale = definition["virtual_scale_A"]
    points = [center, center + scale * axis]
    if definition["descriptor_kind"] == "contact_plane_v1":
        vector = np.asarray(coordinates[definition["plane_atom"]], dtype=float) - center
        vector -= np.dot(vector, axis) * axis
        points.append(center + scale * definition["plane_sign"] * vector / np.linalg.norm(vector))
    result = np.asarray(points)
    if not np.isfinite(result).all():
        raise ValueError("degenerate contact frame")
    return result


def query_role_frames(catalog, build, groups, residues, coordinates, sink, provenance, workers=4, rmsd=.50,
                      typed_tolerances=None, backbone=None):
    if build["role_frame_schema"]["version"] != "typed-contact-frame-v1":
        raise ValueError("unsupported typed contact-frame schema")
    grouped = defaultdict(list)
    for group_id, group in enumerate(groups["groups"]):
        for definition in group["role_frames"]:
            if typed_tolerances is not None:
                definition = dict(definition, matching_tolerances=typed_tolerances)
            grouped[definition["role_signature"]].append((group_id, group, definition))
    frames = [backbone_frame(residue) for residue in residues]
    statistics = dict(queries=0, schemas=0, native_hits=0, source_frames=0,
                      max_frame_rmsd_A=rmsd, distance_metric="virtual-frame-point RMSD")
    for signature, specs in grouped.items():
        queries = []
        for group_id, group, definition in specs:
            world = descriptor_points(definition, coordinates)
            for residue_id, (origin, rotation) in enumerate(frames):
                queries.append((residue_id, group_id, group, definition, (world - origin) @ rotation))
        support = defaultdict(set)
        for part in build["parts"]:
            with closing(_connect(catalog / part["file"])) as db:
                for row in db.execute("SELECT DISTINCT r.aa,json_extract(o.source,'$.pdb_id') AS pdb "
                    "FROM role_frames r JOIN observations o USING(observation_id) WHERE role_signature=?", (signature,)):
                    support[row["aa"]].add(row["pdb"])
        for part in build["parts"]:
            result = _query_role_part(catalog / part["file"], signature, queries, frames, residues,
                                      sink, _part_provenance(provenance, part), support, workers, rmsd,
                                      typed_tolerances, backbone)
            for key in ("queries", "schemas", "native_hits", "source_frames"):
                statistics[key] += result[key]
    return statistics


def _query_role_part(path, signature, queries, frames, residues, sink, provenance, support, workers, rmsd,
                     typed_tolerances=None, backbone=None):
    statistics = dict(queries=0, schemas=0, native_hits=0, source_frames=0)
    with closing(_connect(path)) as db:
        rows = db.execute("SELECT observation_id,frame_id,descriptor_xyz,definition FROM role_frames "
                          "WHERE role_signature=? ORDER BY observation_id,frame_id", (signature,)).fetchall()
        if not rows:
            return statistics
        values = np.stack([np.frombuffer(row["descriptor_xyz"], dtype="<f4").reshape(-1, 3) for row in rows])
        targets = np.stack([query[-1] for query in queries])
        if typed_tolerances is not None:
            from .typed_geometry import conservative_rmsd, scale_bounds, accepted
            cutoff = conservative_rmsd(targets, typed_tolerances, scale_bounds(values))
        else:
            cutoff = rmsd
        hits = ExactRadiusIndex(values).query(targets, cutoff, workers=workers)
        statistics.update(queries=len(queries), schemas=1, source_frames=len(rows))
        unique = {}
        for query, match in zip(queries, hits):
            residue_id, group_id, group, definition, _points = query
            valid = (accepted(values[match.ids], _points, typed_tolerances) if typed_tolerances is not None
                     else np.ones(len(match.ids), dtype=bool))
            for index, distance in zip(match.ids[valid], match.rmsds[valid]):
                source = rows[int(index)]
                key = (residue_id, group_id, source["observation_id"])
                if key not in unique or distance < unique[key][0]:
                    unique[key] = (float(distance), group, definition, source)
        for (residue_id, group_id, observation_id), (distance, group, definition, source) in unique.items():
            row = db.execute("SELECT * FROM observations WHERE observation_id=?", (observation_id,)).fetchone()
            if backbone is not None and not backbone.accepts(json.loads(row["source"]), residue_id):
                continue
            observation = _role_observation(row, source, signature, group, definition,
                                             frames[residue_id], provenance, len(support[row["aa"]]), rmsd)
            mapping = dict(group, chemistry_signature=signature)
            if sink.add_pl("role_" + str(group_id) + "_" + signature, mapping, residues[residue_id], distance, observation) is not None:
                statistics["native_hits"] += 1
    return statistics


def _role_observation(row, frame, signature, group, definition, transform, provenance, support_count, rmsd):
    from .typed_geometry import descriptor_evidence
    origin, rotation = transform
    local = np.frombuffer(row["sidechain_xyz"], dtype="<f4").reshape(-1, 3)
    details = {**provenance, "source_type": "protein_ligand", "source_tier": SOURCE_TIER_DIRECT,
        "source_channel": SOURCE_CHANNEL_PL_TYPED, "catalog_source_type": "PL",
        "score_domain": "unscored_pl", "sampling_prior": 0., "search_channel": "typed_contact_frame",
        "max_frame_rmsd_A": rmsd, "distance_metric": "RMSD over virtual frame points",
        "role_signature": signature, "descriptor_kind": definition["descriptor_kind"],
        "source_frame_id": frame["frame_id"], "source_frame_definition": json.loads(frame["definition"]),
        "query_frame_definition": definition, "query_context_signature": group["chemistry_signature"],
        "source_context_signature": row["chemistry_signature"],
        "interaction_center_atom": definition["center_atom"],
        "support_count": support_count, "support_unit": "distinct_PDB_per_role_and_AA",
        "support_id": row["support_id"], "observation_id": row["observation_id"],
        "source": json.loads(row["source"]), "quality": json.loads(row["quality"]),
        "source_contacts": json.loads(row["contacts"]), "coordinate_frame": "CA-origin-orthonormal-NCA-C"}
    details.update(descriptor_evidence(definition))
    return {"protein_aa": row["aa"], "sidechain_names": json.loads(row["sidechain_names"]),
            "world_xyz": local @ rotation.T + origin, "provenance": details}


def _part_provenance(provenance, part):
    return dict(provenance, part_file=part["file"], part_sha256=part["sha256"],
                compiler_id=part.get("producer_compiler_id", provenance["compiler_id"]),
                source_snapshot_id=part.get("source_snapshot_id", provenance["snapshot_id"]))


def _query_coordinates(groups, ligand, structure_path):
    coordinates = {}
    for atom in groups["atom_names"]:
        if isinstance(ligand, dict):
            selection = np.asarray(ligand.get(atom, []), dtype=float)
            if selection.shape == (3,):
                selection = selection[None, :]
        else:
            selected = ligand.select("name " + atom)
            selection = selected.getCoords() if selected is not None else None
        if selection is None or np.shape(selection) != (1, 3):
            raise ValueError("typed frame requires unique ligand atom " + atom)
        coordinates[atom] = selection[0]
    if not groups.get("external_anchors"):
        return coordinates
    from Bio.PDB.MMCIF2Dict import MMCIF2Dict
    if structure_path is None:
        raise ValueError("PL query external anchors require the parent structure")
    source = Path(structure_path)
    bound = groups["bound_connection"]
    if "structure_sha256" not in bound or not ("native_audit" in bound or "connection_reference" in bound):
        raise ValueError("PL query external anchors require parent-bound connection metadata")
    if hashlib.sha256(source.read_bytes()).hexdigest() != bound["structure_sha256"]:
        raise ValueError("PL query external anchors are bound to another parent structure")
    audit = bound["native_audit"] if "native_audit" in bound else bound["connection_reference"]
    if hashlib.sha256(Path(audit["path"]).read_bytes()).hexdigest() != audit["sha256"]:
        raise ValueError("PL external-anchor reference changed")
    if source.suffix.lower() in (".cif", ".mmcif"):
        data = MMCIF2Dict(str(source))
        rows = list(zip(*(data["_atom_site." + key] for key in (
            "label_asym_id", "auth_seq_id", "label_atom_id", "Cartn_x", "Cartn_y", "Cartn_z"))))
    else:
        rows = [(line[21], line[22:26], line[12:16].strip(), line[30:38], line[38:46], line[46:54])
                for line in source.read_text().splitlines() if line.startswith(("ATOM  ", "HETATM"))]
    for key, anchor in groups["external_anchors"].items():
        matches = [(x, y, z) for chain, number, atom, x, y, z in rows
                   if chain == anchor["chain"] and int(number) == anchor["residue_number"] and atom == anchor["atom"]]
        if len(matches) != 1 or key in coordinates:
            raise ValueError("Bound PL query requires a unique external anchor: " + key)
        coordinates[key] = np.asarray(matches[0], dtype=float)
    return coordinates


def _source_fields(db, row, frame_id):
    extra = dict(source=json.loads(row["source"]), quality=json.loads(row["quality"]),
                 source_contacts=json.loads(row["contacts"]), support_id=row["support_id"])
    if frame_id is not None:
        definition, = db.execute("SELECT definition FROM role_frames WHERE observation_id=? AND frame_id=?",
                                 (row["observation_id"], frame_id)).fetchone()
        extra.update(source_frame_definition=json.loads(definition),
                     source_context_signature=row["chemistry_signature"])
    return extra


@lru_cache(maxsize=4096)
def _source_digest(path, inode, size, mtime, ctime):
    return file_sha256(path)


def _verified_digest(path):
    stat = path.stat()
    return _source_digest(path, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def materialize_pl_source(provenance, *, strict=False):
    """Resolve a deferred PL source. Missing mounts need not prevent bank inspection."""
    if "deferred_source_catalog" not in provenance:
        return provenance
    details = dict(provenance)
    catalog = Path(details.pop("deferred_source_catalog"))
    try:
        receipt = _verified_digest(catalog / "build.json")
        source = catalog / details["part_file"]
        if receipt != details["library_sha"] or _verified_digest(source) != details["part_sha256"]:
            raise ValueError("PL source catalog or original observation shard changed")
    except FileNotFoundError as error:
        if strict:
            raise
        return dict(provenance, resolved=False, resolution_error=str(error))
    with closing(_connect(source)) as db:
        row = db.execute("SELECT * FROM observations WHERE observation_id=?",
                         (details["observation_id"],)).fetchone()
        if row is None:
            raise ValueError("PL observation missing from its original shard")
        details.update(_source_fields(db, row, details.get("source_frame_id")))
    return details


def resolve_bank_pl_source(db, path, compact, *, strict=False):
    """Prefer the first resolvable PL alias, even when COMBS owns the placement."""
    if compact:
        rows = db.execute("SELECT r.details FROM placement_sources p JOIN source_records r "
                          "USING(source_id) WHERE p.path=? AND p.source_id<0 ORDER BY p.source_id DESC",
                          (path,))
        candidates = (json.loads(raw).get("provenance", {}) for raw, in rows)
    else:
        raw, = db.execute("SELECT atoms FROM placements WHERE path=?", (path,)).fetchone()
        primary = json.loads(raw)[0].get("provenance", {})
        candidates = [primary]
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='geometry_matches'").fetchone():
            candidates.extend(json.loads(raw) for raw, in db.execute(
                "SELECT provenance FROM geometry_matches WHERE path=? ORDER BY match_id", (path,)))
    partial = {}
    for candidate in candidates:
        if (candidate.get("source_type") != "protein_ligand" and
                candidate.get("source_channel") not in {SOURCE_CHANNEL_PL_EXACT, SOURCE_CHANNEL_PL_TYPED}
                and "deferred_source_catalog" not in candidate):
            continue
        result = materialize_pl_source(candidate)
        if "source" in result:
            return result
        if not partial or "resolution_error" in result:
            partial = result
    if strict and partial.get("resolved") is False:
        raise FileNotFoundError(partial["resolution_error"])
    return partial


def _descriptor(key, gid, group, definition, rmsd, frame_rmsd):
    signature = key[1:]
    if key[0] == "r":
        from .typed_geometry import descriptor_evidence
        payload = dict(
            source_tier=SOURCE_TIER_DIRECT, source_channel=SOURCE_CHANNEL_PL_TYPED,
            search_channel="typed_contact_frame", max_frame_rmsd_A=frame_rmsd,
            distance_metric="RMSD over virtual frame points", role_signature=signature,
            descriptor_kind=definition["descriptor_kind"], query_frame_definition=definition,
            query_context_signature=group["chemistry_signature"], interaction_center_atom=definition["center_atom"],
            support_unit="distinct_PDB_per_role_and_AA")
        if "contact_annotation" in definition:
            payload["contact_annotation"] = definition["contact_annotation"]
        elif "contact_annotation" in group:
            payload["contact_annotation"] = group["contact_annotation"]
        return "role_" + str(gid) + "_" + signature, {**payload, **descriptor_evidence(definition)}
    payload = dict(source_tier=SOURCE_TIER_DIRECT, source_channel=SOURCE_CHANNEL_PL_EXACT,
                   search_channel="exact_radius2", max_atom_rmsd_A=rmsd,
                   interaction_center_atom=group["center_atom"],
                   support_unit="distinct_PDB_per_chemistry_and_AA", chemistry_signature=signature,
                   atom_types=group["atom_types"], bonds=group["bonds"], matched_automorphism=definition)
    if "contact_annotation" in group:
        payload["contact_annotation"] = group["contact_annotation"]
    return gid, payload


def _indexed(catalog, build, groups, coordinates, residues, provenance, index, rmsd, frame_rmsd, workers,
             typed_tolerances=None, source_channels="all", backbone=None):
    """Gather exact and typed hits, then map only matching sidechain coordinates."""
    started = perf_counter()
    catalog = catalog.resolve()
    if build["role_frame_schema"]["version"] != "typed-contact-frame-v1":
        raise ValueError("unsupported typed contact-frame schema")
    frames = [backbone_frame(residue) for residue in residues]
    count = 0
    role_stats = dict(queries=0, schemas=0, native_hits=0, source_frames=0,
                      max_frame_rmsd_A=frame_rmsd, distance_metric="virtual-frame-point RMSD")
    stats = dict(queries=0, schemas=0, native_hits=0, source_observations=0, parts=len(build["parts"]),
                 provenance=provenance, typed_contact_frame=role_stats)
    from .batch_pl import matches
    matched = matches(index, groups, coordinates, frames, rmsd, frame_rmsd, stats, workers,
                      typed_tolerances=typed_tolerances, source_channels=source_channels)
    if typed_tolerances is not None:
        role_stats.update(typed_tolerances=typed_tolerances, max_frame_rmsd_A=None,
                          distance_metric="virtual_frame_point_RMSD_diagnostic_only")
    if backbone is not None:
        decisions = {}
        for part_no, winners in matched.items():
            with closing(_connect(catalog / build["parts"][part_no]["file"])) as db:
                sources = {}
                for key in list(winners):
                    _, rid, _, oid = key
                    identity = part_no, rid, oid
                    if identity not in decisions:
                        if oid not in sources:
                            observation = index.observations[oid]["key"].tobytes().hex()
                            raw, = db.execute("SELECT source FROM observations WHERE observation_id=?", (observation,)).fetchone()
                            sources[oid] = json.loads(raw)
                        decisions[identity] = backbone.accepts(sources[oid], rid)
                    if not decisions[identity]:
                        del winners[key]
        stats["backbone_conditioning"] = backbone.report()
    stats["probe_seconds"] = perf_counter() - started
    from functools import partial
    return partial(_publish, catalog, build, groups, residues, provenance, index, rmsd, frame_rmsd,
                   frames, matched, stats)


def _publish(catalog, build, groups, residues, provenance, index, rmsd, frame_rmsd, frames, matched, stats, sink):
    role_stats = stats["typed_contact_frame"]
    count = 0
    started = perf_counter()
    packed = "sidechain_layouts" in index.manifest
    stats["source_reads"] = 0 if packed else len(matched)
    if packed and getattr(sink, "compact", False):
        from .compact_pl import insert
        count, role_stats["native_hits"] = insert(sink, catalog, build, index, groups, residues, frames,
                                                   provenance, matched, rmsd, frame_rmsd)
        if hasattr(sink, "pl_materialization_statistics"):
            stats["materialization"] = sink.pl_materialization_statistics
    else:
        for part_no, winners in sorted(matched.items()):
            part = build["parts"][part_no]
            origin_info = _part_provenance(provenance, part)
            with (nullcontext() if packed else closing(_connect(catalog / part["file"]))) as db:
                for (key, rid, gid, oid), (distance, frame_id, definition, multiplicity) in sorted(winners.items()):
                    channel, signature = key[0], key[1:]
                    group = groups["groups"][gid]
                    observation_id = index.observations[oid]["key"].tobytes().hex()
                    if packed:
                        aa, names, local = index.sidechain(oid)
                        extra = dict(deferred_source_catalog=str(catalog))
                    else:
                        row = db.execute("SELECT * FROM observations WHERE observation_id=?", (observation_id,)).fetchone()
                        aa, names = row["aa"], json.loads(row["sidechain_names"])
                        local = np.frombuffer(row["sidechain_xyz"], dtype="<f4").reshape(-1, 3)
                        extra = _source_fields(db, row, frame_id if channel == "r" else None)
                    support = index.manifest["entries"][key]["support"][aa]
                    details = {**origin_info, **extra, "source_type": "protein_ligand", "catalog_source_type": "PL",
                               "score_domain": "unscored_pl", "sampling_prior": 0., "observation_id": observation_id,
                               "support_count": support, "coordinate_frame": "CA-origin-orthonormal-NCA-C"}
                    label, descriptor = _descriptor(key, gid, group, definition, rmsd, frame_rmsd)
                    details.update(descriptor)
                    if channel == "r":
                        mapping = dict(group, chemistry_signature=signature)
                        details["source_frame_id"] = frame_id
                    else:
                        mapping = group
                        details["matched_symmetry_count"] = multiplicity
                    origin, rotation = frames[rid]
                    observation = dict(protein_aa=aa, sidechain_names=names, world_xyz=local @ rotation.T + origin,
                                       provenance=details)
                    if sink.add_pl(label, mapping, residues[rid], distance, observation) is not None:
                        if channel == "r":
                            role_stats["native_hits"] += 1
                        else:
                            count += 1
    stats.update(native_hits=count + role_stats["native_hits"], exact_radius2_native_hits=count,
                 spatial_pairs=dict(index.counters), matched_parts=len(matched),
                 placement_seconds=perf_counter() - started)
    return stats
