"""Batch PL sidechain transforms and expose the same per-hit JSON lazily in the compact bank."""
import hashlib
import json

from Bio.PDB.ic_data import residue_atom_bond_state
from Bio.SeqUtils import seq1
import numpy as np

from .placement_bank import CANONICAL, RADII
from .pl_catalog import _part_provenance
from .unified_catalog import quantize_coordinates


def fields(**parts):
    # JSON fields may contain quoted CCD atom names. Only strip the outer object braces.
    return json.dumps(parts, separators=(",", ":"), allow_nan=False)[1:-1]


def _sources(db):
    db.execute("ALTER TABLE source_records RENAME TO combs_records")
    db.execute("CREATE TABLE pl_parts(part INTEGER PRIMARY KEY, origin TEXT)")
    db.execute("CREATE TABLE pl_templates(template INTEGER PRIMARY KEY, mapping TEXT, descriptor TEXT)")
    db.execute("CREATE TABLE pl_locations(site INTEGER PRIMARY KEY, access TEXT, uri TEXT)")
    db.execute("CREATE TABLE pl_records(source_id INTEGER PRIMARY KEY, template INTEGER, part INTEGER, "
               "site INTEGER, digest TEXT, observation TEXT, distance TEXT, evidence TEXT)")
    db.execute("""
        CREATE VIEW source_records AS
            SELECT source_id,details FROM combs_records
            UNION ALL
            SELECT source_id,'{'||access||',"ligand_rmsd":'||distance||',"template":"'||observation||
                   '","placement_path":'||uri||digest||'",'||mapping||',"provenance":{'||
                   origin||','||descriptor||',"observation_id":"'||observation||'",'||evidence||'}}'
            FROM pl_records JOIN pl_parts USING(part) JOIN pl_templates USING(template)
                            JOIN pl_locations USING(site)
    """)


def _transforms(index, obs, sites, frames, sink):
    """Gather only the complete sidechain arrays for the matched observations."""
    layouts = index.manifest["sidechain_layouts"]
    local_types = np.asarray(index.sidechain_types)[obs]
    offsets = np.asarray(index.sidechain_offsets)[obs]
    origins = np.stack([origin for origin, _ in frames])
    rotations = np.stack([rot.T for _, rot in frames])
    result = [None] * len(obs)
    for layout in np.unique(local_types):
        aa, names = layouts[layout]
        if aa not in CANONICAL:
            continue
        expected = {} if aa == "G" else {"CB": "C", **{k: v[0] for k, v in residue_atom_bond_state.get(aa, {}).items()}}
        positions = np.flatnonzero(local_types == layout)
        if len(names) != len(expected) or set(names) != set(expected):
            sink.skipped["incomplete_sidechain"] += len(positions)
            continue
        ordered = sorted(names)
        radii = np.asarray([RADII[expected[n]] for n in ordered], dtype="<f8")
        if aa not in sink.compact_aa:
            sink.compact_aa[aa] = ordered, radii
            sink.db.execute("INSERT INTO aa_atoms VALUES(?,?,?)", (aa, json.dumps(ordered), radii.tobytes()))
        elif sink.compact_aa[aa][0] != ordered or not np.array_equal(sink.compact_aa[aa][1], radii):
            raise ValueError("PL sidechain layout differs from COMBS")
        at = offsets[positions].astype(np.int64)
        if hasattr(sink, "pl_materialization_statistics"):
            sink.pl_materialization_statistics["transformed_rows"] += len(positions)
        xyz = np.asarray(index.sidechain_xyz)[at[:, None] + np.arange(3*len(names))].reshape(len(at), len(names), 3)
        site = sites[positions]
        raw_world = xyz @ rotations[site] + origins[site, None]
        if not np.isfinite(raw_world).all():
            raise ValueError("Invalid PL sidechain coordinates")
        world = quantize_coordinates(raw_world).reshape(len(at), len(names), 3)
        ordered_xyz = np.ascontiguousarray(world[:, np.argsort(names)], dtype="<f8")
        for i, coords in zip(positions.tolist(), ordered_xyz):
            result[i] = aa, coords.tobytes()
    return result


def insert(sink, catalog, build, index, groups, residues, frames, provenance, matched, rmsd, frame_rmsd):
    """Preserve first-source order, canonical quantized coordinates, and every alias for each geometry."""
    from .pl_catalog import _descriptor
    db = sink.db
    _sources(db)
    jobs = [(part, key, site, gid, oid, *value) for part, winners in sorted(matched.items())
            for (key, site, gid, oid), value in sorted(winners.items())]
    pre_filter_roles = sum(job[1][0] == "r" for job in jobs)
    pre_filter_exact = len(jobs) - pre_filter_roles
    statistics = dict(matched_jobs=len(jobs), eligible_jobs=0, accepted_jobs=0,
                      pre_filter_exact=pre_filter_exact, pre_filter_roles=pre_filter_roles,
                      noop_jobs=0, unmapped_jobs=0, noncanonical_jobs=0,
                      incomplete_sidechain_jobs=0, transformed_rows=0)
    sink.pl_materialization_statistics = statistics
    if not jobs:
        return 0, 0
    locations = []
    for residue in residues:
        number = residue["resnum"]
        pos = sink.positions.get(number) if residue["chain"] == sink.chain else None
        original = seq1(residue["resname"])
        if pos is not None and original != sink.sequence[pos]:
            raise ValueError("PL placement target does not match receptor sequence")
        locations.append((pos, number, original))
    # AA identity is packed independently of sidechain coordinates. Reject
    # unchanged sequences before gathering offsets, coordinates or provenance.
    layouts = index.manifest["sidechain_layouts"]
    types = np.asarray(index.sidechain_types)
    eligible = []
    for job in jobs:
        pos, _number, original = locations[job[2]]
        if pos is None:
            statistics["unmapped_jobs"] += 1
            sink.skipped["unmapped"] += 1
            continue
        aa = layouts[types[job[4]]][0]
        if aa not in CANONICAL or aa == original:
            statistics["noop_jobs" if aa == original else "noncanonical_jobs"] += 1
            sink.skipped["no_op_or_noncanonical"] += 1
            continue
        eligible.append(job)
    jobs = eligible
    statistics["eligible_jobs"] = len(jobs)
    if not jobs:
        return 0, 0
    obs = np.fromiter((j[4] for j in jobs), dtype=np.int64)
    sites = np.fromiter((j[2] for j in jobs), dtype=np.int64)
    geometry = _transforms(index, obs, sites, frames, sink)
    identifiers = np.asarray(index.observations)["key"][obs]
    records, aliases, placements = [], [], {}
    templates, destinations = {}, {}
    uri = sink.path.as_uri() + "#"
    for part in matched:
        source = _part_provenance(provenance, build["parts"][part])
        db.execute("INSERT INTO pl_parts VALUES(?,?)", (part, fields(**source,
                   deferred_source_catalog=str(catalog), source_type="protein_ligand", catalog_source_type="PL",
                   score_domain="unscored_pl", sampling_prior=0., coordinate_frame="CA-origin-orthonormal-NCA-C")))
    accepted_exact = 0
    accepted_roles = 0
    for i, (part, key, site, gid, oid, distance, frame, definition, multiplicity) in enumerate(jobs):
        is_role = key[0] == "r"
        pos, number, original = locations[site]
        if geometry[i] is None:
            statistics["incomplete_sidechain_jobs"] += 1
            continue
        if is_role:
            accepted_roles += 1
        else:
            accepted_exact += 1
        aa, blob = geometry[i]
        location = destinations.get((site, aa))
        if location is None:
            prefix = f"{sink.chain}:{number:08d}:{aa}:"
            location = destinations[site, aa] = (len(destinations), prefix)
            access = fields(position=pos, residue_number=number, to=aa, **{"from": original})
            # Only the hex digest is variable in this JSON string.
            db.execute("INSERT INTO pl_locations VALUES(?,?,?)", (location[0], access, json.dumps(uri + prefix)[:-1]))
        digest = hashlib.sha256(blob).hexdigest()
        path = location[1] + digest
        sid = sink.next_source_record
        sink.next_source_record -= 1
        sink.pl_paths.add(path)
        placements.setdefault(path, (path, pos, number, aa, 0., blob, sid))
        aliases.append((path, sid))
        identity = (gid, key, id(definition))
        if identity not in templates:
            template = templates[identity] = len(templates)
            group = groups["groups"][gid]
            label, descriptor = _descriptor(key, gid, group, definition, rmsd, frame_rmsd)
            mapping = fields(cg="PL:"+key[1:], ligand_atoms=group["atom_names"], cg_map_key="PL_"+str(label),
                             designer_log=sink.log, template_c_score=0.)
            db.execute("INSERT INTO pl_templates VALUES(?,?,?)", (template, mapping, fields(**descriptor)))
        obs_id = identifiers[i].tobytes().hex()
        support = index.manifest["entries"][key]["support"][aa]
        # PL observation IDs and coordinate digests are hex. These values are typed
        # integers, and repr preserves the exact Python float in the lazy JSON view.
        evidence = (f'"source_frame_id":{frame}' if is_role else f'"matched_symmetry_count":{multiplicity}')
        records.append((sid, templates[identity], part, location[0], digest, obs_id, repr(distance),
                        f'"support_count":{support},' + evidence))
    statistics["accepted_jobs"] = len(records)
    if not records:
        return 0, 0
    db.executemany("INSERT INTO pl_records VALUES(?,?,?,?,?,?,?,?)", reversed(records))
    before = db.total_changes
    db.executemany("INSERT OR IGNORE INTO placements VALUES(?,?,?,?,?,?,?)", sorted(placements.values()))
    added = db.total_changes - before
    sink.count += added
    sink.source_counts["protein_ligand"] += added
    sink.merged_geometry_matches += len(records) - added
    db.executemany("INSERT INTO placement_sources VALUES(?,?)", sorted(aliases))
    return accepted_exact, accepted_roles
