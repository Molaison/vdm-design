"""Integrate observed PL and legacy COMBS matches into the same physical goal domain."""
from itertools import groupby
from time import perf_counter

import numpy as np


def register_external(query):
    """Retain every observation for measurement, but seed support only from legal ones.

    Ordered compact paths keep a site's AA contiguous. Read just the coordinate
    columns instead of rehydrating source metadata to test individual states.
    """
    started = perf_counter()
    groups = []
    rows = query.sink.db.execute("SELECT pos,residue,aa,path,coords FROM placements ORDER BY path")
    for (pos, number, aa), block in groupby(rows, key=lambda row: row[:3]):
        names, radii = query.sink.compact_aa[aa]
        paths, coordinates = zip(*((path, blob) for _, _, _, path, blob in block))
        world = np.frombuffer(b"".join(coordinates), dtype="<f8").reshape(len(paths), len(names), 3)
        if number in query.allowed and aa not in query.excluded:
            eligible = query.clashes.mask(world, pos, aa, names, radii)
            query.counts["external_fixed_context_rejected"] += int(np.count_nonzero(~eligible))
            query._register(pos, aa, names, radii, world[eligible])
        else:
            eligible = np.zeros(len(paths), dtype=bool)
        groups.append((pos, aa, paths, world, eligible))
    query.timings["external_register"] += perf_counter() - started
    return groups


def publish_external(query, groups):
    """Union observed contacts and the COMBS conformer bank by exact geometry."""
    started = perf_counter()
    db = query.sink.db
    total = 0
    for pos, aa, paths, world, eligible in groups:
        total += len(paths)
        # A source-independent path already published by the conformer pass has
        # identical goal flags and must be counted only once in representatives.
        keep = [j for j, path in enumerate(paths) if query.external[path] is None]
        if not keep:
            continue
        world = world[keep]
        paths = [paths[j] for j in keep]
        eligible = eligible[keep]
        names, radii = query.sink.compact_aa[aa]
        polar, removal, cavity = query._direct(pos, aa, names, radii, world)
        secondary = np.zeros(len(paths), dtype=bool)
        secondary[eligible] = query._secondary(pos, aa, names, world[eligible])
        displaced = pos in query.displaced
        flags = list(zip(polar.tolist(), removal.tolist(), cavity.view("u1").tolist(), secondary.view("u1").tolist(),
                         (eligible & displaced).view("u1").tolist()))
        query.external.update(zip(paths, flags))
        db.executemany("UPDATE placement_data SET target_mask=?,removal_mask=?,cavity_hit=?,secondary_polar=?,"
                       "secondary_displacement=?,goal_eligible=? WHERE path=?",
                       ((*values, int(legal), path) for path, values, legal in zip(paths, flags, eligible)))
        if not eligible.any():
            continue
        if not eligible.all():
            paths = [paths[j] for j in np.flatnonzero(eligible)]
            polar, removal, cavity, secondary = (mask[eligible] for mask in (polar, removal, cavity, secondary))
        masks = [("cavity", -1, cavity), ("secondary_polar", -1, secondary)]
        if displaced:
            masks.append(("secondary_displacement", -1, np.ones(len(paths), dtype=bool)))
        pending = int(np.bitwise_or.reduce(polar))
        while pending:
            bit = pending & -pending
            pending ^= bit
            j = bit.bit_length() - 1
            matched = (polar & bit) != 0
            if matched.any():
                masks.append(("polar", j, matched))
        pending_removal = int(np.bitwise_or.reduce(removal))
        while pending_removal:
            bit = pending_removal & -pending_removal
            pending_removal ^= bit
            j = bit.bit_length() - 1
            matched = (removal & bit) != 0
            if matched.any():
                masks.append(("removal", j, matched))
        for kind, target, mask in masks:
            selected = np.flatnonzero(mask)
            if len(selected):
                db.execute("INSERT INTO goal_representatives VALUES(?,?,?,?,?,?) "
                           "ON CONFLICT(pos,aa,kind,target_id) DO UPDATE SET count=count+excluded.count",
                           (pos, aa, kind, target, paths[selected[0]], len(selected)))
        query.counts["external_distinct_added_to_goals"] += len(paths)
        query.counts["secondary_polar_geometry"] += int(secondary.sum())
        query.counts["secondary_displacement_geometry"] += len(paths) if displaced else 0
    if query.sink.pl_paths:
        for pos, aa, paths, _, eligible in groups:
            legal = [path for path, valid in zip(paths, eligible) if valid and path in query.sink.pl_paths]
            if not legal:
                continue
            db.execute("INSERT INTO goal_representatives VALUES(?,?,'protein_ligand',-1,?,?)",
                       (pos, aa, legal[0], len(legal)))
            # A PL geometry can already have COMBS support and flags. Resolve the
            # physical path after the union, retaining every original source row.
            preferred = {}
            for path in legal:
                targets, removals, cavity, polar_pair, displaced = query.external[path]
                for kind, hit in (("cavity", cavity), ("secondary_polar", polar_pair),
                                  ("secondary_displacement", displaced)):
                    if hit:
                        preferred.setdefault((kind, -1), path)
                while targets:
                    bit = targets & -targets
                    targets ^= bit
                    preferred.setdefault(("polar", bit.bit_length()-1), path)
                while removals:
                    bit = removals & -removals
                    removals ^= bit
                    preferred.setdefault(("removal", bit.bit_length()-1), path)
            db.executemany("UPDATE goal_representatives SET path=? "
                           "WHERE pos=? AND aa=? AND kind=? AND target_id=?",
                           ((path, pos, aa, kind, target) for (kind, target), path in preferred.items()))
    query.timings["external_publish"] += perf_counter() - started
    return total
