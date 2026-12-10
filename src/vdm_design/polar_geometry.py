"""Directional, soft contact ordering on explicitly typed heavy atoms."""
import json
from pathlib import Path

import numpy as np


def _unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-10)


def _deviation(origin, bases, other, preferred_cos):
    direction = _unit(other - origin)
    inward = [_unit(b - origin) for b in bases]
    if not inward:
        return 0.
    if len(inward) >= 2:
        # Two planar ring bonds define the direction outside the ring.
        return np.linalg.norm(direction + _unit(inward[0] + inward[1]), axis=-1)
    return np.abs(np.sum(inward[0] * direction, axis=-1) - preferred_cos)


class PolarGeometry:
    """Order opportunities, with native whole-context HBondSet as the final judge."""

    def __init__(self, context, pool):
        groups = json.loads(Path(context["ligand_query_groups"]["path"]).read_text())["groups"]
        ligand = {name: xyz for _, name, chain, xyz, _ in pool.environment if chain == context["ligand_chain"]}
        self.bases = {}
        for group in groups:
            center = group["center_atom"]
            names = group["atom_names"]
            self.bases[center] = [ligand[names[j]] for a, b, _ in group["bonds"]
                                  for i, j in ((a, b), (b, a))
                                  if names[i] == center and names[j] in ligand]

    def errors(self, target, aa, name, coords):
        atom = np.asarray(target["xyz"])
        center = coords[name]
        distance = np.linalg.norm(center - atom, axis=-1)
        error = np.abs(distance - 2.9)
        if target["kind"] not in {"ligand", "partner"}:
            return error
        bases = self.bases.get(target["atom"], ()) if target["kind"] == "ligand" else ()
        error += _deviation(atom, bases, center, -.5)
        bonds = {"OG": ["CB"], "OG1": ["CB"], "OH": ["CZ"], "SG": ["CB"], "NZ": ["CE"],
                 "NH1": ["CZ"], "NH2": ["CZ"], "ND2": ["CG"], "NE": ["CD", "CZ"],
                 "NE1": ["CD1", "CE2"], "ND1": ["CG", "CE1"], "NE2": ["CD2", "CE1"] if aa == "H" else ["CD"],
                 "OD1": ["CG"], "OD2": ["CG"], "OE1": ["CD"], "OE2": ["CD"]}
        bonded = [coords[n] for n in bonds.get(name, ())]
        error += _deviation(center, bonded, atom, -1./3 if aa in "STKCY" else -.5)
        if aa in "NQR" and name in ("ND2", "NE2", "NH1", "NH2"):
            # Both terminal amide and guanidinium donors are planar.
            ref = coords[{"N": "CB", "Q": "CG", "R": "NE"}[aa]]
            normal = _unit(np.cross(center - bonded[0], ref - bonded[0]))
            error += np.abs(np.sum(normal * _unit(atom - center), axis=-1))
        return error

    def rank_ligand(self, weighted, targets, roles, radius):
        """Order each first-page ligand hit, preserving alternatives and provenance."""
        from collections import defaultdict

        grouped = defaultdict(list)
        for pos, aa, target, path, blob in weighted.db.execute(
                "SELECT p.pos,p.aa,m.target_id,p.path,p.coords FROM goal_matches m "
                "JOIN placements p ON p.path=m.path WHERE m.target_id IN (" +
                ",".join("?" for _ in targets) + ") ORDER BY p.path,m.target_id", tuple(targets)):
            if (pos, aa) in weighted.identity_counts:
                grouped[aa, target].append((pos, path, blob))
        for (aa, i), rows in grouped.items():
            target = targets[i]
            names, _ = weighted.bank.atom_types[aa]
            xyz = np.frombuffer(b"".join(row[2] for row in rows), dtype="<f8").reshape(len(rows), len(names), 3)
            coords = {name: xyz[:, k] for k, name in enumerate(names)}
            best = np.full(len(rows), np.inf)
            for name in names:
                for donor, acceptor, _ in roles.get((aa, name), ()):
                    if not ((donor and target["role"] in {"ACCEPTOR", "BOTH"}) or
                            (acceptor and target["role"] in {"DONOR", "BOTH"})):
                        continue
                    errors = self.errors(target, aa, name, coords)
                    valid = np.linalg.norm(coords[name] - target["xyz"], axis=-1) <= radius
                    best[valid] = np.minimum(best[valid], errors[valid])
            for n in np.argsort(best, kind="stable"):
                if not np.isfinite(best[n]):
                    break
                pos, path, _ = rows[n]
                yield pos, aa, i, path

    def partners(self, weighted, roles, anchor, used_atom, radius, required_sites):
        """Rank a second polar residue against unused atoms of a direct anchor.

        Process each AA independently. This pass only orders pairs on a
        materialized page and never excludes the rest of the domain.
        """
        from .geometry import CLASH_SCALE

        p, names, world, radii = anchor
        coords = dict(zip(names, world))
        unopened = [(name, d, a) for name in names if name != used_atom
                    for d, a, _ in roles.get((p["to"], name), ())]
        if not unopened:
            return
        for aa, (atom_names, atom_radii) in weighted.bank.atom_types.items():
            supported = [(name, donor, acceptor) for name in atom_names
                         for donor, acceptor, _ in roles.get((aa, name), ())]
            if not supported:
                continue
            # A blocked first placement leaves exactly one legal partner site.
            for pos in sorted(required_sites or weighted.sites):
                if pos == p["position"] or (pos, aa) not in weighted.identity_counts:
                    continue
                rows = weighted.db.execute("SELECT path,coords FROM placements WHERE pos=? AND aa=? "
                                           "ORDER BY path", (pos, aa)).fetchall()
                if not rows:
                    continue
                xyz = np.frombuffer(b"".join(blob for _, blob in rows), dtype="<f8").reshape(len(rows), len(atom_names), 3)
                atoms = {name: xyz[:, j] for j, name in enumerate(atom_names)}
                best = np.full(len(rows), np.inf)
                for a, da, aa0 in unopened:
                    for b, db, ab in supported:
                        if not (da and ab or aa0 and db):
                            continue
                        distances = np.linalg.norm(atoms[b] - coords[a], axis=1)
                        near = distances <= radius
                        if not near.any():
                            continue
                        first = {"kind": "partner", "xyz": coords[a], "atom": a}
                        second = {"kind": "partner", "xyz": atoms[b], "atom": b}
                        error = self.errors(first, aa, b, atoms) + self.errors(second, p["to"], a, coords)
                        best[near] = np.minimum(best[near], error[near])
                # Test new sidechains against each other before loading full
                # provenance. Keep near-boundary cases for the native check.
                ids = np.flatnonzero(np.isfinite(best))
                if len(ids):
                    limit = CLASH_SCALE * (atom_radii[:, None] + radii)
                    delta = xyz[ids, :, None] - world
                    distance2 = np.einsum("...i,...i->...", delta, delta)
                    clash = np.any(distance2 < (limit - 1.e-10)**2, axis=(1, 2))
                    for i in ids[~clash]:
                        yield float(best[i]), pos, aa, rows[i][0]
