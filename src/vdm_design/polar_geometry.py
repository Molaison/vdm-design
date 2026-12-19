"""Directional, soft contact ordering on explicitly typed heavy atoms."""
from collections import defaultdict
from heapq import nsmallest
from itertools import chain
import json
from pathlib import Path

import numpy as np
from Bio.SeqUtils import seq1

from .bank import is_goal_only


_HEAVY_BASES = {
    "N": ("CA",), "O": ("C",), "OXT": ("C",),
    "OG": ("CB",), "OG1": ("CB",), "OH": ("CZ",), "SG": ("CB",), "NZ": ("CE",),
    "NH1": ("CZ",), "NH2": ("CZ",), "ND2": ("CG",), "NE": ("CD", "CZ"),
    "NE1": ("CD1", "CE2"), "ND1": ("CG", "CE1"),
    "OD1": ("CG",), "OD2": ("CG",), "OE1": ("CD",), "OE2": ("CD",),
}
_TETRAHEDRAL = frozenset({"OG", "OG1", "OH", "SG", "NZ"})
_PLANAR_REF = {("N", "ND2"): "CB", ("Q", "NE2"): "CG",
               ("R", "NH1"): "NE", ("R", "NH2"): "NE"}


def _unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-10)


def _deviation(origin, bases, other, preferred_cos):
    direction = _unit(other - origin)
    inward = [_unit(b - origin) for b in bases]
    if not inward:
        return 0.
    if len(inward) >= 2:
        # Two planar heavy bonds define an approximate outward direction.
        return np.linalg.norm(direction + _unit(inward[0] + inward[1]), axis=-1)
    return np.abs(np.sum(inward[0] * direction, axis=-1) - preferred_cos)


def _protein_direction(aa, name, origin, coords, other):
    """A heavy-base ordering proxy, not an explicit-H hydrogen-bond test.

    In particular an OH/SH heavy bond does not specify its H or acceptor lone
    pairs. Missing bases/plane references contribute no directional penalty.
    """
    names = (("CD2", "CE1") if aa == "H" else ("CD",)) if name == "NE2" else _HEAVY_BASES.get(name, ())
    bases = [np.asarray(coords[n]) for n in names if n in coords]
    error = _deviation(origin, bases, other, -1./3 if name in _TETRAHEDRAL else -.5)
    reference = _PLANAR_REF.get((aa, name))
    if bases and reference in coords:
        # The original ligand ordering used this planar-donor preference.
        # Apply the same soft term to either end of a protein contact.
        normal = _unit(np.cross(origin - bases[0], np.asarray(coords[reference]) - bases[0]))
        error += np.abs(np.sum(normal * _unit(other - origin), axis=-1))
    return error


def _has_goal_eligible(weighted):
    flag = getattr(weighted, "_has_goal_eligible", None)
    if flag is not None:
        return bool(flag)
    return any(
        row[1] == "goal_eligible"
        for row in weighted.db.execute("PRAGMA table_info(placement_data)")
    )


class PolarGeometry:
    """Order opportunities, with native whole-context HBondSet as the final judge."""

    def __init__(self, context, pool):
        groups = json.loads(Path(context["ligand_query_groups"]["path"]).read_text())["groups"]
        ligand = {name: xyz for _, name, chain, xyz, _ in pool.environment if chain == context["ligand_chain"]}
        self.receptor = context["receptor_chain"]
        self.retained = {}
        ambiguous = set()
        for pos, name, chain, xyz, _ in pool.environment:
            # The native pool supplies receptor ordinals. Other chains may have
            # pos=None; do not borrow the receptor's identically numbered base.
            if pos is None:
                continue
            key = chain, pos, name
            atoms = self.retained.setdefault((chain, pos), {})
            if key in ambiguous:
                continue
            if name in atoms and not np.array_equal(atoms[name], xyz):
                ambiguous.add(key)
                del atoms[name]
            else:
                atoms[name] = np.asarray(xyz)
        self.bases = {}
        for group in groups:
            center = group["center_atom"]
            names = group["atom_names"]
            self.bases[center] = [ligand[names[j]] for a, b, _ in group["bonds"]
                                  for i, j in ((a, b), (b, a))
                                  if names[i] == center and names[j] in ligand]

    def errors(self, target, aa, name, coords):
        atom = np.asarray(target["xyz"])
        center = np.asarray(coords[name])
        distance = np.linalg.norm(center - atom, axis=-1)
        error = np.abs(distance - 2.9)
        if target["kind"] == "ligand":
            error += _deviation(atom, self.bases.get(target["atom"], ()), center, -.5)
        else:
            if target["kind"] == "partner":
                other_coords, other_aa = target.get("coords", {}), target.get("aa", "")
            else:
                other_coords = self.retained.get((target.get("chain"), target.get("position")), {})
                residue = str(target.get("residue_name", "")).split(":")[0].split("_")[0]
                other_aa = seq1(residue) if residue else ""
            if target["atom"] in other_coords:
                error += _protein_direction(other_aa, target["atom"], atom, other_coords, center)
        error += _protein_direction(aa, name, center, coords, atom)
        return error

    def rank_targets(self, weighted, targets, roles, radius, *, replacement_error=None, per_tier=32):
        """Retain the exact directional prefix per AA, target and source tier.

        Path breaks equal-score ties independently of SQLite scan order. A
        same-site target uses the replacement proxy instead of contact error.
        """
        if not targets:
            return
        has_goal_eligible = _has_goal_eligible(weighted)
        source_table = "placement_data" if has_goal_eligible else "placements"
        eligible_clause = "p.goal_eligible=1 AND " if has_goal_eligible else ""
        cursor = weighted.db.execute(
            f"SELECT p.pos,p.aa,m.target_id,p.path,p.coords FROM goal_matches m "
            f"JOIN {source_table} p ON p.path=m.path WHERE {eligible_clause}m.target_id IN (" +
            ",".join("?" for _ in targets) + ")", tuple(targets))
        allows = getattr(weighted, "allows", None)
        retained = defaultdict(list)
        while batch := cursor.fetchmany(512):
            grouped = defaultdict(list)
            for pos, aa, i, path, blob in batch:
                if (pos, aa) in weighted.identity_counts and (allows is None or allows(path)):
                    grouped[aa, i, is_goal_only(weighted, pos, aa, path)].append((pos, path, blob))
            for key, rows in grouped.items():
                aa, i, _ = key
                target = targets[i]
                names, _ = weighted.bank.atom_types[aa]
                xyz = np.frombuffer(b"".join(row[2] for row in rows), dtype="<f8").reshape(len(rows), len(names), 3)
                coords = {name: xyz[:, k] for k, name in enumerate(names)}
                best = np.full(len(rows), np.inf)
                same_site = np.array([target["kind"] == "protein_sidechain" and
                                      target.get("chain") == self.receptor and pos == target.get("position")
                                      for pos, _, _ in rows])
                for name in names:
                    for donor, acceptor, _ in roles.get((aa, name), ()):
                        if not ((donor and target["role"] in {"ACCEPTOR", "BOTH"}) or
                                (acceptor and target["role"] in {"DONOR", "BOTH"})):
                            continue
                        errors = self.errors(target, aa, name, coords)
                        valid = (np.linalg.norm(coords[name] - target["xyz"], axis=-1) <= radius) & ~same_site
                        best[valid] = np.minimum(best[valid], errors[valid])
                for n in np.flatnonzero(same_site):
                    row = ({"position": rows[n][0], "to": aa}, names, xyz[n], weighted.bank.atom_types[aa][1])
                    best[n] = 0. if replacement_error is None else float(replacement_error(row))
                scores = ((float(error), path, pos) for error, (pos, path, _) in zip(best, rows))
                retained[key] = nsmallest(per_tier, chain(retained[key], scores))
        # The old path-ordered scan discovered groups at their first path.
        for aa, i, secondary in retained:
            for _, path, pos in retained[aa, i, secondary]:
                yield pos, aa, i, path

    def rank_ligand(self, weighted, targets, roles, radius):
        """Compatibility wrapper for the original ligand-only ordering API."""
        yield from self.rank_targets(weighted, targets, roles, radius)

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
        has_goal_eligible = _has_goal_eligible(weighted)
        partner_query = (
            "SELECT path,coords FROM placement_data WHERE goal_eligible=1 AND pos=? AND aa=?"
            if has_goal_eligible
            else "SELECT path,coords FROM placements WHERE pos=? AND aa=?"
        )
        for aa, (atom_names, atom_radii) in weighted.bank.atom_types.items():
            supported = [(name, donor, acceptor) for name in atom_names
                         for donor, acceptor, _ in roles.get((aa, name), ())]
            if not supported:
                continue
            # A blocked first placement leaves exactly one legal partner site.
            for pos in sorted(required_sites or weighted.sites):
                if pos == p["position"] or (pos, aa) not in weighted.identity_counts:
                    continue
                cursor = weighted.db.execute(partner_query, (pos, aa))
                while rows := cursor.fetchmany(512):
                    if hasattr(weighted, "allows"):
                        rows = [(path, blob) for path, blob in rows if weighted.allows(path)]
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
                            first = {"kind": "partner", "xyz": coords[a], "atom": a,
                                     "aa": p["to"], "coords": coords}
                            # One distance term plus both endpoint directions, as
                            # in direct ligand/protein scoring. No angle cutoff.
                            error = self.errors(first, aa, b, atoms)
                            best[near] = np.minimum(best[near], error[near])
                    # Test new sidechains against each other before loading full
                    # provenance. Keep near-boundary cases for the native check.
                    ids = np.flatnonzero(np.isfinite(best))
                    if len(ids):
                        # Stream anchor atoms too. Avoid a batch x partner
                        # atoms x anchor atoms x xyz difference tensor.
                        clash = np.zeros(len(ids), dtype=bool)
                        for center, radius_a in zip(world, radii):
                            limit = CLASH_SCALE * (atom_radii + radius_a)
                            delta = xyz[ids] - center
                            distance2 = np.einsum("...i,...i->...", delta, delta)
                            clash |= np.any(distance2 < (limit - 1.e-10)**2, axis=1)
                        for i in ids[~clash]:
                            yield float(best[i]), pos, aa, rows[i][0]
