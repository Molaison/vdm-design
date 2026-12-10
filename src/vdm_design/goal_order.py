"""Order fixed-pose repair witnesses before the full sequence/conformer search.

The compact table is an ordering hint. Missing or incompatible witnesses never
eliminate an amino acid or imply that the complete domain is exhausted.
"""
from collections import defaultdict
from functools import lru_cache
from heapq import nsmallest
from itertools import islice, tee
import json
from pathlib import Path

import numpy as np

from .geometry import MAINCHAIN
from scipy.spatial import cKDTree


class GoalOrder:
    def __init__(self, weighted, pool):
        self.context = weighted.bank.metadata["goal_reference"]["context"]
        self.targets = self.context["polar_targets"]
        self.radius = self.context["polar_center_radius_A"]
        self.receptor = self.context["receptor_chain"]
        inventory = self.context.get("native_audit") or self.context["polar_inventory"]
        feedback = json.loads(Path(inventory["path"]).read_text())
        self.neighbors = [a for a in feedback["polar_atoms"] if a["source_present"]]
        self.neighbor_tree = cKDTree([a["xyz"] for a in self.neighbors])
        role_data = json.loads(Path(self.context["amino_acid_roles"]["path"]).read_text())
        self.roles = defaultdict(list)
        for state in role_data["states"]:
            for atom in state["atoms"]:
                if not atom["backbone"] and (atom["donor"] or atom["acceptor"]):
                    self.roles[state["aa"], atom["name"]].append(
                        (atom["donor"], atom["acceptor"], state["residue_type"]))
        self.entries = defaultdict(list)
        for pos, aa, kind, target, path in weighted.representatives:
            if kind == "polar":
                kind = "ligand" if self.targets[target]["kind"] == "ligand" else "protein"
            self.entries[kind].append((pos, aa, target, path))
        self.reps = sorted({(p, aa, path) for rows in self.entries.values() for p, aa, _, path in rows})
        from .polar_geometry import PolarGeometry
        self.pool = pool
        self.polar = PolarGeometry(self.context, self.pool)
        self.grid = self.context["cavity_grid"]
        self._packing = None
        self._coverage = lru_cache(maxsize=2048)(self._atom_voxels)

    def _atom_voxels(self, xyz, radius):
        ids = self._packing.query_ball_point(xyz, radius, eps=0)
        return frozenset(ids)

    def _packing_gain(self, row):
        """Exact occupancy delta on the frozen reference for one substitution."""
        if self._packing is None:
            points = np.load(self.grid["comparison_points"]["path"], mmap_mode="r", allow_pickle=False)
            self._packing = cKDTree(points)
            self.owners = defaultdict(set)
            self.old = defaultdict(set)
            for pos, name, chain, center, radius in self.pool.environment:
                if chain == self.context["ligand_chain"]:
                    continue
                owner = pos if name not in {"N", "CA", "C", "O", "OXT"} else None
                for idx in self._coverage(tuple(center), radius):
                    self.owners[idx].add(owner)
                    self.old[owner].add(idx)
            self.free = set(range(len(points))) - self.owners.keys()
        placement, _, coords, radii = row
        pos = placement["position"]
        filled = set()
        for center, radius in zip(coords, radii):
            filled.update(self._coverage(tuple(center), radius))
        lost = sum(self.owners[idx] == {pos} for idx in self.old[pos] - filled)
        return len(filled & self.free) - lost

    def _centers(self, row):
        placement, names, coords, _ = row
        for name, xyz in zip(names, coords):
            for donor, acceptor, state in self.roles.get((placement["to"], name), ()):
                yield name, xyz, donor, acceptor, state

    def _replacement(self, row, needs):
        centers = list(self._centers(row))
        if not centers:
            return 0., {"evidence": "sidechain_polar_removal"}
        matches = []
        pos = row[0]["position"]
        for name, xyz, donor, acceptor, state in centers:
            for idx in self.neighbor_tree.query_ball_point(xyz, self.radius):
                atom = self.neighbors[idx]
                ref, role = atom["atom"], atom["role"]
                if (ref["chain"] == self.receptor and (ref["position"] == pos + 1 or
                        (ref["position"] - 1 in needs and ref["atom"] not in MAINCHAIN))):
                    continue
                if not ((donor and role in {"ACCEPTOR", "BOTH"}) or
                        (acceptor and role in {"DONOR", "BOTH"})):
                    continue
                d = float(np.linalg.norm(xyz - atom["xyz"]))
                matches.append((abs(d - 2.9), name, state, idx, d))
        if not matches:
            return 1., {"evidence": "requires_new_partner"}
        error, name, state, idx, d = min(matches)
        return error, {"evidence": "polar_replacement_proximity", "atom": name, "state": state,
                       "partner": self.neighbors[idx]["atom"], "distance_A": d}

    def _direct(self, row, target_id, needs):
        target = self.targets[target_id]
        if row[0]["position"] == target["position"]:
            if target["kind"] == "protein_sidechain":
                return self._replacement(row, needs)
            return None
        matches = []
        for name, xyz, donor, acceptor, state in self._centers(row):
            role = target["role"]
            if (donor and role in {"ACCEPTOR", "BOTH"}) or (acceptor and role in {"DONOR", "BOTH"}):
                d = float(np.linalg.norm(xyz - target["xyz"]))
                if d <= self.radius:
                    error = self.polar.errors(target, row[0]["to"], name, dict(zip(row[1], row[2])))
                    matches.append((float(error), name, state, d))
        if not matches:
            return None
        error, name, state, distance = min(matches)
        return error, {"evidence": "polar_proximity", "atom": name, "state": state, "distance_A": distance,
                       "ordering_error": error}

    def _pair(self, first, second, direct, *, unused_only=False):
        matches = []
        for a, x, d1, a1, s1 in self._centers(first):
            if unused_only and direct.get("atom") == a:
                continue
            if "state" in direct and direct["state"] != s1:
                continue
            for b, y, d2, a2, s2 in self._centers(second):
                if not ((d1 and a2) or (d2 and a1)):
                    continue
                distance = float(np.linalg.norm(x - y))
                if distance <= self.radius:
                    matches.append((abs(distance - 2.9), a, b, s1, s2, distance))
        if not matches:
            return None
        error, a, b, s1, s2, distance = min(matches)
        return error, {"atoms": [a, b], "states": [s1, s2], "distance_A": distance}

    def _risk(self, positions, rows, lengths, xyz, radii):
        """Soft penalties for steric compression and polar atoms lacking a partner.

        Coverage is evaluated in the original environment minus the replaced
        sidechain. It never serves as a hard feasibility test for a pair.
        """
        if not hasattr(self, "_ligand"):
            sites = [(center, rad) for _, _, chain, center, rad in self.pool.environment
                     if chain == self.context["ligand_chain"]]
            coords, self._ligand_radii = map(np.asarray, zip(*sites))
            self._ligand = cKDTree(coords)
            self._partners = {}
            for side, accepted in enumerate(({"ACCEPTOR", "BOTH"}, {"DONOR", "BOTH"})):
                atoms = [a for a in self.neighbors if a["role"] in accepted]
                if atoms:
                    tree = cKDTree([a["xyz"] for a in atoms])
                    owners = [a["atom"]["position"] - 1 if a["atom"]["chain"] == self.receptor
                              and a["atom"]["atom"] not in MAINCHAIN else -1 for a in atoms]
                    self._partners[side] = tree, np.asarray(owners + [-2])
            self._atom_roles = {}
            self._risks = {}
        parent = np.repeat(np.arange(len(rows)), lengths)
        positions = np.asarray(positions)[parent]
        by_side = []
        for _, (placement, names, _, _) in rows:
            aa = placement["to"]
            if aa not in self._atom_roles:
                self._atom_roles[aa] = [(any(a[0] for a in self.roles.get((aa, n), ())),
                                         any(a[1] for a in self.roles.get((aa, n), ()))) for n in names]
            by_side.extend(self._atom_roles[aa])
        donor, acceptor = np.asarray(by_side).T
        polar = donor | acceptor
        distance, idx = self._ligand.query(xyz)
        other = self._ligand_radii[idx]
        ideal = np.where(polar & (other < 1.6), 2.8, radii + other + .2)
        margin = np.zeros(len(rows))
        np.maximum.at(margin, parent, ideal - distance)
        supported = np.zeros(len(parent), dtype=bool)
        for side, (tree, owners) in self._partners.items():
            mask = donor if side == 0 else acceptor
            d, index = tree.query(xyz[mask], k=4, distance_upper_bound=3.5)
            supported[mask] |= np.any((d >= 2.4) & np.isfinite(d) &
                                      (owners[index] != positions[mask, None]), axis=1)
        debt = np.bincount(parent[polar & ~supported & (distance <= 5.)], minlength=len(rows))
        for i, (path, _) in enumerate(rows):
            self._risks[path] = (float(margin[i]), int(debt[i]))

    def _ordering_rows(self, sampler):
        """Read coordinates only. The producer checked immutable atoms for every
        goal path. Batch the remaining old-sidechain obligations. Actual draws
        still load provenance and pass the complete native collision check.
        """
        weighted = sampler.weighted
        env = [(p, xyz, radius) for p, name, _, xyz, radius in self.pool.environment
               if p is not None and name not in MAINCHAIN]
        if env:
            owner, centers, radii = map(np.asarray, zip(*env))
            tree = cKDTree(centers)
        paths = list(dict.fromkeys(path for rows in self.entries.values() for _, _, _, path in rows))
        result = {}
        from .geometry import CLASH_SCALE
        for start in range(0, len(paths), 800):
            batch = paths[start:start+800]
            rows, atoms, positions, lengths, sizes = [], [], [], [], []
            for path, pos, aa, blob in weighted.db.execute(
                    "SELECT path,pos,aa,coords FROM placements WHERE path IN (" +
                    ",".join("?" for _ in batch) + ")", batch):
                names, rs = weighted.bank.atom_types[aa]
                xyz = np.frombuffer(blob, dtype="<f8").reshape(len(names), 3)
                rows.append((path, ({"position": pos, "to": aa}, names, xyz, rs)))
                atoms.append(xyz)
                positions.append(pos)
                lengths.append(len(rs))
                sizes.append(rs)
            needs = defaultdict(set)
            if env and sum(lengths):
                atom_xyz = np.concatenate(atoms)
                atom_radii = np.concatenate(sizes)
                self._risk(positions, rows, lengths, atom_xyz, atom_radii)
                near = tree.query_ball_point(atom_xyz, CLASH_SCALE * (atom_radii + radii.max()))
                ij = np.fromiter((i for group in near for i in group), dtype=np.intp)
                idx = np.repeat(np.arange(len(near)), [len(group) for group in near])
                parent = np.repeat(np.arange(len(rows)), lengths)[idx]
                distance = np.linalg.norm(atom_xyz[idx] - centers[ij], axis=1)
                limit = CLASH_SCALE * (atom_radii[idx] + radii[ij])
                for k in np.flatnonzero(np.abs(distance - limit) < 1.e-10):
                    distance[k] = np.linalg.norm(atom_xyz[idx[k]] - centers[ij[k]])
                clashes = (distance < limit) & (np.asarray(positions)[parent] != owner[ij])
                for m, p in zip(parent[clashes].tolist(), owner[ij[clashes]].tolist()):
                    needs[m].add(p)
            for i, (path, row) in enumerate(rows):
                required = frozenset(needs.get(i, ()))
                result[path] = row, required, required <= sampler.sites
        sampler.stats["batched_goal_geometries"] = len(result)
        return result

    def _plans(self, sampler):
        # The cache contains only immutable geometric facts. It holds no
        # proposals, random decisions, checkpoint state or database handles.
        bank = sampler.weighted.bank
        key = (bank.path, tuple(sorted(sampler.counts)))
        if key in self.pool.goal_cache:
            return self.pool.goal_cache[key]
        page = bank.metadata["goal_reference"].get("traversal", {})
        ligand = {i: t for i, t in enumerate(self.targets) if t["kind"] == "ligand"}
        if ligand and (page.get("width") or float("inf")) <= 64:
            self.entries["ligand"] = list(self.polar.rank_ligand(sampler.weighted, ligand, self.roles, self.radius))
        batch = self._ordering_rows(sampler) if "polar_inventory" in self.context else None
        plans = []
        for kind in ("ligand", "protein", "cavity", "protein_ligand"):
            represented = set()
            for pos, aa, target, path in self.entries[kind]:
                row, needs, valid = batch[path] if batch is not None else sampler.candidate(path)
                if not valid or len(needs) > 1:
                    continue
                # Keep a separate direct witness for each required displacement.
                identity = (pos, aa, target, needs)
                if identity in represented:
                    continue
                ambiguous = False
                if kind in ("cavity", "protein_ligand"):
                    gain = self._packing_gain(row)
                    if kind == "cavity" and gain <= 0:
                        continue
                    error = -gain
                    direct = {"evidence": "net_voxel_gain" if kind == "cavity" else "observed_pl_contact",
                              "gain_voxels": gain}
                else:
                    match = self._direct(row, target, needs)
                    if match is None:
                        continue
                    error, direct = match
                    ambiguous = self.targets[target]["role_status"] == "ambiguous"
                    direct.update(target_id=target, role_status=self.targets[target]["role_status"])
                    if "polar_inventory" in self.context:
                        direct.update(priority=self.targets[target]["priority"], geometry_proxy=True)
                if batch is not None:
                    margin, debt = getattr(self, "_risks", {}).get(path, (0., 0))
                    direct.update(estimated_overlap_A=margin, unmatched_polar_centers=debt)
                represented.add(identity)
                plans.append((kind, pos, aa, path, needs, float(error), direct, ambiguous))
        # Keep only the compact representatives, never the complete page.
        # Partners need coordinates and conditional blockers for ranking.
        # The selected pair still goes through both native collision checks.
        reps = {}
        if batch is not None:
            risks = getattr(self, "_risks", {})
            for _, _, path in self.reps:
                if path in batch:
                    reps[path] = batch[path], risks.get(path, (0., 0))
        self.pool.goal_cache[key] = plans, reps
        return plans, reps

    def coordinated_pairs(self, sampler, plans, seen, *, anchor_limit=None):
        """Yield a direct ligand witness plus support for its other polar atom."""
        page = sampler.weighted.bank.metadata["goal_reference"].get("traversal", {})
        if not page.get("width") or page["width"] > 64:
            return
        anchors = sorted(((score, path, direct) for kind, _, _, path, _, score, direct, ambiguous in plans
                          if kind == "ligand" and not ambiguous),
                         key=lambda x: (x[2].get("estimated_overlap_A", 0.) > .35,
                                        x[2].get("priority", 0), x[0], x[1]))
        for _, path, direct in islice(anchors, anchor_limit):
            first, needs, valid = sampler.candidate(path)
            if not valid or first[0]["to"] not in {"N", "Q", "R", "H", "E", "D"}:
                continue
            pos = first[0]["position"]
            partners = self.polar.partners(sampler.weighted, self.roles, first, direct["atom"], self.radius, needs)
            ranked = sorted(partners) if anchor_limit is None else nsmallest(anchor_limit, partners)
            for error, site, aa, second in ranked:
                edits = list(sampler.sequence)
                edits[pos], edits[site] = first[0]["to"], aa
                if "".join(edits) in seen:
                    continue
                other, more, valid = sampler.candidate(second)
                if not valid or not more <= {pos} or not sampler.compatible(*sorted((path, second))):
                    continue
                contact = self._pair(first, other, direct, unused_only=True)
                if contact is None:
                    continue
                _, evidence = contact
                evidence["ordering_error"] = error
                yield sorted([first, other], key=lambda x: x[0]["position"]), {
                    "kind": "pair", "anchor_kind": "ligand", "anchor_position": pos,
                    "anchor": direct, "complementary_proximity": evidence,
                    "requires_displacement": bool(needs or more),
                }


    def _modules(self, sampler, rng, size, seen, dispatched, anchor_limit):
        """Yield local witnesses in repair order. Only final sequences are reserved."""
        phases = ["ligand", "protein", "cavity", "pair"]
        if self.entries.get("protein_ligand"):
            phases.append("protein_ligand")
        start = dispatched % len(phases)
        alternate = (dispatched // len(phases)) % 2
        priority = {phase: index for index, phase in enumerate(phases[start:] + phases[:start])}
        order = []
        plans, reps = self._plans(sampler)
        if size == 2 and priority["pair"] == 0 and not alternate:
            yield from self.coordinated_pairs(sampler, plans, seen, anchor_limit=anchor_limit)
        for kind, pos, aa, path, needs, error, direct, ambiguous in plans:
            if aa == sampler.sequence[pos]:
                continue
            seq = sampler.sequence[:pos] + aa + sampler.sequence[pos + 1:]
            polar_replacement = direct["evidence"] == "polar_replacement_proximity"
            prefer = kind == "protein" and polar_replacement != bool(alternate)
            risk = (direct.get("estimated_overlap_A", 0.) > .35,
                    direct.get("unmatched_polar_centers", 0), (pos, aa) in self.pool.past_edits)
            # A packing witness alone gives no evidence for a new polar atom.
            # Give apolar substitutions priority in this channel only.
            packing_polar = ("polar_inventory" in self.context and kind in ("cavity", "protein_ligand")
                             and any(self.roles.get((aa, n)) for n in sampler.weighted.bank.atom_types[aa][0]))
            key = (ambiguous, *risk, packing_polar, direct.get("priority", 0), prefer,
                   sampler.usage[pos], error, rng.random())
            if size == 1 and not needs and seq not in seen and direct["evidence"] != "requires_new_partner":
                order.append(((priority[kind], *key), path, kind, direct, False))
            if size == 2:
                pair_key = (ambiguous, kind in ("cavity", "protein_ligand"), risk[0], risk[2], direct.get("priority", 0),
                            direct["evidence"] == "sidechain_polar_removal",
                            sampler.usage[pos], error, rng.random())
                order.append(((priority["pair"], *pair_key), path, kind, direct, True))
        ordered = sorted(order, key=lambda entry: entry[0])
        if size == 2:
            ordered = islice(ordered, anchor_limit)
        for _, path, kind, direct, pair in ordered:
            row, needs, valid = sampler.candidate(path)
            if not valid:
                continue
            if not pair:
                if not needs:
                    yield [row], {"kind": kind, **direct}
                continue
            pos = row[0]["position"]
            options = []
            for site, aa, second in self.reps:
                if site == pos or aa == sampler.sequence[site] or (needs and site not in needs):
                    continue
                if "target_id" in direct and site == self.targets[direct["target_id"]]["position"]:
                    continue
                partner = direct.get("partner")
                if (partner and partner["chain"] == self.receptor and site == partner["position"] - 1
                        and partner["atom"] not in MAINCHAIN):
                    continue
                edits = list(sampler.sequence)
                edits[pos], edits[site] = row[0]["to"], aa
                if "".join(edits) in seen:
                    continue
                if second in reps:
                    (other, more, valid), (overlap, debt) = reps[second]
                else:
                    other, more, valid = sampler.candidate(second)
                    overlap, debt = 0., 0
                if not valid or not more <= {pos}:
                    continue
                contact = self._pair(row, other, direct)
                if not contact and direct["evidence"] == "requires_new_partner":
                    continue
                if not contact and not needs and not more:
                    continue
                error, evidence = contact if contact else (0., {})
                # Rank the partner too. Displacing the first residue does
                # not excuse compressing the ligand with the second one.
                key = (overlap > .35, max(0, debt - int(bool(contact))), sampler.usage[site],
                       bool(contact) == bool(alternate), not bool(contact), error, rng.random())
                options.append((key, second, evidence, bool(needs or more)))
            for _, second, evidence, displaced in sorted(options, key=lambda entry: entry[0]):
                if sampler.compatible(*sorted((path, second))):
                    other = sampler.candidate(second)[0]
                    yield sorted([row, other], key=lambda item: item[0]["position"]), {
                        "kind": "pair", "anchor_kind": kind, "anchor_position": pos,
                        "anchor": direct, "complementary_proximity": evidence,
                        "requires_displacement": displaced,
                    }

    def _protected_sites(self, evidence):
        """Parent sidechains whose coordinates support this particular witness."""
        direct = evidence.get("anchor", evidence)
        sites = set()
        if "target_id" in direct:
            target = self.targets[direct["target_id"]]
            if target["kind"] == "protein_sidechain":
                sites.add(target["position"])
        partner = direct.get("partner")
        if partner and partner["chain"] == self.receptor and partner["atom"] not in MAINCHAIN:
            sites.add(partner["position"] - 1)
        return sites

    def draw(self, sampler, rng, edit_count, seen):
        """Compose local witnesses lazily, preserving each witness on the joint pose."""
        # Bound speculative joins on a page. A miss goes back to the existing
        # expansion/complete-domain owner and cannot certify exhaustion.
        streams = {}
        lookahead = max(256, 8 * edit_count)

        def choices(size):
            if size not in streams:
                final_seen = seen if size == edit_count else ()
                streams[size] = self._modules(sampler, rng, size, final_seen, len(seen), anchor_limit=32)
            streams[size], cursor = tee(streams[size])
            return cursor

        def extend(layout, rows, sites, protected, modules):
            nonlocal checks_left
            size = layout[0]
            cursor = islice(choices(size), lookahead)
            while checks_left:
                module = next(cursor, None)
                if module is None:
                    break
                group, evidence = module
                group_sites = {row[0]["position"] for row in group}
                if len(group_sites) != size or group_sites & sites:
                    sampler.stats["composition_repeated_site"] += 1
                    continue
                if any(row[0]["to"] == sampler.sequence[row[0]["position"]] for row in group):
                    continue
                retained = self._protected_sites(evidence) - group_sites
                if retained & sites or group_sites & protected:
                    sampler.stats["composition_polar_partner_conflict"] += 1
                    continue
                checks_left -= 1
                combined = rows + group
                reason, _ = self.pool.clash(combined, sampler.ligand_chain)
                if reason:
                    sampler.stats[reason] += 1
                    continue
                used = sites | group_sites
                parts = modules + [{"positions": sorted(group_sites), "witness": evidence}]
                if len(used) == edit_count:
                    sequence = list(sampler.sequence)
                    for placement, *_ in combined:
                        sequence[placement["position"]] = placement["to"]
                    if "".join(sequence) in seen:
                        sampler.stats["duplicate_sequence"] += 1
                        continue
                    witness = evidence if not modules else {"kind": "composition", "modules": parts}
                    return sorted(combined, key=lambda row: row[0]["position"]), witness
                if not checks_left:
                    break
                result = extend(layout[1:], combined, used, protected | retained, parts)
                if result is not None:
                    return result
            return None

        # Give each partition a separate lookahead. A stream of overlapping
        # pairs must not consume all the work before e.g. three singles run.
        for pairs in range(edit_count // 2, -1, -1):
            singles = edit_count - 2 * pairs
            layout = (2,) * pairs + (1,) * singles
            if len(seen) % 2 == 0:
                layout = layout[::-1]
            checks_left = lookahead
            result = extend(layout, [], set(), set(), [])
            if not checks_left:
                sampler.stats["composition_page_limit"] += 1
            if result is not None:
                return result
        return None
