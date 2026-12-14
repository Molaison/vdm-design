"""Order fixed-pose repair witnesses before the full sequence/conformer search.

The compact table is an ordering hint. Missing or incompatible witnesses never
eliminate an amino acid or imply that the complete domain is exhausted.
"""
from collections import defaultdict
from functools import lru_cache
from heapq import heappop, heappush, nsmallest
from itertools import count, islice, zip_longest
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
                owner = pos if chain == self.receptor and name not in MAINCHAIN else None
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

    def joint_packing(self, rows):
        """Recompute the complete replacement on one frozen parent grid.

        Shared old coverage is lost only when every owner is replaced. Shared
        new coverage is counted once, rather than summing per-edit gains.
        """
        if not rows:
            return {"net_voxel_gain": 0, "added_voxels": 0, "lost_voxels": 0}
        self._packing_gain(rows[0])  # Initialize the existing parent occupancy.
        changed = {row[0]["position"] for row in rows}
        filled = set()
        for _, _, coords, radii in rows:
            for center, radius in zip(coords, radii):
                filled.update(self._coverage(tuple(center), radius))
        added = len(filled & self.free)
        lost = sum(owners <= changed and index not in filled for index, owners in self.owners.items())
        return {"net_voxel_gain": added - lost, "added_voxels": added, "lost_voxels": lost}

    def same_goal_intent(self, original, alternative, *, rows):
        from .interaction_contract import same_goal_intent
        return same_goal_intent(original, alternative, rows=rows, context=self.context)

    def witnesses_for(self, rows):
        """Reconstruct explicit goals for a complete-search geometry.

        A fallback hit is a geometry, not a goal certificate. Enumerate valid
        single/pair goal descriptions covering every edit, then let the same
        native admission used by prioritized search verify them. Alternate
        descriptions reuse one joint-pose observation in the admission cache.
        """
        by_pos = {row[0]["position"]: row for row in rows}
        sites = frozenset(by_pos)
        modules, known = [], set()

        def add(group, evidence):
            key = (tuple(sorted(group)), json.dumps(evidence, sort_keys=True))
            if key not in known:
                known.add(key)
                modules.append((frozenset(group), evidence))

        for pos, row in sorted(by_pos.items()):
            _, displaced = self.pool.clash([row], self.context["ligand_chain"], vacated_positions=sites)
            needs = {other for _, other in displaced}
            direct_options = []
            for index, target in enumerate(self.targets):
                if (target["kind"] == "protein_sidechain" and target["chain"] == self.receptor
                        and target["position"] in sites - {pos}):
                    continue  # A removed parent sidechain cannot support a goal.
                for error, direct in self._direct_options(row, index, sites - {pos}):
                    direct = {**direct, "target_id": index, "role_status": target["role_status"]}
                    kind = "ligand" if target["kind"] == "ligand" else "protein"
                    direct_options.append((error, kind, direct))
            gain = self._packing_gain(row)
            if gain > 0:
                direct_options.append((-gain, "cavity", {"evidence": "net_voxel_gain", "gain_voxels": gain}))
            for _, kind, direct in sorted(direct_options, key=lambda value: value[0]):
                if direct["evidence"] != "requires_new_partner":
                    add({pos}, {"kind": kind, **direct})
                for other_pos, other in sorted(by_pos.items()):
                    if other_pos == pos:
                        continue
                    contacts = self._pair_options(row, other, direct)
                    _, more = self.pool.clash([other], self.context["ligand_chain"], vacated_positions=sites)
                    displaced_pair = other_pos in needs or pos in {p for _, p in more}
                    if not contacts and displaced_pair and direct["evidence"] != "requires_new_partner":
                        contacts = [(0., {})]
                    for _, contact in contacts:
                        add({pos, other_pos}, {
                            "kind": "pair", "anchor_kind": kind, "anchor_position": pos,
                            "anchor": direct, "complementary_proximity": contact,
                            "requires_displacement": displaced_pair,
                        })

        def cover(remaining, parts):
            if not remaining:
                if len(parts) == 1:
                    yield parts[0]["witness"]
                else:
                    yield {"kind": "composition", "modules": parts}
                return
            first = min(remaining)
            for group, evidence in modules:
                if first in group and group <= remaining:
                    yield from cover(remaining - group, parts + [
                        {"positions": sorted(group), "witness": evidence}])

        yield from cover(sites, [])
        # Two replacements can refill each other's vacated volume. Neither
        # individual gain need be positive even when the actual joint gain is.
        # This is one whole-proposal objective, never invented per-edit gains.
        if len(sites) > 1:
            gain = self.joint_packing(rows)["net_voxel_gain"]
            if gain > 0:
                yield {"kind": "joint_packing", "evidence": "net_voxel_gain",
                       "positions": sorted(sites), "gain_voxels": gain}

    def _centers(self, row):
        placement, names, coords, _ = row
        for name, xyz in zip(names, coords):
            for donor, acceptor, state in self.roles.get((placement["to"], name), ()):
                yield name, xyz, donor, acceptor, state

    def _replacement_options(self, row, needs):
        """All chemically typed replacement descriptions, ordered by proxy."""
        centers = list(self._centers(row))
        if not centers:
            return [(0., {"evidence": "sidechain_polar_removal"})]
        matches = []
        pos = row[0]["position"]
        coords = dict(zip(row[1], row[2]))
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
                ligand = ref["chain"] == self.context["ligand_chain"]
                target = {"kind": "ligand" if ligand else "protein_backbone" if ref["atom"] in MAINCHAIN
                          else "protein_sidechain", "chain": ref["chain"],
                          "position": None if ligand else ref["position"] - 1, "atom": ref["atom"],
                          "xyz": atom["xyz"], "residue_name": atom.get("residue_name", "")}
                error = float(self.polar.errors(target, row[0]["to"], name, coords))
                matches.append((error, name, state, idx, d))
        if not matches:
            return [(1., {"evidence": "requires_new_partner"})]
        return [(error, {"evidence": "polar_replacement_proximity", "atom": name, "state": state,
                         "partner": self.neighbors[idx]["atom"], "distance_A": distance, "ordering_error": error})
                for error, name, state, idx, distance in sorted(set(matches))]

    def _replacement(self, row, needs):
        return self._replacement_options(row, needs)[0]

    def _direct_options(self, row, target_id, needs):
        """Enumerate atom/state alternatives; distance ranks, not certifies."""
        target = self.targets[target_id]
        if target["chain"] == self.receptor and row[0]["position"] == target["position"]:
            if target["kind"] == "protein_sidechain":
                return self._replacement_options(row, needs)
            return []
        matches = []
        for name, xyz, donor, acceptor, state in self._centers(row):
            role = target["role"]
            if (donor and role in {"ACCEPTOR", "BOTH"}) or (acceptor and role in {"DONOR", "BOTH"}):
                d = float(np.linalg.norm(xyz - target["xyz"]))
                if d <= self.radius:
                    error = self.polar.errors(target, row[0]["to"], name, dict(zip(row[1], row[2])))
                    matches.append((float(error), name, state, d))
        return [(error, {"evidence": "polar_proximity", "atom": name, "state": state,
                         "distance_A": distance, "ordering_error": error})
                for error, name, state, distance in sorted(set(matches))]

    def _direct(self, row, target_id, needs):
        return next(iter(self._direct_options(row, target_id, needs)), None)

    def _pair_options(self, first, second, direct, *, unused_only=False):
        """Keep every complementary pair consistent with the anchor state."""
        matches = []
        first_coords, second_coords = dict(zip(first[1], first[2])), dict(zip(second[1], second[2]))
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
                    target = {"kind": "partner", "xyz": y, "atom": b,
                              "aa": second[0]["to"], "coords": second_coords}
                    error = float(self.polar.errors(target, first[0]["to"], a, first_coords))
                    matches.append((error, a, b, s1, s2, distance))
        return [(error, {"atoms": [a, b], "states": [s1, s2], "distance_A": distance, "ordering_error": error})
                for error, a, b, s1, s2, distance in sorted(set(matches))]

    def _pair(self, first, second, direct, *, unused_only=False):
        return next(iter(self._pair_options(first, second, direct, unused_only=unused_only)), None)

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
                if hasattr(self.pool, "compression_risk"):
                    # Include retained protein atoms; required cooperative
                    # replacements are provisionally vacated for this ranking.
                    overlap = self.pool.compression_risk([row], vacated_positions=required)
                    margin, debt = getattr(self, "_risks", {}).get(path, (0., 0))
                    if not hasattr(self, "_risks"):
                        self._risks = {}
                    self._risks[path] = (max(margin, overlap), debt)
        sampler.stats["batched_goal_geometries"] = len(result)
        return result

    def _plans(self, sampler):
        # The cache contains only immutable geometric facts. It holds no
        # proposals, random decisions, checkpoint state or database handles.
        weighted = sampler.weighted
        bank = weighted.bank
        # Eligibility may remove individual paths when the edit budget changes
        # while retaining the same position/AA keys. Such views cannot share a
        # representative plan merely because those keys still exist.
        key = (bank.path, getattr(weighted, "edit_budget", None),
               tuple(sorted(sampler.sites)), tuple(sorted(sampler.counts.items())))
        if key in self.pool.goal_cache:
            return self.pool.goal_cache[key]
        page = bank.metadata["goal_reference"].get("traversal", {})
        if (page.get("width") or float("inf")) <= 64:
            for kind in ("ligand", "protein"):
                targets = {i: t for i, t in enumerate(self.targets)
                           if (t["kind"] == "ligand") == (kind == "ligand")}
                if not targets:
                    continue
                ranked = list(self.polar.rank_targets(
                    weighted, targets, self.roles, self.radius,
                    replacement_error=lambda row: self._replacement(row, ())[0]))
                # Some producers retain a representative without a goal_matches
                # row (notably removal). Ranking must not remove that witness.
                present = set(ranked)
                self.entries[kind] = ranked + [entry for entry in self.entries[kind] if entry not in present]
        batch = self._ordering_rows(sampler) if "polar_inventory" in self.context else None
        plans = []
        for kind in ("ligand", "protein", "cavity", "protein_ligand"):
            represented = set()
            entries = self.entries[kind]
            if batch is not None:
                # Consider compression before selecting the preferred conformer
                # for this compact table. Stable sorting retains directional
                # order within risk groups; the full bank/fallback is unchanged.
                risks = getattr(self, "_risks", {})
                entries = sorted(entries, key=lambda entry: (
                    risks.get(entry[3], (0., 0))[0] > .35,
                    max(0., risks.get(entry[3], (0., 0))[0] - .35)))
            for pos, aa, target, path in entries:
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
                evidence["search_ordering_error"] = error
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
        if size == 1:
            # Keep each phase's existing ranking, but let every available phase
            # enter the finite lookahead even before the first accepted draw.
            # Accepted-count rotation chooses who starts, not who gets access.
            by_phase = defaultdict(list)
            for entry in ordered:
                by_phase[entry[2]].append(entry)
            ordered = (entry for turn in zip_longest(*(by_phase[phase] for phase in priority))
                       for entry in turn if entry is not None)
        elif size == 2:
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
                if "target_id" in direct:
                    target = self.targets[direct["target_id"]]
                    if (target["chain"] == self.receptor and target["kind"] == "protein_sidechain"
                            and site == target["position"]):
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
            if target["kind"] == "protein_sidechain" and target["chain"] == self.receptor:
                sites.add(target["position"])
        partner = direct.get("partner")
        if partner and partner["chain"] == self.receptor and partner["atom"] not in MAINCHAIN:
            sites.add(partner["position"] - 1)
        return sites

    def draw(self, sampler, rng, edit_count, seen):
        """Fairly compose a finite module page, preserving its joint-pose claims."""
        # Bound speculative joins on a page. A miss goes back to the existing
        # expansion/complete-domain owner and cannot certify exhaustion.
        streams, pages, exhausted = {}, defaultdict(list), set()
        lookahead = max(256, 8 * edit_count)

        def choice(size, index):
            if size not in streams:
                final_seen = seen if size == edit_count else ()
                streams[size] = iter(self._modules(sampler, rng, size, final_seen, len(seen), anchor_limit=32))
            while len(pages[size]) <= index and size not in exhausted:
                module = next(streams[size], None)
                if module is None:
                    exhausted.add(size)
                else:
                    pages[size].append(module)
            return pages[size][index] if index < len(pages[size]) else None

        def combinations(layout):
            # Equal-size modules come from the same stream. Their permutation
            # does not change the joint pose or its set of claims, so visit each
            # combination once, with strictly increasing ranks for that size.
            frontier, serial = [], count()

            def push(ranks, sites, protected):
                if ranks[-1] >= lookahead:
                    return
                # Rank unfinished choices by their cheapest possible complete
                # tuple. This gives the same diagonals without constructing
                # every full tuple under a structurally conflicting prefix.
                lower = list(ranks)
                latest = dict(zip(layout, ranks))
                for size in layout[len(ranks):]:
                    latest[size] = latest.get(size, -1) + 1
                    lower.append(latest[size])
                if max(lower) >= lookahead:
                    return
                heappush(frontier, (sum(lower), max(lower), tuple(lower), next(serial),
                                    ranks, sites, protected))

            push((0,), set(), set())
            while frontier:
                _, _, _, _, ranks, sites, protected = heappop(frontier)
                size = layout[len(ranks) - 1]
                module = choice(size, ranks[-1])
                if module is None:
                    continue
                push(ranks[:-1] + (ranks[-1] + 1,), sites, protected)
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
                if len(ranks) == len(layout):
                    yield [choice(size, rank) for size, rank in zip(layout, ranks)]
                else:
                    # Same-size groups are contiguous in each partition.
                    start = ranks[-1] + 1 if layout[len(ranks)] == size else 0
                    push(ranks + (start,), sites | group_sites, protected | retained)

        def compose(layout, modules, checks_left):
            rows, sites, protected, parts = [], set(), set(), []
            for size, (group, evidence) in zip(layout, modules):
                if not checks_left:
                    return None, checks_left
                group_sites = {row[0]["position"] for row in group}
                if len(group_sites) != size or group_sites & sites:
                    sampler.stats["composition_repeated_site"] += 1
                    return None, checks_left
                if any(row[0]["to"] == sampler.sequence[row[0]["position"]] for row in group):
                    return None, checks_left
                retained = self._protected_sites(evidence) - group_sites
                if retained & sites or group_sites & protected:
                    sampler.stats["composition_polar_partner_conflict"] += 1
                    return None, checks_left
                checks_left -= 1
                combined = rows + group
                reason, _ = self.pool.clash(combined, sampler.ligand_chain)
                if reason:
                    sampler.stats[reason] += 1
                    return None, checks_left
                rows, sites, protected = combined, sites | group_sites, protected | retained
                parts.append({"positions": sorted(group_sites), "witness": evidence})
            sequence = list(sampler.sequence)
            for placement, *_ in rows:
                sequence[placement["position"]] = placement["to"]
            if "".join(sequence) in seen:
                sampler.stats["duplicate_sequence"] += 1
                return None, checks_left
            witness = parts[0]["witness"] if len(parts) == 1 else {"kind": "composition", "modules": parts}
            rows = sorted(rows, key=lambda row: row[0]["position"])
            if not sampler.accept(rows, witness):
                return None, checks_left
            # Admission may have rescued this pose with another exact atom or
            # state claim. A failed joint pose never deletes a reusable module.
            evidence = sampler.goal_evidence if sampler.admission is not None else witness
            return (rows, evidence), checks_left

        # Keep each partition's existing check budget, and rotate after each
        # tuple rather than exhausting an entire pair partition first.
        cursors = []
        for pairs in range(edit_count // 2, -1, -1):
            singles = edit_count - 2 * pairs
            layout = (2,) * pairs + (1,) * singles
            if len(seen) % 2 == 0:
                layout = layout[::-1]
            cursors.append((layout, combinations(layout), lookahead))
        for _ in range(lookahead):
            active = []
            for layout, cursor, checks_left in cursors:
                modules = next(cursor, None)
                if modules is None:
                    continue
                result, checks_left = compose(layout, modules, checks_left)
                if not checks_left:
                    sampler.stats["composition_page_limit"] += 1
                if result is not None:
                    return result
                if checks_left:
                    active.append((layout, cursor, checks_left))
            cursors = active
            if not cursors:
                break
        else:
            sampler.stats["composition_page_limit"] += len(cursors)
        return None
