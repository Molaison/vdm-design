"""Goal-conditioned complete conformer queries and one-step support expansion."""
from collections import defaultdict
from functools import lru_cache
from itertools import chain
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from Bio.SeqUtils import seq1

from . import file_sha256 as sha256
from scipy.spatial import cKDTree
from tempfile import TemporaryDirectory
from ctypes import byref
from .goal_geometry import ImmutableClashes, Grid, Job, Support, kernels, cavity_hits


def load_goal_context(path, structure_path, *, direct_only=False):
    raw = Path(path).read_bytes()
    context = json.loads(raw)
    if context["schema"] != "astrolabe.vdm_goal_context.v1":
        raise ValueError("unsupported vdM goal context")
    if sha256(structure_path) != context["source"]["sha256"]:
        raise ValueError("goal context belongs to a different parent structure")
    if not direct_only:
        reference = context["conformer_catalog"]
        if sha256(Path(reference["path"]) / "conformers.json") != reference["sha256"]:
            raise ValueError("goal conformer catalog identity changed")
    reference = context["amino_acid_roles"]
    if sha256(reference["path"]) != reference["sha256"]:
        raise ValueError("goal native amino-acid role definition changed")
    inventory = context["native_audit"] if "native_audit" in context else context["polar_inventory"]
    for reference in (inventory, context["ligand_query_groups"], context["cavity_grid"]["points"]):
        if sha256(reference["path"]) != reference["sha256"]:
            raise ValueError("goal audit, ligand query groups, or cavity points changed")
    context["context_sha256"] = hashlib.sha256(raw).hexdigest()
    return context


def native_sidechain_roles(path):
    document = json.loads(Path(path).read_text())
    if document["schema"] != "astrolabe.native_protein_roles.v1":
        raise ValueError("unsupported native protein role inventory")
    roles = defaultdict(dict)
    for state in document["states"]:
        for atom in state["atoms"]:
            if atom["backbone"]:
                continue
            record = roles[state["aa"]].setdefault(atom["name"], dict(donor=False, acceptor=False, states=[]))
            donor = bool(atom["donor"])
            acceptor = bool(atom["acceptor"])
            if state["aa"] == "C" and atom["name"] == "SG":
                # Free thiol CYS:SG (SH1) is not a standard N/O polar H-bond donor in ref2015.
                donor, acceptor = False, False
            record["donor"] |= donor
            record["acceptor"] |= acceptor
            record["states"].append(dict(residue_type=state["residue_type"],
                                         donor=donor, acceptor=acceptor))
        # Gly has no sidechain atoms but still has a complete identity domain.
        roles.setdefault(state["aa"], {})
    return dict(roles)


class BackboneRanges:
    """One AA in source order, partitioned by DSSP before per-site range tests."""

    def __init__(self, groups, catalog, offsets, config):
        self.names = groups[0]["sidechain_names"]
        self.elements = groups[0]["elements"]
        if self.names != sorted(self.names) or any(
                (g["sidechain_names"], g["elements"]) != (self.names, self.elements) for g in groups):
            raise ValueError("inconsistent conformer atom order within an amino acid")
        arrays = [catalog.arrays(group) for group in groups]
        self.ids = np.concatenate([a["motif_ids"].astype(np.int64) + 1 + offsets[g["cg"]]
                                   for g, a in zip(groups, arrays)])
        self.ends = np.cumsum([len(a["motif_ids"]) for a in arrays])
        self.gate = getattr(config, "backbone_gating", False)
        self.dssp = self.gate and getattr(config, "backbone_use_dssp", True)
        self.tolerance = float(getattr(config, "backbone_phi_psi_tol_deg", 35.))
        self.workers = int(getattr(config, "indexed_workers", 1))
        # Partition once. Gather just selected coordinates from the immutable mmap.
        self._coords = [a["coords"] for a in arrays]
        for a in arrays:
            if a["dssp"].dtype.kind != "U" or any(
                    a[k].dtype != np.float32 or not a[k].flags.c_contiguous for k in ("coords", "phi", "psi")):
                raise ValueError("unexpected compiled conformer layout")
        self.columns = np.asarray([(a["phi"].ctypes.data, a["psi"].ctypes.data, a["dssp"].ctypes.data,
                                    a["coords"].ctypes.data, a["dssp"].itemsize//4 if self.dssp else 0)
                                   for a in arrays], dtype=np.uintp)
        self.buckets = np.empty((len(self.ids), 12), dtype=np.uint8)
        self.offsets = np.zeros(4, dtype=np.int32)
        kernels().partition(len(groups), self.columns.ctypes.data, self.ends.ctypes.data,
                            self.buckets.ctypes.data, self.offsets.ctypes.data)

    @property
    def coords(self):
        return np.concatenate(self._coords)

    def gather(self, selected):
        local = np.empty((len(selected), len(self.names), 3), dtype=np.float32)
        kernels().gather(self.columns.ctypes.data, self.ends.ctypes.data, 3*len(self.names), len(selected),
                         selected.ctypes.data, local.ctypes.data)
        return local

    def pages(self, residues, width):
        """One pass over DSSP, with disjoint source-ordered page outputs per residue."""
        kinds = {"L": 0, "H": 1, "E": 2}
        queries = np.array([(r.get("phi"), r.get("psi"), kinds[r["sse"]] if self.dssp else 0,
                             self.gate and r.get("phi") is not None, self.gate and r.get("psi") is not None)
                            for r in residues], dtype=np.float64)
        capacity = min(len(self.ids), width*len(self.ends)) if width else len(self.ids)
        counts = np.empty((len(residues), 2), dtype=np.int64)
        output = np.empty((len(residues), capacity), dtype=np.int64)
        kernels().backbone(self.buckets.ctypes.data, self.offsets.ctypes.data, len(self.ends),
                           self.ends.ctypes.data, len(queries), queries.ctypes.data, self.tolerance,
                           width or 0, capacity, self.workers, output.ctypes.data, counts.ctypes.data)
        return {r["resnum"]: (row[:used], int(total)) for r, row, (used, total) in zip(residues, output, counts)}

    def matching(self, residue):
        return self.pages([residue], None)[residue["resnum"]][0]


def complementary_role(target):
    role = target["role"].lower()
    if role == "acceptor":
        return "donor"
    if role == "donor":
        return "acceptor"
    if role in ("both", "donor_acceptor"):
        return "either"
    raise ValueError("unknown target polar role: " + role)


def _insert(db, sql, rows):
    """Reuse a fixed multi-value statement instead of one VM invocation per row."""
    if not rows:
        return
    term = "(" + ",".join(["?"] * len(rows[0])) + ")"
    batch = 64
    aligned = len(rows) // batch * batch
    if aligned:
        statement = sql + " VALUES" + ",".join([term] * batch)
        db.executemany(statement, (tuple(chain.from_iterable(rows[i:i+batch])) for i in range(0, aligned, batch)))
    if aligned < len(rows):
        db.executemany(sql + " VALUES" + term, rows[aligned:])


@lru_cache(1)
def _backbone_columns(manifest_sha, lookup_sha, offsets, gate, dssp, tol, workers):
    """One immutable source inventory per resident. No parent positions or angles."""
    return {}


class GoalDomainQuery:
    """Reuse compiled arrays, range indexes, and immutable masks across waves."""
    def __init__(self, goal_context, compiled, residues, sink, config):
        self.context, self.compiled, self.sink, self.config = goal_context, compiled, sink, config
        self.roles = native_sidechain_roles(goal_context["amino_acid_roles"]["path"])
        self.radius = float(goal_context.get("polar_center_radius_A", 4.))
        self.workers = int(config.indexed_workers)
        placement = sink.context
        self.allowed = set(placement["allowed_residue_numbers"])
        self.excluded = set(placement["excluded_aas"])
        self.residues = [row for row in residues if row["chain"] == sink.chain and row["resnum"] in self.allowed]
        if any(seq1(row["resname"]) != sink.sequence[sink.positions[row["resnum"]]] for row in self.residues):
            raise ValueError("goal domain receptor does not match parent sequence")
        self.clashes = ImmutableClashes(placement["clash_contract"], workers=self.workers)
        self.radii = placement["clash_contract"]["radii"]
        self.contract = placement["clash_contract"]
        self.targets = goal_context["polar_targets"]
        self.grid = goal_context["cavity_grid"]
        self.free = np.load(self.grid["points"]["path"], mmap_mode="r")
        self.free_tree = Grid.voxels(self.free, self.grid["spacing_A"])
        if len(self.targets) > 63:
            raise ValueError("goal placement target masks support at most 63 polar targets")
        self.target_table = np.array([
            (*t["xyz"], {"donor":1, "acceptor":2, "either":3}[complementary_role(t)],
             t["position"] if t["kind"] == "protein_sidechain" else -1, t["role_status"] == "confirmed")
            for t in self.targets], dtype=np.float64)
        self.polar_grid = None
        self.frontiers = defaultdict(list)
        self.displaced = set()
        old = self._old_sidechains()
        self.old_grid = Grid([(*point, radius, pos, 0) for pos, atoms in old.items()
                              for point, radius in atoms], 3.)
        self.old_positions = len(old)
        self.displaced_mask = np.zeros(len(sink.sequence), dtype=bool)
        self.timings = defaultdict(float)
        self.counts = defaultdict(int)
        self.reps = {}
        self.depth = int(goal_context.get("support_expansion_depth", 1))
        if self.depth not in (0, 1):
            raise ValueError("supported complete expansion depth is one pair")
        sink.db.execute("CREATE TABLE goal_representatives(pos INTEGER,aa TEXT,kind TEXT,target_id INTEGER,"
                        "path TEXT,count INTEGER,PRIMARY KEY(pos,aa,kind,target_id)) WITHOUT ROWID")

    def _prepare_expansion(self):
        """Only positive-source traversal needs backbone ranges and catalog offsets."""
        from .pack_conformers import query_catalog

        if self.residues and {row["resnum"] for row in self.residues} != self.allowed:
            raise ValueError("goal domain is missing an allowed residue backbone")
        self.page = self.sink.context.get("goal_page")
        if self.page is not None and (type(self.page) is not int or self.page < 1):
            raise ValueError("goal_page must be a positive traversal width")
        self.deferred = 0
        reference = self.context["conformer_catalog"]
        self.sink.register_goal_reference(self.context, self.compiled)
        self.groups = defaultdict(list)
        if not self.residues:
            # No backbone ranges to traverse. Reused observations still need scoring.
            return
        self.catalog = query_catalog(reference, self.compiled)
        lookup = getattr(self.catalog, "lookup", None)
        self.columns = None
        if lookup:
            self.sink.goal_reference["packed_conformers"] = lookup
            self.columns = _backbone_columns(reference["sha256"], lookup["sha256"],
                self.compiled.manifest["source_manifest_sha256"], getattr(self.config, "backbone_gating", False),
                getattr(self.config, "backbone_use_dssp", True), getattr(self.config, "backbone_phi_psi_tol_deg", 35.),
                self.workers)
        for group in self.catalog.manifest["groups"]:
            if group["aa"] not in self.excluded:
                self.groups[group["aa"]].append(group)

    def _compact_schema(self):
        """Keep one physical path per geometry; views retain the public bank relations."""
        db = self.sink.db
        self.external = dict.fromkeys(path for path, in db.execute("SELECT path FROM placements"))
        if getattr(self.sink, "reused_direct", False):
            # A new goal context owns its masks and positive source assignments.
            db.execute("DROP VIEW goal_flags")
            db.execute("DROP TABLE direct_goal_flags")
            deleted = db.execute("DELETE FROM placement_sources WHERE source_id > 0")
            self.sink.merged_geometry_matches -= deleted.rowcount
        db.execute("ALTER TABLE placements RENAME TO placement_data")
        for field in ("target_mask", "removal_mask", "cavity_hit", "secondary_polar",
                      "secondary_displacement", "goal_only", "is_direct"):
            db.execute(f"ALTER TABLE placement_data ADD COLUMN {field} INTEGER")
        # Conformers and their exact overlaps already passed the native clash gate.
        # Leave unary masks unset until measured, including for rejected observations.
        db.execute("ALTER TABLE placement_data ADD COLUMN goal_eligible INTEGER NOT NULL DEFAULT 1")
        db.execute("UPDATE placement_data SET is_direct=1, goal_only=0")
        db.execute("CREATE VIEW placements AS SELECT path,pos,residue,aa,score,coords,source_id FROM placement_data")
        db.execute("CREATE VIEW goal_flags AS SELECT path,target_mask,removal_mask,cavity_hit,secondary_polar,"
                   "secondary_displacement,goal_only,is_direct FROM placement_data WHERE target_mask IS NOT NULL")
        # Existing observations retain their original primary source. Only a newly
        # inserted conformer derives its first support from the placement itself.
        db.execute("ALTER TABLE placement_sources RENAME TO extra_sources")
        db.execute("CREATE VIEW placement_sources AS SELECT path,source_id FROM placement_data WHERE goal_only=1 "
                   "UNION ALL SELECT path,source_id FROM extra_sources ORDER BY path,source_id")

    def _index_targets(self):
        # Many placements share a polar mask. Expand the few distinct masks
        # once and drive the join from the requested target IDs.
        db = self.sink.db
        db.execute("CREATE INDEX packed_matches ON placement_data(target_mask) WHERE goal_eligible=1 AND target_mask>0")
        db.execute("CREATE TABLE mask_targets(target_mask INTEGER,target_id INTEGER,"
                   "PRIMARY KEY(target_id,target_mask)) WITHOUT ROWID")
        masks = db.execute("SELECT DISTINCT target_mask FROM placement_data WHERE goal_eligible=1 AND target_mask>0")
        db.executemany("INSERT INTO mask_targets VALUES(?,?)",
                       ((mask, j) for mask, in masks for j in range(mask.bit_length()) if mask & (1 << j)))
        db.execute("CREATE VIEW goal_matches AS SELECT p.path,t.target_id FROM mask_targets t "
                   "CROSS JOIN placement_data p WHERE p.target_mask=t.target_mask AND p.goal_eligible=1 AND p.target_mask>0 "
                   "ORDER BY p.path,t.target_id")

    def _old_sidechains(self):
        from Bio.PDB.MMCIF2Dict import MMCIF2Dict

        path = Path(self.context["source"]["path"])
        if path.suffix.lower() in {".cif", ".mmcif"}:
            data = MMCIF2Dict(str(path))
            rows = zip(*(data["_atom_site." + label] for label in (
                "label_asym_id", "auth_seq_id", "label_atom_id", "type_symbol", "Cartn_x", "Cartn_y", "Cartn_z")))
        else:
            rows = [(line[21], line[22:26], line[12:16].strip(), line[76:78].strip(),
                     line[30:38], line[38:46], line[46:54]) for line in path.read_text().splitlines()
                    if line.startswith(("ATOM  ", "HETATM"))]
        sidechains = defaultdict(list)
        for chain, num, atom, element, x, y, z in rows:
            if chain == self.sink.chain and int(num) in self.allowed and element not in ("H", "D") and atom not in self.contract["mainchain"]:
                pos = self.sink.positions[int(num)]
                sidechains[pos].append((np.array([x, y, z], dtype=np.float32).astype(float), self.radii[element]))
        return sidechains

    def _states(self, residues, aa, batch):
        """Batch each AA by position. Keep ProDy's exact transform before PDB rounding."""
        names = batch.names
        radii = np.asarray([self.radii[e] for e in batch.elements], dtype="<f8")
        sidechain = self.roles[aa]
        roles = np.array([sidechain[a]["donor"] + 2*sidechain[a]["acceptor"] for a in names], dtype=np.int32)
        start = perf_counter()
        pages = batch.pages(residues, self.page)
        self.timings["backbone_lookup"] += perf_counter() - start
        start = perf_counter()
        buffers = []
        jobs = (Job * len(residues))()
        for residue in residues:
            pos = self.sink.positions[residue["resnum"]]
            selected, total = pages[residue["resnum"]]
            n = len(selected)
            self.deferred += total - n
            self.counts["backbone_tests"] += len(batch.ids)
            self.counts["backbone_hits"] += n
            if not n:
                continue
            if names:
                local = batch.gather(selected)
                transformed = residue["tf"].apply(local.reshape(-1, 3)).reshape(local.shape)
                xyz = np.ascontiguousarray(transformed, dtype=np.float64)
            else:
                xyz = np.empty((n, 0, 3))
            sources = batch.ids[selected]
            inverse = np.empty(n, dtype=np.int64)
            polar = np.zeros(n, dtype=np.int64)
            removal = np.zeros(n, dtype=np.int64)
            cavity = np.zeros(n, dtype=bool)
            displaced = np.zeros(len(self.sink.sequence), dtype=bool)
            exempt = self.clashes.own_exemptions(pos, aa, names)
            jobs[len(buffers)] = Job(n, pos, xyz.ctypes.data, exempt.ctypes.data, sources.ctypes.data,
                                     inverse.ctypes.data, polar.ctypes.data, removal.ctypes.data,
                                     cavity.ctypes.data, displaced.ctypes.data)
            buffers.append((residue, xyz, sources, inverse, polar, removal, cavity, displaced, exempt))
        kernels().states(self.workers, len(buffers), jobs, len(names), roles.ctypes.data, radii.ctypes.data,
                         byref(self.clashes.grid), self.clashes.scale, byref(self.free_tree), self.grid["spacing_A"]*.5,
                         len(self.targets), self.target_table.ctypes.data, self.radius,
                         byref(self.old_grid) if self.depth else None)
        self.timings["transform_clash_dedup_direct"] += perf_counter() - start
        for job, (residue, xyz, sources, inverse, polar, removal, cavity, displaced, _) in zip(jobs, buffers):
            n, k = job.accepted, job.unique_count
            if not k:
                continue
            xyz, polar, removal, cavity = xyz[:k], polar[:k], removal[:k], cavity[:k]
            self.counts["immutable_hits"] += n
            self.counts["distinct_legal_geometry"] += k
            self.counts["polar_geometry"] += int(np.count_nonzero(polar))
            self.counts["removal_geometry"] += int(np.count_nonzero(removal))
            self.counts["cavity_geometry"] += int(np.count_nonzero(cavity))
            self.displaced.update(np.flatnonzero(displaced).tolist())
            self._register(job.pos, aa, names, radii, xyz[(polar != 0) | (removal != 0) | cavity], register_old=False)
            yield residue, names, radii, xyz, sources[:n], inverse[:n], polar, removal, cavity

    def _direct(self, pos, aa, names, radii, world):
        start = perf_counter()
        polar = np.zeros(len(world), dtype=np.int64)
        removal = np.zeros(len(world), dtype=np.int64)
        world = np.ascontiguousarray(world, dtype=np.float64)
        sidechain = self.roles[aa]
        roles = np.array([sidechain[a]["donor"] + 2*sidechain[a]["acceptor"] for a in names], dtype=np.int32)
        kernels().direct(len(self.targets), self.target_table.ctypes.data, len(world), len(names),
                         world.ctypes.data, pos, roles.ctypes.data, self.radius,
                         polar.ctypes.data, removal.ctypes.data)
        cavity = cavity_hits(world, radii, self.free, self.free_tree, self.grid["spacing_A"], self.workers)
        self.timings["direct_predicates"] += perf_counter() - start
        self.counts["polar_geometry"] += int(np.count_nonzero(polar))
        self.counts["removal_geometry"] += int(np.count_nonzero(removal))
        self.counts["cavity_geometry"] += int(np.count_nonzero(cavity))
        return polar, removal, cavity

    def _register(self, pos, aa, names, radii, direct, register_old=True):
        if not len(direct) or not len(names) or not self.depth:
            return
        start = perf_counter()
        for i, atom in enumerate(names):
            for role in ("donor", "acceptor"):
                if self.roles[aa][atom][role]:
                    self.frontiers[pos, role].append(np.ascontiguousarray(direct[:, i]))
        direct = np.ascontiguousarray(direct, dtype=np.float64)
        radii = np.ascontiguousarray(radii, dtype=np.float64)
        if register_old and len(self.displaced) < self.old_positions:
            kernels().displace(byref(self.old_grid), len(direct), len(names), direct.ctypes.data,
                               pos, radii.ctypes.data, self.clashes.scale, self.displaced_mask.ctypes.data)
            self.displaced.update(np.flatnonzero(self.displaced_mask).tolist())
        self.timings["frontier_and_displacement"] += perf_counter() - start

    def _support_grid(self):
        if self.polar_grid is None:
            rows = np.empty((sum(tree.n for tree in self.frontiers.values()), 6))
            i = 0
            for (site, role), tree in self.frontiers.items():
                rows[i:i+tree.n, :3] = tree.data
                rows[i:i+tree.n, 3:] = (0, site, 1 if role == "acceptor" else 2)
                i += tree.n
            self.polar_grid = Grid(rows, 2.)
        return self.polar_grid

    def _secondary_batch(self, shards):
        """All legal direct states are known before these independent support queries."""
        jobs = (Support * len(shards))()
        results, masks = [], {}
        for i, (residue, aa, names, _, state) in enumerate(shards):
            xyz = state[0]
            hit = np.zeros(len(xyz), dtype=bool)
            results.append(hit)
            if aa not in masks:
                side = self.roles[aa]
                masks[aa] = np.array([side[k]["donor"] + 2*side[k]["acceptor"] for k in names], dtype=np.int32)
            pos = self.sink.positions[residue["resnum"]]
            jobs[i] = Support(pos, len(xyz), len(names), xyz.ctypes.data, masks[aa].ctypes.data, hit.ctypes.data)
        if self.frontiers:
            kernels().support(self.workers, len(jobs), byref(self._support_grid()), self.radius, jobs)
        return results

    def _secondary(self, pos, aa, names, xyz):
        match = np.zeros(len(xyz), dtype=bool)
        if not self.frontiers:
            return match
        sidechain = self.roles[aa]
        roles = np.array([sidechain[a]["donor"] + 2*sidechain[a]["acceptor"] for a in names], dtype=np.int32)
        xyz = np.ascontiguousarray(xyz, dtype=np.float64)
        kernels().secondary(byref(self._support_grid()), len(xyz), len(names), xyz.ctypes.data,
                            pos, roles.ctypes.data, self.radius, match.ctypes.data)
        return match

    def _publish(self, residue, aa, names, radii, xyz, sources, inverse, polar, removal, cavity, secondary, displacement):
        pos, number = self.sink.positions[residue["resnum"]], residue["resnum"]
        use = np.ones(len(xyz), dtype=bool) if displacement else ((polar != 0) | (removal != 0) | cavity | secondary)
        accepted = np.flatnonzero(use)
        if not len(accepted):
            return
        db = self.sink.db
        if aa not in self.sink.compact_aa:
            self.sink.compact_aa[aa] = (names, radii)
            db.execute("INSERT INTO aa_atoms VALUES(?,?,?)", (aa, json.dumps(names), radii.tobytes()))
        elif self.sink.compact_aa[aa][0] != names or not np.array_equal(self.sink.compact_aa[aa][1], radii):
            raise ValueError("goal atom dictionary differs from the rest of the bank")
        prefix = f"{self.sink.chain}:{number:08d}:{aa}:"
        # Only the complete, exact bytes of the consumed coordinates define
        # geometry within this (site, AA). Source multiplicity is stored separately.
        # Consume Python lists once. Inverse follows source order, not hash order.
        # The first source of each placement and every multiplicity are unchanged.
        first = [None] * len(xyz)
        sources = sources.tolist()
        inverse = inverse.tolist()
        for i, source in zip(inverse, sources):
            if first[i] is None:
                first[i] = source
        width = xyz.shape[1] * 3 * xyz.itemsize
        blobs = xyz.reshape(len(xyz), -1).view("V" + str(width)).reshape(-1).tolist() if width else [b""] * len(xyz)
        paths = [prefix + hashlib.sha256(blob).hexdigest() for blob in blobs]
        order = sorted(accepted.tolist(), key=paths.__getitem__)
        flags = list(zip(polar.tolist(), removal.tolist(), cavity.view("u1").tolist(), secondary.view("u1").tolist(),
                         [int(displacement)] * len(paths)))
        placed, overlaps = [], []
        for i in order:
            path = paths[i]
            if path in self.external:
                self.external[path] = flags[i]
                overlaps.append((*flags[i], path))
            else:
                placed.append((path, pos, number, aa, 0., blobs[i], first[i], *flags[i], 1, 0, 1))
        self.pending_rows.extend(placed)
        if len(self.pending_rows) >= 512:
            stop = len(self.pending_rows) // 64 * 64
            _insert(db, "INSERT INTO placement_data", self.pending_rows[:stop])
            del self.pending_rows[:stop]
        if overlaps:
            db.executemany("UPDATE placement_data SET target_mask=?,removal_mask=?,cavity_hit=?,secondary_polar=?,"
                           "secondary_displacement=? WHERE path=?", overlaps)
        added = len(placed)
        self.sink.count += added
        self.sink.source_counts["COMBS_goal"] += added
        used = use.tolist()
        supporting = [(paths[i], src) for i, src in zip(inverse, sources)
                      if used[i] and (src != first[i] or paths[i] in self.external)]
        supporting.sort(key=lambda row: row[0])
        self.sink.merged_geometry_matches += len(supporting)
        _insert(db, "INSERT OR IGNORE INTO extra_sources", supporting)
        kind_hits = [("cavity", -1, cavity), ("secondary_polar", -1, secondary)]
        if displacement:
            kind_hits.append(("secondary_displacement", -1, use))
        pending = int(np.bitwise_or.reduce(polar))
        while pending:
            bit = pending & -pending
            pending ^= bit
            j = bit.bit_length() - 1
            mask = (polar & bit) != 0
            kind_hits.append(("polar", j, mask))
        pending_removal = int(np.bitwise_or.reduce(removal))
        while pending_removal:
            bit = pending_removal & -pending_removal
            pending_removal ^= bit
            j = bit.bit_length() - 1
            mask = (removal & bit) != 0
            kind_hits.append(("removal", j, mask))
        for kind, target_id, hits in kind_hits:
            rows = np.flatnonzero(hits)
            if len(rows):
                db.execute("INSERT INTO goal_representatives VALUES(?,?,?,?,?,?)",
                           (pos, aa, kind, target_id, paths[rows[0]], len(rows)))
        self.counts["native_hits"] += len(supporting) + added
        self.counts["secondary_polar_geometry"] += int(secondary.sum())
        self.counts["secondary_displacement_geometry"] += len(xyz) if displacement else 0

    def _finish_frontiers(self):
        self.frontiers = {key: cKDTree(np.concatenate(points)) for key, points in self.frontiers.items()}

    def _publish_external(self, groups):
        from .external_goals import publish_external

        external = publish_external(self, groups)
        start = perf_counter()
        self._index_targets()
        self.sink.db.execute("CREATE INDEX placements_pos_aa ON placement_data(pos,aa,path)")
        self.timings["placement_index"] = perf_counter() - start
        self.sink.goal_indexed = True
        return external

    def run(self, *, direct_only=False):
        from .external_goals import register_external

        started = perf_counter()
        if not direct_only:
            self._prepare_expansion()
        external_groups = register_external(self)
        self._compact_schema()
        if direct_only:
            self._finish_frontiers()
            external = self._publish_external(external_groups)
            self.sink.register_direct_reference(self.context)
            # The retrieval stage already counted these observations.
            return dict(queries=0, schemas=0, native_hits=0, external_unary_rows=external,
                        traversal=self.sink.traversal, seconds=perf_counter()-started,
                        timing=dict(self.timings), counts=dict(self.counts))

        self.pending_rows = []
        shards = []
        with TemporaryDirectory(dir=str(self.sink.path.parent), prefix="legal-conformers-") as directory:
            for aa, groups in self.groups.items():
                # Bound the number of concurrently open memmaps by one AA.
                start = perf_counter()
                batch = self.columns.get(aa) if self.columns is not None else None
                if batch is None:
                    batch = BackboneRanges(groups, self.catalog, self.sink.goal_offsets, self.config)
                    if self.columns is not None:
                        self.columns[aa] = batch
                self.timings["backbone_prepare"] += perf_counter() - start
                # Keep output scratch bounded when a page expands to the complete domain.
                capacity = min(len(batch.ids), self.page*len(batch.ends)) if self.page else len(batch.ids)
                chunk = max(1, 200000 // max(capacity, 1))
                eligible = [r for r in self.residues if aa != self.sink.sequence[self.sink.positions[r["resnum"]]]]
                for i in range(0, len(eligible), chunk):
                    states = self._states(eligible[i:i+chunk], aa, batch)
                    for residue, names, radii, xyz, sources, inverse, polar, removal, cavity in states:
                        if self.page is not None and self.page <= 64:
                            path = (xyz, sources, inverse, polar, removal, cavity)
                        else:
                            path = Path(directory) / f"{residue['resnum']}-{aa}.npz"
                            np.savez(path, xyz=xyz, sources=sources, inverse=inverse,
                                     polar=polar, removal=removal, cavity=cavity)
                        shards.append((residue, aa, names, radii, path))
                del batch
                print(json.dumps(dict(stage="goal_direct", aa=aa, elapsed=perf_counter()-started,
                                      counts=dict(self.counts), timing=dict(self.timings))), flush=True)
            self._finish_frontiers()
            direct_seconds = perf_counter()-started
            start = perf_counter()
            shards.sort(key=lambda row:(row[0]["resnum"], row[1]))
            in_memory = self.page is not None and self.page <= 64
            support = self._secondary_batch(shards) if in_memory else None
            self.timings["secondary_polar"] += perf_counter() - start
            for seq, (residue, aa, names, radii, path) in enumerate(shards):
                pos = self.sink.positions[residue["resnum"]]
                if in_memory:
                    xyz, sources, inverse, polar, removal, cavity = path
                    secondary = support[seq]
                else:
                    with np.load(path) as shard:
                        xyz, sources, inverse = shard["xyz"], shard["sources"], shard["inverse"]
                        polar, removal, cavity = shard["polar"], shard["removal"], shard["cavity"]
                    path.unlink()
                    start = perf_counter()
                    secondary = self._secondary(pos, aa, names, xyz)
                    self.timings["secondary_polar"] += perf_counter() - start
                start = perf_counter()
                self._publish(residue, aa, names, radii, xyz, sources, inverse, polar, removal, cavity, secondary,
                              pos in self.displaced)
                self.timings["publish"] += perf_counter() - start
                if seq % 10 == 0:
                    print(json.dumps(dict(stage="goal_pair", completed=seq+1, shards=len(shards),
                                          elapsed=perf_counter()-started, bank=self.sink.count,
                                          counts=dict(self.counts), timing=dict(self.timings))), flush=True)
        start = perf_counter()
        _insert(self.sink.db, "INSERT INTO placement_data", self.pending_rows)
        self.timings["publish"] += perf_counter() - start
        external = self._publish_external(external_groups)
        page = dict(stage="goal_page" if self.deferred else "complete", width=self.page, status="ok",
                    deferred_source_assignments=self.deferred,
                    backbone_hits=self.counts["backbone_hits"],
                    complete=self.deferred == 0, traversal="dyadic within each complete backbone range")
        self.sink.traversal = page
        self.sink.goal_reference["traversal"] = page
        return dict(queries=len(shards), schemas=len(self.groups), native_hits=self.counts["native_hits"],
                    traversal=page,
                    seconds=perf_counter()-started, direct_seconds=direct_seconds, timing=dict(self.timings),
                    counts=dict(self.counts), external_unary_rows=external,
                    frontier_atoms=sum(tree.n for tree in self.frontiers.values()),
                    support_expansion_depth=self.depth, displaced_positions=sorted(self.displaced),
                    support_relation="on demand by native roles, different positions, heavy-center distance <= radius",
                    cavity_status="complete sphere to free voxel box intersection; occupancy audit uses voxel centers",
                    immutable_boundary_fallbacks=self.clashes.boundary_fallbacks,
                    role_semantics="possible native microstates; complete assignments require downstream evaluation",
                    scope="direct and one-hop partner domains, no claim of complete higher-order closure")
