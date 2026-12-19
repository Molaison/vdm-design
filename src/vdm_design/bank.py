"""Immutable, disk-backed Designer placements; never enumerate the combination space."""
from __future__ import annotations

from bisect import bisect_right
from contextlib import closing
from itertools import accumulate, groupby, islice
import json
import math
from pathlib import Path
import sqlite3

import numpy as np


def is_goal_only(weighted, pos, aa, path):
    """Recognize both the bank's identity index and flat path sets."""
    direct = getattr(weighted, "direct_paths", None)
    if not direct:
        return False
    paths = direct.get((pos, aa), ()) if isinstance(direct, dict) else direct
    return path not in paths


class PlacementBank:
    def __init__(self, path):
        self.path = Path(path)

    @classmethod
    def write(cls, path, placements):
        # A scan has a private UUID directory. Publish a bank only after COMMIT.
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("CREATE TABLE placements(path TEXT PRIMARY KEY, pos INTEGER, residue INTEGER, "
                       "aa TEXT, score REAL, atoms TEXT) WITHOUT ROWID")
            for placement, names, coords, radii in placements:
                db.execute("INSERT INTO placements VALUES(?,?,?,?,?,?)", (
                    placement["placement_path"], placement["position"], placement["residue_number"],
                    placement["to"], placement["template_c_score"],
                    json.dumps([placement, names, coords.tolist(), radii.tolist()], allow_nan=False),
                ))
        return cls(path)

    def connect(self):
        db = sqlite3.connect(self.path.as_uri() + "?mode=ro&immutable=1", uri=True, check_same_thread=False)
        db.execute("PRAGMA mmap_size=268435456")
        return db

    def prepare(self, db):
        """Load only the small immutable schema and atom dictionaries."""
        columns = {row[1] for row in db.execute("PRAGMA table_info(placements)")}
        self.compact = "coords" in columns
        if not self.compact:
            return
        self.has_goal_matches = bool(db.execute(
            "SELECT 1 FROM sqlite_master WHERE name='goal_matches'").fetchone())
        self.metadata = {key: json.loads(value) for key, value in db.execute("SELECT key,value FROM metadata")}
        if self.metadata.get("schema") != "astrolabe.vdm_ligand_placement_bank.v2":
            raise ValueError("Unsupported compact vdM placement schema")
        self.atom_types = {aa: (tuple(json.loads(names)), np.frombuffer(radii, dtype="<f8"))
                           for aa, names, radii in db.execute("SELECT aa,names,radii FROM aa_atoms")}
        self.site_rows = {pos: (chain, residue, original) for pos, chain, residue, original
                          in db.execute("SELECT pos,chain,residue,original FROM sites")}

    def materialize(self, db, path, *, resolve_pl_source=False):
        """Read one geometry; potentially huge provenance sets stay on disk."""
        if not self.compact:
            encoded, = db.execute("SELECT atoms FROM placements WHERE path=?", (path,)).fetchone()
            placement, names, coords, radii = json.loads(encoded)
            if resolve_pl_source and isinstance(placement.get("provenance"), dict):
                from .vdm_core.pl_catalog import materialize_pl_source
                placement = dict(placement, provenance=materialize_pl_source(placement["provenance"]))
            return placement, tuple(names), np.asarray(coords).reshape(-1, 3), np.asarray(radii)
        pos, residue, aa, score, coordinates, source_id = db.execute(
            "SELECT pos,residue,aa,score,coords,source_id FROM placements WHERE path=?", (path,)
        ).fetchone()
        uri = self.path.as_uri() + "#" + path
        if source_id < 0:
            details, = db.execute("SELECT details FROM source_records WHERE source_id=?", (source_id,)).fetchone()
            placement = json.loads(details)
            placement["placement_path"] = uri
            if resolve_pl_source and isinstance(placement.get("provenance"), dict):
                from .vdm_core.pl_catalog import materialize_pl_source
                placement["provenance"] = materialize_pl_source(placement["provenance"])
        else:
            reference = self.metadata["goal_reference"]
            cg, offset = next((cg, item["offset"]) for cg, item in reference["cg_offsets"].items()
                              if item["offset"] <= source_id - 1 < item["offset"] + item["count"])
            placement = {
                "position": pos, "residue_number": residue, "from": self.site_rows[pos][2], "to": aa,
                "cg": cg, "ligand_atoms": [], "cg_map_key": "goal", "ligand_rmsd": 0.,
                "ligand_rmsd_semantics": "not_applicable_backbone_anchored_goal",
                "template_c_score": score, "score_semantics": "uncalibrated_sampling_prior",
                "template": f"COMBS:{cg}:{source_id - 1 - offset}", "placement_path": uri,
                "designer_log": self.metadata.get("designer_log"),
            }
        placement["bank_source_id"] = source_id
        placement["source_provenance"] = {"bank": str(self.path), "placement": path,
                                          "relation": "placement_sources"}
        names, radii = self.atom_types[aa]
        coords = np.frombuffer(coordinates, dtype="<f8").reshape(-1, 3)
        if len(names) != len(coords) or len(radii) != len(coords):
            raise ValueError("Compact vdM atom dictionary and coordinate lengths differ")
        return placement, names, coords, radii

    def resolve_pl_provenance(self, db, path, *, strict=False):
        from .vdm_core.pl_catalog import resolve_bank_pl_source
        return resolve_bank_pl_source(db, path, self.compact, strict=strict)


class WeightedSites:
    """Small identity metadata with all conformations retained in SQLite.

    Legacy banks keep their score-weighted CDF consumer. Compact multi-source
    banks use uniform AA identity priors because COMBS and PL source scores have
    not been calibrated against each other; geometry multiplicity adds no weight.
    """
    def __init__(self, bank, positions, excluded, *, rotamer_policy="random"):
        if rotamer_policy not in {"random", "representatives_first"}:
            raise ValueError("rotamer_policy must be random or representatives_first")
        self.bank = bank
        self.rotamer_policy = rotamer_policy
        self.db = bank.connect()
        try:
            bank.prepare(self.db)
            self._has_goal_eligible = any(
                row[1] == "goal_eligible"
                for row in self.db.execute("PRAGMA table_info(placement_data)")
            )
            self._index(positions, excluded)
            self.direct_vdm_paths = self.direct_paths
            self.polar_representatives = [entry for entry in self.representatives if entry[2] == "polar"]
            self.removal_representatives = [entry for entry in self.representatives if entry[2] == "removal"]
            self.preferred_paths = {}
            if self.rotamer_policy == "representatives_first":
                for pos, aa, _kind, _target, path in self.representatives:
                    self.preferred_paths.setdefault((pos, aa), {})[path] = None
        except BaseException:
            self.close()
            raise

    def _collect_compact_direct_paths(self, allowed, blocked):
        db = self.db
        direct_paths = {}
        allowed_pos = {pos for pos, (_chain, number, _orig) in self.bank.site_rows.items() if number in allowed}
        if not allowed_pos:
            return direct_paths
        # Packed banks carry an explicit flag even for paths shared by sources.
        # Older compact banks encode direct observations as negative IDs.
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='placement_data'").fetchone():
            # Both public views come from this table. Avoid a self-join on
            # every placement in a large packed page.
            query = "SELECT pos,aa,path FROM placement_data WHERE is_direct=1"
            if self._has_goal_eligible:
                query += " AND goal_eligible=1"
        elif db.execute("SELECT 1 FROM sqlite_master WHERE name='goal_flags'").fetchone():
            query = ("SELECT pos,aa,path FROM placements LEFT JOIN goal_flags USING(path) "
                     "WHERE coalesce(is_direct, source_id < 0)=1")
        else:
            query = "SELECT pos,aa,path FROM placements WHERE source_id < 0"
        for pos, aa, path in db.execute(query + " ORDER BY pos,aa,path"):
            if pos in allowed_pos and aa not in blocked:
                direct_paths.setdefault((pos, aa), {})[path] = None
        return direct_paths

    def _index(self, positions, excluded):
        db = self.db
        db.execute("PRAGMA temp_store=FILE")
        db.execute("PRAGMA temp.cache_size=-2048")
        self.representatives = []
        self.direct_paths = {}
        if self.bank.compact and db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='goal_representatives'").fetchone():
            allowed, blocked = set(positions), set(excluded)
            self.count = 0
            self.sites, self.identities = {}, {}
            self.identity_counts, self.identity_weights = {}, {}
            for pos, aa, kind, target, path, count in db.execute(
                    "SELECT pos,aa,kind,target_id,path,count FROM goal_representatives ORDER BY pos,aa,kind,target_id"):
                if kind == "all":
                    self.count += count
                if self.bank.site_rows[pos][1] not in allowed or aa in blocked:
                    continue
                if kind == "all":
                    self.identities.setdefault(pos, set()).add(aa)
                    self.identity_counts[pos, aa] = count
                    self.identity_weights[pos, aa] = 1.
                    self.sites[pos] = self.sites.get(pos, 0.) + 1.
                else:
                    self.representatives.append((pos, aa, kind, target, path))
            if self.count != self.bank.metadata["count"]:
                raise ValueError("vdM identity summary does not cover the complete placement bank")
            self.direct_paths = self._collect_compact_direct_paths(allowed, blocked)
            return
        source_table = "placement_data" if self._has_goal_eligible else "placements"
        eligible_filter = "goal_eligible=1 AND " if self._has_goal_eligible else ""
        self.count, = db.execute(
            f"SELECT count(*) FROM {source_table}"
            + (" WHERE goal_eligible=1" if self._has_goal_eligible else "")
        ).fetchone()
        if self.bank.compact:
            allowed = set(positions)
            db.execute("CREATE TEMP TABLE allowed(pos INTEGER PRIMARY KEY)")
            db.executemany("INSERT INTO allowed VALUES(?)", ((pos,) for pos, (_, number, _) in
                           self.bank.site_rows.items() if number in allowed))
            join_key = "pos"
        else:
            db.execute("CREATE TEMP TABLE allowed(residue INTEGER PRIMARY KEY)")
            db.executemany("INSERT INTO allowed VALUES(?)", ((n,) for n in positions))
            join_key = "residue"
        db.execute("CREATE TEMP TABLE blocked(aa TEXT PRIMARY KEY)")
        db.executemany("INSERT INTO blocked VALUES(?)", ((aa,) for aa in excluded))
        eligible = (f" FROM {source_table} JOIN allowed USING({join_key})"
                    f" WHERE {eligible_filter}aa NOT IN (SELECT aa FROM blocked)")
        top = None if self.bank.compact else db.execute("SELECT MAX(score)" + eligible).fetchone()[0]
        self.sites = {}
        self.identities = {}
        self.identity_counts = {}
        self.identity_weights = {}
        # One sequence identity has one prior, independent of how many near-
        # duplicate observed geometries happen to realize it in the source PDB.
        prior = "0.0" if self.bank.compact else "MAX(score)"
        for pos, aa, count, score in db.execute(
                "SELECT pos,aa,count(*)," + prior + eligible + " GROUP BY pos,aa"):
            self.identities.setdefault(pos, set()).add(aa)
            self.identity_counts[pos, aa] = count
            self.identity_weights[pos, aa] = 1. if self.bank.compact else math.exp(max(-30., score - top))
        if self.bank.compact:
            for (pos, _), weight in self.identity_weights.items():
                self.sites[pos] = self.sites.get(pos, 0.) + weight
            self.direct_paths = self._collect_compact_direct_paths(set(positions), set(excluded))
            return
        db.execute("CREATE TEMP TABLE cdf(pos INTEGER, mass REAL, path TEXT,"
                   " PRIMARY KEY(pos, mass, path)) WITHOUT ROWID")
        rows = db.execute("SELECT pos,aa,path,score" + eligible + " ORDER BY path")
        with db:
            for pos, group in groupby(rows, key=lambda row: row[0]):
                mass = 0.
                aas = set()
                for _, aa, path, score in group:
                    mass += math.exp(max(-30., score - top))
                    db.execute("INSERT INTO cdf VALUES(?,?,?)", (pos, mass, path))
                    aas.add(aa)
                    self.direct_paths.setdefault((pos, aa), {})[path] = None
                if pos in self.sites:
                    raise ValueError("Designer placement position has multiple residue directories")
                self.sites[pos] = mass
                self.identities[pos] = aas

    def materialize(self, path, *, resolve_pl_source=False):
        return self.bank.materialize(self.db, path, resolve_pl_source=resolve_pl_source)

    def resolve_pl_provenance(self, path, *, strict=False):
        return self.bank.resolve_pl_provenance(self.db, path, strict=strict)

    def values(self, pos, aa, rng, *, view=None):
        """Rotate only nonempty tiers, using the eligible index when supplied.

        representatives_first gives the retained prefix precedence over all
        other paths. Within the prefix and again in the remainder, direct
        paths precede goal-only paths. Random policy skips the prefix.
        When Tier-1 energy ranking is present on the eligible view, conformers
        within each tier are ordered by ascending Tier-1 energy.
        """
        domain = self if view is None else view
        identity = pos, aa
        preferred = (domain.preferred_paths.get(identity, {})
                     if self.rotamer_policy == "representatives_first" else {})
        direct = domain.direct_paths.get(identity, {})
        tier1_ranked = getattr(domain, "tier1_ranked_paths", None)
        if tier1_ranked and identity in tier1_ranked:
            ranked = tier1_ranked[identity]
            emitted = set()
            if preferred:
                for path in ranked:
                    if path in preferred and path in direct:
                        emitted.add(path)
                        yield path
                for path in ranked:
                    if path in preferred and path not in direct:
                        emitted.add(path)
                        yield path
            if direct and len(direct) < len(ranked):
                for path in ranked:
                    if path not in emitted and path in direct:
                        emitted.add(path)
                        yield path
            for path in ranked:
                if path not in emitted:
                    yield path
            return
        for path in preferred:
            if path in direct:
                yield path
        for path in preferred:
            if path not in direct:
                yield path
        remaining = domain.identity_counts[identity] - len(preferred)
        if not remaining:
            return
        mixed = 0 < len(direct) < domain.identity_counts[identity]
        if mixed:
            count = len(direct) - sum(path in direct for path in preferred)
            if count:
                start = rng.randrange(count)
                for lo, hi in ((start, count), (0, start)):
                    paths = (path for path in direct if path not in preferred)
                    yield from islice(paths, lo, hi)
                remaining -= count
        if not remaining:
            return
        # Keep the original bank pivot even for a filtered domain.
        offset = rng.randrange(self.identity_counts[identity])
        source_where = ("placement_data WHERE pos=? AND aa=? AND goal_eligible=1"
                        if self._has_goal_eligible else "placements WHERE pos=? AND aa=?")
        pivot, = self.db.execute(
            f"SELECT path FROM {source_where} ORDER BY path LIMIT 1 OFFSET ?",
            (pos, aa, offset),
        ).fetchone()
        for operator in (">=", "<"):
            for path, in self.db.execute(
                    f"SELECT path FROM {source_where} AND path{operator}? ORDER BY path",
                    (pos, aa, pivot)):
                if path in preferred or (mixed and path in direct):
                    continue
                if view is None or view.allows(path):
                    yield path

    def close(self):
        self.db.close()

    def space_size(self, cap):
        counts = [1] + [0] * cap
        for aas in self.identities.values():
            for n in range(cap, 0, -1):
                counts[n] += counts[n-1] * len(aas)
        return sum(counts[1:])

    def draw(self, rng, size):
        if self.bank.compact:
            raise ValueError("Compact goal banks require the sequence/geometry constraint sampler")
        remaining = dict(self.sites)
        selected = []
        for _ in range(size):
            cumulative = list(accumulate(remaining.values()))
            offset = rng.random() * cumulative[-1]
            index = min(bisect_right(cumulative, offset), len(remaining) - 1)
            pos = tuple(remaining)[index]
            mass = remaining.pop(pos)
            local = min(offset - (cumulative[index-1] if index else 0.), math.nextafter(mass, 0.))
            row, = self.db.execute(
                "SELECT atoms FROM placements WHERE path=(SELECT path FROM cdf "
                "WHERE pos=? AND mass>? ORDER BY mass,path LIMIT 1)", (pos, local)
            ).fetchone()
            placement, names, coords, radii = json.loads(row)
            selected.append((placement, tuple(names), np.array(coords).reshape(-1, 3), np.array(radii)))
        return selected
