"""Direct, immutable output compatible with Astrolabe's PlacementBank v1."""
import hashlib
import json
from pathlib import Path
import sqlite3

import numpy as np
try:
    import polars as pl
except ImportError:
    pl = None
from Bio.PDB.ic_data import residue_atom_bond_state
from Bio.SeqUtils import seq1
from . import source_digest, file_sha256
from .typed_geometry import validate_tolerances
from .unified_catalog import (
    SOURCE_CHANNEL_COMBS,
    SOURCE_TIER_DIRECT,
    classify_source_channel,
    quantize_coordinates,
)


MAINCHAIN = {"N", "CA", "C", "O", "OXT"}
RADII = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80}
CANONICAL = frozenset("ACDEFGHIKLMNPQRSTVWY")


COORDINATE_SEMANTICS = "canonical-float64-3dp"
QUANTIZATION_VERSION = "world-float64-3dp-positive-zero-v1"


class PlacementBankSink:
    def __init__(self, path, context_path, output_dir, provenance, compact=False):
        self.path = Path(path).resolve()
        if self.path.exists():
            raise FileExistsError(self.path)
        self.temporary = self.path.with_suffix(self.path.suffix + ".partial")
        if self.temporary.exists():
            raise FileExistsError(self.temporary)
        context = json.loads(Path(context_path).read_text())
        if context["schema"] != "astrolabe.vdm_ligand_placement_context.v1":
            raise ValueError("unsupported placement context schema")
        self.context = context
        self.compact = compact
        self.goal_reference = None
        self.traversal = None
        self.goal_offsets = {}
        self.compact_aa = {}
        self.pl_paths = set()
        self.next_source_record = -1
        self.chain = context["receptor_chain"]
        self.positions = {int(key): value for key, value in context["residue_positions"].items()}
        self.sequence = context["sequence"]
        self.log = str(Path(output_dir) / "designer.log")
        self.provenance = dict(provenance)
        if compact:
            self.provenance.setdefault("source_channels", "all")
            self.provenance.setdefault("pl_backbone_gate", "none")
            self.provenance["typed_tolerances"] = validate_tolerances(self.provenance.get("typed_tolerances"))
            self.provenance.setdefault("coordinate_quantization_version", QUANTIZATION_VERSION)
        self.reused_direct = False
        self.count = 0
        self.scan_statistics = {}
        self.source_counts = {"COMBS": 0, "protein_ligand": 0, "COMBS_goal": 0}
        self.merged_geometry_matches = 0
        self.skipped = {"unmapped": 0, "no_op_or_noncanonical": 0, "incomplete_sidechain": 0}
        self.db = sqlite3.connect(str(self.temporary))
        if compact:
            # One new private .partial bank, atomically published after commit.
            # Larger pages avoid per-4KiB writes to the shared filesystem.
            self.db.execute("PRAGMA page_size=32768")
            self.db.execute("PRAGMA journal_mode=MEMORY")
            self.db.execute("PRAGMA temp_store=MEMORY")
        self.db.execute("PRAGMA cache_size=-131072")
        self.db.execute("BEGIN")
        if compact:
            self.db.execute("CREATE TABLE placements(path TEXT PRIMARY KEY,pos INTEGER,residue INTEGER,"
                            "aa TEXT,score REAL,coords BLOB,source_id INTEGER) WITHOUT ROWID")
            self.db.execute("CREATE TABLE aa_atoms(aa TEXT PRIMARY KEY,names TEXT,radii BLOB) WITHOUT ROWID")
            self.db.execute("CREATE TABLE sites(pos INTEGER PRIMARY KEY,chain TEXT,residue INTEGER,original TEXT)")
            self.db.executemany("INSERT INTO sites VALUES(?,?,?,?)",
                                ((pos, self.chain, number, self.sequence[pos]) for number, pos in self.positions.items()))
            self.db.execute("CREATE TABLE source_records(source_id INTEGER PRIMARY KEY,details TEXT)")
            self.db.execute("CREATE TABLE placement_sources(path TEXT,source_id INTEGER,"
                            "PRIMARY KEY(path,source_id)) WITHOUT ROWID")
        else:
            self.db.execute("CREATE TABLE placements(path TEXT PRIMARY KEY, pos INTEGER, residue INTEGER, "
                            "aa TEXT, score REAL, atoms TEXT) WITHOUT ROWID")
        self.db.execute("CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT) WITHOUT ROWID")
        if not compact:
            self.db.execute("CREATE TABLE geometry_matches(match_id INTEGER PRIMARY KEY,path TEXT,provenance TEXT)")
            self.db.execute("CREATE TEMP TABLE geometries(identity TEXT PRIMARY KEY,path TEXT) WITHOUT ROWID")

    def __enter__(self):
        return self

    def __exit__(self, kind, value, traceback):
        if kind is None:
            metadata = {"schema": ("astrolabe.vdm_ligand_placement_bank.v2" if self.compact
                                    else "astrolabe.vdm_ligand_placement_bank.v1"),
                        "coordinate_semantics": "PDB-3dp-parsed-float32",
                        "score_semantics": "legacy-round-2dp",
                        "provenance": self.provenance, "count": self.count,
                        "direct_count": self.source_counts["COMBS"] + self.source_counts["protein_ligand"],
                        "skipped": self.skipped,
                        "scan_statistics": self.scan_statistics, "source_counts": self.source_counts,
                        "distinct_geometry_count": (self.count if self.compact else
                            self.db.execute("SELECT count(*) FROM geometries").fetchone()[0]),
                        "merged_geometry_matches": self.merged_geometry_matches,
                        "additional_provenance": "geometry_matches table keyed by canonical placement path",
                        "source_domains": {
                            "COMBS": {"coordinates": "canonical-float64-3dp" if self.compact else "PDB-3dp-parsed-float32",
                                      "score": "combs_bb_ind_round2", "source_tier": "direct_vdm"},
                            "protein_ligand": {"coordinates": "canonical-float64-3dp" if self.compact else "float64-world-from-float32-local",
                                               "score": "unscored_pl", "sampling_prior": 0., "source_tier": "direct_vdm"},
                            "COMBS_goal": {"coordinates": "canonical-float64-3dp" if self.compact else "PDB-3dp-parsed-float32",
                                           "score": "unscored_goal", "sampling_prior": 0., "source_tier": "goal_conformer"}}}
            if self.compact:
                metadata["coordinate_semantics"] = COORDINATE_SEMANTICS
                metadata["allowed_residue_numbers"] = sorted(set(self.context["allowed_residue_numbers"]))
                if self.goal_reference is None:
                    self.finish_direct()
            elif self.source_counts["protein_ligand"]:
                metadata["coordinate_semantics"] = "source-specific"
            if self.source_counts["protein_ligand"]:
                metadata["score_semantics"] = "source-specific; PL zero is an uncalibrated sampling prior"
            if self.source_counts["COMBS_goal"]:
                metadata["score_semantics"] = "source-specific; goal/PL zero is an uncalibrated sampling prior"
            if self.traversal is not None:
                metadata["traversal"] = self.traversal
                if self.goal_reference is not None and "traversal" not in self.goal_reference:
                    self.goal_reference["traversal"] = self.traversal
            if self.compact:
                if not getattr(self, "goal_indexed", False):
                    obj = self.db.execute(
                        "SELECT type FROM sqlite_master WHERE name='placements'"
                    ).fetchone()
                    target_table = "placement_data" if (obj and obj[0] == "view") else "placements"
                    self.db.execute(
                        f"CREATE INDEX IF NOT EXISTS placements_pos_aa ON {target_table}(pos,aa,path)"
                    )
                if self.goal_reference is not None and self.db.execute(
                        "SELECT 1 FROM sqlite_master WHERE name='goal_representatives'").fetchone():
                    self.db.execute("INSERT INTO goal_representatives "
                                    "SELECT pos,aa,'all',-1,min(path),count(*) FROM placement_data "
                                    "WHERE goal_eligible=1 GROUP BY pos,aa")
                    # WeightedSites checks count against the identity summary. The
                    # full retained inventory remains in distinct_geometry_count.
                    metadata["count"], = self.db.execute(
                        "SELECT coalesce(sum(count),0) FROM goal_representatives WHERE kind='all'"
                    ).fetchone()
                    if self.pl_paths:
                        preferred = self.db.execute("SELECT path,pos,aa FROM goal_representatives "
                                                    "WHERE kind='protein_ligand'").fetchall()
                        self.db.executemany("UPDATE goal_representatives SET path=? "
                                            "WHERE pos=? AND aa=? AND kind='all' AND target_id=-1", preferred)
                metadata.update(coordinate_storage="little-endian float64[k,3] bytes in canonical aa_atoms order",
                                radius_storage="little-endian float64[k] bytes",
                                additional_provenance="placement_sources plus common goal_reference; negative IDs use source_records",
                                goal_reference=self.goal_reference, designer_log=self.log)
            self.db.executemany("INSERT INTO metadata VALUES(?,?)",
                                ((key, json.dumps(value, allow_nan=False)) for key, value in metadata.items()))
            self.db.commit()
            self.db.close()
            self.temporary.replace(self.path)
        else:
            self.db.rollback()
            self.db.close()

    def add(self, cg_id, mapping, residue, ligand_id, key, rmsd, frame):
        if residue["chain"] != self.chain or residue["resnum"] not in self.positions:
            self.skipped["unmapped"] += 1
            return
        pos = self.positions[residue["resnum"]]
        original = seq1(residue["resname"])
        if self.sequence[pos] != original:
            raise ValueError("placement target does not match the receptor sequence")
        center = frame.filter((pl.col("chain") == "X") & (pl.col("resnum") == 10))
        residue_types = center["resname"].unique().to_list()
        if len(residue_types) != 1:
            raise ValueError("ambiguous central motif residue")
        aa = seq1(residue_types[0])
        if aa not in CANONICAL or aa == original:
            self.skipped["no_op_or_noncanonical"] += 1
            return
        expected = {} if aa == "G" else {
            "CB": "C", **{name: state[0] for name, state in residue_atom_bond_state.get(aa, {}).items()}}
        names_all = center["name"].to_list()
        keep = [i for i, name in enumerate(names_all)
                if name not in MAINCHAIN and not name.lstrip("0123456789").startswith(("H", "D"))]
        names = [names_all[i] for i in keep]
        if len(names) != len(expected) or set(names) != set(expected):
            self.skipped["incomplete_sidechain"] += 1
            return
        local = center.select(["c_x", "c_y", "c_z"]).to_numpy()[keep]
        world = residue["tf"].apply(local)
        coords = quantize_coordinates(world)
        radii = [RADII[expected[name]] for name in names]
        score = round(float(frame["C_score_bb_ind"][0]), 2)
        rounded_rmsd = round(float(rmsd), 2)
        motif_name = "_".join(str(item) for item in key)
        legacy_name = (f"Lig-{ligand_id}_key_{'-'.join(str(z) for z in cg_id)}_rmsd_"
                       f"{rounded_rmsd}_{score}__{motif_name}.pdb")
        # A bank URI is an identifier, not a claim that a PDB file was written.
        # Legacy path ordering keeps every site's weighted CDF contiguous.
        identity = (self.path.as_uri() + f"#chain_{self.chain}/"
                    f"res_{residue['resnum']:03d}_{residue['resname']}/" + legacy_name)
        provenance = {
            "source_type": "COMBS",
            "source_tier": SOURCE_TIER_DIRECT,
            "source_channel": SOURCE_CHANNEL_COMBS,
            "score_domain": "combs_bb_ind",
            "observation_id": list(key),
            "query_id": [*cg_id, self.chain, residue["resnum"], ligand_id],
            "chemistry_signature": [mapping["correspond_resname"], mapping["correspond_names"]],
            "library_fingerprint": self.provenance["database_fingerprint"],
        }
        if "phi" in center.columns:
            phi_val = center["phi"][0]
            if phi_val is not None and np.isfinite(float(phi_val)):
                provenance["source_phi"] = float(phi_val)
        if "psi" in center.columns:
            psi_val = center["psi"][0]
            if psi_val is not None and np.isfinite(float(psi_val)):
                provenance["source_psi"] = float(psi_val)
        if "dssp" in center.columns:
            dssp_val = center["dssp"][0]
            if dssp_val is not None and str(dssp_val).strip():
                provenance["source_dssp"] = str(dssp_val).strip()
        placement = {
            "position": pos, "residue_number": residue["resnum"], "from": original, "to": aa,
            "cg": mapping["cg"], "ligand_atoms": mapping["lgd_sel"],
            "cg_map_key": "_".join(str(item) for item in cg_id),
            "ligand_rmsd": rounded_rmsd, "template_c_score": score,
            "template": motif_name, "placement_path": identity, "designer_log": self.log,
            "provenance": provenance,
        }
        return self._insert(placement, names, coords, radii, "COMBS")

    def add_pl(self, group_id, group, residue, rmsd, observation):
        if residue["chain"] != self.chain or residue["resnum"] not in self.positions:
            self.skipped["unmapped"] += 1
            return None
        pos = self.positions[residue["resnum"]]
        original, aa = seq1(residue["resname"]), observation["protein_aa"]
        if self.sequence[pos] != original:
            raise ValueError("PL placement target does not match receptor sequence")
        if aa not in CANONICAL or aa == original:
            self.skipped["no_op_or_noncanonical"] += 1
            return None
        expected = {} if aa == "G" else {
            "CB": "C", **{name: state[0] for name, state in residue_atom_bond_state.get(aa, {}).items()}}
        names = observation["sidechain_names"]
        raw_coords = np.asarray(observation["world_xyz"], dtype=float)
        if len(names) != len(expected) or set(names) != set(expected):
            self.skipped["incomplete_sidechain"] += 1
            return None
        if raw_coords.shape != (len(names), 3) or not np.isfinite(raw_coords).all():
            raise ValueError("invalid PL sidechain coordinates")
        coords = quantize_coordinates(raw_coords)
        cg_label = "PL:" + group["chemistry_signature"]
        cg_map_key = "PL_" + str(group_id)
        provenance = dict(observation["provenance"])
        tier, channel = classify_source_channel(cg_label, cg_map_key, provenance)
        provenance.setdefault("source_tier", tier)
        provenance.setdefault("source_channel", channel)
        source_id = provenance["observation_id"]
        identity = (self.path.as_uri() + f"#chain_{self.chain}/res_{residue['resnum']:03d}_{residue['resname']}/"
                    f"PL-group_{group_id}__observation_{source_id}")
        placement = {
            "position": pos, "residue_number": residue["resnum"], "from": original, "to": aa,
            "cg": cg_label, "ligand_atoms": group["atom_names"],
            "cg_map_key": cg_map_key, "ligand_rmsd": float(rmsd),
            "template_c_score": 0., "template": source_id, "placement_path": identity,
            "designer_log": self.log, "provenance": provenance,
        }
        radii = [RADII[expected[name]] for name in names]
        return self._insert(placement, names, coords, radii, "protein_ligand")

    def add_unified_hit(self, residue, hit, *, cg_label=None, cg_map_key=None, ligand_atoms=None):
        """Insert a normalized UnifiedHit (COMBS, PL_exact, or PL_typed) into the bank."""
        if residue["chain"] != self.chain or residue["resnum"] not in self.positions:
            self.skipped["unmapped"] += 1
            return None
        pos = self.positions[residue["resnum"]]
        original, aa = seq1(residue["resname"]), hit.aa
        if self.sequence[pos] != original:
            raise ValueError("placement target does not match receptor sequence")
        if aa not in CANONICAL or aa == original:
            self.skipped["no_op_or_noncanonical"] += 1
            return None
        expected = {} if aa == "G" else {
            "CB": "C", **{name: state[0] for name, state in residue_atom_bond_state.get(aa, {}).items()}}
        names = list(hit.sidechain_names)
        if len(names) != len(expected) or set(names) != set(expected):
            self.skipped["incomplete_sidechain"] += 1
            return None
        coords = quantize_coordinates(hit.world_xyz)
        if coords.shape != (len(names), 3):
            raise ValueError("invalid unified hit sidechain coordinates")
        radii = [RADII[expected[name]] for name in names]
        is_combs = hit.source_channel == SOURCE_CHANNEL_COMBS
        source_type = "COMBS" if is_combs else "protein_ligand"
        prov = dict(hit.provenance)
        prov.setdefault("source_tier", hit.source_tier)
        prov.setdefault("source_channel", hit.source_channel)
        if hit.support_count is not None:
            prov.setdefault("support_count", hit.support_count)
        if hit.support_unit is not None:
            prov.setdefault("support_unit", hit.support_unit)
        obs_id = str(prov.get("observation_id", ""))
        cg_name = cg_label or prov.get("cg") or (
            "PL:" + str(prov.get("role_signature") or prov.get("chemistry_signature") or "")
        )
        map_key = cg_map_key or (
            f"COMBS_{obs_id}" if is_combs else f"PL_{hit.source_channel}_{prov.get('group_id', 0)}"
        )
        score = round(float(hit.c_score), 2) if (is_combs and hit.c_score is not None) else 0.0
        identity = (
            self.path.as_uri()
            + f"#chain_{self.chain}/res_{residue['resnum']:03d}_{residue['resname']}/"
            + f"{hit.source_channel}__{obs_id}"
        )
        placement = {
            "position": pos,
            "residue_number": residue["resnum"],
            "from": original,
            "to": aa,
            "cg": cg_name,
            "ligand_atoms": list(ligand_atoms if ligand_atoms is not None else prov.get("ligand_atoms", [])),
            "cg_map_key": map_key,
            "ligand_rmsd": round(float(hit.rmsd), 2) if is_combs else float(hit.rmsd),
            "template_c_score": score,
            "template": obs_id,
            "placement_path": identity,
            "designer_log": self.log,
            "provenance": prov,
        }
        return self._insert(placement, names, coords, radii, source_type)

    def register_direct_reference(self, context):
        self.traversal = {"stage": "direct_only", "complete": False, "width": 0}
        # A plain copy can retain positive aliases that need the source offsets.
        reference = (self.goal_reference or {}) if context is None else {"context": context}
        self.goal_reference = dict(reference, traversal=self.traversal)

    def finish_direct(self, context=None):
        """Expose Stage-0 flags without replacing copied, already measured masks."""
        if context is not None and self.reused_direct:
            previous = (self.goal_reference or {}).get("context")
            if previous and previous != context:
                raise ValueError("cached direct bank goal flags belong to a different context")
        self.register_direct_reference(context)
        self.db.execute("CREATE TABLE IF NOT EXISTS direct_goal_flags("
                        "path TEXT PRIMARY KEY,target_mask INTEGER,removal_mask INTEGER,"
                        "cavity_hit INTEGER,secondary_polar INTEGER,secondary_displacement INTEGER,"
                        "goal_only INTEGER,is_direct INTEGER) WITHOUT ROWID")
        self.db.execute("INSERT OR IGNORE INTO direct_goal_flags "
                        "SELECT path,0,0,0,0,0,0,1 FROM placements WHERE source_id<0")
        self.db.execute("CREATE VIEW IF NOT EXISTS goal_flags AS SELECT * FROM direct_goal_flags")

    def _validate_direct_identity(self, metadata):
        source = metadata.get("provenance") or {}
        if not source.get("structure_sha256") or source["structure_sha256"] != self.provenance.get("structure_sha256"):
            raise ValueError("cached direct bank belongs to a different parent structure")
        if metadata.get("coordinate_semantics") != COORDINATE_SEMANTICS:
            raise ValueError("cached direct bank coordinate semantics mismatch")
        if metadata.get("allowed_residue_numbers") != sorted(set(self.context["allowed_residue_numbers"])):
            raise ValueError("cached direct bank allowed-site domain mismatch")
        if not source.get("cg_map_sha256") or not source.get("database_fingerprint"):
            raise ValueError("cached direct bank missing retrieval fingerprints")
        # input_provenance contains only retrieval inputs, never expansion/page controls.
        current = json.loads(json.dumps(self.provenance, allow_nan=False))
        missing = object()
        for key in sorted(source.keys() | current.keys()):
            if source.get(key, missing) != current.get(key, missing):
                raise ValueError(f"cached direct bank retrieval mismatch: {key}")

    def copy_direct_from(self, source_bank_path):
        """Copy Stage-0 direct COMBS/PL placements and provenance from a cached compact bank."""
        if not self.compact:
            raise ValueError("copy_direct_from requires a compact PlacementBankSink")
        src_path = Path(source_bank_path).resolve()
        if not src_path.is_file():
            raise FileNotFoundError(f"cached direct bank not found: {src_path}")
        src = sqlite3.connect(src_path.as_uri() + "?mode=ro&immutable=1", uri=True)
        try:
            src_meta = {k: json.loads(v) for k, v in src.execute("SELECT key,value FROM metadata")}
            if src_meta.get("schema") != "astrolabe.vdm_ligand_placement_bank.v2":
                raise ValueError("cached direct bank must use compact v2 schema")
            self._validate_direct_identity(src_meta)
            src_sites = {pos: (chain, res, orig) for pos, chain, res, orig
                         in src.execute("SELECT pos,chain,residue,original FROM sites")}
            cur_sites = {pos: (self.chain, number, self.sequence[pos]) for number, pos in self.positions.items()}
            if src_sites != cur_sites:
                raise ValueError("cached direct bank site mapping does not match placement context")

            for aa, names_json, raw_radii in src.execute("SELECT aa,names,radii FROM aa_atoms"):
                names = json.loads(names_json)
                radii = np.frombuffer(raw_radii, dtype="<f8").copy()
                if aa not in self.compact_aa:
                    self.compact_aa[aa] = (names, radii)
                    self.db.execute("INSERT INTO aa_atoms VALUES(?,?,?)", (aa, names_json, raw_radii))
                elif self.compact_aa[aa][0] != names or not np.array_equal(self.compact_aa[aa][1], radii):
                    raise ValueError("cached direct bank AA atom layout mismatch")

            # Preserve normalized PL storage, including its lazy source_records view.
            tables = {name for name, in src.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            records = "source_records"
            if "pl_records" in tables:
                from .compact_pl import _sources
                _sources(self.db)
                records = "combs_records"
                for table in ("pl_parts", "pl_templates", "pl_locations", "pl_records"):
                    rows = src.execute(f"SELECT * FROM {table}")
                    params = ",".join("?" for _ in rows.description)
                    self.db.executemany(f"INSERT INTO {table} VALUES({params})", rows)
            self.db.executemany(f"INSERT INTO {records} VALUES(?,?)",
                                src.execute(f"SELECT source_id,details FROM {records} WHERE source_id<0"))
            self.db.executemany("INSERT INTO placements VALUES(?,?,?,?,?,?,?)", src.execute(
                "SELECT path,pos,residue,aa,score,coords,source_id FROM placements WHERE source_id<0"))
            self.db.executemany("INSERT INTO placement_sources VALUES(?,?)", src.execute(
                "SELECT s.path,s.source_id FROM placement_sources s JOIN placements p USING(path) "
                "WHERE p.source_id<0"))
            self.goal_reference = src_meta.get("goal_reference")
            self.reused_direct = True
            self.finish_direct()
            self.db.executemany("INSERT OR REPLACE INTO direct_goal_flags VALUES(?,?,?,?,?,?,?,?)", src.execute(
                "SELECT f.path,f.target_mask,f.removal_mask,f.cavity_hit,f.secondary_polar,"
                "f.secondary_displacement,f.goal_only,f.is_direct FROM goal_flags f "
                "JOIN placements p USING(path) WHERE p.source_id<0"))
            minimum, copied = self.db.execute("SELECT min(source_id),count(*) FROM source_records").fetchone()
            self.next_source_record = (minimum or 0) - 1
            aliases, = self.db.execute("SELECT count(*) FROM placement_sources").fetchone()
            self.count, = self.db.execute("SELECT count(*) FROM placements").fetchone()
            self.merged_geometry_matches = aliases - self.count
            for path, primary, sid, details in self.db.execute(
                    "SELECT p.path,p.source_id,s.source_id,r.details FROM placements p "
                    "JOIN placement_sources s USING(path) JOIN source_records r ON r.source_id=s.source_id"):
                parsed = json.loads(details)
                _, channel = classify_source_channel(parsed.get("cg"), parsed.get("cg_map_key"), parsed.get("provenance"))
                if channel != SOURCE_CHANNEL_COMBS:
                    self.pl_paths.add(path)
                if sid == primary:
                    self.source_counts["COMBS" if channel == SOURCE_CHANNEL_COMBS else "protein_ligand"] += 1
            return dict(copied_placements=self.count, copied_sources=copied,
                        copied_aliases=aliases, source_bank=str(src_path))
        finally:
            src.close()

    def _insert(self, placement, names, coords, radii, source_type):
        if self.compact:
            return self._insert_compact(placement, names, coords, radii, source_type)
        normalized = np.where(coords == 0., 0., coords)
        named = sorted(zip(names, normalized.tolist()))
        signature = hashlib.sha256(json.dumps(
            [placement["position"], placement["to"], named], separators=(",", ":"), allow_nan=False,
        ).encode()).hexdigest()
        prior = self.db.execute("SELECT path FROM geometries WHERE identity=?", (signature,)).fetchone()
        if prior is not None:
            # COMBS owns the template score regardless of which channel arrived first.
            if source_type == "COMBS":
                raw, = self.db.execute("SELECT atoms FROM placements WHERE path=?", prior).fetchone()
                previous = json.loads(raw)[0]
                if previous["cg"].startswith("PL:"):
                    primary = dict(placement, placement_path=prior[0])
                    atoms = json.dumps([primary, names, coords.tolist(), radii], allow_nan=False)
                    self.db.execute("UPDATE placements SET score=?,atoms=? WHERE path=?",
                                    (primary["template_c_score"], atoms, prior[0]))
                    self.source_counts["COMBS"] += 1
                    self.source_counts["protein_ligand"] -= 1
                    placement = previous
            support = dict(placement["provenance"], query_ligand_atoms=placement["ligand_atoms"],
                           query_cg=placement["cg"], ligand_rmsd=placement["ligand_rmsd"])
            self.db.execute("INSERT INTO geometry_matches(path,provenance) VALUES(?,?)",
                            (prior[0], json.dumps(support, allow_nan=False)))
            self.merged_geometry_matches += 1
            return prior[0]
        path = placement["placement_path"]
        self.db.execute("INSERT INTO placements VALUES(?,?,?,?,?,?)", (
            path, placement["position"], placement["residue_number"], placement["to"],
            placement["template_c_score"], json.dumps([placement, names, coords.tolist(), radii], allow_nan=False),
        ))
        self.db.execute("INSERT OR IGNORE INTO geometries VALUES(?,?)", (signature, path))
        self.count += 1
        self.source_counts[source_type] += 1
        return path

    def register_goal_reference(self, context, compiled):
        offset = 0
        offsets = {}
        for cg, info in sorted(compiled.manifest["cgs"].items()):
            offsets[cg] = dict(offset=offset, count=info["motifs"])
            offset += info["motifs"]
        self.traversal = None
        self.goal_offsets = {cg: info["offset"] for cg, info in offsets.items()}
        self.goal_reference = dict(context=context, cg_offsets=offsets,
            compiled_catalog=dict(path=str(compiled.directory), sha256=hashlib.sha256(
                (compiled.directory / "catalog.json").read_bytes()).hexdigest()),
            source_manifest_sha256=compiled.manifest["source_manifest_sha256"],
            positive_source_id="1 + cg offset + compiled motif ID")

    def _insert_compact(self, placement, names, coords, radii, source_type):
        aa = placement["to"]
        order = np.argsort(names)
        ordered_names = [names[i] for i in order]
        ordered_radii = np.asarray(radii, dtype="<f8")[order]
        coordinates = np.ascontiguousarray(
            quantize_coordinates(np.asarray(coords, dtype=np.float64).reshape(-1, 3)[order]),
            dtype="<f8",
        )
        if aa not in self.compact_aa:
            self.compact_aa[aa] = (ordered_names, ordered_radii)
            self.db.execute("INSERT INTO aa_atoms VALUES(?,?,?)",
                            (aa, json.dumps(ordered_names), ordered_radii.tobytes()))
        elif (self.compact_aa[aa][0] != ordered_names or
              not np.array_equal(self.compact_aa[aa][1], ordered_radii)):
            raise ValueError("canonical AA atom names or radii changed within one compact bank")
        signature = hashlib.sha256(coordinates.tobytes()).hexdigest()
        path = f"{self.chain}:{placement['residue_number']:08d}:{aa}:{signature}"
        if source_type == "protein_ligand":
            self.pl_paths.add(path)
        if source_type == "COMBS_goal":
            provenance = placement["provenance"]
            source_id = 1 + self.goal_offsets[provenance["source_cg"]] + provenance["compiled_motif_id"]
        else:
            source_id = self.next_source_record
            self.next_source_record -= 1
            details = dict(placement, placement_path=self.path.as_uri() + "#" + path)
            self.db.execute("INSERT INTO source_records VALUES(?,?)", (source_id, json.dumps(details, allow_nan=False)))
        prior = self.db.execute("SELECT 1 FROM placements WHERE path=?", (path,)).fetchone()
        if prior is None:
            self.db.execute("INSERT INTO placements VALUES(?,?,?,?,?,?,?)",
                            (path, placement["position"], placement["residue_number"], aa,
                             placement["template_c_score"], coordinates.tobytes(), source_id))
            self.count += 1
            self.source_counts[source_type] += 1
        else:
            self.merged_geometry_matches += 1
        self.db.execute("INSERT OR IGNORE INTO placement_sources VALUES(?,?)", (path, source_id))
        return path

    def materialize(self, path, *, resolve_pl_source=False):
        if self.compact:
            return materialize_compact(
                self.db, self.path, path, self.goal_reference, self.log,
                resolve_pl_source=resolve_pl_source,
            )
        raw, = self.db.execute("SELECT atoms FROM placements WHERE path=?", (path,)).fetchone()
        placement, names, coords, radii = json.loads(raw)
        if resolve_pl_source and isinstance(placement.get("provenance"), dict):
            from .pl_catalog import materialize_pl_source
            placement = dict(placement, provenance=materialize_pl_source(placement["provenance"]))
        return placement, names, np.asarray(coords).reshape(-1, 3), np.asarray(radii)

    def materialize_pl_source(self, path, *, strict=False):
        from .pl_catalog import resolve_bank_pl_source
        return resolve_bank_pl_source(self.db, path, self.compact, strict=strict)


def materialize_compact(db, bank_path, path, goal_reference, designer_log, *, resolve_pl_source=False):
    """Return the existing four-tuple from one v2 internal path key.

    The caller reuses the SQLite connection. Source arrays are referenced for
    provenance only: stored consumed coordinates need no refitting.
    """
    position, number, aa, score, raw_coords, source_id = db.execute(
        "SELECT pos,residue,aa,score,coords,source_id FROM placements WHERE path=?", (path,)).fetchone()
    names_json, raw_radii = db.execute("SELECT names,radii FROM aa_atoms WHERE aa=?", (aa,)).fetchone()
    names = json.loads(names_json)
    coordinates = np.frombuffer(raw_coords, dtype="<f8").reshape(len(names), 3)
    radii = np.frombuffer(raw_radii, dtype="<f8")
    chain, _number, original = db.execute("SELECT chain,residue,original FROM sites WHERE pos=?", (position,)).fetchone()
    uri = Path(bank_path).resolve().as_uri() + "#" + path
    if source_id < 0:
        raw, = db.execute("SELECT details FROM source_records WHERE source_id=?", (source_id,)).fetchone()
        placement = dict(json.loads(raw), placement_path=uri)
        if resolve_pl_source and isinstance(placement.get("provenance"), dict):
            from .pl_catalog import materialize_pl_source
            placement["provenance"] = materialize_pl_source(placement["provenance"])
    else:
        cg, info = next((cg, info) for cg, info in goal_reference["cg_offsets"].items()
                        if info["offset"] <= source_id - 1 < info["offset"] + info["count"])
        motif_id = source_id - 1 - info["offset"]
        context = goal_reference["context"]
        placement = dict(position=position, residue_number=number, **{"from": original}, to=aa,
                         cg=cg, ligand_atoms=[], cg_map_key="goal",
                         ligand_rmsd=0., template_c_score=score, template=f"COMBS:{cg}:{motif_id}",
                         placement_path=uri, designer_log=designer_log,
                         provenance=dict(source_type="COMBS", source_tier="goal_conformer",
                           source_channel="COMBS_goal", score_domain="unscored_goal", sampling_prior=0.,
                           search_channel="goal_conformer", source_cg=cg, compiled_motif_id=motif_id,
                           library_fingerprint=goal_reference["source_manifest_sha256"],
                           goal_context_sha256=context["context_sha256"], actual_hydrogen_bond_verified=False,
                           ligand_rmsd_semantics="not_applicable; zero is a legacy schema placeholder",
                           relations="placement_sources, goal_matches, goal_flags",
                           source_provenance=dict(bank=str(Path(bank_path).resolve()),
                                                  table="placement_sources", path=path)))
    return placement, names, coordinates, radii


def selected_cg_entries(cg_map, max_cgs):
    """Stable sorting preserves mapping order within each CG name before capping."""
    return sorted(cg_map.items(), key=lambda item: item[1]["cg"])[:max_cgs]


def input_provenance(structure_path, database_path, cg_map, compiled_catalog=None, unified_catalog=None,
                     config=None, max_cgs=None):
    root = Path(__file__).parent
    # Unified retrieval uses only the unified arrays. The optional compiled
    # catalog and raw root belong to expansion, bound by register_goal_reference.
    if unified_catalog is not None:
        compiled_catalog = database_path = None
    # Metadata inventory is explicitly identified; corpus contents stay immutable
    # under the external run binding, which owns its content fingerprint.
    inventory = []
    if database_path:
        for path in sorted(Path(database_path).rglob("*")):
            if path.is_file() and (".parquet" in path.name or path.suffix == ".feather"):
                stat = path.stat()
                inventory.append((str(path.relative_to(database_path)), stat.st_size, stat.st_mtime_ns))
    result = {"source_sha256": source_digest(root.parent),
            "structure_sha256": hashlib.sha256(Path(structure_path).read_bytes()).hexdigest(),
            "cg_map_sha256": hashlib.sha256(json.dumps(
                {"max_cgs": max_cgs, "entries": selected_cg_entries(cg_map, max_cgs)},
                sort_keys=True).encode()).hexdigest(),
            "database_path": str(Path(database_path).resolve()) if database_path else None,
            "database_fingerprint_kind": "relative-path-size-mtime-ns-inventory",
            "database_fingerprint": hashlib.sha256(json.dumps(inventory).encode()).hexdigest(),
            "database_files": len(inventory)}
    if compiled_catalog is not None:
        result["compiled_catalog_sha256"] = hashlib.sha256(
            (compiled_catalog.directory / "catalog.json").read_bytes()).hexdigest()
        result["database_fingerprint"] = compiled_catalog.manifest["source_manifest_sha256"]
        result["database_fingerprint_kind"] = "compiled-source-content-manifest-sha256"
    if unified_catalog is not None:
        result["unified_catalog_sha256"] = unified_catalog.manifest_sha256
        result["database_fingerprint"] = unified_catalog.manifest_sha256
        result["database_fingerprint_kind"] = "unified-catalog-manifest-sha256"
    if config is not None:
        for key, filename in (("pl_catalog", "build.json"), ("compiled_pl_catalog", "catalog.json"),
                              ("pl_query_groups", None)):
            path = getattr(config, key, None)
            if path:
                result[key + "_sha256"] = file_sha256(Path(path) / filename if filename else path)
        for key in ("source_channels", "pl_backbone_gate", "pl_frame_rmsd", "cg_rmsd_threshold",
                    "indexed_backbone_gate", "backbone_gating", "backbone_phi_psi_tol_deg",
                    "backbone_use_dssp", "use_hbond_only", "allowed_aa_types", "ligand_expr",
                    "protein_expr", "interface_distance"):
            result[key] = getattr(config, key, None)
        eligible = getattr(config, "eligible_residues_per_cg", None) or {}
        result["eligible_sites_by_cg"] = {
            str(key): sorted((row["chain"], int(row["pdb_num"])) for row in rows)
            for key, rows in eligible.items()
        }
        result.update(typed_tolerances=config.pl_typed_tolerances, max_cgs=max_cgs,
                      max_residues=config.debug_max_residues if config.debug_mode else None,
                      pl_site_domain="allowed" if config.goal_context_path else "interface")
    return result
