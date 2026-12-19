"""Complete PL descriptor index, sorted by chemical signature and spatial cell."""
from collections import defaultdict
import json
import hashlib
import os
import sqlite3
from contextlib import closing
from tempfile import TemporaryDirectory
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np

from . import file_sha256 as sha256
from . import native_cache


CELL = .5
CHANNELS = {"e": "exact_radius2", "r": "typed_contact_frame"}


def cell_code(cells):
    shifted = cells.astype(np.int64) + 2**20
    if np.any((shifted < 0) | (shifted >= 2**21)):
        raise ValueError("PL coordinates outside the spatial index domain")
    return (shifted[:, 0] << 42) + (shifted[:, 1] << 21) + shifted[:, 2]


def publish(catalog, output, build, row_type, id_type, fmt):
    if build["status"] not in ("complete", "complete_with_source_failures"):
        raise ValueError("The PL descriptor index requires a terminal source inventory")
    if build["planned_sources"] != build["completed_sources"]:
        raise ValueError("The PL descriptor source inventory does not reconcile")
    manifest = output / "catalog.json"
    if manifest.exists():
        raise FileExistsError(manifest)
    started = perf_counter()
    entries = {}
    archives = []
    total = 0
    for part in build["parts"]:
        archive = output / "parts" / (part["sha256"] + ".npz")
        with np.load(archive, allow_pickle=False) as data:
            keys, widths, counts = data["keys"], data["widths"], data["counts"]
            for key, width, count in zip(keys, widths.tolist(), counts.tolist()):
                entry = entries.setdefault(key.decode(), dict(width=width, count=0, cursor=0))
                if width != entry["width"]:
                    raise ValueError("PL descriptor dimensionality mismatch across source shards")
                entry["count"] += count
            total += len(data["obs"])
        archives.append(archive)
    if total != build["completed_observations"]:
        raise ValueError("PL descriptor observations do not reconcile")
    row_length = xyz_length = 0
    for entry in entries.values():
        entry["row_start"], entry["xyz_start"] = row_length, xyz_length
        row_length += entry["count"]
        xyz_length += entry["count"] * entry["width"]
    if total > np.iinfo(np.uint32).max:
        raise OverflowError("Too many PL source observations for the index")
    observations = np.empty(total, dtype=id_type)
    rows = np.empty(row_length, dtype=row_type)
    coordinates = np.empty(xyz_length, dtype="<f4")
    support = np.empty(total, dtype="<u4")
    pdb_index = {}
    base = 0
    for part_number, archive in enumerate(archives):
        with np.load(archive, allow_pickle=False) as data:
            keys, counts = data["keys"], data["counts"]
            local_rows, xyz = data["rows"], data["xyz"]
            local_rows["obs"] += base
            begin = at = 0
            for key, count in zip(keys, counts.tolist()):
                entry = entries[key.decode()]
                i = entry["row_start"] + entry["cursor"]
                j = entry["xyz_start"] + entry["cursor"] * entry["width"]
                size = count * entry["width"]
                rows[i:i+count] = local_rows[begin:begin+count]
                coordinates[j:j+size] = xyz[at:at+size]
                begin += count
                at += size
                entry["cursor"] += count
            ids = data["obs"]
            observations["key"][base:base+len(ids)] = ids
            observations["part"][base:base+len(ids)] = part_number
            codes = np.fromiter((pdb_index.setdefault(k, len(pdb_index)) for k in data["pdb"]),
                                dtype=np.uint32, count=len(ids))
            if len(pdb_index) > 2**24:
                raise OverflowError("PL PDB code inventory exceeded the support field")
            support[base:base+len(ids)] = (codes << 8) + data["aa"].view(np.uint8)
            base += len(ids)
        if part_number % 50 == 0:
            print(json.dumps(dict(phase="assemble", parts=part_number+1, seconds=perf_counter()-started)), flush=True)
    cells = []
    cell_count = 0
    for key, entry in entries.items():
        if entry.pop("cursor") != entry["count"]:
            raise ValueError("Incomplete PL descriptor coverage")
        i, j, count, width = entry["row_start"], entry["xyz_start"], entry["count"], entry["width"]
        records = rows[i:i+count]
        coords = coordinates[j:j+count*width].reshape(count, width)
        if not np.isfinite(coords).all():
            raise ValueError("Nonfinite PL descriptor")
        # By Cauchy-Schwarz the distance between descriptor centroids is
        # bounded by the complete RMSD, independently of descriptor width.
        centers = coords.reshape(count, width // 3, 3).mean(axis=1, dtype=np.float64)
        codes = cell_code(np.floor(centers / CELL))
        del centers
        order = np.argsort(codes, kind="stable")
        coords[:] = coords[order]
        records[:] = records[order]
        codes = codes[order]
        begin = np.flatnonzero(np.r_[True, codes[1:] != codes[:-1]])
        cells.append(np.column_stack([codes[begin], begin, np.r_[begin[1:], len(codes)]]))
        entry.update(cell_start=cell_count, cell_count=len(begin))
        cell_count += len(begin)
        identities = np.unique(support[records["obs"]])
        aas, counts = np.unique(identities & 255, return_counts=True)
        entry["support"] = {chr(aa): int(n) for aa, n in zip(aas, counts)}
    arrays = dict(observations=observations, rows=rows, coordinates=coordinates, cells=np.concatenate(cells))
    from .pl_geometry import assemble
    layouts, geometry = assemble(archives, output, observations)
    arrays.update(geometry)
    files = {}
    for name, array in arrays.items():
        path = output / (name + ".npy")
        np.save(path, array, allow_pickle=False)
        stat = path.stat()
        files[name] = dict(bytes=stat.st_size, mtime_ns=stat.st_mtime_ns, sha256=sha256(path))
    result = dict(format=fmt, build_sha256=sha256(catalog / "build.json"),
                  snapshot_id=build["snapshot_id"], compiler_id=build["compiler_id"],
                  parts=build["parts"], entries=entries, observations=total, descriptors=row_length,
                  typed_frames=sum(e["count"] for k, e in entries.items() if k.startswith("r")),
                  exact_fragments=sum(e["count"] for k, e in entries.items() if k.startswith("e")),
                  source_count=build["completed_sources"], files=files, cell_size_A=CELL, projection="centroid",
                  channels=CHANNELS, sidechain_layouts=layouts, sort_seconds=perf_counter()-started)
    if result["exact_fragments"] != total or result["typed_frames"] != build["counts"]["role_frame_rows"]:
        raise ValueError("PL descriptor channel counts differ from source receipts")
    temporary = manifest.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(manifest)
    _manifest(manifest.read_bytes(), ())
    print(json.dumps({k: v for k, v in result.items() if k not in ("parts", "entries", "files", "sidechain_layouts")}), flush=True)


@lru_cache(maxsize=2)
def _manifest(raw, signatures=None):
    """Index all family metadata once per immutable catalog, fetch requested keys on demand."""
    key = hashlib.sha256(raw).hexdigest()
    file = native_cache() / f"pl-v1-{key}.sqlite"
    if signatures is None:
        return json.loads(raw), key
    if not file.exists():
        metadata = json.loads(raw)
        if not os.access(file.parent, os.W_OK):
            return metadata, key
        entries = metadata.pop("entries")
        with TemporaryDirectory(dir=file.parent) as tmp:
            temp = Path(tmp) / file.name
            with closing(sqlite3.connect(str(temp))) as db, db:
                db.execute("PRAGMA cache_size=-65536")
                db.execute("PRAGMA page_size=32768")
                db.execute("PRAGMA journal_mode=MEMORY")
                db.execute("CREATE TABLE families(key TEXT PRIMARY KEY, data TEXT) WITHOUT ROWID")
                db.execute("INSERT INTO families VALUES('',?)", (json.dumps(metadata),))
                db.executemany("INSERT INTO families VALUES(?,?)",
                               ((k, json.dumps(v)) for k, v in entries.items()))
            temp.replace(file)
    with closing(sqlite3.connect(file.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        get = "SELECT data FROM families WHERE key=?"
        metadata = json.loads(db.execute(get, ("",)).fetchone()[0])
        metadata["entries"] = {k: json.loads(row[0]) for k in signatures for row in db.execute(get, (k,))}
    return metadata, key


@lru_cache(maxsize=7)
def _mapped(path, sha256, mtime, inode):
    return np.load(path, mmap_mode="r", allow_pickle=False)


class SpatialPL:
    def __init__(self, directory, source, build, fmt, signatures=None):
        directory = Path(directory)
        self.manifest, self.manifest_sha = _manifest((directory / "catalog.json").read_bytes(), signatures)
        projection = self.manifest.get("projection", "first_point")
        self.centroid = projection == "centroid"
        self.cell_size = self.manifest["cell_size_A"]
        if (self.manifest["format"] != fmt or
                (projection, self.cell_size) not in (("first_point", 2.), ("centroid", CELL)) or
                self.manifest["build_sha256"] != sha256(source / "build.json") or
                self.manifest["parts"] != build["parts"] or self.manifest["snapshot_id"] != build["snapshot_id"]):
            raise ValueError("Compiled PL index does not correspond to these source shards")
        for name, reference in self.manifest["files"].items():
            path = directory / (name + ".npy")
            stat = path.stat()
            if (stat.st_size, stat.st_mtime_ns) != (reference["bytes"], reference["mtime_ns"]):
                raise ValueError("Compiled immutable PL array metadata changed")
            setattr(self, name, _mapped(path, reference["sha256"], stat.st_mtime_ns, stat.st_ino))
        self.counters = defaultdict(int)

    def sidechain(self, oid):
        aa, names = self.manifest["sidechain_layouts"][int(self.sidechain_types[oid])]
        begin, end = self.sidechain_offsets[oid:oid+2]
        return aa, names, self.sidechain_xyz[int(begin):int(end)].reshape(-1, 3)
