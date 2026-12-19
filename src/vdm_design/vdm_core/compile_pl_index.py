"""Compile immutable, source-complete PL shards into exact query arrays."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
from time import perf_counter

import numpy as np

from . import file_sha256 as sha256


FORMAT = "vdm.pl-descriptors.v1"
ROW = np.dtype([("obs", "<u4"), ("frame", "<i4")])
ID = np.dtype([("key", "V32"), ("part", "<u4")])


def _extract(task):
    source, archive, digest, snapshot, publish = task
    if (publish or not archive.exists()) and sha256(source) != digest:
        raise ValueError("PL source bytes changed before compilation: " + str(source))
    if archive.exists():
        with np.load(archive, allow_pickle=False) as part:
            if str(part["format"]) != FORMAT or str(part["source_sha256"]) != digest:
                raise ValueError("PL descriptor archive metadata mismatch")
        return "reused", source.name
    groups = {}
    ids, pdbs, aas = {}, [], []
    with closing(sqlite3.connect(source.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        db.execute("PRAGMA mmap_size=1073741824")
        metadata = dict(db.execute("SELECT * FROM metadata"))
        if metadata["snapshot_id"] != snapshot or metadata["complete"] != "true":
            raise ValueError("PL source is incomplete or belongs to another snapshot")
        for key, signature, aa, blob, pdb in db.execute(
                "SELECT observation_id,chemistry_signature,aa,fragment_xyz,json_extract(source,'$.pdb_id') "
                "FROM observations"):
            idx = len(ids)
            ids[key] = idx
            pdbs.append(pdb)
            aas.append(aa)
            groups.setdefault("e" + signature, []).append((idx, -1, blob))
        for key, frame, signature, blob in db.execute(
                "SELECT observation_id,frame_id,role_signature,descriptor_xyz FROM role_frames"):
            groups.setdefault("r" + signature, []).append((ids[key], frame, blob))
    keys = sorted(groups)
    counts, widths, xyz, rows = [], [], [], []
    for name in keys:
        items = groups.pop(name)
        width = len(items[0][2])
        if not width or width % 12 or any(len(blob) != width for _, _, blob in items):
            raise ValueError("PL signature changed coordinate dimensionality")
        counts.append(len(items))
        widths.append(width // 4)
        xyz.append(b"".join(blob for _, _, blob in items))
        rows.extend((obs, frame) for obs, frame, _ in items)
    if any(len(aa) != 1 for aa in aas) or any(len(pdb) > 12 for pdb in pdbs):
        raise ValueError("PL identity exceeds the descriptor field width")
    raw = b"".join(bytes.fromhex(key) for key in ids)
    if len(raw) != len(ids) * 32:
        raise ValueError("PL observation identifiers must be SHA-256")
    temporary = archive.with_suffix(".building")
    with temporary.open("xb") as stream:
        np.savez(stream, format=FORMAT, source_sha256=digest, keys=np.asarray(keys, dtype="S65"),
                 counts=np.asarray(counts, dtype="<u4"), widths=np.asarray(widths, dtype="<u4"),
                 xyz=np.frombuffer(b"".join(xyz), dtype="<f4"), rows=np.asarray(rows, dtype=ROW),
                 obs=np.frombuffer(raw, dtype="V32"), aa=np.asarray(aas, dtype="S1"),
                 pdb=np.asarray(pdbs, dtype="S12"))
    temporary.replace(archive)
    return "compiled", source.name


def compile_parts(catalog, output, workers, publish=False):
    build = json.loads((catalog / "build.json").read_text())
    if build["schema"] != "protein-ligand-contact-v1":
        raise ValueError("Unexpected PL source schema")
    parts = output / "parts"
    parts.mkdir(exist_ok=True, parents=True)
    tasks = [(catalog / item["file"], parts / (item["sha256"] + ".npz"), item["sha256"],
              build["snapshot_id"], publish) for item in build["parts"]]
    started = perf_counter()
    compiled = reused = 0
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for outcome, filename in executor.map(_extract, tasks):
            compiled += int(outcome == "compiled")
            reused += int(outcome == "reused")
            if (compiled + reused) % 20 == 0:
                print(json.dumps(dict(last=filename, seconds=perf_counter()-started, compiled=compiled,
                                      reused=reused, total=len(tasks))), flush=True)
    print(json.dumps(dict(phase="shard_archives", compiled=compiled, reused=reused, observed_parts=len(tasks),
                          source_status=build["status"], seconds=perf_counter()-started)), flush=True)
    return build


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pl_catalog", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--stage", choices=("parts", "publish"), required=True)
    args = parser.parse_args()
    build = compile_parts(args.pl_catalog, args.output, args.workers, args.stage == "publish")
    if args.stage == "publish":
        from .native_kernels import load_kernel
        load_kernel("descriptor")
        from .pl_spatial import publish
        from .pl_geometry import prepare
        prepare(args.pl_catalog, args.output, build, args.workers)
        publish(args.pl_catalog, args.output, build, ROW, ID, FORMAT)
