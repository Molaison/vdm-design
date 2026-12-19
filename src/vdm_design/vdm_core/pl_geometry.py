"""Pack original float32 PL sidechains by descriptor observation ID."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
from time import perf_counter

import numpy as np
from .compiled_catalog import sha256


def extract(task):
    source, descriptors, output, digest, verify = task
    target = output / descriptors.name
    if target.exists():
        return 0
    if verify and sha256(source) != digest:
        raise ValueError("PL source bytes changed before sidechain packing")
    with np.load(descriptors, allow_pickle=False) as archive:
        ids = archive["obs"]
    by_id = {}
    with closing(sqlite3.connect(source.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        db.execute("PRAGMA mmap_size=1073741824")
        for key, aa, names, xyz in db.execute(
                "SELECT observation_id, aa, sidechain_names, sidechain_xyz FROM observations"):
            by_id[bytes.fromhex(key)] = aa, names, xyz
    if len(by_id) != len(ids):
        raise ValueError("PL packing must preserve all observation identities")
    types, codes, blocks = {}, [], []
    for key in ids:
        aa, names, xyz = by_id[key.tobytes()]
        code = types.setdefault((aa, names), len(types))
        codes.append(code)
        blocks.append(xyz)
    labels = [[aa, json.loads(names)] for aa, names in types]
    lengths = np.asarray([len(names) * 12 for aa, names in labels], dtype=np.uint32)
    codes = np.asarray(codes, dtype=np.uint32)
    if not np.array_equal(lengths[codes], [len(block) for block in blocks]):
        raise ValueError("PL sidechain names and float32 atom counts disagree")
    tmp = target.with_suffix(".building")
    with tmp.open("xb") as fh:
        np.savez(fh, labels=json.dumps(labels), codes=codes,
                 obs_sha256=hashlib.sha256(ids.tobytes()).hexdigest(), source_sha256=digest,
                 xyz=np.frombuffer(b"".join(blocks), dtype="<f4"))
    tmp.replace(target)
    return len(ids)


def prepare(catalog, output, build, workers, staging=False):
    """An incremental scan can run on already-sealed descriptor shards."""
    root = output / "geometry"
    root.mkdir(exist_ok=True)
    tasks = []
    for part in build["parts"]:
        digest = part["sha256"]
        descriptor = output / "parts" / (digest + ".npz")
        if staging and not descriptor.exists():
            continue
        tasks.append((catalog / part["file"], descriptor, root, digest, staging))
    started = perf_counter()
    total = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, added in enumerate(pool.map(extract, tasks), 1):
            total += added
            if i % 50 == 0 or i == len(tasks):
                print(json.dumps(dict(phase="sidechains", parts=i, total=len(tasks), added=total,
                                      seconds=perf_counter() - started)), flush=True)


def assemble(archives, output, observations):
    labels = {}
    ordinal = 0
    codes = np.empty(len(observations), dtype="<u4")
    blocks = []
    for descriptor in archives:
        with np.load(output / "geometry" / descriptor.name, allow_pickle=False) as archive:
            keys = json.loads(str(archive["labels"]))
            mapping = np.asarray([labels.setdefault((aa, tuple(names)), len(labels))
                                  for aa, names in keys], dtype="<u4")
            local = archive["codes"]
            end = ordinal + len(local)
            ids = observations["key"][ordinal:end]
            if (str(archive["source_sha256"]) != descriptor.stem or
                    str(archive["obs_sha256"]) != hashlib.sha256(ids.tobytes()).hexdigest()):
                raise ValueError("PL sidechain inventory changed relative to the descriptor rows")
            codes[ordinal:end] = mapping[local]
            ordinal = end
            blocks.append(archive["xyz"])
    sizes = np.asarray([len(names) * 3 for aa, names in labels], dtype=np.uint32)
    starts = np.empty(len(codes) + 1, dtype="<u8")
    starts[0] = 0
    np.cumsum(sizes[codes], dtype=np.uint64, out=starts[1:])
    xyz = np.concatenate(blocks)
    if ordinal != len(observations) or starts[-1] != len(xyz) or not np.isfinite(xyz).all():
        raise ValueError("Incomplete PL placement geometry")
    return list(labels), dict(sidechain_types=codes, sidechain_offsets=starts, sidechain_xyz=xyz)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pl_catalog", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    prepare(args.pl_catalog, args.output, json.loads((args.pl_catalog / "build.json").read_text()),
            args.workers, staging=True)
