"""Collocate the five hot conformer columns in one source-bound read-only mapping."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from . import compile_conformers, native_cache
from .compiled_catalog import sha256


COLUMNS = ("motif_ids", "coords", "phi", "psi", "dssp")
FORMAT = "combs-conformer-lookup-v1"


def bundle_path(source):
    return source.with_name(source.name + "-packed")


def ideal_frame(install=False):
    """Load the exact COMBS frame without importing pandas for a nine-number array."""
    root = Path(__file__).parent
    source = root / "rvrsprot_gpu/constants/ideal_alanine_bb_only.pkl"
    path = native_cache() / ("frame-" + sha256(source) + ".npy")
    if not install and path.is_file():
        return np.load(path, allow_pickle=False)
    from .rvrsprot_gpu.basic.constant import ideal_ala_coords
    if install:
        from tempfile import TemporaryDirectory
        path.parent.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as build:
            temporary = Path(build) / path.name
            np.save(temporary, ideal_ala_coords, allow_pickle=False)
            temporary.replace(path)
    return ideal_ala_coords


def pack(source):
    from .native_kernels import load_kernel
    load_kernel("goal")
    ideal_frame(install=True)
    started = perf_counter()
    catalog = source / "conformers.json"
    manifest = json.loads(catalog.read_text())
    if manifest["format"] != compile_conformers.FORMAT:
        raise ValueError("Unknown source conformer format")
    files = {item["file"]: item for item in manifest["files"]}
    output = bundle_path(source)
    temporary = output.with_name(output.name + ".building")
    if output.exists():
        raise FileExistsError(output)
    temporary.mkdir()
    data = temporary / "columns.bin"
    layout = {}
    with data.open("xb") as stream:
        for group in sorted(manifest["groups"], key=lambda g: (g["aa"], g["cg"])):
            name = group["directory"]
            columns = layout[name] = {}
            for column in COLUMNS:
                filename = f"{name}/{column}.npy"
                item = files[filename]
                raw = (source / filename).read_bytes()
                if hashlib.sha256(raw).hexdigest() != item["sha256"]:
                    raise ValueError("Conformer array changed: " + filename)
                array = np.load(BytesIO(raw), allow_pickle=False)
                if list(array.shape) != item["shape"] or str(array.dtype) != item["dtype"]:
                    raise ValueError("Mismatched conformer array metadata")
                stream.write(bytes((-stream.tell()) % 64))
                columns[column] = [stream.tell(), array.dtype.str, array.shape]
                stream.write(array.tobytes(order="C"))
            if len(layout) % 50 == 0:
                print(len(layout), stream.tell(), perf_counter() - started, flush=True)
    stat = data.stat()
    receipt = dict(format=FORMAT, source_sha256=sha256(catalog), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns,
                   sha256=sha256(data), groups=len(layout), arrays=len(layout)*len(COLUMNS))
    index = temporary / "lookup.json"
    index.write_text(json.dumps(dict(receipt, layout=layout), sort_keys=True))
    data.chmod(0o444)
    index.chmod(0o444)
    temporary.rename(output)
    print(json.dumps(dict(receipt, seconds=perf_counter()-started)), flush=True)


class PackedConformers:
    def __init__(self, directory, reference, compiled):
        self.directory = directory
        index = directory / "lookup.json"
        receipt = json.loads(index.read_text())
        self.manifest = json.loads((Path(reference["path"]) / "conformers.json").read_text())
        if (receipt["format"] != FORMAT or receipt["source_sha256"] != reference["sha256"] or
                self.manifest["format"] != compile_conformers.FORMAT or
                self.manifest["compiler_sha256"] != sha256(compile_conformers.__file__) or
                self.manifest["source_manifest_sha256"] != compiled.manifest["source_manifest_sha256"] or
                self.manifest["atom_store_sha256"] != compile_conformers.atom_store_identity(compiled)):
            raise ValueError("The packed lookup belongs to a different conformer inventory")
        data = directory / "columns.bin"
        stat = data.stat()
        if (stat.st_size, stat.st_mtime_ns) != (receipt["bytes"], receipt["mtime_ns"]):
            raise ValueError("Immutable packed conformer bytes changed")
        self.buffer = np.memmap(data, dtype=np.uint8, mode="r")
        self.layout = receipt["layout"]
        self.lookup = dict(path=str(index), sha256=sha256(index), columns_sha256=receipt["sha256"])

    def arrays(self, group):
        return {key: np.ndarray(shape, dtype=dtype, buffer=self.buffer, offset=offset)
                for key, (offset, dtype, shape) in self.layout[group["directory"]].items()}


def query_catalog(reference, compiled):
    """load_goal_context has already verified the original manifest digest."""
    source = Path(reference["path"]).resolve()
    directory = bundle_path(source)
    if directory.exists():
        return PackedConformers(directory, reference, compiled)
    return compile_conformers.ConformerCatalog(source, compiled)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--conformers", type=Path, required=True)
    args = parser.parse_args()
    pack(args.conformers.resolve())
