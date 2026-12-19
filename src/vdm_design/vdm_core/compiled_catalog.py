"""Immutable, content-fingerprinted COMBS arrays and lazy motif atom slices."""
import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "POLARS_MAX_THREADS"):
    os.environ.setdefault(_name, "4")
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import polars as pl

FORMAT = "combs-immutable-arrays-v1"
KEYS = ["CG", "rota", "probe_name"]
TEXT_COLUMNS = ["name", "resname", "chain", "dssp"]
NUMERIC_COLUMNS = ["resnum", "phi", "psi", "hbond"]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compiler_fingerprint():
    root = Path(__file__).parent
    files = [Path(__file__), root / "fast_vdm_loader_polars.py",
             root / "rvrsprot_gpu/combs/__search_cg_vdms_polars.py",
             root / "rvrsprot_gpu/basic/constant.py",
             root / "rvrsprot_gpu/constants/ideal_alanine_bb_only.pkl"]
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def schema_key(mapping):
    return hashlib.sha256(json.dumps(
        [mapping["represent_name"], mapping["correspond_resname"], mapping["correspond_names"]],
        separators=(",", ":"),
    ).encode()).hexdigest()


def _save(path, values):
    np.save(path, np.asarray(values), allow_pickle=False)


def _compile_cg(frame, directory, mappings, extract):
    directory.mkdir()
    # Stable sorting retains original within-motif atom order and first score.
    ordered = frame.sort(KEYS, maintain_order=True)
    groups = ordered.group_by(KEYS, maintain_order=True).agg(
        pl.len().alias("atom_count"), pl.col("C_score_bb_ind").first().alias("score"),
    ).with_row_index("motif_id")
    _save(directory / "offsets.npy", np.r_[0, np.cumsum(groups["atom_count"].to_numpy(), dtype=np.int64)])
    for name in ["CG", "rota", "score"]:
        _save(directory / (name + ".npy"), groups[name].to_numpy())
    center_aa = ordered.filter((pl.col("chain") == "X") & (pl.col("resnum") == 10)).group_by(
        KEYS, maintain_order=True).agg(pl.col("resname").first().alias("central_aa"))
    central = groups.select(KEYS).join(center_aa, on=KEYS, how="left", maintain_order="left")
    _save(directory / "central_aa.npy", np.asarray(central["central_aa"].fill_null("").to_list(), dtype="U3"))
    probe = groups["probe_name"].cast(pl.String).rechunk().to_arrow()
    buffers = probe.buffers()
    offsets_dtype = np.int64 if str(probe.type) == "large_string" else np.int32
    _save(directory / "probe_offsets.npy", np.frombuffer(buffers[1], dtype=offsets_dtype))
    (directory / "probe_bytes.bin").write_bytes(bytes(buffers[2]))
    _save(directory / "coords.npy", np.ascontiguousarray(ordered.select(["c_x", "c_y", "c_z"]).to_numpy()))
    dictionaries = {}
    for name in TEXT_COLUMNS:
        encoded = ordered[name].cast(pl.String).fill_null("").cast(pl.Categorical)
        dictionaries[name] = encoded.cat.get_categories().to_list()
        _save(directory / (name + ".npy"), encoded.to_physical().to_numpy())
    for name in NUMERIC_COLUMNS:
        series = ordered[name]
        if name == "hbond":
            series = series.fill_null(False).cast(pl.Boolean)
        elif series.dtype == pl.Null:
            series = series.cast(pl.Float64)
        _save(directory / (name + ".npy"), series.to_numpy())
    (directory / "dictionaries.json").write_text(json.dumps(dictionaries))
    schemas = {}
    for mapping in mappings:
        key = schema_key(mapping)
        if key in schemas:
            continue
        labels, coords = extract(frame, mapping["represent_name"], mapping["correspond_resname"],
                                 mapping["correspond_names"])
        motif_ids = labels.join(groups.select(KEYS + ["motif_id"]), on=KEYS, how="left",
                                maintain_order="left")["motif_id"]
        if motif_ids.null_count():
            raise ValueError("descriptor labels do not resolve to complete motif store")
        _save(directory / (key + ".descriptors.npy"), np.ascontiguousarray(
            np.asarray(coords, dtype=np.float64).reshape(len(labels), len(mapping["correspond_names"]), 3)))
        _save(directory / (key + ".motif_ids.npy"), motif_ids.to_numpy())
        schemas[key] = {"count": len(labels), "represent_name": mapping["represent_name"],
                        "correspond_resname": mapping["correspond_resname"],
                        "correspond_names": mapping["correspond_names"]}
    return {"rows": len(frame), "motifs": len(groups), "schemas": schemas}


def compile_catalog(database_path, cg_map_path, output):
    from .fast_vdm_loader_polars import load_vdm_data_polars
    from .rvrsprot_gpu.combs.__search_cg_vdms_polars import get_vdm_labels_coords_polars
    started = time.perf_counter()
    database, output = Path(database_path).resolve(), Path(output).resolve()
    temporary = output.with_name(output.name + ".building")
    if output.exists() or temporary.exists():
        raise FileExistsError("compilation requires a new catalog directory")
    temporary.mkdir(parents=True)
    mappings = list(json.loads(Path(cg_map_path).read_text()).values())
    sources = []
    for path in sorted(database.rglob("*")):
        if path.is_file() and (".parquet" in path.name or path.suffix == ".feather"):
            stat = path.stat()
            sources.append({"file": str(path.relative_to(database)), "bytes": stat.st_size,
                            "mtime_ns": stat.st_mtime_ns, "sha256": sha256(path)})
    (temporary / "source_manifest.json").write_text(json.dumps(sources, indent=2))
    manifest = {"format": FORMAT, "compiler_sha256": compiler_fingerprint(),
                "source_root": str(database), "source_files": len(sources),
                "source_bytes": sum(item["bytes"] for item in sources),
                "source_manifest_sha256": sha256(temporary / "source_manifest.json"),
                "atom_map_sha256": sha256(cg_map_path), "cgs": {},
                "coordinate_frame": "COMBS ideal-alanine N/CA/C fit", "units": "angstrom"}
    for cg_name in sorted({Path(item["file"]).parts[0] for item in sources}):
        stamp = time.perf_counter()
        frame = load_vdm_data_polars(str(database), cg_name, None, use_columns_only=True,
                                    use_lazy=True, hbond_only=False)
        manifest["cgs"][cg_name] = _compile_cg(
            frame, temporary / cg_name, [m for m in mappings if m["cg"] == cg_name],
            get_vdm_labels_coords_polars,
        ) if not frame.is_empty() else {"rows": 0, "motifs": 0, "schemas": {}}
        manifest["cgs"][cg_name]["compile_seconds"] = time.perf_counter() - stamp
        del frame
        print(json.dumps({"cg": cg_name, **manifest["cgs"][cg_name]}), flush=True)
    manifest["files"] = []
    for path in sorted(temporary.rglob("*")):
        if path.is_file():
            stat = path.stat()
            item = {"file": str(path.relative_to(temporary)), "bytes": stat.st_size,
                    "mtime_ns": stat.st_mtime_ns, "sha256": sha256(path)}
            if path.suffix == ".npy":
                values = np.load(path, mmap_mode="r", allow_pickle=False)
                item.update(shape=list(values.shape), dtype=str(values.dtype))
            manifest["files"].append(item)
            path.chmod(0o444)
    manifest["compile_seconds"] = time.perf_counter() - started
    (temporary / "catalog.json").write_text(json.dumps(manifest, indent=2))
    (temporary / "catalog.json").chmod(0o444)
    temporary.rename(output)
    print(json.dumps({"status": "complete", "catalog": str(output),
                      "source_files": len(sources), "compile_seconds": manifest["compile_seconds"]}), flush=True)


class CompiledCatalog:
    def __init__(self, directory, database_path):
        self.directory = Path(directory).resolve()
        self.manifest = json.loads((self.directory / "catalog.json").read_text())
        if self.manifest["format"] != FORMAT or self.manifest["compiler_sha256"] != compiler_fingerprint():
            raise ValueError("compiled catalog format/compiler mismatch; explicitly recompile")
        database = Path(database_path).resolve()
        if str(database) != self.manifest["source_root"]:
            raise ValueError("compiled catalog belongs to a different source root")
        source_path = self.directory / "source_manifest.json"
        if sha256(source_path) != self.manifest["source_manifest_sha256"]:
            raise ValueError("compiled source inventory changed")
        sources = json.loads(source_path.read_text())
        actual_files = {str(path.relative_to(database)) for path in database.rglob("*")
                        if path.is_file() and (".parquet" in path.name or path.suffix == ".feather")}
        if actual_files != {source["file"] for source in sources}:
            raise ValueError("COMBS source inventory changed; explicitly recompile")
        # Metadata detects ordinary changes; content hashes were checked at
        # publication. This is not a claim of rehashing 5 GB for each parent.
        for source in sources:
            stat = (database / source["file"]).stat()
            if (stat.st_size, stat.st_mtime_ns) != (source["bytes"], source["mtime_ns"]):
                raise ValueError("COMBS source metadata changed; explicitly recompile")
        for item in self.manifest["files"]:
            stat = (self.directory / item["file"]).stat()
            if (stat.st_size, stat.st_mtime_ns) != (item["bytes"], item["mtime_ns"]):
                raise ValueError("immutable catalog file metadata changed")

    def cg(self, name):
        return CompiledCG(self.directory / name, self.manifest["cgs"][name])


class CachedLabels:
    def __init__(self, source, motif_ids):
        self.source, self.motif_ids = source, motif_ids

    def row(self, index):
        return self.source.key(int(self.motif_ids[index]))

    def __getitem__(self, indices):
        ids = self.motif_ids[indices]
        keys = [self.source.key(int(index)) for index in ids]
        result = pl.DataFrame(keys, schema=KEYS, orient="row")
        return result.with_columns(pl.Series("_motif_id", ids))


class CompiledCG:
    def __init__(self, directory, metadata):
        self.directory, self.metadata = directory, metadata
        self.arrays = {}
        self.dictionaries = json.loads((directory / "dictionaries.json").read_text())

    def array(self, name):
        if name not in self.arrays:
            self.arrays[name] = np.load(self.directory / (name + ".npy"), mmap_mode="r", allow_pickle=False)
        return self.arrays[name]

    def key(self, motif_id):
        offsets = self.array("probe_offsets")
        if "probe_bytes" not in self.arrays:
            self.arrays["probe_bytes"] = np.memmap(self.directory / "probe_bytes.bin", mode="r", dtype=np.uint8)
        probe = self.arrays["probe_bytes"][offsets[motif_id]:offsets[motif_id + 1]].tobytes().decode()
        return self.array("CG")[motif_id].item(), self.array("rota")[motif_id].item(), probe

    def compile_schema(self, mapping):
        from .exact_radius import ExactRadiusIndex
        key = schema_key(mapping)
        if key not in self.metadata["schemas"]:
            raise ValueError("ordered CG schema is not compiled; explicitly compile requested atom map")
        coords = self.array(key + ".descriptors")
        motif_ids = self.array(key + ".motif_ids")
        return CachedLabels(self, motif_ids), ExactRadiusIndex(coords)

    def motif(self, motif_id):
        lo, hi = self.array("offsets")[motif_id:motif_id + 2]
        values = {}
        for name in TEXT_COLUMNS:
            dictionary = np.asarray(self.dictionaries[name])
            values[name] = dictionary[self.array(name)[lo:hi]]
        for name in NUMERIC_COLUMNS:
            values[name] = self.array(name)[lo:hi]
        coords = self.array("coords")[lo:hi]
        for index, name in enumerate(["c_x", "c_y", "c_z"]):
            values[name] = coords[:, index]
        for name, value in zip(KEYS, self.key(motif_id)):
            values[name] = np.repeat(value, hi - lo)
        values["C_score_bb_ind"] = np.repeat(self.array("score")[motif_id], hi - lo)
        return pl.DataFrame(values)

    def materialize(self, labels):
        return {self.key(int(index)): self.motif(int(index)) for index in labels["_motif_id"].unique()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--vdm_database", required=True)
    parser.add_argument("--cg_atommap", required=True)
    parser.add_argument("--output", required=True)
    options = parser.parse_args()
    compile_catalog(options.vdm_database, options.cg_atommap, options.output)
