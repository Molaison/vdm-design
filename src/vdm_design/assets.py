"""Resolve the same optional installed vdM backend at startup, execution and recovery."""
import hashlib
import json
from pathlib import Path

from .state import file_reference


CATALOG_OPTIONS = ("compiled_catalog", "pl_catalog", "compiled_pl_catalog", "pl_query_groups", "goal_context")


def eligible_installation(multi_site, compiled_catalog=None, pl_catalog=None,
                          compiled_pl_catalog=None, pl_query_groups=None, goal_context=None):
    return multi_site is True and all(item is None for item in (
        compiled_catalog, pl_catalog, compiled_pl_catalog, pl_query_groups, goal_context))


def installation_files(index, reference):
    """Bind immutable catalog receipts, without rehashing the raw PL inventory."""
    return {
        "installation": Path(reference["path"]),
        "compiled_catalog": Path(index["compiled_catalog"]) / "catalog.json",
        "compiled_pl_catalog": Path(index["compiled_pl_catalog"]) / "catalog.json",
        "pl_catalog": Path(index["pl_catalog"]) / "build.json",
        "pl_query_groups": Path(index["pl_query_groups"]),
        "protein_roles": Path(index["protein_roles"]),
        "conformers": Path(index["conformers"]) / "conformers.json",
    }


def source_digest(backend):
    """Match Designer placement_bank.input_provenance on the actual backend."""
    root = (Path(backend) / "vdm_core").resolve(strict=True)
    source = hashlib.sha256()
    for path in sorted([*root.rglob("*.py"), *root.rglob("*.cpp")]):
        source.update(str(path.relative_to(root)).encode())
        source.update(path.read_bytes())
    return source.hexdigest()


def load_index(asset_root, atom_map):
    """Read the installation selected by the exact Designer chemical-group map."""
    root = Path(asset_root).expanduser().resolve(strict=True)
    path = root / (file_reference(atom_map)["sha256"] + ".json")
    if not path.is_file():
        raise FileNotFoundError(f"No ligand index for {atom_map} in {root}: expected {path.name}")
    index = json.loads(path.read_text())
    if index.get("schema") != "astrolabe.vdm_ligand_index.v1":
        raise ValueError(f"Unsupported vdM ligand index: {path}")
    for field in ("database_path", "repo_path", "backend", "compiled_catalog", "pl_catalog",
                  "compiled_pl_catalog", "pl_query_groups", "protein_roles", "conformers"):
        if not isinstance(index.get(field), str) or not index[field]:
            raise ValueError(f"Missing path {field} in {path}")
        index[field] = str((root / index[field]).resolve())
    return index, file_reference(path.resolve())


def installed_index(database, atom_map, designer, asset_root, *, required=False):
    root = Path(asset_root)
    if not required and not (root / (file_reference(atom_map)["sha256"] + ".json")).is_file():
        return None, None
    index, ref = load_index(root, atom_map)
    if Path(index["database_path"]) != database or Path(index["repo_path"]) != designer:
        if required:
            raise ValueError(f"vdM index database_path or repo_path differs from the configured path: {ref['path']}")
        return None, None
    sampler = Path(index["backend"]) / "vdm_core/sample_vdm_with_anchor_ligand_polars_cg_first.py"
    if not sampler.is_file():
        raise FileNotFoundError(f"Missing resident Designer sampler: {sampler}")
    for role, path in installation_files(index, ref).items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing vdM asset {role}: {path}")
    return index, ref
