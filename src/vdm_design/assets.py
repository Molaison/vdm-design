"""Resolve external catalogs and the packaged runtime for startup and recovery."""
import json
from pathlib import Path

from .state import file_reference
from .vdm_core import source_digest


BACKEND = Path(__file__).resolve().parent
CATALOG_OPTIONS = ("compiled_catalog", "unified_catalog", "pl_catalog", "compiled_pl_catalog", "pl_query_groups", "goal_context")


def eligible_installation(multi_site, compiled_catalog=None, pl_catalog=None,
                          compiled_pl_catalog=None, pl_query_groups=None, goal_context=None,
                          unified_catalog=None):
    return multi_site is True and all(item is None for item in (
        compiled_catalog, unified_catalog, pl_catalog, compiled_pl_catalog, pl_query_groups, goal_context))


def installation_files(index, reference):
    """Bind immutable catalog receipts, without rehashing the raw PL inventory."""
    files = {
        "installation": Path(reference["path"]),
        "compiled_catalog": Path(index["compiled_catalog"]) / "catalog.json",
        "compiled_pl_catalog": Path(index["compiled_pl_catalog"]) / "catalog.json",
        "pl_catalog": Path(index["pl_catalog"]) / "build.json",
        "pl_query_groups": Path(index["pl_query_groups"]),
        "protein_roles": Path(index["protein_roles"]),
        "conformers": Path(index["conformers"]) / "conformers.json",
    }
    if index.get("unified_catalog"):
        files["unified_catalog"] = Path(index["unified_catalog"]) / "manifest.json"
    return files


def load_index(asset_root, atom_map):
    """Read the installation selected by the exact Designer chemical-group map."""
    root = Path(asset_root).expanduser().resolve(strict=True)
    path = root / (file_reference(atom_map)["sha256"] + ".json")
    if not path.is_file():
        raise FileNotFoundError(f"No ligand index for {atom_map} in {root}: expected {path.name}")
    index = json.loads(path.read_text())
    if index.get("schema") != "astrolabe.vdm_ligand_index.v1":
        raise ValueError(f"Unsupported vdM ligand index: {path}")
    # Old manifests name two checkouts. Keep repo_path as a configuration
    # identity only; neither checkout is an executable input any more.
    index["backend"] = str(BACKEND)
    index.setdefault("repo_path", str(BACKEND))
    for field in ("database_path", "repo_path", "compiled_catalog", "pl_catalog",
                  "compiled_pl_catalog", "pl_query_groups", "protein_roles", "conformers"):
        if not isinstance(index.get(field), str) or not index[field]:
            raise ValueError(f"Missing path {field} in {path}")
        index[field] = str((root / index[field]).resolve())
    if index.get("unified_catalog") is not None:
        if not isinstance(index["unified_catalog"], str) or not index["unified_catalog"]:
            raise ValueError(f"Invalid optional path unified_catalog in {path}")
        index["unified_catalog"] = str((root / index["unified_catalog"]).resolve())
    return index, file_reference(path.resolve())


def installed_index(database, atom_map, designer, asset_root, *, required=False):
    root = Path(asset_root)
    if not required and not (root / (file_reference(atom_map)["sha256"] + ".json")).is_file():
        return None, None
    index, ref = load_index(root, atom_map)
    if Path(index["database_path"]) != database or Path(index["repo_path"]) not in (designer, BACKEND):
        if required:
            raise ValueError(f"vdM index database_path or repo_path differs from the configured path: {ref['path']}")
        return None, None
    for role, path in installation_files(index, ref).items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing vdM asset {role}: {path}")
    return index, ref
