"""Bundled task-260 Designer runtime. See NOTICE.txt for provenance."""
import hashlib
import os
from pathlib import Path


def native_cache():
    """Keep generated indexes and CPU kernels out of read-only packages."""
    path = Path(os.environ.get("VDM_DESIGN_NATIVE_CACHE", ".vdm-native"))
    if not path.exists():
        path.mkdir(parents=True, exist_ok=True)
    return path


def source_digest(backend):
    """Bind both the host checkpoint and placement bank to the same code and frames."""
    root = (Path(backend) / "vdm_core").resolve(strict=True)
    source = hashlib.sha256()
    constants = root / "rvrsprot_gpu/constants"
    for path in sorted([*root.rglob("*.py"), *root.rglob("*.cpp"), *constants.glob("*")]):
        source.update(str(path.relative_to(root)).encode())
        source.update(path.read_bytes())
    return source.hexdigest()


def file_sha256(path):
    """Stream a catalog file without importing the Polars-based COMBS compiler."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
