"""Content-addressed, Python ABI-independent CPU kernels shared by Designer workers."""
import ctypes
from functools import lru_cache
import hashlib
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from . import native_cache


@lru_cache(None)
def load_kernel(name):
    source = Path(__file__).with_name(name + ".cpp")
    flags = ["-std=c++17", "-O3", "-fPIC", "-shared", "-ffp-contract=off", "-fopenmp"]
    key = hashlib.sha256(source.read_bytes() + repr(flags).encode()).hexdigest()
    directory = native_cache()
    binary = directory / f"{name}-{platform.machine()}-{key}.so"
    if not binary.is_file():
        compiler = shutil.which("g++")
        if not compiler:
            raise RuntimeError(f"Designer kernel {source.name} is absent in this deployment and g++ is unavailable")
        directory.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=directory) as build:
            result = Path(build) / binary.name
            subprocess.run([compiler, *flags, str(source), "-o", str(result)], check=True)
            result.replace(binary)
    # The evaluation image uses the Designer interpreter's libgomp.
    runtime = Path(sys.prefix) / "lib/libgomp.so.1"
    if runtime.is_file():
        ctypes.CDLL(str(runtime), mode=ctypes.RTLD_GLOBAL)
    return ctypes.CDLL(str(binary))
