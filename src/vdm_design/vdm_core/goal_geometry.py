"""Exact fixed-context clash filtering from the controller's native contract."""
import numpy as np
from ctypes import Structure, c_void_p as P, c_int as I, c_double as D, c_int64, byref
from functools import lru_cache

from .native_kernels import load_kernel
from .unified_catalog import quantize_coordinates


@lru_cache(None)
def kernels():
    lib = load_kernel("goal")
    lib.partition.argtypes = [I,P,P,P,P]
    lib.gather.argtypes = [P,P,I,I,P,P]
    lib.backbone.argtypes = [P,P,I,P,I,P,D,I,I,I,P,P]
    lib.support.argtypes = [I,I,P,D,P]
    lib.states.argtypes = [I,I,P,I,P,P,P,D,P,D,I,P,D,P]
    lib.immutable.argtypes = [P,I,I,P,I,P,P,D,P]
    lib.cavities.argtypes = [P,I,I,P,P,D,P]
    lib.direct.argtypes = [I,P,I,I,P,I,P,D,P,P]
    lib.secondary.argtypes = [P,I,I,P,I,P,D,P]
    lib.displace.argtypes = [P,I,I,P,I,P,D,P]
    for fn in (lib.support, lib.states, lib.partition, lib.gather, lib.backbone, lib.immutable, lib.cavities, lib.direct, lib.secondary, lib.displace):
        fn.restype = None
    return lib


def bank_coordinates(world):
    """Canonical 3dp float64 coordinate quantization shared across COMBS, PL, and goals."""
    raw = np.asarray(world, dtype=np.float64)
    if raw.size == 0:
        return raw.copy()
    return quantize_coordinates(raw, 3).reshape(raw.shape)


class Grid(Structure):
    """Cell offsets and xyz/radius/position/bitmask rows owned by this object."""
    _fields_ = [("rows", P), ("bins", P), ("origin", D*3), ("step", D),
                ("max_radius", D), ("shape", c_int64*3)]

    def __init__(self, records, step):
        super().__init__()
        records = np.asarray(records, dtype=np.float64).reshape(-1, 6)
        xyz = records[:, :3]
        origin = xyz.min(axis=0) if len(xyz) else np.zeros(3)
        coords = np.floor((xyz-origin) / step).astype(np.int64)
        shape = coords.max(axis=0, initial=0) + 1
        cells = np.ravel_multi_index(coords.T, shape)
        self._rows = np.ascontiguousarray(records[np.argsort(cells, kind="stable")])
        self._bins = np.empty(np.prod(shape)+1, dtype=np.int64)
        self._bins[0] = 0
        np.cumsum(np.bincount(cells, minlength=len(self._bins)-1), out=self._bins[1:])
        self.rows, self.bins = self._rows.ctypes.data, self._bins.ctypes.data
        self.origin[:], self.shape[:] = origin, shape
        self.max_radius = records[:, 3].max(initial=0.)
        self.step = step

    @classmethod
    def voxels(cls, points, spacing):
        rows = np.zeros((len(points), 6))
        rows[:, :3] = points
        return cls(rows, max(1., 2*spacing))


class Support(Structure):
    _fields_ = [("position", c_int64), ("n", c_int64), ("atoms", c_int64),
                ("xyz", P), ("roles", P), ("match", P)]


class Job(Structure):
    _fields_ = [("n", c_int64), ("pos", c_int64), ("xyz", P), ("exemptions", P), ("sources", P),
                ("inverse", P), ("mask", P), ("removal_mask", P), ("cavity", P), ("displaced", P),
                ("accepted", c_int64), ("unique_count", c_int64)]


class ImmutableClashes:
    def __init__(self, contract, workers=4):
        if contract["schema"] != "astrolabe.vdm_immutable_clash.v1":
            raise ValueError("unsupported native immutable clash contract")
        self.scale = float(contract["clash_radius_scale"])
        # Atom C is always bit zero, for the preceding peptide exception.
        bits = {atom: 1 << i for i, atom in enumerate(["C"] + sorted(set(contract["mainchain"]) - {"C"}))}
        self.exemptions = {aa: {atom: sum(bits[k] for k in own) for atom, own in by_atom.items()}
                           for aa, by_atom in contract["own_bonded_backbone_exemptions"].items()}
        self.predecessors = set(contract["proline_peptide_predecessors"])
        self.grid = Grid([(*row["xyz"], row["radius"], -2147483648 if row["pos"] is None else row["pos"],
                           bits.get(row["atom"], 0)) for row in contract["environment"]], 3.)
        self.boundary_fallbacks = 0  # Every hit now uses the native strict distance predicate.

    def own_exemptions(self, position, aa, atom_names):
        own = self.exemptions[aa]
        exempt = np.array([own[atom] for atom in atom_names], dtype=np.int32)
        if aa == "P" and position in self.predecessors and "CD" in atom_names:
            exempt[atom_names.index("CD")] |= -(1 << 31)
        return exempt

    def mask(self, world, position, aa, atom_names, radii):
        world = np.ascontiguousarray(world, dtype=np.float64)
        radii = np.ascontiguousarray(radii, dtype=np.float64)
        keep = np.empty(len(world), dtype=bool)
        exempt = self.own_exemptions(position, aa, atom_names)
        kernels().immutable(byref(self.grid), len(world), len(atom_names), world.ctypes.data,
                            position, radii.ctypes.data, exempt.ctypes.data, self.scale, keep.ctypes.data)
        return keep


def cavity_hits(world, radii, free, tree, spacing, workers):
    """Exact sphere/AABB intersection including cell corners."""
    grid = tree if isinstance(tree, Grid) else Grid.voxels(free, spacing)
    world = np.ascontiguousarray(world, dtype=np.float64)
    radii = np.ascontiguousarray(radii, dtype=np.float64)
    hits = np.zeros(len(world), dtype=bool)
    kernels().cavities(byref(grid), len(world), len(radii), world.ctypes.data, radii.ctypes.data,
                       .5*spacing, hits.ctypes.data)
    return hits
