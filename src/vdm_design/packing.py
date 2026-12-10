"""Fixed-parent contact-shell free volume for vdM goals and paired audits.

The domain includes open pocket gaps; it does not assert a sealed cavity.
"""
from pathlib import Path
import json

import numpy as np
from scipy.spatial import cKDTree

from .state import file_reference
from .geometry import RADII


def _atoms(path, columns=None):
    path = Path(path)
    if path.suffix.lower() in {".cif", ".mmcif"}:
        from Bio.PDB.MMCIF2Dict import MMCIF2Dict

        data = columns if columns is not None else MMCIF2Dict(str(path))
        columns = [data["_atom_site." + name] for name in
                   ("label_asym_id", "label_atom_id", "type_symbol", "Cartn_x", "Cartn_y", "Cartn_z")]
        rows = list(zip(*columns, strict=True))
    else:
        rows = [(line[21:22], line[12:16].strip(), line[76:78].strip(),
                 line[30:38], line[38:46], line[46:54]) for line in path.read_text().splitlines()
                if line.startswith(("ATOM  ", "HETATM"))]
    rows = [row for row in rows if row[2] not in {"H", "D"}]
    return (np.asarray([row[0] for row in rows]), np.asarray([row[1] for row in rows]),
            np.asarray([row[3:] for row in rows], dtype=float), np.asarray([RADII[row[2]] for row in rows]))


def _spheres(origin, shape, spacing, coords, radii):
    occupied = np.zeros(shape, dtype=bool)
    shape = np.asarray(shape)
    for center, radius in zip(coords, radii):
        start = np.maximum(0, np.ceil((center - radius - origin) / spacing).astype(int))
        stop = np.minimum(shape, np.floor((center + radius - origin) / spacing).astype(int) + 1)
        if np.any(stop <= start):
            continue
        distances = [(origin[i] + spacing * np.arange(start[i], stop[i]) - center[i]) ** 2
                     for i in range(3)]
        inside = (distances[0][:, None, None] + distances[1][None, :, None] +
                  distances[2][None, None, :]) <= radius ** 2
        occupied[tuple(slice(start[i], stop[i]) for i in range(3))] |= inside
    return occupied


def prepare(structure, *, ligand_chain, protein_chains, output_dir, spacing=0.75, shell=4.5, columns=None):
    """Publish the finite voxel-center query domain in parent coordinates."""
    chains, names, coords, radii = _atoms(structure, columns)
    ligand, protein = chains == ligand_chain, np.isin(chains, protein_chains)
    if not ligand.any() or not protein.any():
        raise ValueError("Packing grid requires the ligand and protein chain groups")
    origin = np.floor(np.min(coords[ligand] - (radii[ligand] + shell)[:, None], axis=0) / spacing) * spacing
    upper = np.max(coords[ligand] + (radii[ligand] + shell)[:, None], axis=0)
    shape = np.ceil((upper - origin) / spacing).astype(int) + 1
    ligand_near = _spheres(origin, shape, spacing, coords[ligand], radii[ligand] + shell)
    protein_near = _spheres(origin, shape, spacing, coords[protein], radii[protein] + shell)
    ligand_occupied = _spheres(origin, shape, spacing, coords[ligand], radii[ligand])
    environment_occupied = _spheres(origin, shape, spacing, coords[~ligand], radii[~ligand])
    domain = ligand_near & protein_near & ~ligand_occupied
    points = origin + spacing * np.argwhere(domain)
    occupied = environment_occupied[domain]
    free = points[~occupied]
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    for name, array in (("points", points), ("parent_occupied", occupied), ("free_points", free)):
        np.save(output / f"{name}.npy", array, allow_pickle=False)
    result = {
        "schema": "astrolabe.vdm_packing_grid.v1", "source": file_reference(structure),
        "ligand_chain": ligand_chain, "protein_chains": list(protein_chains),
        "spacing_A": spacing, "shell_A": shell, "origin": origin.tolist(), "shape": shape.tolist(),
        "points": file_reference(output / "free_points.npy"),
        "comparison_points": file_reference(output / "points.npy"),
        "parent_occupied": file_reference(output / "parent_occupied.npy"),
        "ligand_atoms": {name: xyz.tolist() for name, xyz in zip(names[ligand], coords[ligand])},
        "parent_free_voxels": len(free), "parent_free_volume_A3": float(len(free) * spacing ** 3),
        "qualification": "Voxel centers outside parent van der Waals spheres and within the declared "
                         "surface-distance shell of both ligand and protein. Open pocket gaps are included; "
                         "this is a free-volume packing proxy, not closed-cavity or binding-energy evidence.",
    }
    (output / "reference.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result
