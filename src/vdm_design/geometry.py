from pathlib import Path
import numpy as np
from Bio.PDB.Atom import Atom
from Bio.SeqUtils import seq1, seq3

CANONICAL_AA = frozenset("ACDEFGHIKLMNPQRSTVWY")
MAINCHAIN = {"N", "CA", "C", "O", "OXT"}
RADII = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80}
CLASH_SCALE = 0.75


def _xyz(value):
    xyz = np.asarray(value, float)
    if xyz.shape != (3,) or not np.isfinite(xyz).all():
        raise ValueError('coordinates must be finite 3-vectors')
    return xyz


def replace_preview_sidechain(residue, aa, coordinates):
    """Graft a placed heavy sidechain without changing the retained backbone."""
    for atom in list(residue):
        if atom.name not in MAINCHAIN:
            residue.detach_child(atom.id)
    residue.resname = seq3(aa).upper()
    for name, xyz in coordinates.items():
        residue.add(Atom(name, _xyz(xyz), 0.0, 1.0, ' ', f'{name:>4}', 0, element=name[0]))


def _model_sequences(model, fixed_ccd_chains, fixed_ccd_atoms, author_ids=None):
    """Shared sequence checks for an already resolved, single physical model."""
    sequences, numbering = {}, {}
    for chain in model:
        if chain.id in fixed_ccd_chains:
            residues = [residue for residue in chain if residue.id[0] != "W"]
            if (len(residues) != 1 or residues[0].id[0] == " "
                    or residues[0].resname != fixed_ccd_chains[chain.id]):
                raise ValueError(f"vdm_pair expected single CCD {fixed_ccd_chains[chain.id]!r} on {chain.id}.")
            missing_atoms = (fixed_ccd_atoms or {}).get(chain.id, set()) - {
                atom.name for atom in residues[0]
            }
            if missing_atoms:
                raise ValueError(f"CCD {chain.id} is missing mapped chemical-group atoms: {sorted(missing_atoms)}")
            continue
        residues, ids = [], []
        for residue in chain:
            aa = seq1(residue.resname, undef_code="X")
            if residue.id[0] == "W":
                continue
            if aa not in CANONICAL_AA:
                if residue.id[0] == " " or "CA" in residue:
                    raise ValueError("vdm_pair structure contains a noncanonical protein residue.")
                continue
            if residue.is_disordered() == 2:
                raise ValueError("vdm_pair cannot map disordered residue identities.")
            residues.append(aa)
            ids.append([int(residue.id[1]), residue.id[2].strip()])
        if residues:
            sequences[str(chain.id)] = "".join(residues)
            numbering[str(chain.id)] = ids
    if not set(fixed_ccd_chains).issubset(model.child_dict):
        raise ValueError("vdm_pair structure is missing a declared CCD context chain.")
    chain_map = {chain: chain for chain in sequences}
    if author_ids is not None:
        for chain in sequences:
            if len(author_ids.get(chain, ())) != 1:
                raise ValueError("NEED_DECISION: ambiguous mmCIF label-to-author chain mapping.")
            chain_map[chain] = next(iter(author_ids[chain]))
        if len(set(chain_map.values())) != len(chain_map):
            raise ValueError("NEED_DECISION: merged mmCIF author chains cannot identify one binder.")
    return sequences, numbering, chain_map


def _source_connections(path, target_chains, *, columns=None):
    """Read declared ligand connections in the physical chain namespace."""
    path = Path(path)
    targets = set(target_chains)
    if path.suffix.lower() in {".cif", ".mmcif"}:
        from Bio.PDB.MMCIF2Dict import MMCIF2Dict

        data = columns if columns is not None else MMCIF2Dict(str(path))
        atom_numbering = {}
        for chain, label, atom, author, insertion in zip(
                data["_atom_site.label_asym_id"], data["_atom_site.label_seq_id"],
                data["_atom_site.label_atom_id"], data["_atom_site.auth_seq_id"],
                data.get("_atom_site.pdbx_PDB_ins_code", ["?"] * len(data["_atom_site.id"])), strict=True):
            atom_numbering.setdefault((chain, label, atom), set()).add((int(author), insertion))
        for i, kind in enumerate(data.get("_struct_conn.conn_type_id", ())):
            if not (kind.startswith("covale") or kind == "disulf"):
                continue
            # analyze_interface uses physical label chains for mmCIF, even
            # when several physical copies share the same author chain ID.
            ends = [data[f"_struct_conn.ptnr{partner}_label_asym_id"][i] for partner in (1, 2)]
            if targets.intersection(ends):
                endpoints = []
                for partner, chain in zip((1, 2), ends):
                    insertion = data.get(f"_struct_conn.pdbx_ptnr{partner}_PDB_ins_code", ["?"] *
                                         len(data["_struct_conn.conn_type_id"]))[i]
                    if insertion not in {"?", ".", ""}:
                        raise NotImplementedError("Qualified covalent audit does not support insertion codes")
                    atom = data[f"_struct_conn.ptnr{partner}_label_atom_id"][i]
                    label = data[f"_struct_conn.ptnr{partner}_label_seq_id"][i]
                    numbers = atom_numbering.get((chain, label, atom), set())
                    if len(numbers) != 1:
                        raise ValueError("Covalent connection has no unique source atom endpoint")
                    author, atom_insertion = next(iter(numbers))
                    if atom_insertion not in {"?", ".", ""}:
                        raise NotImplementedError("Qualified covalent audit does not support insertion codes")
                    endpoints.append((chain, author, atom))
                yield frozenset(endpoints)
    else:
        atoms, connections = {}, []
        for line in path.read_text().splitlines():
            if line.startswith(("ATOM  ", "HETATM")):
                atoms[int(line[6:11])] = (line[21:22], int(line[22:26]), line[12:16].strip())
            elif line.startswith("LINK  ") and targets.intersection((line[21:22], line[51:52])):
                if line[26:27].strip() or line[56:57].strip():
                    raise NotImplementedError("Qualified covalent audit does not support insertion codes")
                yield frozenset(((line[21:22], int(line[22:26]), line[12:16].strip()),
                                 (line[51:52], int(line[52:56]), line[42:46].strip())))
            elif line.startswith("CONECT"):
                ids = [int(line[j:j + 5]) for j in range(6, len(line), 5) if line[j:j + 5].strip()]
                connections.extend((ids[0], other) for other in ids[1:])
        for first, second in connections:
            a, b = atoms[first], atoms[second]
            if a[:2] != b[:2] and targets.intersection((a[0], b[0])):
                yield frozenset((a, b))
