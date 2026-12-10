"""Graft selected receptor sidechains without losing the full parent's connectivity."""

from io import StringIO
from pathlib import Path

from Bio.PDB import MMCIFIO, PDBIO
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.SeqUtils import seq1

from .geometry import MAINCHAIN, replace_preview_sidechain
from .files import atomic_text_writer


def _atom_key(atom):
    residue = atom.parent
    return residue.parent.id, str(residue.id[1]), residue.id[2].strip(), residue.resname, atom.name


def _cif_template(original):
    # Retain the exact labels, atom coordinates and connection records. A
    # Bio.PDB structure-only export regenerates label IDs and drops struct_conn.
    data = {key: value for key, value in original.items()
            if key == "data_" or key.startswith(("_atom_site.", "_struct_conn.", "_chem_comp"))}
    atoms = {key.removeprefix("_atom_site."): value for key, value in data.items()
             if key.startswith("_atom_site.")}
    rows = [dict(zip(atoms, values)) for values in zip(*atoms.values(), strict=True)]
    atom_labels = {}
    for row in rows:
        label = tuple(row[key] for key in ("label_asym_id", "label_seq_id", "label_comp_id", "label_atom_id"))
        atom_labels.setdefault(label, []).append(row)

    writer = MMCIFIO()
    writer.set_dict({k: v for k, v in data.items() if not k.startswith("_atom_site.")})
    header = StringIO()
    writer.save(header)
    header.write("loop_\n" + "".join("_atom_site." + k + "\n" for k in atoms))

    def line(row):
        return " ".join(writer._format_mmcif_col(row[k], len(row[k])) for k in atoms) + "\n"

    return data, rows, atom_labels, header.getvalue(), tuple(map(line, rows)), line


def _cif_preview(source, chain, grafts, bonds, stream, parent):
    if "vdm_template" not in parent.xtra:
        columns = parent.xtra.get("vdm_columns")
        parent.xtra["vdm_template"] = _cif_template(columns or MMCIF2Dict(str(source)))
    data, rows, atom_labels, header, lines, line = parent.xtra["vdm_template"]
    connected = set()
    for i, kind in enumerate(data.get("_struct_conn.conn_type_id", ())):
        ends = []
        for index in (1, 2):
            stem = f"_struct_conn.ptnr{index}_label_"
            label = tuple(data[stem + field][i] for field in ("asym_id", "seq_id", "comp_id", "atom_id"))
            matches = atom_labels.get(label, ())
            if len(matches) != 1:
                raise ValueError(f"vdm_ligand cannot resolve unique mmCIF connection endpoint {label}")
            row = matches[0]
            if row["auth_asym_id"] == chain and row["auth_seq_id"] in grafts:
                raise ValueError(f"vdm_ligand preview would change mmCIF connection endpoint {label}")
            insertion = row.get("pdbx_PDB_ins_code", "?")
            ends.append((row["auth_asym_id"], row["auth_seq_id"],
                         "" if insertion in {".", "?"} else insertion,
                         row["label_comp_id"], row["label_atom_id"]))
        if kind.startswith("covale") or kind == "disulf":
            connected.add(frozenset(ends))
    for a, b in bonds:
        if frozenset((_atom_key(a), _atom_key(b))) not in connected:
            raise ValueError("vdm_ligand declared covalent bond is not present in the source mmCIF struct_conn")

    serial = max(int(row["id"]) for row in rows)
    emitted = set()
    output = [header]
    for row, original in zip(rows, lines):
        position = row["auth_seq_id"]
        residue = grafts.get(position) if row["auth_asym_id"] == chain and row["group_PDB"] == "ATOM" else None
        if residue is None:
            output.append(original)
            continue
        row = dict(row)
        if row["label_atom_id"] in MAINCHAIN:
            row["label_comp_id"] = residue.resname
            if "auth_comp_id" in row:
                row["auth_comp_id"] = residue.resname
            output.append(line(row))
        if row["label_atom_id"] != "CA":
            continue
        if position in emitted:
            raise ValueError("vdm_ligand cannot write a graft with ambiguous parent CA")
        emitted.add(position)
        for atom in residue:
            if atom.name in MAINCHAIN:
                continue
            serial += 1
            new = dict(row, id=str(serial), label_atom_id=atom.name, type_symbol=atom.element,
                       label_alt_id=".", occupancy="1.0", B_iso_or_equiv="0.0")
            new.update(zip(("Cartn_x", "Cartn_y", "Cartn_z"), (f"{x:.3f}" for x in atom.coord)))
            if "auth_atom_id" in new:
                new["auth_atom_id"] = atom.name
            if "pdbx_formal_charge" in new:
                new["pdbx_formal_charge"] = "?"
            output.append(line(new))
    if emitted != grafts.keys():
        raise ValueError("vdm_ligand preview did not materialize all selected residues")
    stream.write("".join(output) + "#\n")


def _pdb_endpoint(atom):
    residue = atom.parent
    return (f"{atom.fullname:4}{atom.altloc:1}{residue.resname:>3} "
            f"{residue.parent.id:1}{residue.id[1]:4d}{residue.id[2]:1}")


def _pdb_preview(source, model, chain, grafts, bonds, stream):
    original = source.read_text().splitlines()
    links = [line for line in original if line.startswith(("LINK  ", "SSBOND"))]
    conect = [line for line in original if line.startswith("CONECT")]
    for line in links:
        refs = ((line[21], line[22:26]), (line[51], line[52:56])) if line.startswith("LINK") else (
            (line[15], line[17:21]), (line[29], line[31:35]))
        if any(c == chain and str(int(num)) in grafts for c, num in refs):
            raise ValueError("vdm_ligand preview would change a PDB LINK/SSBOND endpoint")
    old_atoms = [line for line in original if line.startswith(("ATOM  ", "HETATM"))]
    by_serial = {int(line[6:11]): line for line in old_atoms}
    if len(by_serial) != len(old_atoms):
        raise ValueError("vdm_ligand preview requires unique PDB atom serials")
    edges = set()
    for line in conect:
        serials = [int(line[i:i + 5]) for i in range(6, len(line.rstrip()), 5)]
        for serial in serials:
            row = by_serial[serial]
            if row[21] == chain and str(int(row[22:26])) in grafts:
                raise ValueError("vdm_ligand preview would change a PDB CONECT endpoint")
        edges.update(frozenset((serials[0], n)) for n in serials[1:])
    for a, b in bonds:
        sides = {_pdb_endpoint(a), _pdb_endpoint(b)}
        if (frozenset((a.serial_number, b.serial_number)) not in edges
                and not any(line.startswith("LINK") and {line[12:27], line[42:57]} == sides for line in links)):
            links.append(f"LINK        {_pdb_endpoint(a)}{' ' * 15}{_pdb_endpoint(b)}")
    serial = max(by_serial) + 1  # Reserve the final parent's potential TER serial.
    for residue in grafts.values():
        for atom in residue:
            if atom.name not in MAINCHAIN:
                serial += 1
                atom.serial_number = serial
    writer = PDBIO()
    writer.set_structure(model)
    coords = StringIO()
    writer.save(coords, write_end=False, preserve_atom_numbering=True)
    for line in links:
        stream.write(line + "\n")
    stream.write(coords.getvalue())
    for line in conect:
        stream.write(line + "\n")
    stream.write("END\n")


def write_ligand_preview(source, parent, features, selected, sequence, output):
    """Publish the full parent complex with only selected receptor sidechains grafted."""
    cif = Path(output).suffix == ".cif"
    model = parent if cif else parent.copy()
    chain = features["receptor_chain"]
    by_chain = {
        physical: {pos: model[physical][(" ", number, insertion or " ")]
                   for pos, (number, insertion) in enumerate(numbering)}
        for physical, numbering in features["protein_numbering"].items()
    }
    by_chain.update({physical: {0: next(r for r in model[physical] if r.resname == ccd)}
                     for physical, ccd in features["fixed_ccd_chains"].items()})
    by_position = by_chain[chain]
    bonds = [tuple(by_chain[physical_chain][pos][name]
                   for physical_chain, pos, name in bond) for bond in features["covalent_bonds"]]
    grafts = {}
    for placement, names, coords, _ in selected:
        num, pos = placement["residue_number"], placement["position"]
        residue = by_position[pos]
        if cif:
            residue = by_position[pos] = residue.copy()
        replace_preview_sidechain(residue, placement["to"], dict(zip(names, coords, strict=True)))
        grafts[str(num)] = residue
    if "".join(seq1(by_position[pos].resname) for pos in range(len(by_position))) != sequence:
        raise ValueError("vdm_ligand preview sequence differs from the proposal")
    output = Path(output)
    with atomic_text_writer(output) as stream:
        if output.suffix == ".cif":
            _cif_preview(source, chain, grafts, bonds, stream, parent)
        else:
            _pdb_preview(source, model, chain, grafts, bonds, stream)
    return str(output)
