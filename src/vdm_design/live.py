"""Pose-dependent queries. Installation assets contain chemistry and indices only."""
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy.spatial import cKDTree

from .state import file_reference
from .geometry import MAINCHAIN


class DesignerSession:
    """One interpreter owned and drained by this mutator."""
    def __init__(self, command, repo, env, directory):
        self.log = directory / "designer-session.log"
        with self.log.open("a") as errors:
            self.process = subprocess.Popen(
                [*command, "--resident"], env=env, cwd=repo, stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=errors, text=True, bufsize=1)

    def request(self, argv, log):
        process = self.process
        process.stdin.write(json.dumps(dict(argv=argv, log=str(log))) + "\n")
        process.stdin.flush()
        for line in process.stdout:
            if line.startswith("VDM_RESULT "):
                return json.loads(line.partition(" ")[2])["returncode"]
        raise RuntimeError(f"vdM Designer closed before reporting the request. See {self.log}")

    def close(self):
        self.process.stdin.close()
        status = self.process.wait()
        self.process.stdout.close()
        if status:
            raise RuntimeError(f"vdM Designer exited with status {status}. See {self.log}")


def _dump(path, data):
    path.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False))
    return file_reference(path)


def _bound_groups(features, pool, chemistry, directory, source):
    from .geometry import _source_connections

    ligand = features["ligand_chain"]
    declared = set(_source_connections(pool.source, [ligand], columns=pool.model.xtra.get("vdm_columns")))
    bound = chemistry.get("bound_connection")
    bonds = [bond for bond in features["covalent_bonds"] if any(end[0] == ligand for end in bond)]
    if not bound:
        if bonds or declared:
            raise ValueError("Noncovalent vdM index cannot serve a covalent task")
        return
    protein_end, ligand_end = tuple(bound["protein"]), tuple(bound["ligand"])
    expected = {frozenset((protein_end, ligand_end))}
    if len(bonds) != 1 or (declared and declared != expected):
        raise ValueError("Bound vdM chemistry does not match source connection")
    actual = set()
    for chain, pos, atom in bonds[0]:
        number = (next(iter(pool.model[chain])).id[1] if chain == ligand else
                  features["protein_numbering"][chain][pos][0])
        actual.add((chain, number, atom))
    if {frozenset(actual)} != expected:
        raise ValueError("Bound vdM task and CCD endpoints differ")
    receptor, number, sulfur = protein_end
    cys = pool.model[receptor][number]
    target = next(iter(pool.model[ligand]))
    distance = float(cys[sulfur] - target[ligand_end[2]])
    if (cys.resname != "CYS" or sulfur != "SG" or "HG" in cys or
            bound["leaving_hydrogen"] in target or not 1.5 <= distance <= 2.5):
        raise ValueError("Incompatible Cys–ligand anchor in current vdM parent")
    bound["structure_sha256"] = source["sha256"]
    bound["connection_reference"] = _dump(directory / "connection.json", dict(
        source=source, distance_A=distance, declared=bool(declared), endpoints=sorted(actual),
        ccd_sha256=chemistry["ccd_sha256"], qualification="CCD and geometry only"))


def _accessible_area(center, radii, xyz, tree, index, directions):
    points = center + directions * radii[index]
    ids = tree.query_ball_point(center, radii[index] + radii.max())
    ids.remove(index)
    delta = points[:, None, :] - xyz[ids]
    exposed = np.all(np.einsum("ijk,ijk->ij", delta, delta) > radii[ids]**2, axis=1)
    return float(4 * np.pi * radii[index]**2 * exposed.mean())


def _polar_sites(features, pool, index, chemistry):
    from Bio.SeqUtils import seq1

    receptor, ligand = features["receptor_chain"], features["ligand_chain"]
    states = json.loads(Path(index["protein_roles"]).read_text())["states"]
    role_options = {}
    for state in states:
        for atom in state["atoms"]:
            d, a = atom["donor"], atom["acceptor"]
            role_options.setdefault((state["aa"], atom["name"]), set()).add((bool(d), bool(a)))
    roles = {}
    for key, options in role_options.items():
        donor, acceptor = any(x[0] for x in options), any(x[1] for x in options)
        if donor or acceptor:
            # Search across possible states; this union is never an actual
            # microstate. Final native validation fixes one consistent state.
            roles[key] = "BOTH" if donor and acceptor else "DONOR" if donor else "ACCEPTOR"
    inventory, ids, targets = [], [], []
    xyz = pool.tree.data
    radii = np.asarray([row[4] for row in pool.environment]) + 1.4
    ligand_mask = np.array([row[2] == ligand for row in pool.environment])
    nearest = np.empty(len(xyz))
    for query in (ligand_mask, ~ligand_mask):
        nearest[query] = cKDTree(xyz[~query]).query(xyz[query])[0]
    numbers = {chain: {number: i for i, (number, _) in enumerate(rows)}
               for chain, rows in features["protein_numbering"].items()}
    k = 0
    for chain in pool.model:
        for residue in chain.get_unpacked_list():
            number = residue.id[1]
            position = 0 if chain.id == ligand else numbers.get(chain.id, {}).get(number)
            aa = seq1(residue.resname)
            for atom in residue.get_unpacked_list():
                if atom.element in {"H", "D"}:
                    continue
                i, k = k, k + 1
                name = atom.name
                role = index["chemical_roles"].get(name) if chain.id == ligand else roles.get((aa, name))
                if (not role or position is None or
                        (chain.id == receptor and (position, name) in features["covalent_receptor_atoms"])):
                    continue
                ids.append(i)
                inventory.append(dict(atom=dict(chain=chain.id, position=position + 1, atom=name),
                                      xyz=xyz[i].tolist(), role=role, source_present=True,
                                      role_ambiguous=len(role_options.get((aa, name), ())) > 1,
                                      residue_name=residue.resname, residue_number=number))
    count = 162
    theta = (np.pi * (3. - np.sqrt(5.))) * np.arange(count)
    z = 1 - (2 * np.arange(count) + 1) / count
    r = np.sqrt(1 - z*z)
    directions = np.column_stack((r*np.cos(theta), r*np.sin(theta), z))
    polar = cKDTree(xyz[ids])
    for i, row in zip(ids, inventory):
        atom, role = row["atom"], row["role"]
        chain, name = atom["chain"], atom["atom"]
        if chain not in {receptor, ligand} or nearest[i] > 5.0:
            continue
        area = _accessible_area(xyz[i], radii, xyz, pool.tree, i, directions)
        paired = False
        for j in polar.query_ball_point(xyz[i], 3.5):
            other = inventory[j]
            partner = other["atom"]
            if (partner["chain"] == chain and partner["position"] == atom["position"] or
                    role == other["role"] != "BOTH"):
                continue
            if partner["chain"] == chain and abs(partner["position"] - atom["position"]) == 1:
                if name in MAINCHAIN and partner["atom"] in MAINCHAIN:
                    continue
            if np.linalg.norm(xyz[i] - xyz[ids[j]]) >= 2.4:
                paired = True
                break
        ambiguous = row["role_ambiguous"]
        if chain == ligand:
            typed = chemistry["atom_types"][name]
            ambiguous = (typed["donor"], typed["acceptor"]) != (role != "ACCEPTOR", role != "DONOR")
        kind = ("ligand" if chain == ligand else "protein_backbone" if name in MAINCHAIN
                else "protein_sidechain")
        targets.append(dict(chain=chain, residue_number=row["residue_number"], insertion_code="",
                            position=None if chain == ligand else atom["position"] - 1,
                            atom=name, residue_name=row["residue_name"], xyz=row["xyz"], role=role,
                            role_status="ambiguous" if ambiguous else "confirmed", kind=kind,
                            estimated_sasa_A2=area, possible_partner=paired,
                            priority=int(area > 1.) * 2 + int(paired)))
    return inventory, targets


def prepare_live_goals(index, features, pool, directory):
    from .packing import prepare
    source = file_reference(pool.source)
    if source["sha256"] != pool.identity[-1]:
        raise ValueError("Parent changed while preparing vdM goals")
    receptor, ligand = features["receptor_chain"], features["ligand_chain"]
    chemistry = json.loads(Path(index["pl_query_groups"]).read_text())
    names = {name for _, name, chain, _, _ in pool.environment if chain == ligand}
    if features["ligand_ccd"] != chemistry["component"] or names != set(chemistry["atom_names"]):
        raise ValueError("vdM ligand identity or heavy atom names differ from installed chemistry")
    _bound_groups(features, pool, chemistry, directory, source)
    groups = _dump(directory / "groups.json", chemistry)
    inventory, targets = _polar_sites(features, pool, index, chemistry)
    observation = _dump(directory / "polar.json", {"polar_atoms": inventory, "source": source})
    proteins = list(features["protein_numbering"])
    grid = prepare(pool.source, ligand_chain=ligand, protein_chains=proteins, output_dir=directory / "grid",
                   columns=pool.model.xtra.get("vdm_columns"))
    conformers = Path(index["conformers"])
    goals = dict(schema="astrolabe.vdm_goal_context.v1", source=source, receptor_chain=receptor,
                 ligand_chain=ligand, fixed_protein_chains=sorted(set(proteins) - {receptor}),
                 conformer_catalog=dict(path=str(conformers),
                                        sha256=file_reference(conformers / "conformers.json")["sha256"]),
                 amino_acid_roles=file_reference(index["protein_roles"]), ligand_query_groups=groups,
                 polar_inventory=observation, polar_targets=targets, polar_center_radius_A=4.,
                 cavity_grid=grid, qualification="Heavy-atom contact and surface ordering only. "
                 "Role status concerns chemical typing. No native H-bond or BUNS measurement.")
    return dict(context=_dump(directory / "goals.json", goals), groups=groups,
                polar=observation, points=grid["points"], comparison_points=grid["comparison_points"])
