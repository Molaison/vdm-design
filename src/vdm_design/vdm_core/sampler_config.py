"""Shared ligand sampler definitions independent of optional GPU/PDB export code."""
import logging
from typing import Dict, List, Optional


logger = logging.getLogger(__name__)


class VdMSamplerConfig:
    """Configuration class for vdM sampler parameters."""

    def __init__(self):
        # Default vdM mapping for MTX ligand
        self.vdm_cg_aa_atommap_dict_MTX = {
            (0, 0): {
                "cg": "conh2",
                "lgd_sel": ["N", "O", "C", "C11"],
                "represent_name": "NE2",
                "correspond_resname": "GLN",
                "correspond_names": ["NE2", "OE1", "CD", "CG"],
            },
            (0, 1): {
                "cg": "conh2",
                "lgd_sel": ["N", "O", "C", "C11"],
                "represent_name": "ND2",
                "correspond_resname": "ASN",
                "correspond_names": ["ND2", "OD1", "CG", "CB"],
            },
            (1, 0): {
                "cg": "coo",
                "lgd_sel": ["CA", "CT", "O1", "O2"],
                "represent_name": "OD1",
                "correspond_resname": "ASP",
                "correspond_names": ["CB", "CG", "OD1", "OD2"],
            },
            (1, 1): {
                "cg": "coo",
                "lgd_sel": ["CA", "CT", "O1", "O2"],
                "represent_name": "OE1",
                "correspond_resname": "GLU",
                "correspond_names": ["CG", "CD", "OE1", "OE2"],
            },
            (2, 0): {
                "cg": "coo",
                "lgd_sel": ["CB", "CG", "OE1", "OE2"],
                "represent_name": "OD1",
                "correspond_resname": "ASP",
                "correspond_names": ["CB", "CG", "OD1", "OD2"],
            },
            (2, 1): {
                "cg": "coo",
                "lgd_sel": ["CB", "CG", "OE1", "OE2"],
                "represent_name": "OE1",
                "correspond_resname": "GLU",
                "correspond_names": ["CG", "CD", "OE1", "OE2"],
            },
            (5, 0): {
                "cg": "ccn",
                "lgd_sel": ["C4A", "C4", "NA4"],
                "represent_name": "NZ",
                "correspond_resname": "LYS",
                "correspond_names": ["CD", "CE", "NZ"],
            },
            (5, 1): {
                "cg": "ccn",
                "lgd_sel": ["N3", "C4", "NA4"],
                "represent_name": "NZ",
                "correspond_resname": "LYS",
                "correspond_names": ["CD", "CE", "NZ"],
            },
            (5, 2): {
                "cg": "ccn",
                "lgd_sel": ["N1", "C2", "NA2"],
                "represent_name": "NZ",
                "correspond_resname": "LYS",
                "correspond_names": ["CD", "CE", "NZ"],
            },
            (5, 3): {
                "cg": "ccn",
                "lgd_sel": ["N3", "C2", "NA2"],
                "represent_name": "NZ",
                "correspond_resname": "LYS",
                "correspond_names": ["CD", "CE", "NZ"],
            },
        }


        # Allowed amino acid types for each chemical group
        self.allowed_aa_types: Dict[str, Optional[List[str]]] = {
            "conh2": None,
            "coo": None,
            "ccn": None
        }

        # Default parameters
        self.rmsd_threshold = 0.75
        self.clash_radius = 2.3
        self.interface_distance = 5.0

        # Backbone/SSE gating (simple, effective pruning)
        # - Uses template phi/psi (computed from backbone atoms) and optionally vdM dssp/phi/psi columns if present.
        # - Implemented in CG-first sampler; safe fallback when columns are missing.
        self.backbone_gating = True
        self.backbone_phi_psi_tol_deg = 35.0
        self.backbone_bin_deg = 20.0
        self.backbone_use_dssp = True
        self.backbone_cache_max = 32

        # vdM-template clash filtering (remove vdMs that clash with the fixed template protein)
        self.filter_template_clash = True
        self.template_clash_radius = 2.3
        self.protein_expr = "protein"
        self.ligand_expr = "hetero"

        # Debug mode settings
        self.debug_mode = False
        self.debug_max_residues = 1

        # H-bond saturation filter
        self.eligible_residues_per_cg: Optional[Dict] = None

def make_ligpro_interface(
    structure, protein_expr="protein", ligand_expr="hetero", distance=5.0
):
    """
    Identify protein-ligand interface residues.
    Same as CPU version.
    """
    try:
        interface = structure.select(
            # IMPORTANT: wrap ligand_expr in parentheses so compound expressions like
            # "chain C and hetero" are scoped correctly inside the "of (...)" clause.
            f"({protein_expr}) and (within {distance} of ({ligand_expr}))"
        )

        if interface is None:
            logger.warning("No interface residues found")
            return []

        interface_resnums = interface.getResnums().tolist()
        interface_chids = interface.getChids().tolist()

        seg_chain_id = list(zip(interface_chids, interface_resnums))
        return list(set(seg_chain_id))

    except Exception as e:
        logger.error(f"Error in interface identification: {e}")
        return []
