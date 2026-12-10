"""Public parent and result contract. Site indices follow zero-based polymer order."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class DesignRequest:
    structure: str | Path
    receptor_chain: str
    ligand_chain: str
    ligand_ccd: str
    mutable_sites: list[int]
    seed: int | None
    edit_budget: int
    covalent_bonds: tuple = ()  # pairs of (physical chain, zero-based polymer index, atom name)
    other_ccds: dict[str, str] = field(default_factory=dict)
    excluded_aas: tuple[str, ...] = ()
    assembly: str = ""
    step: int | None = None
    parent_id: int = 0
    run_id: str = "standalone"


@dataclass(frozen=True)
class Proposal:
    sequence: str
    edits: list[dict]
    preview: str
    evidence: dict
    status: str = "proposed"


class ProposalInfeasible(ValueError):
    def __init__(self, reason, message):
        self.reason = reason
        super().__init__(message)
