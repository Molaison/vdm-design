"""Execute the real core argv builder and backend CLI parser/config statements.

Set VDM_BACKEND_SOURCE to the external source checkout. The search and bank
publication are controlled fixtures: these tests verify the process boundary,
not native library search or the empty-PL goal-domain path.
"""
import argparse
import ast
from contextlib import ExitStack
import json
import logging
import os
from pathlib import Path
import sqlite3
import sys
from types import SimpleNamespace

import pytest

from vdm_design.engine import DesignEngine
from vdm_design.state import file_reference


@pytest.fixture
def boundary(tmp_path, monkeypatch):
    configured = os.environ.get("VDM_BACKEND_SOURCE")
    if not configured:
        pytest.skip("VDM_BACKEND_SOURCE is needed for the external parser contract")
    backend = Path(configured)
    monkeypatch.syspath_prepend(str(backend))
    from vdm_core.sampler_config import VdMSamplerConfig
    source = backend / "vdm_core/sample_vdm_with_anchor_ligand_polars_cg_first.py"
    tree = ast.parse(source.read_text())
    main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
    calls = []
    logger = logging.getLogger("vdm-contract")
    logger.setLevel(logging.INFO)
    groups = tmp_path / "groups.json"
    groups.write_text(json.dumps({"0_0": {"cg": "ph", "lgd_sel": ["C1"]}}))
    goals = tmp_path / "goals.json"
    goals.write_text("{}")
    database, compiled, pl = (tmp_path / name for name in ("db", "combs", "pl"))
    (database / "ph").mkdir(parents=True)
    compiled.mkdir()
    pl.mkdir()
    (compiled / "catalog.json").write_text("{}")
    (pl / "build.json").write_text("{}")

    class Sink:
        def __init__(self, path, context, output, provenance, compact):
            self.path, self.context, self.compact = path, json.loads(Path(context).read_text()), compact
        def __enter__(self): return self
        def __exit__(self, *exc):
            assert self.compact
            metadata = {"schema": "astrolabe.vdm_ligand_placement_bank.v2",
                        "goal_reference": {"context": {"context_sha256": file_reference(goals)["sha256"]},
                                           "traversal": {"width": self.context["goal_page"]}}}
            with sqlite3.connect(self.path) as db:
                db.execute("CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT)")
                db.executemany("INSERT INTO metadata VALUES(?,?)", [(k, json.dumps(v)) for k, v in metadata.items()])

    def process(_input, _output, _database, config, **kwargs):
        calls.append(config)
        return {"status": "completed", "total_vdms_found": 0, "processing_time": 0.}

    namespace = dict(__name__="vdm_core._contract", __package__="vdm_core", argparse=argparse,
                     os=os, Path=Path, logger=logger, ExitStack=ExitStack,
                     VdMSamplerConfig=VdMSamplerConfig, CompiledCatalog=lambda *args: object(),
                     PlacementBankSink=Sink, input_provenance=lambda *args: {},
                     process_structure_cg_first_polars=process)
    exec(compile(ast.Module(body=[main], type_ignores=[]), str(source), "exec"), namespace)

    def run(command, *, stdout, **kwargs):
        handler = logging.StreamHandler(stdout)
        handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
        logger.addHandler(handler)
        try:
            return SimpleNamespace(returncode=namespace["main"](command[3:]))
        finally:
            logger.removeHandler(handler)

    monkeypatch.setattr("vdm_design.engine.subprocess.run", run)
    kwargs = dict(python_bin=sys.executable, repo_path=backend, database_path=database, cg_atommap=groups,
                  compiled_catalog=compiled, pl_catalog=pl, pl_query_groups=groups, output_dir=tmp_path / "out")
    features = dict(structure=tmp_path / "parent.pdb", receptor_chain="A", ligand_chain="B", sequence="A",
                    residue_positions={1: 0}, positions={1: 0}, excluded_aas=(),
                    live_goals={"context": file_reference(goals), "groups": file_reference(groups)})
    return kwargs, features, calls


@pytest.mark.parametrize("options", [
    {}, {"source_channels": "combs"},
    {"source_channels": "combs_exact", "pl_backbone_gate": "phi_psi"},
    {"pl_backbone_gate": "phi_psi_ss", "rotamer_policy": "representatives_first",
     "typed_tolerances": {"position_A": .4, "axis_deg": 35, "plane_deg": 20}},
])
def test_core_arguments_reach_actual_backend_config(boundary, options):
    kwargs, features, calls = boundary
    with DesignEngine(**kwargs, **options) as engine:
        bank = engine._sample(features)
        assert bank.path.is_file()
        assert len(calls) == 1
        config = calls[0]
        assert config.source_channels == options.get("source_channels", "all")
        assert config.pl_backbone_gate == options.get("pl_backbone_gate", "none")
        assert config.pl_typed_tolerances == options.get("typed_tolerances")
        assert config.placement_bank_sink.context["allowed_residue_numbers"] == [1]
        assert config.indexed_backbone_gate == "exact"
        assert config.backbone_gating is True
        assert config.backbone_phi_psi_tol_deg == 35.
        assert engine.rotamer_policy == options.get("rotamer_policy", "random")


@pytest.mark.parametrize("option", [
    {"source_channels": "combs"}, {"pl_backbone_gate": "phi_psi"},
    {"typed_tolerances": {"position_A": .4}}, {"rotamer_policy": "representatives_first"},
])
def test_scientific_restore_rejects_a_different_experiment(boundary, option):
    kwargs, _features, _calls = boundary
    with DesignEngine(**kwargs) as original:
        state = original.snapshot_state(binding="run")
    with DesignEngine(**kwargs) as unchanged:
        unchanged.restore_state(state, binding="run")
    with DesignEngine(**kwargs, **option) as changed:
        with pytest.raises(ValueError, match="Incompatible"):
            changed.restore_state(state, binding="run")
