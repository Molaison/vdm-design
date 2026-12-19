# vdm-design

> **Astrolabe compatibility branch** | This branch packages the runtime source tree from
> `165e158e625a78cc2e545f2efdbc2a9133245c15` with the bundled sampler and its
> package data. Install the exact commit pinned by Astrolabe with the
> `sampler` extra. The local version label distinguishes this build from the older
> `0.2.0` package. The upstream documentation below describes the main branch.
> See `src/vdm_design/vdm_core/NOTICE.txt` for component provenance.

`vdm-design` generates ligand-anchored protein substitutions and writes the corresponding full-complex sidechain preview. The library, CLI and Astrolabe adapter use the same task 260 sampler. It consumes existing indexed COMBS and protein–ligand observations through the resident Designer process.

The maintained branch is `main`. Version `0.2.0` adds mandatory validation of the actual joint proposal, alongside exact placement and current-parent sequence deduplication. The [candidate repair report](docs/CANDIDATE_REPAIR_20261214.md) explains the COMBS/RIF comparison, concrete failures, fixes and evidence. The [earlier candidate audit](docs/CANDIDATE_FILTER_AUDIT_20261214.md) describes the pre-fix `c99bee0` behavior. The [Astrolabe adapter delivery](integration/astrolabe/README.md) uses the same core.

## Python and CLI

Install in a Python 3.10+ environment with `python -m pip install .`. Supply an external installation manifest, the matching Designer chemical-group map, and a Python interpreter with the Designer requirements. Use physical chain IDs and zero-based polymer positions for all sites and covalent endpoints.

```python
import json
from pathlib import Path
from vdm_design import DesignEngine, DesignRequest

job = json.loads(Path("request.json").read_text())
with DesignEngine.open(**job["installation"]) as engine:
    proposal = engine.propose(DesignRequest(**job["request"]))
    print(proposal.sequence, proposal.preview, proposal.evidence["repair_witness"])
```

```sh
vdm-design propose request.json --checkpoint state.json > proposal.json
vdm-design propose next-request.json --resume state.json --checkpoint state.json > next.json
```

[examples/01_request.json](examples/01_request.json) uses the first ADRB2–NVP draw of `composition-4/natural/gpcr101`. Set the paths to your copies of that parent, atom map, manifest directory and Designer interpreter, and supply the native validation configuration below. Relative request paths resolve from the working directory. The pinned `library_version` is the installation JSON SHA-256. The CLI returns JSON on stdout, with status `proposed` (exit 0), or `infeasible` with a scientific reason (exit 2). Invalid inputs, missing assets and backend failures exit 1. The Python API raises `ProposalInfeasible` with the same `reason`.

### Native interaction validation

Every output must pass the native observer. Configure `interaction_validation` in the installation arguments or manifest, or point `VDM_DESIGN_INTERACTION_VALIDATION` at that JSON configuration. Standalone example:

```json
{
  "command": ["/path/to/astrolabe-python", "-m", "vdm_design.native_worker", "--work-dir", "/path/to/run/native-validation"],
  "config": {
    "task_config": "/path/to/existing-task.yaml",
    "binder_chains": ["A"],
    "target_chains": ["B"],
    "extra_residue_params": ["/path/to/NVP.params"]
  },
  "timeout_seconds": 120
}
```

The observer interpreter needs PyRosetta, this package and the [reviewed Astrolabe integration](integration/astrolabe/README.md). That integration exposes a private-pose preprocessing callback in the existing audit and supplies its native chemistry/loading owners. Qualified covalent inputs instead supply `covalent_ccd` and `molfile_to_params` together, allowing the existing bound-chemistry loader to own parameterization. Commands are argv arrays, never shell strings. Missing observers and native failures raise an execution error; they are not scientific exhaustion.

The process stays alive across draws. It fixes the heavy coordinates and residue states, explicitly optimizes H, then runs the existing whole-context HBondSet/SASA audit. All declared polar edges must coexist in that one pose, and their actual residue-pair energies must be favorable. Every edited residue is also checked for newly introduced or worsened unfavorable repulsive pairs. Packing needs positive joint voxel gain plus an actual contact with an improved, attractive native sidechain Lennard-Jones contribution; an old backbone contact cannot provide that evidence. Polar removal requires a paired parent audit. Every accepted proposal must introduce no new reported buried unsatisfied polar atoms. Existing parent BUN can remain.

Read `proposal.evidence["interaction_validation"]` for the exact requirements, verified edges, observed states, H-only receipt, native pair energies, packing contacts and paired atomic delta. The certificate distinguishes a verified contact, joint packing improvement and removal of an unsatisfied polar atom. The heavy-only preview does not itself encode His tautomers or the optimized H coordinates. Downstream code must apply the recorded states and revalidate after coordinate changes. These checks apply to the reported pose and energy protocol; they do not measure experimental binding affinity or validate overall folding stability.

Pure removal of an observed BUN remains a valid repair. The native benchmark counts delivered unique sequences in three mutually exclusive categories: `interaction_only`, `polar_removal_only`, and `mixed_interaction_and_polar_removal`, derived from the final receipt's objectives. Pure removal contributes to BUN-repair output, while new-interaction output is reported separately; mixed repairs are not counted twice.

The energy policy uses the existing `ref2015` scorefunction: polar pairs must have negative weighted short-range interaction energy; an edited pair cannot rise above `max(parent_pair, 0)` while also increasing `fa_rep`. Packing contact uses native LJ surface gap ≤ 0.5 Å among CountPair-eligible heavy-atom pairs, together with negative and improved strict sidechain `fa_atr + fa_rep`, negative whole-pair energy and positive joint occupancy gain. Only a 1e−6 REU numerical tolerance is applied to energy comparisons. The native Etable BB/SC partition separates backbone and sidechain energy; native CountPair excludes or scales atom pairs according to bonded topology. Excluded covalent near-neighbors cannot supply the packing-contact evidence. This versioned policy binds certificates and checkpoints; the report records why the previous 0.75-radius broad clash test alone admitted strongly repulsive examples.

## Install the assets

1. Obtain the authorized task 260 Designer checkout at `a5408891cc6f0b9327d313adcc45400b68b76821` and prepare its interpreter using its `pyproject.toml` and `requirements.txt`. The resident sampler needs its native kernels. Provide a compatible `.vdm-native` cache or the C++17/OpenMP build tools required by Designer. The host library only imports NumPy, SciPy and Biopython. Reference CPU versions were Python 3.11, NumPy 1.26.4, SciPy 1.17.0 and Biopython 1.86.
2. Mount the existing COMBS vdMs, the matching compiled COMBS catalog for the atom map, the PL source catalog and compiled PL catalog, conformer catalog, `protein-roles.json`, ligand chemistry JSON, and installation JSON together with the Designer checkout. `asset_root` selects the directory containing `<atom-map-sha256>.json`. The `cg_atommap` input is the separate Designer map with `cg` and `lgd_sel` entries. Task 260 provides two installed chemistries, NVP and covalently bound ZBV. The BL1–ZBV benchmark declares `covalent_bonds` as `[[["A",12,"SG"],["B",0,"CAB"]]]`.
3. In the installation manifest (`astrolabe.vdm_ligand_index.v1`), set `backend` to the pinned resident Designer and `repo_path` to the configured Designer checkout identity. Set `database_path`, `compiled_catalog`, `pl_catalog`, `compiled_pl_catalog`, `conformers`, `pl_query_groups` and `protein_roles` to the mounted resources. Relative paths in this manifest resolve against `asset_root`. For portable deployment, mount the raw database at the `source_root` recorded in the existing compiled COMBS catalog (a container bind mount suffices). Preserve the source files, sizes and nanosecond mtimes checked by Designer. Additional paths inside frozen receipts may also require matching mounts.
4. [asset-versions.json](asset-versions.json) lists the source-run checksums for the atom maps, manifests, chemistry, roles and backend. Set `library_version` for an exact installation-manifest pin. Changing paths inside that JSON changes its pin. Compare the individual catalog receipts when deploying a relocated installation. Keep the compiled data external. No database rebuild is part of this workflow.

The extracted controller code comes from Apache-2.0 Astrolabe `1e9f6bf77d219e6da8dcb5c6b894e9c2eb422828` (previous report baseline `cc78ba4843192f2137dc236d4e29bc1df7ae87ac`). The package changes import boundaries, request construction, asset discovery, CLI and state binding. See [LICENSE](LICENSE). The external Designer declares MIT in its metadata and includes derived modules. Redistribution rights for the full Designer bundle, raw databases and derived PL indices have not been established here. Provision those assets through their owners. Upstream documents its code license and its separate database download in the [COMBS2024 repository](https://github.com/npolizzi/Combs2024).

## Sampling and recovery

`edit_budget` bounds the native seeded draw. A partial page draws the intended count against the mutable mask, searches single and paired repair modules and expands the page when needed. A successful draw includes the exact requested number of real substitutions, the placed source rows, a validated whole-complex sidechain preview and its native certificate. Inspect `evidence.repair_witness`, `interaction_validation`, `goal_traversal`, `placement_bank`, and each edit's `placement_path` and `source_provenance`. The placement bank retains source aliases. Heavy-atom proximity orders the search; exact target verification controls delivery. Single substitutions use the same multi-site core with `edit_budget=1`.

Use one engine per serial trajectory with an explicit integer seed per draw. `step` is optional telemetry. `parent_id` is the accepted parent identifier. Keep it fixed across rejections; change it with the accepted parent. Parent identity includes sequence, chains, mask, chemistry/bonds, coordinate path and content. New parent coordinates rebuild the bank while the resident Designer keeps its compiled indices. The source policy keeps dispatched full sequences across coordinate replacement for the same accepted sequence, and carries prior edits to related accepted parents. Standalone `propose` records delivery after the preview is written. In the same core build and runtime, an integer seed plus the same pre-draw scientific state reproduces the draw.

At a quiescent boundary, store `engine.snapshot_state(binding=request.run_id).to_dict()` with the caller's next request/seed. Restore with `engine.restore_state(record, binding=request.run_id)`. Keep the original bank, live goals, grids and their referenced paths. The checkpoint binds the sampling policy, installation, backend source, observer configuration and measured native protocol. Version 0.2 uses `compositional-validated-v3`; old proximity-only checkpoints are rejected rather than silently recertified. To replay an Astrolabe scientific snapshot, also supply the original `binder_chain`, `ligand_chain` installation settings and original checkpoint binding. Full Astrolabe trajectory journals additionally bind code, configuration and runtime. Resume those journals with the matching version. Concurrent calls on one engine are unsupported.

## Astrolabe

Use the [reviewed Astrolabe adapter](integration/astrolabe/README.md), then install this package into the **runtime interpreter** used by `scripts/astrolabe`. Updating the package alone does not convert an Astrolabe checkout that still contains the old embedded sampler. For an immutable image, install just this wheel with `python -m pip install --no-deps --target <mounted-directory> .` and add the mounted directory to the runtime profile's `env.PYTHONPATH`. Supply the three scientific dependencies in that interpreter. Set `VDM_DESIGN_ASSET_ROOT` in the runtime profile or retain the native installation under `astrolabe/assets/vdm_ligand`.

Keep the native `_type: vdm_ligand`, `VDMLigand` alias, selectors, `multi_site: true`, Designer parameters and `stages.*.mutation_num`. Run `scripts/astrolabe run --standalone INPUT.json --proposal-only --profile` with the existing task config. Astrolabe resolves the stage allocation, protected segments, and seed. The adapter calls `DesignEngine.prepare`, `sample` and `materialize`, validates the segment queue and returns the existing structure proposal. Batch reservations precede dispatch; only dispatched sequences enter the durable bank state. The native draw window, evaluator selection, scoring, acceptance and trajectory journal stay with Astrolabe.

## Verification and scope

`benchmarks/native_candidate_repair.py` runs the installed public API with native validation, records exact edit counts, failures and delivered certificates, and distinguishes a walltime limit from scientific exhaustion. The older `python -I tests/01_replay.py REQUEST.json TRAJECTORY_DIR` checks byte-level equivalence to archived pre-fix outputs and must be run at the matching historical source version; version 0.2 intentionally rejects archived invalid interaction witnesses. Working directories and covalent connection receipt locations are resolved before comparing underlying records.

The original extraction was frozen at `3739a12`. The refinement included early PL no-op filtering, an optional representative-first rotamer traversal, optional PL backbone and Typed geometry predicates, source-support accounting and proposal diagnostics; see its historical status in [docs/SCIENTIFIC_REFINEMENT.md](docs/SCIENTIFIC_REFINEMENT.md). Version 0.2 adds final physical admission, conservative parent-local eligibility and complete alternative atom/state search. It does not select new universal Typed/backbone cutoffs from the small selected-only calibration sample.

### Scientific experiment options

Pass these through the existing installation settings in the Python API, CLI request or Astrolabe adapter. The backend options require the reviewed patch described in [backend-patches/README.md](backend-patches/README.md). Both callers still use one installed Designer backend and one `vdm_design` core.

| Option | Default | Experimental comparison |
|---|---|---|
| `rotamer_policy` | `"random"` | `"representatives_first"` tries existing goal representatives before the complete original conformer domain. |
| `source_channels` | `"all"` | `"combs"`, `"combs_exact"`, `"all"` separate COMBS, PL Exact and PL Typed contributions. |
| `pl_backbone_gate` | `"none"` | `"phi_psi"` and `"phi_psi_ss"` use source and target peptide geometry; the latter also uses DSSP. Missing dimensions do not reject a hit and are counted; measured incompatibilities still reject it. |
| `typed_tolerances` | `null` | A mapping with required `position_A` and optional `axis_deg`, `plane_deg` applies independent geometric tests. Omitted or `null` angular values leave that angular dimension unconstrained. Chemical role signatures remain exact. |

Typed thresholds describe transfer errors between existing contact frames, not donor–acceptor distances. No new angular or positional values are recommended as universal defaults. PL backbone filtering currently uses an experimental 35° circular tolerance for each of φ and ψ; selected-contact retention alone does not establish its design value. Nondefault options bind the checkpoint. Changing backend source also changes its existing source identity, so a checkpoint from the old backend is not silently resumed with the new one.

Install the test environment with `python -m pip install -e '.[test]'` before running `python -m pytest -q`. Supply `VDM_BACKEND_SOURCE` as described in the backend patch instructions to include the actual parser-contract tests. [benchmarks/README.md](benchmarks/README.md) explains matched actual-edit controls, full candidate identities, timing boundaries and physical deltas. [docs/CURRENT_IMPLEMENTATION_MAP.md](docs/CURRENT_IMPLEMENTATION_MAP.md) separates the original capabilities from the refinement changes. [docs/REMOTE_RECOVERY.md](docs/REMOTE_RECOVERY.md) records the interrupted real runs and the commands needed to resume validation without duplicating jobs. New whole-trajectory performance, three-channel design ablation and post-prediction improvement remain unverified until those runs finish.

See [01_acceptance.md](01_acceptance.md) for the CPU replay results, source commits, alternative repair-graph boundary and local evidence layout.
