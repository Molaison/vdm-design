# vdm-design

`vdm-design` generates ligand-anchored protein substitutions and writes the corresponding full-complex sidechain preview. The library, CLI and Astrolabe adapter use the same task 260 sampler. It consumes existing indexed COMBS and protein–ligand observations through the resident Designer process.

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

[examples/01_request.json](examples/01_request.json) uses the first ADRB2–NVP draw of `composition-4/natural/gpcr101`. Set the paths to your copies of that parent, atom map, manifest directory and Designer interpreter. Relative request paths resolve from the working directory. The pinned `library_version` is the installation JSON SHA-256. The CLI returns JSON on stdout, with status `proposed` (exit 0), or `infeasible` with a scientific reason (exit 2). Invalid inputs, missing assets and backend failures exit 1. The Python API raises `ProposalInfeasible` with the same `reason`.

## Install the assets

1. Obtain the authorized task 260 Designer checkout at `a5408891cc6f0b9327d313adcc45400b68b76821` and prepare its interpreter using its `pyproject.toml` and `requirements.txt`. The resident sampler needs its native kernels. Provide a compatible `.vdm-native` cache or the C++17/OpenMP build tools required by Designer. The host library only imports NumPy, SciPy and Biopython. Reference CPU versions were Python 3.11, NumPy 1.26.4, SciPy 1.17.0 and Biopython 1.86.
2. Mount the existing COMBS vdMs, the matching compiled COMBS catalog for the atom map, the PL source catalog and compiled PL catalog, conformer catalog, `protein-roles.json`, ligand chemistry JSON, and installation JSON together with the Designer checkout. `asset_root` selects the directory containing `<atom-map-sha256>.json`. The `cg_atommap` input is the separate Designer map with `cg` and `lgd_sel` entries. Task 260 provides two installed chemistries, NVP and covalently bound ZBV. The BL1–ZBV benchmark declares `covalent_bonds` as `[[["A",12,"SG"],["B",0,"CAB"]]]`.
3. In the installation manifest (`astrolabe.vdm_ligand_index.v1`), set `backend` to the pinned resident Designer and `repo_path` to the configured Designer checkout identity. Set `database_path`, `compiled_catalog`, `pl_catalog`, `compiled_pl_catalog`, `conformers`, `pl_query_groups` and `protein_roles` to the mounted resources. Relative paths in this manifest resolve against `asset_root`. For portable deployment, mount the raw database at the `source_root` recorded in the existing compiled COMBS catalog (a container bind mount suffices). Preserve the source files, sizes and nanosecond mtimes checked by Designer. Additional paths inside frozen receipts may also require matching mounts.
4. [asset-versions.json](asset-versions.json) lists the source-run checksums for the atom maps, manifests, chemistry, roles and backend. Set `library_version` for an exact installation-manifest pin. Changing paths inside that JSON changes its pin. Compare the individual catalog receipts when deploying a relocated installation. Keep the compiled data external. No database rebuild is part of this workflow.

The extracted controller code comes from Apache-2.0 Astrolabe `1e9f6bf77d219e6da8dcb5c6b894e9c2eb422828` (previous report baseline `cc78ba4843192f2137dc236d4e29bc1df7ae87ac`). The package changes import boundaries, request construction, asset discovery, CLI and state binding. See [LICENSE](LICENSE). The external Designer declares MIT in its metadata and includes derived modules. Redistribution rights for the full Designer bundle, raw databases and derived PL indices have not been established here. Provision those assets through their owners. Upstream documents its code license and its separate database download in the [COMBS2024 repository](https://github.com/npolizzi/Combs2024).

## Sampling and recovery

`edit_budget` bounds the native seeded draw. A partial page draws the intended count against the mutable mask, searches single and paired repair modules and expands the page when needed. A successful draw includes the exact requested number of real substitutions, the placed source rows and a whole-complex sidechain preview. Inspect `evidence.repair_witness`, `goal_traversal`, `placement_bank`, and each edit's `placement_path` and `source_provenance`. The placement bank retains source aliases. Heavy-atom proximity and cavity evidence are geometric proxies. They do not measure binding affinity.

Use one engine per serial trajectory with an explicit integer seed per draw. `step` is optional telemetry. `parent_id` is the accepted parent identifier. Keep it fixed across rejections; change it with the accepted parent. Parent identity includes sequence, chains, mask, chemistry/bonds, coordinate path and content. New parent coordinates rebuild the bank while the resident Designer keeps its compiled indices. The source policy keeps dispatched full sequences across coordinate replacement for the same accepted sequence, and carries prior edits to related accepted parents. Standalone `propose` records delivery after the preview is written. An integer seed plus the same pre-draw scientific state reproduces the draw.

At a quiescent boundary, store `engine.snapshot_state(binding=request.run_id).to_dict()` with the caller's next request/seed. Restore with `engine.restore_state(record, binding=request.run_id)`. Keep the original bank, live goals, grids and their referenced paths. The checkpoint binds the sampling policy, installation and backend source identity. To replay an Astrolabe scientific snapshot, also supply the original `binder_chain`, `ligand_chain` installation settings and original checkpoint binding. Full Astrolabe trajectory journals additionally bind code, configuration and runtime. Resume those journals with the matching version. Concurrent calls on one engine are unsupported.

## Astrolabe

Install this package into the **runtime interpreter** used by `scripts/astrolabe` on the integration branch `feat/vdm-design-core`. For an immutable image, install just this wheel with `python -m pip install --no-deps --target <mounted-directory> .` and add the mounted directory to the runtime profile's `env.PYTHONPATH`. Supply the three scientific dependencies in that interpreter. Set `VDM_DESIGN_ASSET_ROOT` in the runtime profile or retain the native installation under `astrolabe/assets/vdm_ligand`.

Keep the native `_type: vdm_ligand`, `VDMLigand` alias, selectors, `multi_site: true`, Designer parameters and `stages.*.mutation_num`. Run `scripts/astrolabe run --standalone INPUT.json --proposal-only --profile` with the existing task config. Astrolabe resolves the stage allocation, protected segments, and seed. The adapter calls `DesignEngine.prepare`, `sample` and `materialize`, validates the segment queue and returns the existing structure proposal. Batch reservations precede dispatch; only dispatched sequences enter the durable bank state. The native draw window, evaluator selection, scoring, acceptance and trajectory journal stay with Astrolabe.

## Verification and scope

`python -I tests/01_replay.py REQUEST.json TRAJECTORY_DIR` runs the installed public API against real `workload.json` and `records.jsonl`, following their parent schedule and seeds. `--cli-result PATH` also checks the first CLI proposal. The comparison covers the actual edits, placement row and source provenance, witnesses, cache/expansion behavior and full preview file bytes. Working directories and covalent connection receipt locations are resolved before comparing the underlying records. Use a fresh writable output directory and the source version's referenced files.

The mainline uses the task 260 compositional sampler. VDM-02..08 (early no-op filtering, lazy rotamers, PL backbone, independent typed tolerances, popularity, delta and ablations) remain outside this extraction. CPU replay verifies preservation of the supplied sampling behavior. Independent biological validation, GPU inference and deployment on a second host were outside this run.

See [01_acceptance.md](01_acceptance.md) for the CPU replay results, source commits, alternative repair-graph boundary and local evidence layout.
