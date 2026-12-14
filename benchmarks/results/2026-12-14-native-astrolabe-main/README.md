# Current-main Astrolabe canary with installed vdM 0.2.0

The public Astrolabe proposal-only command returned one final-qualified **A:D273S** proposal in **307.583 s**. It used the existing task, mask, seed and chemistry through the current-main adapter and an installed vdM 0.2.0 wheel. The adapter started the resident native observer internally. This is the final integration positive example; it did not require a separate user validation workflow.

## Delivered proposal

Residue labels below use **one-based physical chain ordinals**. Core placement position 272 is A:273. These labels are not automatically PDB/mmCIF author residue numbers.

| Measured property | Result |
|---|---:|
| Mutation | A:D273S |
| Objective category | `interaction_only` |
| Declared / natively verified heavy-atom HB claims | 1 / 1 |
| Exact claimed interaction | NVP B:1 N8 donor → SER A:273 OG acceptor |
| Native HB energy | −0.6193718278371166 REU |
| Complete claimed residue-pair weighted energy | −0.8276610777107498 REU |
| New full-complex buried unsatisfied atoms | 0 |
| Full-complex buried unsatisfied count, parent → child | 208 → 208 |
| Interface buried unsatisfied count, parent → child | 3 → 3 |
| Newly unfavorable edited-residue pairs with increased repulsion | 0 |
| H optimization performed | Yes |
| Heavy coordinates after H optimization | Exactly unchanged from the loaded candidate |

The accepted preview SHA256 is `5c9fff1161a3f5e211038219089a42cc4e87dfe44797430b5bf305d3eb7d523f`. The parent SHA256 is `c05127dcf814c9d9a8f8c9110da2a27fefe1031c438d8839919b8903fbce9c2f`. Both source files were checked against the native receipt before archiving. Compressed copies preserve their original bytes.

The earlier integration-worktree v4 canary delivered the same candidate-coordinate SHA256. The two runs demonstrate two execution paths for **one unique positive candidate**, rather than two independent designs. This final main-port run is the primary integration evidence.

## Search accounting

The run performed **29 new native measurements**. The primary result recorded for each new measurement was:

| Primary result | New native measurements |
|---|---:|
| Unverified claimed HB | 8 |
| Removal target was not natively buried and unsatisfied | 6 |
| Newly unfavorable edited pair with increased repulsion | 7 |
| Newly buried unsatisfied atom | 1 |
| Nonpositive joint packing gain | 6 |
| Accepted | 1 |
| **Total** | **29** |

There were also **28 cached-observation witness assessments**. `observer_counts` contains all 57 witness assessments, while `primary_native_results` contains the 29 new-measurement results. These counters answer different questions and must not be added together as native measurements.

`derived-counts.json` classifies only accepted receipts into mutually exclusive categories: `interaction_only`, `polar_removal_only`, and `mixed_interaction_and_polar_removal`. This run has counts **1 / 0 / 0**. The separate gpcr101 v5 run has **0 / 1 / 0** for S175G; that repair is not counted as a new interaction. Classification uses the existing native receipts and introduces no new measurement or gate change.

## Execution and source identity

- Public entry point: `scripts/astrolabe run --standalone input.json --proposal-only --profile`, pinned to CPUs 8 and 9. Full command, runtime and task are archived.
- vdM runtime: installed `vdm-design 0.2.0`, bound from the task-owned `runtime-packages/vdm-design-0.2.0` directory into `/opt/vdm-core`. The wheel-install receipt verifies all 23 modules against the frozen source. This run did not bind the repository source directory in its place.
- Astrolabe baseline: `ea2f6b26b8f9153e14d3b52b6d7f9cf77f0b6bf0`. The tested minimal port was subsequently committed as `2c76c7a4e74eb837926997aab499c9a174c02775`. The delivery receipt verifies every one of the 545 archived `astrolabe/*.py` files against the canary source map; only documentation was finalized afterward.
- Canonical Astrolabe Python-source digest: `666cfdf2e89398d4f054ec016e50338ea3093f59102226b687653eada1612e01`.
- Energy policy SHA256: `64b66296927c7bb4db4aaf86096d6215f709a0f461165d71327d8e2f02706587`.
- Native identity SHA256: `4809b0bc92e02be70ff85223a83da100361386409bb508f512630f9f711e9a3d`.
- Native protocol SHA256: `fefd4b8cf48640c98ca56be0c9f0826fb66f7d78d7f88f57d41440aab9660173`.

The command exited 0 without an operational stop. Timing includes the full public CLI path and is an observed run time, not a controlled performance comparison with earlier searches.

## Adjacent integration checks

The same SIF ran the cold-import check with a deliberate import blocker for `vdm_design`. All nine startup, recovery, disabled/null/non-vdM and selected-resource declaration checks passed. Four targeted resource-compatibility tests passed, with six unrelated tests deselected. Their commands, logs and combined receipt are included. The earlier CPU-only attempt missing `omegaconf` remains in the owned original records; it was not reported as a pass.

## Evidence files and scope

`summary.json` is the readable measured result. `proposal-evidence.json.gz` preserves the full public proposal receipt; `admissions.jsonl.gz` preserves per-new-measurement decisions. `candidate-preview.cif.gz` and `parent.cif.gz` preserve the measured structures. The task, runtime, exact command, process result, source map, package-install receipt and Astrolabe delivery receipt make the execution traceable. `artifact-provenance.json` records original and archived file hashes.

These observations establish that this fixed candidate, explicit chemical state and native protocol satisfy the implemented HB, BUN, pair-energy and coordinate-integrity gates. They do not measure experimental affinity or stability. The canary itself used the isolated current-main port and installed package; deployment of regular production entry points is recorded separately.
