# Scientific and algorithmic refinement — delivery record

Historical pre-0.2 refinement record. See the [0.2 repair report](CANDIDATE_REPAIR_20261214.md) for the current physical admission rules, real native results and activated Astrolabe main integration.

## Outcome and evidence boundary

This branch implements a targeted PL materialization optimization, optional conformer/backbone/Typed policies, source-support accounting and a reusable scientific benchmark/diagnostic layer. It preserves the existing compositional sampler and standalone/Astrolabe core boundary. Independent review found and fixed actual counting, timing, provenance and angular-numerics errors.

The available native selected-contact data and historical predictions are sufficient to reject several unsupported defaults. They are not sufficient to establish a better whole-design policy, a universal 10× speedup, or new post-prediction physical improvement. The remote service failed after isolated worktrees and baseline runs were started; unresolved calls are recorded in [REMOTE_RECOVERY.md](REMOTE_RECOVERY.md). Local code, differential tests, real archived evidence and native-structure calibration continued independently.

The delivery commit contains this record, core changes, backend patch, executable tests and result tables. The parent is `3739a12f36812669a74ba9d0c936ca4fd1b31a3e`. The patch targets Designer `a5408891cc6f0b9327d313adcc45400b68b76821`. The Astrolabe main branch is outside this change.

## VDM-01 through VDM-09

“Complete” below applies only to the explicitly stated engineering/evidence scope. A successful fixture is not labeled a successful real trajectory. Every item is represented in this commit; backend implementation files are listed in the patch manifest.

| ID | Actual problem and source | Delivered implementation and evidence | Status and remaining work |
|---|---|---|---|
| **VDM-01** | `goal_order.py:draw`, `engine.py:_compute_combination_at_budget`: composition already implemented; real matched-edit speedup was inconsistent. | Preserved budget, conditional constraints, witness protection, paging and checkpoint semantics. New replay uses original schedules and verifies actual substitutions. | **Partial.** Existing composition retained and reviewed. New full-trajectory performance revalidation is blocked; no replacement sampler or speculative warm cache. |
| **VDM-02** | `vdm_core/compact_pl.py:insert`: PL transformed no-op coordinates before rejecting identity; COMBS already filtered early. | Packed AA/site metadata filters before `_transforms`. Frozen-code differential fixture preserves eligible coordinate/provenance bytes and raw hit counts; actual coordinate transforms 5→2. | **Complete for implementation and differential verification.** Real-bank materialization/time benefit remains unmeasured. Reapply only the reviewed backend patch and validate real outputs before promotion. |
| **VDM-03** | `WeightedSites.values`, `CompatibleSites._geometry`: identity-first fallback existed; first conformer was randomly offset. Actual predictor input is a separate identity. | Optional `representatives_first` tries goal representatives, then the complete circular domain; same feasible-sequence fixture uses 2→1 materializations. Coverage, conflict rescue, multiplicity neutrality and recovery tests pass. Full model-input hash is provided. | **Partial.** No conformers removed. Real proposal quality/throughput comparison and evaluator-side full-input deduplication integration are pending. Default remains random. |
| **VDM-04** | PL only aligns N–CA–C frame; this does not encode neighboring peptide φ/ψ or DSSP. | Optional `pl_backbone.py` derives true source/target peptide geometry and DSSP, pins source bytes, counts missing measurements and uses circular differences. Selected-source sensitivity is recorded separately. | **Partial.** Implemented and calibrated on selected native contacts. Full candidate-loss, feasible-sequence, quality and time comparisons remain pending. Default remains no extra gate. |
| **VDM-05** | `pl_catalog.py`, `pl_spatial.py`, `batch_pl.py`: old Typed RMSD conflated independent geometric quantities. | Independent center/axis/unsigned-plane predicates; exact chemical role signatures retained; conservative grid/kernel bounds; vectorized exact filtering. Python dense and real C++ native query comparisons pass. Numerical zero-tolerance defect found and fixed. | **Partial.** Algorithmic coverage checked; selected geometry sensitivity measured. Interaction-class H-bond calibration and whole-library cost/quality still pending. Legacy default retained. |
| **VDM-06** | Source scores and counts were easy to mistake for independent support or energies. | `priors.py` separates hits, observations, PDB support, supplied independent clusters, enrichment and experimental sequence weights. Real selected aliases deduplicated; malformed source identities rejected. | **Partial; default weighting is no-go on current evidence.** Beads template weighting was not verified from its actual code/trace. No validated homology clusters or complete background denominator; no empirical support for replacing uniform identity prior. |
| **VDM-07** | Witness/proxy improvements could hide new BUN or repulsion; fixed previews could lose contacts after prediction. | `diagnostics.py` compares reported audit inventories when protocol and chain groups agree; `audit_replay.py` connects the existing evaluator protocol. Historical sequence/sample outcomes and contact retention recomputed. No arbitrary weighted total. | **Partial.** Reusable diagnostics and historical failure analysis complete. The caller must supply complete inventories for whole-complex claims. New policy arms and linked predicted audits are still required. |
| **VDM-08** | No controlled three-channel/new-policy causal comparison under identical edits, parents and timing. | `benchmarking.py` and `replay.py` capture all attempts, code/assets, matched edits, time boundaries and available funnel stages. Baseline process started; unknown outcomes preserved. | **Blocked for new native/GPU experiment.** COMBS-only, COMBS+Exact, all-channel and independent policy arms have not passed real acceptance. Missing stages remain null. |
| **VDM-09** | Preserve independent package and one Astrolabe scientific implementation. | Same `DesignEngine`; adapter forwards options; backend patch installed once for both clients. README, map, patch/application instructions and recovery runbook updated. | **Partial.** Source-level interface/default-state compatibility reviewed. New patched-backend native Astrolabe proposal and recovery replay still pending. No Astrolabe-main merge. |

## Scientific decisions supported by real evidence

### Prediction score and physical repair must be measured separately

The historical archive is pinned by SHA-256 `aa40ebce41441a2578bc05427aa6265b573dcaca3421a90de2b19ca938364537`. Its per-file hashes, paired records and recalculation are in [historical-calibration](../benchmarks/results/historical-calibration/README.md). These experiments predate composition-4 and do not measure this branch's effect.

| Historical experiment | Unique sequences per 10 proposal slots | Better original evaluator score | Of improved sequences: worse BUN / worse repulsion |
|---|---:|---:|---:|
| GPCR old baseline | 3 | 1 | 0 / 1 |
| GPCR PL candidate | 10 | 4 | 1 / 1 |
| ZBV old baseline | 3 | 1 | 1 / 1 |
| ZBV PL candidate | 10 | 7 | 7 / 7 |

For the selected ZBV double substitution, the direct ligand H bond survived in 5/5 predicted samples while the second-shell support survived in 0/5. The preview reduced BUN by two; the predictions increased BUN by 7, 7, 7, 5 and 10. The five samples remain one sequence-level design, not five successful designs.

In a different archived 50-preview set, 41 proposals had zero unmatched polar-center proxy; 14 of those still introduced an independently audited unsatisfied atom. All ten cavity witnesses increased packing, but none established ligand H-bond repair. The appropriate response is to retain separate target repair, new burden and predicted-outcome measurements. These data do not determine a new mixture of hand-chosen ranking weights.

### Natural support is not the count of returned rows

`benchmarks/support_evidence.py` independently recalculates [selected-source-support.json](../benchmarks/results/selected-source-support.json): 25 selected aliases correspond to 23 observations, 16 assembly files, 15 PDB IDs and 17 assembly-specific residue–ligand pairs. All 55 source-center contact annotations are packing proximity. The selected data provide no complete homolog-independence labels. `independent_source_support` remains null.

The simple baseline is uniform AA identity mass; optional source shares and COMBS-style enrichment are explicit analysis utilities. A PDB count is not renamed “independent support,” and a C-score is not interpreted as binding free energy. No weighted default is promoted from selected-only outcomes.

### Typed matching and backbone gates remain experiments

The exact native source reconstruction and DSSP result receipts are in `benchmarks/results/native-selected-calibration/`. The scientific method, sampling scope and primary-source comparison are documented alongside those results. Frames are checked against their recorded source SHA; a changed downloaded assembly is excluded rather than substituted.

Selected Typed hits passing the old 0.5 Å virtual-point RMSD can have materially different center, axis and plane errors. The new predicate allows those dimensions to be tested independently. Its conservative bound covers the accepted domain, including axial freedom and unsigned-plane ambiguity. A broad safe bound can increase coarse-search work; native coverage tests establish correctness, not a throughput improvement.

The selected sample is predominantly packing evidence. It cannot calibrate universal hydrogen-bond orientation tolerances. Similarly, deleting native placements by φ/ψ or DSSP is not itself evidence of better sequences. Both policies therefore remain opt-in until matched candidate/sequence/quality comparisons exist.

The measured sample contains 24 PL aliases from 15 byte-matching assemblies; one changed downloaded assembly was excluded. These aliases represent 22 observations and 14 selected proposal-edit instances, not 24 independent structures or globally unique coordinate placements. The backbone result is 24/24 retained with no extra gate, 10/24 with circular φ/ψ differences at 35°, and the same 10/24 with φ/ψ plus DSSP. The one unknown source SS annotation belongs to an alias already rejected by measured angles; every selected target SS is known.

Of 23 reconstructable Typed aliases, 11 pass center/axis/plane limits of 0.5 Å / 30° / 30°, 17 pass 0.5 Å / 60° / 60°, and 22 pass 0.75 Å / 60° / 60°. These are sensitivity hypotheses evaluated on hits selected by the old matcher. They do not estimate whole-library recall or improved sequences. Independent verification reproduced 96 φ/ψ values, all 23 frame metrics and all 1,472 memberships in the 64-policy grid. Independent native DSSP outputs matched 573 GPCR, 238 ZBV and 1,936 multi-chain source assignments.

## Verification and review

The validation manifest in `benchmarks/results/refinement-validation.json` records actual commands, environment, results and patch checks. Install the core package before running its tests. Backend tests require the supplied patch and frozen base source for differential comparison; the test documents its minimal import fixture and compiles the real native descriptor kernel.

Independent review reports are in `docs/reviews/`: sampler reviewed evidence/statistics; evidence reviewer checked scientific predicates and native recall; scientist reviewed PL early filtering; integration review checked argument and state propagation. Actual defects were fixed and retested before delivery. The reviews identify the remaining full-native empty-PL-bank/adapter acceptance boundary explicitly.

## Accepted no-go decisions

1. Do not reimplement VDM-01, COMBS early no-op or identity-first fallback already present in the audited source.
2. Do not remove alternative rotamers to improve apparent latency; retain full-domain rescue.
3. Do not adopt universal Typed angle/distance or PL backbone defaults from a selected packing-heavy sample.
4. Do not use raw hits, selected PDB counts or uncalibrated C-score combinations as a default sequence ranking.
5. Do not treat witness coverage, cavity filling or confidence-score gain as net physical improvement.
6. Do not add a warm-view cache until profiling shows a meaningful bottleneck and equivalent recovery/coverage can be checked.
7. Do not claim a new ≥10× result from timed-out/unknown runs, changed observer boundaries, fewer edits or historical experiments.

## Required continuation

Use [REMOTE_RECOVERY.md](REMOTE_RECOVERY.md) to inspect already-started jobs first. Deploy the exact reviewed core/backend pair into isolated worktrees, regenerate run identities, then run a final-observer frozen baseline and matched actual-edit arms on the same parent schedules. Preserve failures and the full candidate domain. Link full parent/preview/predicted audits under one evaluator protocol before choosing any new default. Only measured gains in useful improvements per wall time justify promotion.
