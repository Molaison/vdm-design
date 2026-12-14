# Current Implementation Map

Historical map of the pre-0.2 extraction and refinement. The current native admission, actual Astrolabe main integration and validation results are documented in the [0.2 repair report](CANDIDATE_REPAIR_20261214.md).

## Audited revisions and ownership

The starting state was checked against actual Git state and source, rather than a historical task label.

| Component | Verified starting state | Role |
|---|---|---|
| `Molaison/vdm-design` | clean `main` at `3739a12f36812669a74ba9d0c936ca4fd1b31a3e`; no open PR found | Request, scientific controller, placement search, preview and recovery |
| Task-260 Designer | clean `a5408891cc6f0b9327d313adcc45400b68b76821` | COMBS/PL catalogs, native descriptor query, coordinate materialization |
| Astrolabe integration | clean `feat/vdm-design-core` at `4f5de2ce5f17048473a0578d5d3494b4afcf6daf` | Thin adapter to `DesignEngine`; owns trajectory/evaluator lifecycle |

The historical name `delivery/astrolabe-adapter` was not the observed active branch. The inspected extraction thread was idle, and no task-260 worker was found running before the new isolated worktrees were created. A later remote service failure interrupted live validation; it did not authorize assuming any outstanding run had finished.

The local starting tree was fetched at the exact GitHub commit and every original blob was hash-checked. The original commit object was then reconstructed from its Git metadata and accepted only after its SHA-1 exactly matched upstream; the local working branch uses that authenticated content as a shallow base. The delivery commit is based on the real upstream commit above. The backend remains an external installed dependency. This repository carries a reviewable patch, not a second executable copy of its scientific implementation.

## From natural evidence to an evaluated proposal

1. **Observation.** COMBS stores a natural chemical-group/residue relationship; PL stores a residue–ligand observation with source structure, coordinates and chemistry provenance. Repeated structures and assemblies are not automatically independent evidence.
2. **Descriptor hit.** One observation can create multiple symmetry permutations, typed frames and target-site hits. Exact matches use the matching fragment chemistry. Typed matches use the declared chemical role signature and a frame with a center, directed axis and, when defined, an in-plane point.
3. **Placement.** The backend maps source coordinates through the target residue backbone frame. The compact bank retains coordinate placements and their source aliases. A different alias can explain the same placement.
4. **Sequence identity.** `WeightedSites` groups candidates by target position and amino-acid identity. `CompatibleSites` selects an unseen identity assignment and searches its conformer domains. `GoalOrder` first seeks useful single/pair repair witnesses and composes them under the real edit budget.
5. **Proposal.** The core checks whole-combination feasibility, writes a full-complex preview, records placements and witnesses, and marks a dispatched sequence as seen through `record_dispatched_combination`. Batch reservations protect pending deliveries.
6. **Model input and outcome.** Astrolabe/caller constructs the actual predictor input, including templates, ligand, seed and evaluator settings. `diagnostics.model_input_identity` can identify that input. This branch does not replace the caller's scheduler with a new deduplication registry. Predicted physical deltas require linked, compatible audits.

These are different identity domains. A candidate funnel must measure each stage explicitly; missing stages remain `null`. The number of conformer combinations can exceed the number of individual placements, so monotone counts are not imposed across incompatible domains.

## Source-level capability map

Paths under `vdm_core/` refer to the pinned external Designer plus the supplied patch. Other paths refer to this package.

| Capability | Actual source boundary | Baseline finding | Change / remaining gap |
|---|---|---|---|
| COMBS compiled lookup | `vdm_core/compiled_catalog.py`, `indexed_cg.py`, `goal_domains.py:GoalDomainQuery` | Implemented; immutable indexed geometry is reused. | Preserved. No rebuild or smaller library substituted. |
| COMBS backbone context | `goal_domains.py:BackboneRanges`, `_backbone_columns`, goal-domain query | Backbone selection already exists in the optimized route; original COMBS policies vary by backbone dependence and contact class. | Preserved; PL conditioning is a separate option, not an assumed universal COMBS rule. |
| PL Exact/Typed index | `vdm_core/pl_spatial.py:SpatialPL`, `batch_pl.py`, `pl_catalog.py` | Complete signature/cell index; native batch query; no nearest-k truncation. Exact used real-fragment atom RMSD; Typed used virtual-frame-point RMSD, both with 0.5 Å defaults. | Optional independent Typed predicate and a conservative coarse radius; original Exact/default Typed path retained. |
| Typed frame | `pl_catalog.py:descriptor_points`, `_descriptor`, `_role_observation` | Center; normalized directed base axis; projected in-plane point when defined. Signature enforces declared role compatibility. Symmetry/frame aliases are observable. | Center, axis and unsigned plane-normal errors are separate. A two-point frame leaves axial rotation free. No new interaction class is invented. |
| COMBS no-op elimination | `goal_domains.py` before `_states` | Already excludes parent AA before coordinates. | **No-go:** no duplicate implementation. |
| PL no-op elimination | `vdm_core/compact_pl.py:insert`, `_transforms` | Parent-AA check occurred after coordinate work. | Metadata eligibility now precedes coordinate transforms; eligible placement/source outputs checked against frozen code. |
| Sequence-first organization | `src/vdm_design/bank.py:WeightedSites._index`; `constraints.py:draw_unique` | Compact banks already use a uniform AA-identity prior; conformer multiplicity does not directly multiply it. | Preserved. Natural observation counts are not installed as sequence weights. |
| Lazy alternative conformers | `WeightedSites.values`; `CompatibleSites._candidate`, `_geometry` | Lazy loading, caching and full-domain fallback already exist. | Optional representative-first traversal; all original alternatives remain reachable. |
| Goal ordering | `goal_order.py:_plans`, `_modules`, `coordinated_pairs`, `draw` | Existing phase rotation, geometric risk, packing and goal-priority heuristics; source `C_score` is not the compact-bank sequence prior. | Diagnostics expose failures. No unsupported new weighted score. Full policy-outcome comparison remains open. |
| Joint compatibility | `constraints.py`, `goal_order.py:draw`; native final clash check | Conditional old-sidechain displacement, partner protection, disjoint positions and joint checks. | Preserved; no singleton pruning that would delete a rescuable combination. |
| Mutation budget and pagination | `engine.py:_compute_combination_at_budget` | Fixes real edit count before paging and never reduces it on expansion; checks returned sequence differences. | Preserved and covered by replay controls/contract tests. |
| Sequence dispatch deduplication | `engine.py` seen sets, batch reservations and `record_dispatched_combination` | Present for delivered sequences. | Distinct full model-input identity added as diagnostics; evaluator-side cross-run dedup remains caller work. |
| Recovery | `engine.py:_state_identity`, `snapshot_state`, `restore_state`; `state.py` | Binds parent, bank, assets, backend source and scientific state. | Nondefault experiments bind state; original all-default fields are preserved. Changed backend source intentionally invalidates old state. |
| Reuse/lifecycle | Resident Designer; `GoalOrder._plans` cache; per-draw `WeightedSites`/`CompatibleSites` | Heavy index reuse implemented; controller views reopen per draw. | **No-go for now:** no speculative warm-view cache without a returned profile. |
| Statistical support | Source provenance and `src/vdm_design/priors.py` | COMBS C-score, PL source counts and compact sequence prior had distinct meanings. | Deduplicated observation/structure support, optional externally supplied independence clusters, explicit enrichment baseline. No default popularity policy. |
| Physical delta | `src/vdm_design/diagnostics.py`; `benchmarks/audit_replay.py` | Existing witness proxies did not establish net physical benefit. | Parent/preview/predicted paired measurements, gained/lost contacts, new/removed/exposed unsatisfied atoms, packing and evaluator kept separate. |
| Scientific acceptance | `benchmarking.py`; `benchmarks/replay.py`, `retrospective.py` | Historical performance and predictor records existed, but were not a clean new-policy ablation. | Reusable harness and historical recalculation completed; full new native/GPU comparisons blocked by connection failure. |

## Misunderstandings resolved by source and data

- Sequence-first sampling and lazy alternate-rotamer search were already present. The remaining work was the PL materialization boundary and optional representative ordering.
- COMBS does not impose one universal strict φ/ψ+DSSP gate on all sidechains. Its original implementation distinguishes geometry filtering, backbone-conditioned enrichment and contact-specific choices.
- A Typed virtual-frame RMSD of 0.5 Å is not equivalent to a 0.5 Å center tolerance plus a fixed angular tolerance. The selected native data demonstrate the difference.
- PL natural proximity records include packing contacts. A Typed match or a matched polar-center proxy alone does not establish an H bond, a reduction in BUN or post-prediction repair.
- Distinct descriptor hits, observations, assembly files, PDB IDs and homolog-independent support are different quantities. The selected evidence has no validated homology-cluster denominator.
- Existing speedup was not universally ≥10× under matched actual edits; the recorded reuse aggregate and one trajectory were below that threshold. This branch does not claim to have closed that gap without new real-run evidence.

Detailed owner investigations and cross-review resolutions are in `docs/reviews/` and `wave1-sampling-map.md`. The package-level delivery status is in [SCIENTIFIC_REFINEMENT.md](SCIENTIFIC_REFINEMENT.md).
