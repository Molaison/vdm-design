# Typed geometry and PL backbone refinement

## Decision and evidence boundary

The implemented changes make the existing Typed matcher scientifically inspectable and support a controlled PL backbone experiment. They are opt-in. The selected native evidence does **not** justify replacing the default Typed rule, enabling a PL backbone gate by default, or calling any new tolerance an interaction-specific calibration.

The original 0.5 A Typed virtual-frame RMSD combines translation and rotation. Separating those dimensions changes real selected membership: 0.5 A / 30 deg / 30 deg retains 11 of 23 reconstructable selected Typed aliases. A 35-degree phi/psi gate removes 14 of 24 reconstructable selected PL aliases; adding secondary structure removes no additional aliases in this sample. Neither removal result establishes improved design quality.

Full data and run receipts: [native-selected-calibration](../benchmarks/results/native-selected-calibration/README.md). Independent reviews: [science implementation](reviews/evidence-review-of-science.md), [sampling materialization](reviews/science-review-of-sampling.md).

## Verified starting implementation

The external Designer baseline is `a5408891cc6f0b9327d313adcc45400b68b76821`; the controller baseline is `3739a12f36812669a74ba9d0c936ca4fd1b31a3e`. These were checked against the actual clean remote repositories before development.

| Mechanism | Actual baseline source / behavior | Implication |
|---|---|---|
| Exact PL matching | `vdm_core/pl_catalog.py`, `batch_pl.py`, `pl_spatial.py`: fragment chemistry plus true atom automorphisms; RMSD of real fragment atoms | The old Exact cutoff remains its own rule. |
| Typed PL matching | Producer `library/oxygen-compiler-v5b/astrolabe/mutators/vdm_pl_roles.py`; consumer `pl_catalog.py:descriptor_points` | Center, one-Angstrom normalized base-axis point, optional projected in-plane point. The old virtual-point RMSD is not an independently specified center/angle tolerance. |
| Typed chemistry | Published role signature includes center element/charge/hydrogen count/heavy degree/hybridization/aromaticity/donor/acceptor, base properties, bond order, local formal charge and descriptor kind | The experiment preserves exact equality of this signature. It does not silently broaden donor, acceptor or atom-type compatibility. |
| Typed symmetry / freedom | Plane-helper choices and both plane signs are enumerated; freely rotating/SP3 cases use an axis-only representation | An axis-only frame cannot scientifically constrain rotation about that axis. Plane sign is not a physical distinction. |
| Current COMBS backbone gate | `indexed_cg.py:backbone_row_mask`, `goal_domains.py:BackboneRanges` and central-residue compiled annotations | Optimized COMBS gating was already present. The current custom implementation uses central residue annotations, circular angles and a collapsed secondary-structure class; target coarse SSE is derived from phi/psi windows. These paths were retained. |
| PL backbone metadata | Raw observation has N/CA/C frame coordinates and a pinned original source path/SHA, but no phi/psi or DSSP fields | N/CA/C alone cannot determine phi and psi. Source peptide neighbors must be read from the original structure. |
| Statistical support | PL records distinguish support IDs and distinct-PDB counts; compiled COMBS supplies CG/rota/probe identity and score | None of these fields alone supplies a validated homology-independent sample size. |

## Original COMBS: what was actually verified

Primary implementation: `npolizzi/Combs2024`, fixed commit `c17476366b07e1861a94e133da5bf3a61ba5d6ee`. The investigation read the source and then checked its implications against the tutorial configuration, rather than inferring a universal policy from documentation.

| Question | Verified primary-source anchor | Finding |
|---|---|---|
| Is there one obligatory phi/psi gate? | [`design/_sample.py` contact tolerances](https://github.com/npolizzi/Combs2024/blob/c17476366b07e1861a94e133da5bf3a61ba5d6ee/combs2/design/_sample.py#L33-L36), [filter implementation](https://github.com/npolizzi/Combs2024/blob/c17476366b07e1861a94e133da5bf3a61ba5d6ee/combs2/design/_sample.py#L397-L424) | Tolerances depend on contact class. This code compares circular differences with twice its named tolerance; the sidechain-exclusion option bypasses most non-Gly sidechain angle checks. |
| Is backbone conditioning the same as an angle gate? | [`_sample.py` backbone dependence](https://github.com/npolizzi/Combs2024/blob/c17476366b07e1861a94e133da5bf3a61ba5d6ee/combs2/design/_sample.py#L340-L395) | Central ABPLE/DSSP or three-residue classes, enriched-cluster/top-rank choices, burial and rotamer choices are distinct controls. |
| What does an original example actually enable? | [Biotin tutorial](https://github.com/npolizzi/Combs2024/blob/c17476366b07e1861a94e133da5bf3a61ba5d6ee/tutorials/files/HPC_scripts/biotin/run_design.py#L105-L124), [loading flags](https://github.com/npolizzi/Combs2024/blob/c17476366b07e1861a94e133da5bf3a61ba5d6ee/tutorials/files/HPC_scripts/biotin/run_design.py#L178-L188) | Backbone-independent settings and `filter_by_phi_psi=False` coexist with the sidechain-excluding filter option. Blanket strict-sidechain filtering is not faithful parity with this example. |
| What is C_score? | [`parse/cluster.py`](https://github.com/npolizzi/Combs2024/blob/c17476366b07e1861a94e133da5bf3a61ba5d6ee/combs2/parse/cluster.py#L227-L280) | Within a scored stratum, log(cluster observation count / mean observed-cluster count). ABPLE, DSSP and hydrogen-bond strata are calculated separately. |
| Are AA propensities different? | [`design/functions.py:_make_cg_propensities`](https://github.com/npolizzi/Combs2024/blob/c17476366b07e1861a94e133da5bf3a61ba5d6ee/combs2/design/functions.py#L1432-L1511) | Counts deduplicate CG/rota/probe identities; AA frequency given chemical group/backbone class is divided by its background AA frequency. |
| Does distinct PDB imply independent support? | [`parse/nr.py`](https://github.com/npolizzi/Combs2024/blob/c17476366b07e1861a94e133da5bf3a61ba5d6ee/combs2/parse/nr.py#L31-L66) | The original nonredundancy procedure clusters 24 flanking sequence positions extracted from a 27-character local context, with mismatch cutoff 0.24. It is not just counting PDB IDs. |

These source-level facts complement the original [2020 COMBS paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC7526616/) and [2024 drug-binding design paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC11290694/). The current compact sampler's uniform AA-identity prior must remain distinguished from COMBS enrichment, natural observation count and a binding free energy. The source-balanced diagnostic baseline is documented with `priors.py`; this work does not install a popularity-based sampling default.

### Beads template weights: unverified

The Beads route's actual template-weight implementation and execution artifacts were not available in the retrieved source snapshot, and the remote access failure prevented completing that audit. This remains an explicit WP4/VDM-06 gap. COMBS C_score, PL support counts and legacy `MAX(score)` are not substituted for a verified Beads weight definition. Before comparing that prior, obtain its exact implementation, template identity/deduplication rule and a real weighted-sampling trace.

## Implemented Typed predicate

CLI: `--pl_typed_tolerances '{"position_A":0.5,"axis_deg":30,"plane_deg":30}'`. The example numbers demonstrate syntax, not recommended calibrated thresholds. Omitting the option preserves the existing virtual-frame RMSD path and the original Exact behavior.

| Dimension | New inspectable rule | Undefined dimension |
|---|---|---|
| Chemical compatibility | Exact equality of the existing published role signature; provenance records the predicate and that it passed | No unvalidated alternative chemical equivalence is introduced. |
| Position | Euclidean distance between centers, in A | Required for the experimental policy. |
| Axis | Directed center-to-base angular difference, in degrees | Point-only frames have no axis test. `null` disables the angular limit. |
| Plane | Angle between **unoriented** plane normals, in [0,90] degrees | Axis-only frames have no plane test. `null` disables the angular limit. |

`null` disables an angular tolerance, not validity checks on a frame that claims to define that direction. Degenerate defined directions are rejected. Independent review found that `acos` of a normalized self-dot-product could spuriously reject identical non-axis-aligned float32 frames at a zero-degree tolerance. The implementation now uses stable `atan2(norm(cross), dot)` angles and a 1,000-frame exact-self regression.

The old virtual-frame RMSD is retained as a diagnostic and existing representative-ordering value when the optional physical predicate is used. It is no longer its acceptance criterion. This work does not infer a donor–acceptor distance, hydrogen-bond energy or post-prediction repair from a transfer-frame match.

### Conservative spatial search bound

Both the Python spatial path and production C++ batch path use the same existing grid and native Euclidean prefilter. Let center error be at most e; source and query axis-point lengths be r and s; and directed axis error be at most a. Then

\[
\|r u-s v\|\le |r-s|+2\min(r,s)\sin(a/2).
\]

The axis-point displacement is bounded by this quantity plus e. The in-plane point uses the deliberately broad bound e+r+s because either plane sign is valid. The RMS of these point bounds encloses every exact-predicate match. Centroid displacement is no greater than point RMS, so the existing centroid grid remains recall-safe; the older first-point projection uses its existing square-root-of-point-count outer factor.

Source radial extrema are measured from the float32 descriptors, rather than assuming that stored one-Angstrom vectors are mathematically exact. Bounds are rounded outward. The plane limit refines the final vectorized predicate; it does not tighten this conservative coarse bound. Broad bounds may cost throughput, so no performance improvement is claimed for this experimental option.

Independent verification compares a scalar all-source oracle with the Python grid on 153,600 source/query comparisons and with the actual compiled `descriptor.cpp` batch kernel on 172,800 comparisons. It covers one/two/three-point frames, both grid projections, float32 offsets, free angular limits and boundary cases. No top-k or smaller candidate domain is introduced.

## Implemented PL backbone experiment

CLI: `--pl_backbone_gate none|phi_psi|phi_psi_ss`, default `none`.

`pl_backbone.py` verifies pinned source bytes and reads real neighboring peptide atoms. A broken or missing peptide link leaves that angle unknown. The experimental angle criterion is a circular 35-degree difference for each available phi/psi; it is a comparison baseline, not a threshold calibrated for PL transfer or a declaration of original COMBS equivalence.

For `phi_psi_ss`, source and target are annotated by the same DSSP version, then H/G/I collapse to H, E/B to E, and other assigned states to L. Unknown annotations remain unknown. Missing source/angle/SS information is retained and counted; a known incompatible dimension can still reject an otherwise partly unknown observation.

The target identity follows the actual ProDy caller: label chain, author residue number, and first coordinate model. A unique insertion code is resolved explicitly; ambiguous targets are unknown. A regression uses label chain A, author chain Z, model serial 7 and insertion B. The existing producer already excludes ambiguous duplicate backbone atoms at one chain/number.

DSSP 4 is read through its native mmCIF summary, avoiding the legacy output's chain-ID limits. Protein projections preserve original atom-site column values and polymer metadata; original source SHA and projected DSSP-input SHA are recorded separately. This permits custom ligands such as ZBV without inventing a CCD definition or changing protein coordinates. The existing DSSP 3 text-output path remains available. Successful measurements are cached by source identity/file state, algorithm schema, mode and DSSP runtime/version; transient failures are not persisted as permanent unknowns.

## Selected native experiment

The experiment reuses the existing GPCR and ZBV parent structures and selected chemistry receipt. Of 16 downloaded public assembly files, 15 match the exact original compressed bytes. `32rd-assembly1.cif.gz` differs and its K17R alias is excluded, leaving 24 measured PL aliases, including 23 Typed aliases. The full result carries individual row indices and original/downloaded SHAs.

All 23 Typed virtual RMSDs reconstructed from original source atoms and target backbone-local frames agree with the recorded values within 2.20e-5 A. The single Exact alias lacks its selected atom automorphism in the receipt, so its RMSD is explicitly unassessable; its backbone can still be measured.

| Fixed measured sample | No extra gate | phi/psi | phi/psi + DSSP |
|---|---:|---:|---:|
| GPCR, 12 aliases | 12 retained | 4 retained, 8 rejected | 4 retained, 8 rejected |
| ZBV, 12 aliases after one SHA exclusion | 12 retained | 6 retained, 6 rejected | 6 retained, 6 rejected |
| Total, 24 aliases | 24 retained | 10 retained, 14 rejected | 10 retained, 14 rejected |

All selected target SS values are known. Source SS is unknown for one 5v2c alias after the documented 30-second DSSP timeout; its known phi/psi already rejects it. Twelve known source/target SS mismatches occur only among angle-rejected aliases. Thus this selected sample shows **no additional membership effect from SS**, not evidence that SS can never help another task.

The 23 Typed aliases have center errors 0.203–0.713 A, directed axis errors 11.40–60.13 degrees, and, for 10 plane-defined aliases, normal errors 12.40–71.20 degrees. All were selected under the legacy rule, illustrating its coupled geometry.

| Position A | Axis deg | Plane deg | Retained / 23 Typed aliases | Selected edit instances covered |
|---:|---:|---:|---:|---:|
| 0.50 | 30 | 30 | 11 | 8 |
| 0.50 | 60 | 60 | 17 | 12 |
| 0.50 | unrestricted | unrestricted | 17 | 12 |
| 0.75 | 60 | 60 | 22 | 13 |

The complete 64-policy grid is recorded. An edit instance is `(case, proposal ordinal, edit)`, not a global unique coordinate placement. Selection under the old policy truncates the population: this experiment cannot measure candidate recall outside that policy, the whole candidate funnel, or improved proposals per time budget.

The original selected receipt's 55 listed source-center contacts are all `packing_proximity`. Only one alias uses a polar query center, and its listed source contact is ILE carbon proximity. This is evidence about packing-transfer sensitivity. It supplies no verified hydrogen-bond geometry distribution for calibrating polar interaction tolerances.

## Acceptance and no-go decisions

- Accept the optional independent Typed predicate and conservative coarse search on their tested mathematical/numerical properties. Keep the current default until independent full-domain real-task/predictor evidence supports a change.
- Accept optional source-derived PL backbone measurement and its explicit unknown handling. Do not enable a universal 35-degree or secondary-structure gate merely because it reduces the selected sample.
- Do not promote 0.5 A / 30 degrees / 30 degrees to an interaction-aware default. The available native selected contacts are overwhelmingly packing evidence and have no negative/contact-quality reference population.
- Do not interpret distinct PDB support, observation frequency or C_score as binding free energy or homolog-independent evidence.
- Continue with matched-parent, matched-actual-edit, matched-budget COMBS / Exact / Typed ablations and new prediction audits once remote execution recovers. Required missing outcomes are feasible conformers, net physical delta, preservation after prediction and effective improvements per wall-clock budget.

The final local regression command reports 12 passed tests (8 geometry/backbone, 1 actual C++ batch, 3 compact materialization differential). Independent review additionally reconstructed 96 source/target phi/psi values and all 23 frame metrics without importing this implementation, and checked every alias membership in all 64 policies. The backend implementation lives only in the external Designer; the controller and Astrolabe adapter call that shared implementation.
